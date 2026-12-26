"""
Regression tests for v5.9 Chronological Bar-by-Bar PC Sleep-Gap Replay
and BREAKOUT_IGNITION / BREAKDOWN_IGNITION Climax Blow-Off De-Noising.
"""
from __future__ import annotations

from collections import deque
import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine
from backend.signal_predictor import MarketSignalPredictor


def test_v59_mover_chronological_bar_replay_across_3h_pc_sleep_gap() -> None:
    """
    Reproduces live CKBUSDT sleep-gap bug:
      - Trade is IN_TRADE at t0 (entry=100, sl=98, tp1=102.7, tp2=104.9).
      - PC sleeps for 3 hours (t0 -> t0 + 180m).
      - At t0 + 15m, candle pumps to 104.3 (+2.15R >= TP1 102.7) with low=100.4 (> SL).
      - At t0 + 100m, candle pulls back to 97.5 (<= original SL 98.0, <= BE 100.0).
      - Bar-by-bar replay MUST lock TP1 at t0 + 15m and resolve as TP1_BE_WIN (+0.63R), NEVER -1.08R STOPPED!
      - Also verifies an ARMED trade that filled at +10m and hit TP2 at +35m during sleep resolves as TP2_WON!
    """
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    t0_ms = 1_700_000_000_000

    eng.tracked_outcomes["MOV_CKB_SLEEP"] = {
        "id": "MOV_CKB_SLEEP",
        "engine_version": "5.9",
        "order_kind": "LIMIT",
        "symbol": "CKBUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "badge": "CONT",
        "score": 91,
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "tp1": 102.7,
        "tp2": 104.9,
        "status": "IN_TRADE",
        "realized_r": None,
        "created_ms": t0_ms - 300_000,
        "filled_ms": t0_ms,
        "resolved_ms": None,
    }

    bars_ckb: List[Dict[str, Any]] = []
    for i in range(1, 37):
        b_open = t0_ms + i * 300_000
        if i == 3:
            # +15m: smashes through TP1 (102.7) up to 104.3 (+2.15R!) without touching SL
            bars_ckb.append({"open_ms": b_open, "open": 101.0, "high": 104.3, "low": 100.5, "close": 103.6, "is_closed": True})
        elif i == 20:
            # +100m: pulls back through BE (100.0) down to 97.5
            bars_ckb.append({"open_ms": b_open, "open": 100.8, "high": 101.0, "low": 97.5, "close": 98.0, "is_closed": True})
        else:
            px_b = 101.2 if i < 20 else 98.2
            bars_ckb.append({"open_ms": b_open, "open": px_b, "high": px_b + 0.3, "low": px_b - 0.3, "close": px_b, "is_closed": True})

    eng.kline_5m_buffers["CKBUSDT"] = deque(bars_ckb, maxlen=64)
    radar.market_state["CKBUSDT"] = {"symbol": "CKBUSDT", "last_price": 98.2}

    # ARMED trade that filled at +10m and hit TP2 at +35m while PC slept 3h
    eng.tracked_outcomes["MOV_ARMED_SLEEP_WIN"] = {
        "id": "MOV_ARMED_SLEEP_WIN",
        "engine_version": "5.9",
        "order_kind": "LIMIT",
        "symbol": "VVVUSDT",
        "direction": "LONG",
        "setup_type": "BREAKOUT_IGNITION_LONG",
        "badge": "BRK",
        "score": 90,
        "entry_price": 30.0,
        "stop_loss": 29.4,
        "tp1": 30.81,
        "tp2": 31.47,
        "status": "ARMED",
        "realized_r": None,
        "created_ms": t0_ms,
        "filled_ms": None,
        "resolved_ms": None,
    }
    bars_vvv: List[Dict[str, Any]] = []
    for i in range(1, 37):
        b_open = t0_ms + i * 300_000
        if i == 2:
            # +10m (within 25m ARMED window!): dips to 29.95 -> fills LIMIT @ 30.0
            bars_vvv.append({"open_ms": b_open, "open": 30.2, "high": 30.4, "low": 29.95, "close": 30.3, "is_closed": True})
        elif i == 7:
            # +35m: rallies to 31.60 -> hits TP2 (31.47)!
            bars_vvv.append({"open_ms": b_open, "open": 30.7, "high": 31.60, "low": 30.6, "close": 31.5, "is_closed": True})
        else:
            bars_vvv.append({"open_ms": b_open, "open": 30.25, "high": 30.35, "low": 30.15, "close": 30.30, "is_closed": True})

    eng.kline_5m_buffers["VVVUSDT"] = deque(bars_vvv, maxlen=64)
    radar.market_state["VVVUSDT"] = {"symbol": "VVVUSDT", "last_price": 30.5}

    # Wake up 3 hours later in a single step!
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms + 185 * 60 * 1000)

    ckb = eng.tracked_outcomes["MOV_CKB_SLEEP"]
    assert ckb["status"] == "TP1_BE_WIN"
    assert float(ckb["realized_r"]) > 0.50

    vvv = eng.tracked_outcomes["MOV_ARMED_SLEEP_WIN"]
    assert vvv["status"] == "TP2_WON"
    assert float(vvv["realized_r"]) >= 1.80


def test_v59_predictor_chronological_bar_replay_across_pc_sleep_gap() -> None:
    """Predicted Setups (`MarketSignalPredictor`) also replay missed 5m bars chronologically across sleep gaps."""
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = eng
    t0_ms = 1_700_000_000_000

    sig: Dict[str, Any] = {
        "id": "SIG_SLEEP_15M",
        "engine_version": "5.9",
        "symbol": "HYPEUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "lifecycle": "IN_TRADE",
        "entry_price": 50.0,
        "fill_price": 50.0,
        "stop_loss": 49.0,
        "active_stop_loss": 49.0,
        "tp1": 51.4,
        "tp2": 52.5,
        "runner_enabled": False,
        "price_precision": 3,
        "created_ms": t0_ms - 600_000,
        "filled_ms": t0_ms,
        "tranche_mode": "E1_E2_FULL",
        "filled_weight": 1.0,
        "realized_r": None,
    }
    pred.signals[sig["id"]] = sig

    bars_hype: List[Dict[str, Any]] = []
    for i in range(1, 30):
        b_open = t0_ms + i * 300_000
        if i == 4:
            # +20m: hits TP1 (51.4) up to 51.9
            bars_hype.append({"open_ms": b_open, "open": 50.5, "high": 51.9, "low": 50.4, "close": 51.6, "is_closed": True})
        elif i == 18:
            # +90m: drops back below BE (50.0) to 48.7
            bars_hype.append({"open_ms": b_open, "open": 50.2, "high": 50.3, "low": 48.7, "close": 48.9, "is_closed": True})
        else:
            px_h = 50.6 if i < 18 else 48.9
            bars_hype.append({"open_ms": b_open, "open": px_h, "high": px_h + 0.2, "low": px_h - 0.2, "close": px_h, "is_closed": True})

    eng.kline_5m_buffers["HYPEUSDT"] = deque(bars_hype, maxlen=64)
    radar.market_state["HYPEUSDT"] = {"symbol": "HYPEUSDT", "last_price": 48.9, "mark_price": 48.9}

    pred.update_live_lifecycles(now_ms=t0_ms + 150 * 60 * 1000)
    assert sig["lifecycle"] == "TP1_BE_WIN"
    assert float(sig["realized_r_net"]) > 0.50


def test_v59_breakout_ignition_blocks_late_climax_spikes_and_anchors_ema9_retest() -> None:
    """
    1) Late +2.15% single-bar 5m climax spike (stretch 1.75 ATR, RSI 72) is blocked from Pure Mode.
    2) Early +0.95% 12-bar breakout with OI +0.8%, CLV 0.78, and healthy stretch (0.85 ATR) passes Pure Mode
       and anchors its retest limit >= 0.16 ATR below live price toward EMA9.
    """
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # 1) Overextended small-cap blow-off spike (like PLUME / CHIP 96-score losers)
    client.symbols_meta["CLIMAXUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["CLIMAXUSDT"] = {
        "symbol": "CLIMAXUSDT",
        "last_price": 1.0500,
        "high_24h": 1.0520,
        "low_24h": 0.9400,
        "vwap_24h": 0.9900,
        "change_1m_pct": 0.75,
        "change_5m_pct": 2.15,
        "change_15m_pct": 2.40,
        "change_24h_pct": 11.0,
        "quote_volume_24h": 7_500_000.0,
        "open_interest_usdt": 3_000_000.0,
        "oi_delta_15m_pct": 0.80,
        "vol_pace_5m_mult": 2.8,
        "funding_rate_pct": 0.01,
    }
    eng.micro_cache["CLIMAXUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0120,
            "ema9": 1.0320,
            "ema21": 1.0280,
            "ema_bull": True,
            "ema21_stretch_atr": 1.83,
            "rsi_5m": 72.5,
            "rvol_5m": 2.8,
            "taker_buy_pct": 58.0,
            "sustained_buy_pct_6": 55.0,
            "k_chg_5m_cur": 2.15,
            "k_chg_5m_impulse": 2.15,
            "k_chg_15m": 2.40,
            "clv_last": 0.75,
            "breakout_up_12": True,
            "lo_6": 1.0260,
            "regime_15m": "TRENDING",
            "adx_15m": 25.0,
            "chop_15m": 44.0,
            "htf_15m_bull": True,
            "htf_15m_chop": False,
        },
    )

    # 2) Clean early 12-bar breakout with healthy stretch (0.85 ATR, RSI 63, CLV 0.78, OI +0.9%)
    client.symbols_meta["EARLYBRKUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["EARLYBRKUSDT"] = {
        "symbol": "EARLYBRKUSDT",
        "last_price": 1.0200,
        "high_24h": 1.0220,
        "low_24h": 0.9600,
        "vwap_24h": 0.9950,
        "change_1m_pct": 0.35,
        "change_5m_pct": 0.95,
        "change_15m_pct": 1.15,
        "change_24h_pct": 5.8,
        "quote_volume_24h": 18_000_000.0,
        "open_interest_usdt": 6_500_000.0,
        "oi_delta_15m_pct": 0.95,
        "oi_delta_1h_pct": 1.8,
        "vol_pace_5m_mult": 1.9,
        "funding_rate_pct": -0.005,
    }
    eng.micro_cache["EARLYBRKUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0100,
            "ema9": 1.0155,
            "ema21": 1.0115,
            "ema_bull": True,
            "ema21_stretch_atr": 0.85,
            "rsi_5m": 63.0,
            "rvol_5m": 1.9,
            "taker_buy_pct": 57.5,
            "sustained_buy_pct_6": 55.0,
            "k_chg_5m_cur": 0.95,
            "k_chg_5m_impulse": 0.95,
            "k_chg_15m": 1.15,
            "clv_last": 0.78,
            "breakout_up_12": True,
            "lo_6": 1.0060,
            "regime_15m": "TRENDING",
            "adx_15m": 24.0,
            "chop_15m": 45.0,
            "htf_15m_bull": True,
            "htf_15m_chop": False,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True, read_only=True)
    long_syms = [r["symbol"] for r in snap["going_long"]]
    assert "CLIMAXUSDT" not in long_syms
    assert "EARLYBRKUSDT" in long_syms
    early_row = next(r for r in snap["going_long"] if r["symbol"] == "EARLYBRKUSDT")
    assert early_row["entry_price"] <= 1.0200 - 0.16 * 0.0100 + 1e-6
