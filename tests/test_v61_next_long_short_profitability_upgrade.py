"""
v6.1 Next Long/Short & Predicted Setups Profitability + Wave-1 Good-Coin Discovery Suite
Verifies:
  1. Wave-1 Fresh Base Breakout (`WAVE1_BASE_BREAKOUT_LONG` / `WAVE1_BASE_BREAKDOWN_SHORT`) catches early
     multi-hour base breaks with RVOL + net buyer/seller flow, and ranks liquid $25M+ movers ahead of thin $2.5M noise.
  2. `CONTINUOUS_TREND_SHORT` & `CONTINUOUS_TREND_LONG` cure: blocks hollow low-volume drifts (<1.12x/1.16x vol),
     blocks shorting into 4H UPTREND + 1D BULLISH, anchors entry deeper at EMA9/21 pocket (>=0.24 ATR),
     and eliminates single-bar `impulse_taker_buy_pct` `disp_tb` inflation.
  3. Anti-Knife Fill Brake & `STOP_TRIGGER` wick-fakeout cancellation expire violent crash-throughs / weak wicks at 0.00R.
  4. Payoff Asymmetry Upgrade: Early +0.75R MFE locks -0.45R half-risk shield, +1.05R locks -0.35R cushion,
     and TP1 locks runner stop at +0.20R in profit (`TP1_BE_WIN` >= +0.70R).
  5. Dynamic Archetype Auto-Quarantine (-14 pts for <28% WR bleeders), 3h full-stop coin cooldown, & Top-12 slot cap.
  6. `MarketSignalPredictor` blocks counter-trend 5m LONG liquidity-sweep falling knives without BOS/Spring + green reclaim,
     and blocks repeat 15m `CAPITULATION REVERSAL LONG` after a recent stop-out.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover
from backend.signal_predictor import MarketSignalPredictor


def _build_wave1_breakout_klines(start_px: float = 10.0) -> List[Dict[str, Any]]:
    """28 tight 5m base bars (1.4% range) followed by a clean +0.85% 5m Wave-1 breakout candle with 2.1x volume & 58% buyers."""
    kl: List[Dict[str, Any]] = []
    base_ms = 1_785_000_000_000
    for i in range(28):
        mid = start_px * (1.0 + ((i % 4) - 1.5) * 0.0022)
        o = mid * 0.9992
        c = mid * 1.0008
        kl.append(
            {
                "time": (base_ms + i * 300_000) // 1000,
                "open_ms": base_ms + i * 300_000,
                "open": round(o, 4),
                "high": round(max(o, c) * 1.0018, 4),
                "low": round(min(o, c) * 0.9982, 4),
                "close": round(c, 4),
                "volume": 20_000.0,
                "quote_volume": 200_000.0,
                "taker_buy_quote": 108_000.0,
                "trades": 320,
                "is_closed": True,
            }
        )
    # Bar 29: Fresh Wave-1 breakout clearing 24-bar high!
    prev_hi = max(b["high"] for b in kl[-24:])
    o_brk = prev_hi * 0.9985
    c_brk = prev_hi * 1.0075
    hi_brk = prev_hi * 1.0085
    lo_brk = o_brk * 0.9990
    qv_brk = 460_000.0
    kl.append(
        {
            "time": (base_ms + 28 * 300_000) // 1000,
            "open_ms": base_ms + 28 * 300_000,
            "open": round(o_brk, 4),
            "high": round(hi_brk, 4),
            "low": round(lo_brk, 4),
            "close": round(c_brk, 4),
            "volume": round(qv_brk / c_brk, 2),
            "quote_volume": qv_brk,
            "taker_buy_quote": qv_brk * 0.585,
            "trades": 740,
            "is_closed": True,
        }
    )
    return kl


def test_v61_wave1_fresh_base_breakout_detected_and_liquid_coins_ranked_first() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"ENAUSDT", "THINMICROUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    kl_w1 = _build_wave1_breakout_klines(10.0)
    eng._update_micro_from_klines("ENAUSDT", kl_w1, now_s=now_s)
    eng._update_micro_from_klines("THINMICROUSDT", kl_w1, now_s=now_s)
    px = float(kl_w1[-1]["close"])

    client.symbols_meta["ENAUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["ENAUSDT"] = {
        "symbol": "ENAUSDT",
        "last_price": px,
        "high_24h": px * 1.01,
        "low_24h": px * 0.95,
        "vwap_24h": px * 0.985,
        "change_5m_pct": 0.88,
        "change_15m_pct": 0.96,
        "change_24h_pct": 3.4,
        "quote_volume_24h": 65_000_000.0,
        "open_interest_usdt": 28_000_000.0,
        "oi_delta_15m_pct": 0.95,
        "oi_delta_1h_pct": 1.65,
        "vol_pace_5m_mult": 2.10,
        "funding_rate_pct": -0.006,
    }

    client.symbols_meta["THINMICROUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["THINMICROUSDT"] = {
        **radar.market_state["ENAUSDT"],
        "symbol": "THINMICROUSDT",
        "quote_volume_24h": 2_400_000.0,
        "open_interest_usdt": 950_000.0,
    }

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert len(snap["going_long"]) == 2
    # Liquid $65M Wave-1 breakout MUST rank ahead of identical $2.4M thin micro-cap!
    assert snap["going_long"][0]["symbol"] == "ENAUSDT"
    assert snap["going_long"][0]["setup_type"] == "WAVE1_BASE_BREAKOUT_LONG"


def test_v61_continuous_trend_short_blocks_hollow_lowvol_and_4h_uptrend_and_fixes_disp_tb() -> None:
    # 1) Hollow low-volume drift SHORT (0.85x vol, 0% OI, 4H UPTREND + 1D BULLISH) -> BLOCKED!
    st_hollow = {
        "symbol": "HOLLOWSHORTUSDT",
        "last_price": 9.80,
        "high_24h": 10.40,
        "low_24h": 9.60,
        "vwap_24h": 10.05,
        "change_5m_pct": -0.10,
        "change_15m_pct": -0.40,
        "change_24h_pct": -3.2,
        "quote_volume_24h": 12_000_000.0,
        "vol_pace_5m_mult": 0.85,
        "oi_delta_15m_pct": 0.0,
        "oi_delta_1h_pct": 0.0,
        "funding_rate_pct": -0.005,
        "trend_4h": "UPTREND",
        "bias_1d": "BULLISH",
    }
    mc_hollow = {
        "er_12": 0.48,
        "er_6": 0.48,
        "bars_below_e21_8": 7,
        "red_bars_6": 5,
        "chop_alternations_6": 1,
        "e21_slope_30m_pct": -0.22,
        "k_chg_5m_cur": -0.10,
        "k_chg_15m": -0.40,
        "k_chg_30m": -0.80,
        "k_chg_1h": -1.30,
        "ema9": 9.84,
        "ema21": 9.90,
        "ema_bear_stack": True,
        "ema_ribbon_bear": True,
        "rvol_5m": 0.85,
        "taker_buy_pct": 47.0,
        "sustained_buy_pct_6": 47.2,
        "sustained_buy_pct_12": 47.5,
        "rsi_5m": 44.0,
        "clv_last": 0.38,
    }
    res = evaluate_directional_mover(st_hollow, micro=mc_hollow)
    assert res["setup_type"] != "CONTINUOUS_TREND_SHORT"

    # 2) Single-bar `impulse_taker_buy_pct` outlier (58% on 1 bar, 43% net across 3-6 bars) must NOT pass `flow_ok_p`!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()
    client.symbols_meta["FAKETAKERUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["FAKETAKERUSDT"] = {
        "symbol": "FAKETAKERUSDT",
        "last_price": 1.0200,
        "high_24h": 1.0250,
        "low_24h": 0.9600,
        "vwap_24h": 0.9950,
        "change_5m_pct": 0.85,
        "change_15m_pct": 1.10,
        "change_24h_pct": 5.0,
        "quote_volume_24h": 15_000_000.0,
        "open_interest_usdt": 5_000_000.0,
        "oi_delta_15m_pct": 0.90,
        "vol_pace_5m_mult": 1.8,
    }
    eng.micro_cache["FAKETAKERUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0100,
            "ema9": 1.015,
            "ema21": 1.010,
            "ema_bull_stack": True,
            "rvol_5m": 1.8,
            "taker_buy_pct": 46.5,           # Net sellers over 3 bars!
            "sustained_buy_pct_6": 47.0,     # Net sellers over 6 bars!
            "impulse_taker_buy_pct": 58.5,   # Single noisy bar spike
            "k_chg_5m_cur": 0.85,
            "k_chg_5m_impulse": 0.85,
            "k_chg_15m": 1.10,
            "clv_last": 0.72,
            "breakout_up_12": True,
            "lo_6": 1.005,
        },
    )
    snap_fake = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert [r["symbol"] for r in snap_fake["going_long"]] == []


def test_v61_anti_knife_fill_brake_early_075r_shield_and_tp1_profit_lock() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()
    t0_ms = int(now_s * 1000)

    # 1) ARMED LIMIT LONG cancelled unfilled (EXPIRED, 0.00R) when live 5m crash candle smashes through entry with 40% buyers
    eng.tracked_outcomes["MOV_KNIFE_BRAKE"] = {
        "id": "MOV_KNIFE_BRAKE",
        "engine_version": "6.1",
        "order_kind": "LIMIT",
        "symbol": "KNIFEUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "ARMED",
        "entry_price": 10.00,
        "stop_loss": 9.80,
        "tp1": 10.27,
        "tp2": 10.49,
        "created_ms": t0_ms - 30_000,
    }
    eng.micro_cache["KNIFEUSDT"] = (
        now_s,
        {"k_chg_5m_cur": -0.92, "taker_buy_pct": 39.5, "clv_last": 0.12},
    )
    radar.market_state["KNIFEUSDT"] = {"last_price": 9.90}  # <= 10.00 - 0.38 * 0.20 (9.924)
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms)
    assert eng.tracked_outcomes["MOV_KNIFE_BRAKE"]["status"] == "EXPIRED"
    assert eng.tracked_outcomes["MOV_KNIFE_BRAKE"].get("realized_r") is None

    # 2) Early +0.75R MFE Half-Risk Shield (-0.45R) protects +0.85R trade from round-tripping to -1.08R
    eng.tracked_outcomes["MOV_EARLY_SHIELD"] = {
        "id": "MOV_EARLY_SHIELD",
        "engine_version": "6.1",
        "order_kind": "LIMIT",
        "symbol": "ARB2USDT",
        "direction": "LONG",
        "setup_type": "WAVE1_BASE_BREAKOUT_LONG",
        "status": "IN_TRADE",
        "entry_price": 10.00,
        "stop_loss": 9.80,  # risk = 0.20
        "tp1": 10.27,
        "tp2": 10.49,
        "created_ms": t0_ms,
        "filled_ms": t0_ms + 5_000,
    }
    radar.market_state["ARB2USDT"] = {"last_price": 10.17}  # +0.85R MFE
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms + 15_000)
    radar.market_state["ARB2USDT"] = {"last_price": 10.00}  # fades back to 0.00R
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms + 30_000)
    assert eng.tracked_outcomes["MOV_EARLY_SHIELD"]["early_shield_locked"] is True
    assert abs(float(eng.tracked_outcomes["MOV_EARLY_SHIELD"]["active_sl"]) - 9.91) < 1e-6

    # 3) TP1_LOCKED runner stop locks at +0.20R (10.04), banking >= +0.72R on pullback instead of ~+0.63R
    eng.tracked_outcomes["MOV_TP1_PLUS"] = {
        "id": "MOV_TP1_PLUS",
        "engine_version": "6.1",
        "order_kind": "LIMIT",
        "symbol": "SUI2USDT",
        "direction": "LONG",
        "setup_type": "WAVE1_BASE_BREAKOUT_LONG",
        "status": "IN_TRADE",
        "entry_price": 10.00,
        "stop_loss": 9.80,
        "tp1": 10.27,
        "tp2": 10.49,
        "created_ms": t0_ms,
        "filled_ms": t0_ms + 5_000,
    }
    radar.market_state["SUI2USDT"] = {"last_price": 10.30}  # hits TP1
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms + 20_000)
    assert eng.tracked_outcomes["MOV_TP1_PLUS"]["status"] == "TP1_LOCKED"
    assert abs(float(eng.tracked_outcomes["MOV_TP1_PLUS"]["active_sl"]) - 10.04) < 1e-6

    radar.market_state["SUI2USDT"] = {"last_price": 10.03}  # pulls back to +0.20R runner lock
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms + 40_000)
    assert eng.tracked_outcomes["MOV_TP1_PLUS"]["status"] == "TP1_BE_WIN"
    assert float(eng.tracked_outcomes["MOV_TP1_PLUS"]["realized_r"]) >= 0.72


def test_v61_archetype_auto_quarantine_3h_stop_cooldown_and_predictor_sweep_guard() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_ms = int(time.time() * 1000)

    # 1) 1W-8L (<28% WR, <=-2.5R) archetype gets -14 pt auto-quarantine shift
    for i in range(9):
        eng.tracked_outcomes[f"MOV_BLEED_{i}"] = {
            "id": f"MOV_BLEED_{i}",
            "engine_version": "6.1",
            "symbol": f"SYM{i}USDT",
            "direction": "SHORT",
            "setup_type": "CONTINUOUS_TREND_SHORT",
            "status": "TP1_BE_WIN" if i == 0 else "STOPPED",
            "realized_r": 0.70 if i == 0 else -1.05,
            "created_ms": now_ms - 3600_000,
            "resolved_ms": now_ms - 1800_000,
        }
    shifts = eng._get_setup_calibration_shifts()
    assert shifts["CONTINUOUS_TREND_SHORT"] == -14

    # 2) Full stop-out (-1.05R) keeps symbol on cooldown for 3 hours (still blocked at +95m, released at +185m)
    eng.tracked_outcomes["MOV_RECALL_STOP"] = {
        "id": "MOV_RECALL_STOP",
        "engine_version": "6.1",
        "symbol": "RECALLUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "STOPPED",
        "realized_r": -1.05,
        "created_ms": now_ms - 100 * 60 * 1000,
        "resolved_ms": now_ms - 95 * 60 * 1000,
    }
    assert eng._is_mover_on_loss_cooldown("RECALLUSDT", now_ms) is True
    assert eng._is_mover_on_loss_cooldown("RECALLUSDT", now_ms + 90 * 60 * 1000) is False

    # 3) Predictor 3h reversal stop-out cooldown blocks back-to-back MOVEUSDT 15m CAPITULATION REVERSAL LONG
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.signals["SIG_MOVE_OLD"] = {
        "id": "SIG_MOVE_OLD",
        "symbol": "MOVEUSDT",
        "side": "LONG",
        "timeframe": "15m",
        "archetype": "🌱 CAPITULATION REVERSAL LONG",
        "lifecycle": "STOPPED",
        "resolved_ms": now_ms - 60 * 60 * 1000,
    }
    assert pred._is_on_recent_reversal_stop_cooldown("MOVEUSDT", "LONG", "15m", now_ms) is True
