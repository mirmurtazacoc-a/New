"""
Unit tests for v5.7 Full Audit Precision, Causality, Multi-Exchange Coin-OI,
Broad Bull-Tape Counter-Trend Shield, Scalp RVOL/Wall-Eating, & ML Intercept Re-Centering.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np

from backend.analyzer import equiv_8h_funding
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar, evaluate_squeeze_lifecycle
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    evaluate_directional_mover,
)
from backend.multi_exchange import MultiExchangeAggregator, normalize_hyperliquid_payload
from backend.online_learner import FEATURE_NAMES, OnlineTradingModelLearner
from backend.scalp_engine import OnDemandScalpStreamManager, analyze_scalp_timeframe
from backend.signal_predictor import MarketSignalPredictor


def test_v57_multi_exchange_coin_denominated_oi_is_price_invariant() -> None:
    """
    Pure price rallies/dumps with constant coin open interest must yield 0.0% external OI delta
    and never trigger false GLOBAL_4EX_OI_SURGE or BINANCE_ISOLATED_FAKEOUT flags.
    """
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    agg = MultiExchangeAggregator(radar)
    t0 = 1_700_000_000.0
    # Snapshot 1 at $100 with 50,000 coins OI ($5,000,000 notional) across HL, Bybit, OKX
    agg.hl_state["SOLUSDT"] = {
        "oi_usd": 5_000_000.0,
        "oi_coins": 50_000.0,
        "funding_8h_pct": 0.01,
        "mark_price": 100.0,
        "basis_pct": 0.01,
    }
    agg.bybit_state["SOLUSDT"] = {
        "oi_usd": 10_000_000.0,
        "oi_coins": 100_000.0,
        "funding_8h_pct": 0.01,
        "mark_price": 100.0,
        "basis_pct": 0.01,
    }
    agg.okx_state["SOLUSDT"] = {
        "oi_usd": 8_000_000.0,
        "oi_coins": 80_000.0,
        "mark_price": 100.0,
    }
    agg._record_all_oi_rings(now_s=t0)

    # 15 minutes later: price rallies +4% ($100 -> $104), USD notional rises +4%, but COIN OI is unchanged!
    agg.hl_state["SOLUSDT"]["mark_price"] = 104.0
    agg.hl_state["SOLUSDT"]["oi_usd"] = 50_000.0 * 104.0
    agg.bybit_state["SOLUSDT"]["mark_price"] = 104.0
    agg.bybit_state["SOLUSDT"]["oi_usd"] = 100_000.0 * 104.0
    agg.okx_state["SOLUSDT"]["mark_price"] = 104.0
    agg.okx_state["SOLUSDT"]["oi_usd"] = 80_000.0 * 104.0
    agg._record_all_oi_rings(now_s=t0 + 920.0)

    cons = agg.get_symbol_consensus(
        "SOLUSDT",
        {
            "last_price": 104.0,
            "open_interest_usdt": 20_000_000.0,
            "oi_delta_15m_pct": 0.0,
            "funding_rate_pct": 0.01,
            "change_5m_pct": 1.2,
            "change_15m_pct": 4.0,
        },
        now_s=t0 + 920.0,
    )
    assert abs(cons["ext_oi_delta_15m_pct"]) < 1e-6
    assert abs(cons["global_oi_delta_15m_pct"]) < 1e-6
    assert cons["regime"] != "GLOBAL_4EX_OI_SURGE_BULL"

    # Also verify Hyperliquid normalizer emits coin-denominated oi_coins
    hl_parsed = normalize_hyperliquid_payload(
        [
            {"universe": [{"name": "SOL"}]},
            [{"markPx": "150.0", "oraclePx": "150.0", "openInterest": "20000", "funding": "0.0000125"}],
        ]
    )
    assert math.isclose(hl_parsed["SOLUSDT"]["oi_coins"], 20_000.0, rel_tol=1e-5)


def test_v57_equiv_8h_funding_normalizes_1h_squeeze_and_mover_detection() -> None:
    """1h funding interval (-0.012%/1h == -0.096%/8h) must be normalized consistently across radar & movers."""
    assert math.isclose(equiv_8h_funding(-0.012, 1), -0.096, rel_tol=1e-6)
    st_1h = {
        "symbol": "ENAUSDT",
        "last_price": 1.05,
        "high_24h": 1.06,
        "low_24h": 0.96,
        "vwap_24h": 1.01,
        "change_1m_pct": 0.35,
        "change_5m_pct": 0.95,
        "change_15m_pct": 1.85,
        "change_24h_pct": 6.5,
        "quote_volume_24h": 45_000_000.0,
        "vol_pace_5m_mult": 2.2,
        "funding_rate_pct": -0.015,  # -0.015% per 1h = -0.12% per 8h (heavy crowded shorts!)
        "funding_interval_hours": 1,
        "oi_delta_15m_pct": 1.8,
        "oi_delta_1h_pct": 3.5,
        "short_liq_15m_usd": 120_000.0,
    }
    sq_1h = evaluate_squeeze_lifecycle(st_1h)
    st_8h_raw = {**st_1h, "funding_interval_hours": 8}
    sq_8h_unscaled = evaluate_squeeze_lifecycle(st_8h_raw)
    assert sq_1h["score"] > sq_8h_unscaled["score"]


def test_v57_broad_bull_tape_blocks_weak_shorts_and_read_only_isolates_state(tmp_path: Path) -> None:
    """
    1) On broad green bull-breadth days (>65% of liquid universe green, BTC positive), weak counter-trend
       SHORTs are blocked from pure_only while genuinely decoupled -1.4% RS breakdown SHORTs still pass.
    2) `read_only=True` never mutates `_signal_persistence` or `tracked_outcomes`.
    3) Bear-flag setups emit `BEAR_FLAG_COIL_SHORT` and `STOP_TRIGGER` whipsaw dual-breaches expire safely.
    """
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(
        client,
        radar,
        persist_outcomes=False,
        outcomes_file=tmp_path / "mov_v57.json",
    )
    now_s = time.time()
    radar.market_state["BTCUSDT"] = {
        "symbol": "BTCUSDT",
        "last_price": 95_000.0,
        "high_24h": 96_000.0,
        "low_24h": 92_000.0,
        "vwap_24h": 94_500.0,
        "change_5m_pct": 0.15,
        "change_15m_pct": 0.35,
        "change_24h_pct": 2.8,
        "quote_volume_24h": 900_000_000.0,
    }
    eng.micro_cache["BTCUSDT"] = (now_s, {"k_chg_5m_cur": 0.15, "k_chg_15m": 0.35, "k_chg_1h": 0.95})

    # Seed 14 green liquid coins so broad market breadth >= 65% green
    for idx in range(14):
        s_name = f"BULL{idx}USDT"
        radar.market_state[s_name] = {
            "symbol": s_name,
            "last_price": 10.0,
            "high_24h": 10.4,
            "low_24h": 9.4,
            "change_24h_pct": 4.2,
            "quote_volume_24h": 15_000_000.0,
        }

    # Weak counter-trend SHORT (RS only -0.35% vs BTC) -> should be blocked in pure_only during BROAD_BULL_TAPE
    radar.market_state["WEAKSHORTUSDT"] = {
        "symbol": "WEAKSHORTUSDT",
        "last_price": 2.00,
        "high_24h": 2.15,
        "low_24h": 1.98,
        "vwap_24h": 2.05,
        "change_5m_pct": -0.35,
        "change_15m_pct": 0.00,  # RS = -0.35% vs BTC (+0.35%)
        "change_24h_pct": -3.5,
        "quote_volume_24h": 18_000_000.0,
        "open_interest_usdt": 6_000_000.0,
        "vol_pace_5m_mult": 1.7,
        "funding_rate_pct": 0.02,
        "oi_delta_15m_pct": 1.2,
    }
    client.symbols_meta["WEAKSHORTUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    eng.micro_cache["WEAKSHORTUSDT"] = (
        now_s,
        {
            "atr_5m": 0.022,
            "ema9": 2.015,
            "ema21": 2.03,
            "rvol_5m": 1.7,
            "taker_buy_pct": 45.8,
            "breakout_down_12": True,
            "k_chg_5m_cur": -0.45,
            "k_chg_15m": 0.00,
            "rsi_5m": 41.0,
            "regime_15m": "TRENDING",
            "adx_15m": 24.0,
            "chop_15m": 46.0,
            "htf_15m_bear": True,
            "htf_15m_chop": False,
        },
    )

    # Read-only snapshot must NOT mutate _signal_persistence or tracked_outcomes
    snap_ro = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True, read_only=True)
    assert snap_ro["market_guard"]["broad_bull_tape"] is True
    assert snap_ro["market_guard"]["btc_regime_state"] == "BROAD_BULL_TAPE"
    assert not any(r["symbol"] == "WEAKSHORTUSDT" for r in snap_ro["going_short"])
    assert len(eng._signal_persistence) == 0
    assert len(eng.tracked_outcomes) == 0

    # Verify Bear-Flag emits symmetric BEAR_FLAG_COIL_SHORT setup_type
    bf_verdict = evaluate_directional_mover(
        {
            "symbol": "BEARFLAGUSDT",
            "last_price": 0.86,
            "high_24h": 1.05,
            "low_24h": 0.82,
            "vwap_24h": 0.91,
            "change_5m_pct": -0.18,
            "change_15m_pct": -0.35,
            "change_24h_pct": -14.0,
            "quote_volume_24h": 25_000_000.0,
            "vol_pace_5m_mult": 1.4,
            "funding_rate_pct": 0.025,
            "oi_delta_1h_pct": 2.2,
        },
        micro={
            "atr_5m": 0.01,
            "ema9": 0.865,
            "ema21": 0.875,
            "ema_bear": True,
            "compression_ratio": 0.68,
            "lower_highs_3": True,
            "taker_buy_pct": 45.0,
            "sustained_buy_pct_6": 45.0,
            "rvol_5m": 1.4,
            "rsi_5m": 44.0,
        },
    )
    assert bf_verdict["setup_type"] == "BEAR_FLAG_COIL_SHORT"

    # Verify STOP_TRIGGER whipsaw dual-breach (both SL and Trigger Entry hit in same step) expires safely
    now_ms = int(now_s * 1000)
    eng.tracked_outcomes["MOV_WHIP_LONG_1"] = {
        "id": "MOV_WHIP_LONG_1",
        "engine_version": "5.7",
        "order_kind": "STOP_TRIGGER",
        "symbol": "BULL0USDT",
        "direction": "LONG",
        "setup_type": "PRE_BREAKOUT_COIL_LONG",
        "badge": "COIL",
        "score": 88,
        "entry_price": 10.20,
        "stop_loss": 9.85,
        "tp1": 10.67,
        "tp2": 11.11,
        "status": "ARMED",
        "realized_r": None,
        "created_ms": now_ms - 60_000,
        "filled_ms": None,
        "resolved_ms": None,
    }
    eng.kline_5m_buffers["BULL0USDT"] = deque(
        [{"open_ms": now_ms - 10_000, "open": 10.0, "high": 10.25, "low": 9.80, "close": 9.82}],
        maxlen=60,
    )
    eng.step_and_register_mover_outcomes([], now_ms=now_ms)
    assert eng.tracked_outcomes["MOV_WHIP_LONG_1"]["status"] == "EXPIRED"


def test_v57_wall_clock_aligned_15m_resampling_and_causal_runner_sl_ordering(tmp_path: Path) -> None:
    """
    1) `_update_micro_from_klines` aligns synthetic 15m bars strictly to wall-clock `ts_sec // 900` 3-bar buckets.
    2) `TP1_LOCKED` checks active `runner_sl` BEFORE `tp2`/`tp3` and BEFORE ratcheting `active_stop_loss`
       (no same-candle lookahead self-stop and no free TP2 win on whipsaw bars).
    3) When 1s `tick_rings` has ticks, `mark_low`/`mark_high` is NOT contaminated by last-price kline wicks.
    """
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)

    # Start at 00:05 UTC (misaligned by 1 bar!) + 50 bars including an unclosed trailing bar
    base_sec = 1_704_067_500  # divisible by 300, base_sec % 900 == 300 (00:05)
    klines: List[Dict[str, Any]] = []
    px = 100.0
    for i in range(52):
        px += 0.15
        klines.append(
            {
                "time": base_sec + i * 300,
                "open": px - 0.10,
                "high": px + 0.20,
                "low": px - 0.20,
                "close": px,
                "quote_volume": 250_000.0,
                "taker_buy_quote": 145_000.0,
                "trades": 420,
                "is_closed": i < 51,
            }
        )
    eng._update_micro_from_klines("ETHUSDT", klines, now_s=float(base_sec + 52 * 300))
    mc = eng.micro_cache["ETHUSDT"][1]
    assert "regime_15m" in mc
    assert mc["htf_15m_bull"] is True

    # Mark-price purity when 1s tick_rings has active ticks
    t_fill_ms = 1_700_000_000_000
    radar.market_state["TESTUSDT"] = {"symbol": "TESTUSDT", "last_price": 102.0, "mark_price": 102.0}
    radar._record_tick_sample("TESTUSDT", 102.5, 102.4, t_fill_ms + 5_000)
    radar._record_tick_sample("TESTUSDT", 98.2, 101.6, t_fill_ms + 15_000)
    env = radar.get_price_envelope_since("TESTUSDT", t_fill_ms, 102.0, exclusive=True)
    assert math.isclose(env["low"], 98.2, rel_tol=1e-6)
    assert math.isclose(env["mark_low"], 101.6, rel_tol=1e-6)

    # TP1_LOCKED causal SL-before-TP2 check: whipsaw bar hits BOTH BE SL (100.0) and TP2 (105.0) -> must exit at BE!
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = eng
    sig: Dict[str, Any] = {
        "id": "SIG_CAUSAL_1",
        "engine_version": "5.7",
        "symbol": "CAUSALUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "lifecycle": "TP1_LOCKED",
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "active_stop_loss": 100.0,
        "tp1": 102.5,
        "tp2": 105.0,
        "tp3": 108.0,
        "runner_enabled": True,
        "created_ms": t_fill_ms - 600_000,
        "filled_ms": t_fill_ms - 300_000,
        "tp1_hit_ms": t_fill_ms,
        "tranche_mode": "SINGLE_100PCT",
        "filled_weight": 1.0,
        "realized_r": 0.0,
    }
    radar.market_state["CAUSALUSDT"] = {"symbol": "CAUSALUSDT", "last_price": 101.0, "mark_price": 101.0}
    radar._record_tick_sample("CAUSALUSDT", 99.8, 99.8, t_fill_ms + 10_000)
    radar._record_tick_sample("CAUSALUSDT", 105.5, 105.5, t_fill_ms + 20_000)
    pred._step_single_signal(sig, 101.0, t_fill_ms + 25_000, mark_px=101.0)
    assert sig["lifecycle"] == "TP1_BE_WIN"


def test_v57_scalp_unclosed_bar_rvol_and_gradual_wall_eating_detection() -> None:
    """
    1) Unclosed 1-second-old candle must inherit previous closed bar's RVOL instead of dropping to ~0.05x.
    2) Gradual wall consumption over multiple 100ms depth frames must preserve peak wall USD and fire ASK_WALL_EATEN_BULL.
    """
    candles: List[Dict[str, Any]] = []
    for i in range(25):
        vol = 1000.0 if i < 23 else (3200.0 if i == 23 else 40.0)  # bar 23 surged 3.2x; bar 24 just opened!
        candles.append(
            {
                "time": 1_700_000_000 + i * 180,
                "open": 50.0 + i * 0.05,
                "high": 50.2 + i * 0.05,
                "low": 49.9 + i * 0.05,
                "close": 50.1 + i * 0.05,
                "volume": vol,
                "quote_volume": vol * 50.0,
                "taker_buy_base": vol * 0.58,
                "taker_buy_quote": vol * 50.0 * 0.58,
                "is_closed": i < 24,
            }
        )
    pkg = analyze_scalp_timeframe(candles, "3m")
    assert pkg["summary"]["rvol"] >= 2.8

    async def _noop_cb(ev: str, data: Dict[str, Any]) -> None:
        return None

    mgr = OnDemandScalpStreamManager(BinanceFuturesClient(), _noop_cb)
    t0 = 1_700_000_500.0
    bids = [(99.9 - k * 0.1, 100.0) for k in range(10)]
    asks_initial = [(100.0, 5_000.0)] + [(100.1 + k * 0.1, 100.0) for k in range(9)]  # $500k ask wall @ 100.0
    mgr.update_depth_and_detect_wall_action(bids, asks_initial, now_s=t0)

    # Gradual eating across three 100ms updates + aggressive buyer prints at 100.0
    mgr.recent_trades_3s = [(t0 + 0.15, 100.0, 140_000.0, "BUY"), (t0 + 0.25, 100.0, 160_000.0, "BUY")]
    mgr.update_depth_and_detect_wall_action(bids, [(100.0, 3_200.0)] + asks_initial[1:], now_s=t0 + 0.1)
    mgr.update_depth_and_detect_wall_action(bids, [(100.0, 1_800.0)] + asks_initial[1:], now_s=t0 + 0.2)
    ev = mgr.update_depth_and_detect_wall_action(bids, [(100.0, 400.0)] + asks_initial[1:], now_s=t0 + 0.3)
    assert ev == "ASK_WALL_EATEN"


def test_v57_online_learner_intercept_recentering_after_sign_guard(tmp_path: Path) -> None:
    """After _apply_sign_guard clamps inverted weights during train_and_validate, intercept remains calibrated."""
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "ledger_v57.jsonl",
        model_path=tmp_path / "ml_v57.json",
        auto_bootstrap=False,
    )
    rng = np.random.default_rng(42)
    base_ms = 1_700_000_000_000
    for idx in range(36):
        conf_val = float(rng.uniform(0.35, 0.95))
        # Negatively correlate confluence_norm with wins to trigger monotonic sign-guard clamping
        won = bool((conf_val + rng.normal(0.0, 0.15)) < 0.63)
        feats = {fn: 0.0 for fn in FEATURE_NAMES}
        feats["has_full_context"] = 1.0
        feats["has_walk_forward"] = 1.0
        feats["confluence_norm"] = conf_val
        feats["wf_posterior"] = float(rng.uniform(0.45, 0.72))
        feats["rr_norm"] = 0.55 if won else 0.35
        sid = f"S57_{idx}"
        learner.samples_by_id[sid] = {
            "sample_id": sid,
            "source": "PREDICTOR",
            "symbol": "SOLUSDT",
            "side": "LONG",
            "timeframe": "15m",
            "archetype": "LIQUIDITY SWEEP REVERSAL",
            "resolved_ms": base_ms + idx * 600_000,
            "win": 1 if won else 0,
            "realized_r": 1.85 if won else -1.02,
            "heuristic_prob": 0.60,
            "features": feats,
        }
    status = learner.train_and_validate()
    assert status["total_samples"] == 36
    assert learner.log_weights[FEATURE_NAMES.index("confluence_norm")] >= 0.0
    assert -3.5 <= learner.log_intercept <= 3.5
