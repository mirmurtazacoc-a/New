"""
Unit & Integration Tests for PerpPulse v5.0 Precision & Execution Physics Suite:
1. Archetype-Matched Walk-Forward Backtesting (`SWEEP_REVERSAL`, `COIL_BREAKOUT`, `FVG_PULLBACK`, `AUTO`)
2. Velocity-Impact Brake on Resting Limits (prevents 60s vertical waterfall knife-catch stop-outs)
3. Smart In-Trade Early Abort (`THESIS_ABORT` saving ~0.55R-0.65R on post-grace OI flush / structure break)
4. 22-Feature Online Self-Learning ML Model + Zero-Loss 16->22 Saved Weight Migration
5. `BTCDOMUSDT` & `ETH/BTC` Altseason Rotation + Narrative Sector Correlation Cap (`MEME`, `AI_DEPIN`, `DEFI_RWA`, etc.)
6. Sub-Second / 1s WebSocket Tick-Ring & Post-Event Kline `High / Low` Wick Envelope Accounting
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    classify_coin_sector,
    compute_alt_rotation_regime,
)
from backend.online_learner import (
    FEATURE_NAMES,
    OnlineTradingModelLearner,
    extract_causal_features,
)
from backend.signal_predictor import MarketSignalPredictor, walk_forward_backtest


def _make_mean_reverting_range_candles(n: int = 120) -> List[Dict[str, Any]]:
    """
    Build a deterministic range-bound candle series where:
      - Downside 10-bar liquidity sweeps reclaim and bounce +2.5% (SWEEP_REVERSAL wins)
      - Upside 8-bar high-volume breakouts immediately mean-revert -2.5% (COIL_BREAKOUT fails)
    """
    candles: List[Dict[str, Any]] = []
    px = 100.0
    for i in range(n):
        cycle = i % 16
        vol = 1000.0
        if cycle == 5:
            # Downside sweep below prior 10-bar low (~98.8) with bullish reclaim close -> bounces next bars
            o, l, h, c = 99.4, 97.9, 99.8, 99.5
            vol = 1800.0
        elif cycle in (6, 7, 8):
            # Follow-through bounce up to ~102.4 (hits Sweep TP1 & TP2)
            step = (cycle - 5) * 0.95
            o = 99.5 + (step - 0.95)
            c = 99.5 + step
            l = o - 0.15
            h = c + 0.35
        elif cycle == 12:
            # Fake upside breakout above prior 8-bar high (~102.7) on high volume -> dumps next bars
            o, l, h, c = 101.8, 101.6, 103.4, 103.2
            vol = 2400.0
        elif cycle in (13, 14, 15):
            # Mean-reversion dump back to 99.2 (stops out breakout chasers)
            step = (cycle - 12) * 1.35
            o = 103.2 - (step - 1.35)
            c = 103.2 - step
            h = o + 0.15
            l = c - 0.35
        else:
            o = px
            c = 100.0 + (0.25 if (i % 2 == 0) else -0.25)
            h = max(o, c) + 0.45
            l = min(o, c) - 0.45
        px = c
        candles.append(
            {
                "open_time": 1_700_000_000_000 + i * 300_000,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": vol,
                "is_closed": True,
            }
        )
    return candles


def test_v50_archetype_matched_walk_forward_backtest() -> None:
    candles = _make_mean_reverting_range_candles(135)
    wf_sweep = walk_forward_backtest(candles, side="LONG", archetype="LIQUIDITY SWEEP REVERSAL", horizon_bars=12)
    wf_brk = walk_forward_backtest(candles, side="LONG", archetype="VOLATILITY COIL BREAKOUT", horizon_bars=12)
    wf_fvg = walk_forward_backtest(candles, side="LONG", archetype="TREND FVG RETEST", horizon_bars=12)

    assert wf_sweep["matched_family"] == "SWEEP_REVERSAL"
    assert wf_brk["matched_family"].startswith("COIL_BREAKOUT")
    assert wf_fvg["matched_family"].startswith("FVG_PULLBACK")
    assert wf_sweep["sample_trades"] >= 4
    assert wf_brk["sample_trades"] >= 3
    # On a range-bound coin, Sweep Reversal significantly outperforms Breakout chasing!
    assert wf_sweep["posterior_win_prob"] > wf_brk["posterior_win_prob"] + 0.15
    assert wf_sweep["profit_factor"] > wf_brk["profit_factor"]


def test_v50_velocity_impact_brake_blocks_waterfall_then_fills_or_invalidates() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)

    # Case A: Waterfall hits entry -> brake holds -> micro-wick bounce clears brake -> clean fill!
    sig_a = {
        "id": "SOLUSDT_5m_LONG_1000",
        "symbol": "SOLUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "entry_price": 150.0,
        "entry_zone": [149.8, 150.2],
        "stop_loss": 148.2,
        "active_stop_loss": 148.2,
        "tp1": 152.7,
        "tp2": 154.5,
        "price_precision": 3,
        "created_ms": 1_000_000,
        "expires_ms": 2_200_000,
        "lifecycle": "ARMED",
        "_live_micro": {
            "k_chg_5m_cur": -1.35,
            "clv_last": 0.06,
            "taker_buy_pct": 33.0,
            "bull_cvd_absorption": False,
            "lower_wick_spring": False,
        },
    }
    pred._step_single_signal(sig_a, live_px=149.95, now_ms=1_030_000, mark_px=149.95)
    assert sig_a["lifecycle"] == "ARMED"
    assert sig_a["velocity_brake_active"] is True
    assert "Velocity Brake" in sig_a["velocity_brake_reason"]

    # Next tick: seller exhaustion & micro-wick bounce (CLV rises to 0.44, buyers 49%) while at 149.98
    sig_a["_live_micro"] = {
        "k_chg_5m_cur": -0.75,
        "clv_last": 0.44,
        "taker_buy_pct": 49.0,
        "bull_cvd_absorption": True,
        "lower_wick_spring": False,
    }
    pred._step_single_signal(sig_a, live_px=149.98, now_ms=1_045_000, mark_px=149.98)
    assert sig_a["lifecycle"] == "IN_TRADE"
    assert sig_a["velocity_brake_active"] is False
    assert sig_a["fill_price"] == 149.98

    # Case B: Waterfall slices straight through entry AND hits SL -> INVALIDATED (0.0R loss saved!)
    sig_b = {
        "id": "SUIUSDT_5m_LONG_1000",
        "symbol": "SUIUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "entry_price": 3.000,
        "entry_zone": [2.995, 3.005],
        "stop_loss": 2.950,
        "active_stop_loss": 2.950,
        "tp1": 3.075,
        "tp2": 3.125,
        "price_precision": 4,
        "created_ms": 1_000_000,
        "expires_ms": 2_200_000,
        "lifecycle": "ARMED",
        "_live_micro": {
            "k_chg_5m_cur": -1.45,
            "clv_last": 0.05,
            "taker_buy_pct": 31.0,
        },
    }
    pred._step_single_signal(sig_b, live_px=2.998, now_ms=1_020_000, mark_px=2.998)
    assert sig_b["lifecycle"] == "ARMED"
    pred._step_single_signal(sig_b, live_px=2.945, now_ms=1_035_000, mark_px=2.948)
    assert sig_b["lifecycle"] == "INVALIDATED"
    assert sig_b.get("realized_r") is None


def test_v50_smart_in_trade_early_abort_saves_r_after_grace_period() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)

    radar.market_state["ENAUSDT"] = {
        "symbol": "ENAUSDT",
        "last_price": 0.980,
        "mark_price": 0.980,
        "oi_delta_5m_pct": -2.9,
        "oi_delta_15m_pct": -3.6,
        "change_5m_pct": -0.85,
    }
    sig = {
        "id": "ENAUSDT_5m_LONG_2000",
        "engine_version": "5.0",
        "symbol": "ENAUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "entry_price": 1.000,
        "fill_price": 1.000,
        "filled_weight": 1.0,
        "stop_loss": 0.950,
        "active_stop_loss": 0.950,
        "tp1": 1.075,
        "tp2": 1.125,
        "price_precision": 4,
        "created_ms": 2_000_000,
        "filled_ms": 2_010_000,
        "lifecycle": "IN_TRADE",
        "_live_micro": {
            "k_chg_5m_cur": -0.85,
            "taker_buy_pct": 38.0,
            "upthrust_trap_short": False,
            "bear_cvd_exhaustion": True,
        },
    }

    # 1) Inside 3-minute grace window (held 90s): do NOT prematurely abort at -0.40R!
    pred._step_single_signal(sig, live_px=0.980, now_ms=2_100_000, mark_px=0.980)
    assert sig["lifecycle"] == "IN_TRADE"

    # 2) Past 3-minute grace window (held 220s) with heavy -2.9% OI long flush + 62% sellers at -0.40R -> THESIS_ABORT!
    pred._step_single_signal(sig, live_px=0.980, now_ms=2_230_000, mark_px=0.980)
    assert sig["lifecycle"] == "THESIS_ABORT"
    assert -0.45 <= float(sig["realized_r"]) <= -0.35
    assert "Early Abort" in sig["abort_reason"]


def test_v50_online_learner_22_features_and_16_to_22_weight_migration(tmp_path: Path) -> None:
    assert len(FEATURE_NAMES) == 22
    feats = extract_causal_features(
        side="LONG",
        timeframe="15m",
        confluence_score=76.0,
        counter_score=34.0,
        rr_ratio=2.5,
        entry_distance_atr=0.4,
        alpha_context={
            "archetype": "VOLATILITY COIL BREAKOUT",
            "adx14": 31.0,
            "chop14": 41.0,
            "rs_regime": "ALPHA_LEADER",
            "rs_vs_btc_pct": 2.4,
            "trapped_oi_regime": "TRAPPED_SHORTS_UNDERWATER",
            "spot_perp_regime": "SPOT_ACCUMULATION_BULL",
            "cross_ex_regime": "HL_WHALES_LONG_VS_BINANCE_SHORTS",
            "micro_5m": {"bull_cvd_absorption": True, "spring_reclaim_long": True},
        },
    )
    assert feats["regime_trend_chop"] > 0.5
    assert feats["rs_vs_btc_aligned"] >= 0.85
    assert feats["trapped_oi_aligned"] == 1.0
    assert feats["spot_perp_aligned"] == 1.0
    assert feats["multi_ex_aligned"] == 1.0
    assert feats["candle_physics_5m"] >= 0.75

    # Verify seamless migration of saved 16-feature v4.x model state into 22-feature v5.0 learner
    legacy_16 = FEATURE_NAMES[:16]
    model_file = tmp_path / "ml_model_state.json"
    ledger_file = tmp_path / "ml_ledger.jsonl"
    legacy_payload = {
        "model_version": 9,
        "last_trained_ms": 1_790_000_000_000,
        "feature_names": legacy_16,
        "promoted_linear": True,
        "promoted_ridge": True,
        "best_l2_logistic": 2.5,
        "best_l2_ridge": 3.0,
        "scaler_mean": [0.1 * i for i in range(16)],
        "scaler_std": [1.0 for _ in range(16)],
        "log_weights": [0.25 if i == 0 else 0.05 for i in range(16)],
        "log_intercept": 0.12,
        "ridge_weights": [0.18 if i == 0 else 0.02 for i in range(16)],
        "ridge_intercept": 0.22,
        "symbol_posteriors": {"SOLUSDT": {"trades": 5, "wins": 4, "losses": 1, "raw_win_rate_pct": 80.0, "posterior_win_prob": 0.65, "posterior_expected_r": 0.55, "cumulative_r": 3.4, "last_resolved_ms": 1_790_000_000_000}},
        "archetype_posteriors": {},
        "tf_side_posteriors": {},
        "quarantined_symbols": {},
        "quarantined_archetypes": {},
        "metrics": {"rich_context_samples": 24, "overall_win_rate_pct": 54.0},
    }
    model_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    learner = OnlineTradingModelLearner(ledger_path=ledger_file, model_path=model_file, auto_bootstrap=False)
    assert learner.model_version == 9
    assert learner.promoted_linear is True
    assert len(learner.log_weights) == 22
    assert abs(float(learner.log_weights[0]) - 0.25) < 1e-6
    assert abs(float(learner.log_weights[16])) < 1e-6  # New feature initialized safely to 0.0
    scored = learner.score_setup(
        symbol="SOLUSDT",
        side="LONG",
        timeframe="15m",
        heuristic_prob=0.68,
        heuristic_expected_r=0.65,
        confluence_score=74.0,
        counter_score=36.0,
        rr_ratio=2.4,
    )
    assert 50.0 <= scored["calibrated_win_prob_pct"] <= 89.0


def test_v50_btcdom_altseason_rotation_and_sector_correlation_cap() -> None:
    assert classify_coin_sector("1000PEPEUSDT") == "MEME"
    assert classify_coin_sector("WIFUSDT") == "MEME"
    assert classify_coin_sector("TAOUSDT") == "AI_DEPIN"
    assert classify_coin_sector("ENAUSDT") == "DEFI_RWA"
    assert classify_coin_sector("SOLUSDT") == "L1_MAJOR"
    assert classify_coin_sector("BTCUSDT") == "BTC_ETH"

    # 1) Altseason Rotation: BTCDOM falling + ETH outperforming BTC
    ms_alt = {
        "BTCUSDT": {"last_price": 95000.0, "change_15m_pct": 0.20, "change_24h_pct": 1.0},
        "ETHUSDT": {"last_price": 3600.0, "change_15m_pct": 0.65, "change_24h_pct": 3.1},
        "BTCDOMUSDT": {"last_price": 54.2, "change_15m_pct": -0.35, "change_24h_pct": -1.1},
    }
    rot_alt = compute_alt_rotation_regime(ms_alt)
    assert rot_alt["regime"] == "ALTSEASON_ROTATION"
    assert rot_alt["runner_boost"] is True
    assert rot_alt["alt_long_pts"] > 0

    # 2) BTC Dominance Drain: BTC pumping while BTCDOM rises and ETH/BTC lags
    ms_drain = {
        "BTCUSDT": {"last_price": 97000.0, "change_15m_pct": 0.75, "change_24h_pct": 2.8},
        "ETHUSDT": {"last_price": 3550.0, "change_15m_pct": 0.10, "change_24h_pct": 0.5},
        "BTCDOMUSDT": {"last_price": 56.8, "change_15m_pct": 0.32, "change_24h_pct": 1.2},
    }
    rot_drain = compute_alt_rotation_regime(ms_drain)
    assert rot_drain["regime"] == "BTC_DRAIN_HEADWIND"
    assert rot_drain["alt_long_pts"] < 0

    # 3) Sector Slot Cap: Max 2 at-risk MEME LONGs; 3rd weaker blocked, stronger (> +1.5%) evicts weakest ARMED!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    s1 = {"id": "DOGE_15m_LONG", "symbol": "DOGEUSDT", "timeframe": "15m", "side": "LONG", "lifecycle": "IN_TRADE", "win_prob_pct": 68.0}
    s2 = {"id": "PEPE_15m_LONG", "symbol": "1000PEPEUSDT", "timeframe": "15m", "side": "LONG", "lifecycle": "ARMED", "win_prob_pct": 65.0}
    pred.signals[s1["id"]] = s1
    pred.signals[s2["id"]] = s2
    open_sigs = [s1, s2]

    # Weaker 3rd MEME LONG (66.0% <= 65.0 + 1.5) is blocked
    assert pred._enforce_sector_slot_cap("WIFUSDT", "LONG", 66.0, open_sigs, existing=None) is None
    assert "PEPE_15m_LONG" in pred.signals

    # Uncorrelated AI_DEPIN LONG is allowed right alongside 2 MEME LONGs
    assert pred._enforce_sector_slot_cap("TAOUSDT", "LONG", 64.0, open_sigs, existing=None) is not None

    # Much stronger 3rd MEME LONG (71.5% > 65.0 + 1.5) evicts weaker ARMED PEPE slot!
    updated_open = pred._enforce_sector_slot_cap("BONKUSDT", "LONG", 71.5, open_sigs, existing=None)
    assert updated_open is not None
    assert "PEPE_15m_LONG" not in pred.signals


def test_v50_subsecond_tick_ring_and_post_event_wick_envelope_tracking() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    mover = MarketDirectionalMoverEngine(client, radar)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = mover

    # Pre-creation deep wick at t=900ms MUST NOT contaminate a signal created at t=1000ms!
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "18.50", "P": "2.0", "q": "50000000"}], now_ms=900)
    radar.ingest_mark_price_array([{"s": "LINKUSDT", "p": "18.50", "i": "18.50", "r": "0.0001"}], now_ms=900)

    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "20.20", "P": "2.0", "q": "50000000"}], now_ms=1000)
    radar.ingest_mark_price_array([{"s": "LINKUSDT", "p": "20.20", "i": "20.20", "r": "0.0001"}], now_ms=1000)

    sig = {
        "id": "LINKUSDT_5m_LONG_1",
        "engine_version": "5.0",
        "symbol": "LINKUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "entry_price": 20.00,
        "entry_zone": [19.95, 20.05],
        "stop_loss": 19.50,
        "active_stop_loss": 19.50,
        "tp1": 20.75,
        "tp2": 21.25,
        "price_precision": 3,
        "created_ms": 1000,
        "expires_ms": 900_000,
        "lifecycle": "ARMED",
    }
    pred.signals[sig["id"]] = sig
    # Creation tick at t=1000: stays ARMED (ignores t=900 pre-creation 18.50 tick!)
    pred.update_live_lifecycles(now_ms=1000)
    assert sig["lifecycle"] == "ARMED"

    # Intra-interval 1s tick at t=1400 dips to 19.98 (fills limit @ 20.00), then bounces to 20.25 at t=2200 before lifecycle poll!
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "19.98", "P": "2.0", "q": "50100000"}], now_ms=1400)
    radar.ingest_mark_price_array([{"s": "LINKUSDT", "p": "19.99", "i": "19.99", "r": "0.0001"}], now_ms=1400)
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "20.25", "P": "2.5", "q": "50200000"}], now_ms=2200)
    radar.ingest_mark_price_array([{"s": "LINKUSDT", "p": "20.25", "i": "20.25", "r": "0.0001"}], now_ms=2200)

    pred.update_live_lifecycles(now_ms=2200)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["fill_price"] == 19.98

    # Intra-interval wick at t=2700 taps TP1 (20.78 >= 20.75) and pulls back to 20.55 at t=3300 -> TP1_LOCKED!
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "20.78", "P": "4.0", "q": "50500000"}], now_ms=2700)
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "20.55", "P": "3.2", "q": "50600000"}], now_ms=3300)
    radar.ingest_mark_price_array([{"s": "LINKUSDT", "p": "20.55", "i": "20.55", "r": "0.0001"}], now_ms=3300)

    pred.update_live_lifecycles(now_ms=3300)
    assert sig["lifecycle"] == "TP1_LOCKED"
    assert sig["active_stop_loss"] == sig["fill_price"]
