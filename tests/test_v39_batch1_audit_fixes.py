"""
Regression suite for Batch 1 (`v3.9`) Critical Bug & ML Fixes:
1. Gapped 15m kline buffer auto-reset + `lightweight=True` Whale Reversal detection.
2. Permanent ML domain sign guardrail at `n >= 150` + out-of-sample discrimination gate (`top_wr >= base_val_wr`).
3. `>= 75%`-mitigated FVG micro-sliver retirement + honest `60% E1 Core + 40% E2 Deep` tranche fill accounting.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from backend.analyzer import analyze_timeframe, detect_fvgs
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.online_learner import FEATURE_NAMES, OnlineTradingModelLearner
from backend.signal_predictor import MarketSignalPredictor


def test_v39_tier2_15m_buffer_gap_reset_and_lightweight_whale_reversals():
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT"})

    # Seed 2 consecutive 15m bars (900s apart)
    t0_ms = 1_796_000_000_000
    for k in range(2):
        ts_ms = t0_ms + k * 900_000
        radar._ingest_tier2_kline(
            {
                "s": "SOLUSDT",
                "k": {"t": ts_ms, "T": ts_ms + 899_999, "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "1000", "q": "100000", "V": "500", "Q": "50000", "x": True},
            }
        )
    assert len(radar.kline_15m_buffers["SOLUSDT"]) == 2

    # Simulate 4-hour gap after roster rotation -> must reset stale buffer instead of splicing across a hole!
    gapped_ms = t0_ms + 4 * 3_600_000
    radar._ingest_tier2_kline(
        {
            "s": "SOLUSDT",
            "k": {"t": gapped_ms, "T": gapped_ms + 899_999, "o": "108", "h": "109", "l": "107", "c": "108.5", "v": "1200", "q": "130000", "V": "600", "Q": "65000", "x": False},
        }
    )
    assert len(radar.kline_15m_buffers["SOLUSDT"]) == 1
    assert radar.kline_15m_buffers["SOLUSDT"][0]["time"] == gapped_ms // 1000

    # Verify lightweight=True still detects 15m Whale UTAD Top Reversals for MarketRadar promotion
    candles = []
    for i in range(34):
        px = 100.0 + 0.2 * np.sin(i * 0.4)
        candles.append(
            {
                "time": 1_796_000_000 + i * 900,
                "open": float(px - 0.1),
                "high": float(px + 0.3),
                "low": float(px - 0.3),
                "close": float(px + 0.05),
                "volume": 1000.0,
                "quote_volume": 100000.0,
                "taker_buy_quote": 50000.0,
                "is_closed": True,
            }
        )
    candles[18].update({"open": 102.5, "high": 105.0, "low": 102.2, "close": 104.0})
    candles[32].update({"open": 104.2, "high": 106.3, "low": 104.0, "close": 105.2, "volume": 2500.0, "quote_volume": 260000.0, "taker_buy_quote": 95000.0})
    candles[33].update({"open": 105.2, "high": 105.6, "low": 103.8, "close": 104.0, "volume": 2300.0, "quote_volume": 240000.0, "taker_buy_quote": 80000.0})

    tf_lw = analyze_timeframe(candles, "15m", lightweight=True)
    assert tf_lw["structure"]["whale_reversals"]["signal"] == "TOP_REVERSAL"


def test_v39_online_ml_permanent_sign_guard_above_150_samples(tmp_path: Path):
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "l_v39.jsonl",
        model_path=tmp_path / "m_v39.json",
        auto_bootstrap=False,
    )
    # Inject 165 samples (>= 150!) where higher confluence/walk-forward suffered collider losses
    for idx in range(165):
        high_conf = (idx % 2 == 0)
        won = not high_conf if idx < 135 else (idx % 3 == 0)
        sig = {
            "id": f"SOL_5m_LONG_{1796000000 + idx}",
            "symbol": "SOLUSDT",
            "timeframe": "5m",
            "side": "LONG",
            "archetype": "MULTI-TF CONFLUENCE PULLBACK",
            "grade": "A+" if high_conf else "A",
            "win_prob_pct": 72.0 if high_conf else 63.0,
            "expected_r": 0.70 if high_conf else 0.40,
            "confluence_score": 86.0 if high_conf else 66.0,
            "counter_score": 28.0 if high_conf else 48.0,
            "rr_ratio": 2.2,
            "entry_price": 100.0,
            "stop_loss": 99.0,
            "tp1": 101.4,
            "tp2": 102.2,
            "walk_forward": {
                "sample_trades": 12,
                "wins": 9 if high_conf else 6,
                "losses": 3 if high_conf else 6,
                "profit_factor": 2.4 if high_conf else 1.15,
                "posterior_win_prob": 0.70 if high_conf else 0.52,
            },
            "liquidity_context": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP", "obi": 0.1},
            "lifecycle": "TP2_WON" if won else "STOPPED",
            "realized_r": 1.8 if won else -1.0,
            "resolved_ms": 1_796_000_000_000 + idx * 60_000,
        }
        learner.record_predicted_trade(sig, auto_retrain=False)

    st = learner.train_and_validate()
    w_map = dict(zip(FEATURE_NAMES, learner.log_weights.tolist()))
    # Sign guard must hold even when rich_context_samples >= 150!
    assert st["metrics"]["rich_context_samples"] == 165
    assert w_map["wf_posterior"] >= 0.0
    assert w_map["confluence_norm"] >= 0.0
    assert w_map["edge_spread_norm"] >= -0.02


def test_v39_fvg_micro_remnant_retirement_and_inverted_e1_e2_fill_accounting():
    # 1) Bullish FVG from 100.0 to 104.0 (size 4.0) wicked 90% down to 100.4 must be retired
    fvg_candles = [
        {"time": 1000, "open": 99.0, "high": 100.0, "low": 98.5, "close": 99.8},
        {"time": 1900, "open": 99.8, "high": 105.0, "low": 99.7, "close": 104.6},
        {"time": 2800, "open": 104.6, "high": 105.5, "low": 104.0, "close": 105.0},
        {"time": 3700, "open": 105.0, "high": 105.1, "low": 100.4, "close": 103.5},  # 90% filled!
    ]
    assert detect_fvgs(fvg_candles) == []

    # 2) Honest 60% E1 Core + 40% E2 Deep fill accounting in _step_single_signal
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)

    sig = {
        "id": "ENA_15m_LONG_1",
        "symbol": "ENAUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 100.0,
        "entry_ladder": {
            "e1_label": "60% Core Entry",
            "e1_price": 100.0,
            "e2_label": "40% Deep Zone",
            "e2_price": 99.4,
        },
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,
        "tp2": 105.0,
        "price_precision": 2,
        "lifecycle": "ARMED",
        "expires_ms": now_ms + 3_600_000,
    }

    # Touch E1 (100.0) without reaching E2 (99.4) -> 60% filled!
    pred._step_single_signal(sig, live_px=100.0, now_ms=now_ms, mark_px=100.0)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["tranche_mode"] == "E1_60PCT_CORE"
    assert math.isclose(sig["filled_weight"], 0.60)
    assert math.isclose(sig["fill_price"], 100.0)

    # Dip deeper into E2 (99.35) -> upgrades to 100% honest limit blended fill (0.60*100.0 + 0.40*99.40 = 99.76)
    pred._step_single_signal(sig, live_px=99.35, now_ms=now_ms + 5_000, mark_px=99.35)
    assert sig["tranche_mode"] == "E1_E2_FULL"
    assert math.isclose(sig["filled_weight"], 1.0)
    assert math.isclose(sig["fill_price"], 99.76, rel_tol=1e-4)
