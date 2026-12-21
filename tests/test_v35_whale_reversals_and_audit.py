"""
Regression tests for v3.5 Whale Top & Bottom Reversal Engine and Complete Audit Fixes:
1. Multi-bar Wyckoff UTAD Top Reversal + Passive Ask Absorption + Top-50 Ask Wall enrichment.
2. Multi-bar Wyckoff Spring Bottom Reversal + Passive Bid Absorption + OI Flush Washout enrichment.
3. Audit fixes: TP2_RUNNER persistence/overwrite guard, Whale Reversal archetypes, and OnlineLearner `promoted_ridge` persistence.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from backend.analyzer import (
    compute_atr,
    compute_rsi,
    compute_sma,
    detect_pivots,
    detect_whale_reversals,
    enrich_whale_reversal_with_intel,
)
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.online_learner import OnlineTradingModelLearner
from backend.signal_predictor import MarketSignalPredictor, classify_setup_archetype


def _make_base_candles(n: int = 32, base: float = 100.0) -> list[dict]:
    candles = []
    t0 = 1795000000
    for i in range(n):
        px = base + 0.25 * np.sin(i * 0.4)
        candles.append(
            {
                "time": t0 + i * 900,
                "open": float(px - 0.1),
                "high": float(px + 0.35),
                "low": float(px - 0.35),
                "close": float(px + 0.05),
                "volume": 1000.0,
                "quote_volume": 100000.0,
                "taker_buy_quote": 50000.0,
                "is_closed": True,
            }
        )
    return candles


def test_v35_whale_utad_top_reversal_and_intel_enrichment():
    candles = _make_base_candles(34, base=100.0)
    # Create a clean prior swing high at index 18 (high = 105.0)
    candles[17]["high"], candles[17]["close"] = 103.2, 102.8
    candles[18]["open"], candles[18]["high"], candles[18]["low"], candles[18]["close"] = 102.8, 105.0, 102.5, 104.2
    candles[19]["high"], candles[19]["close"] = 103.5, 102.2
    candles[20]["high"], candles[20]["close"] = 102.5, 101.6

    # 2-bar Wyckoff UTAD breakout trap at indices 32-33: breaks above 105.0 to 106.4 on 2.4x vol, then closes sharply below 104.4 with negative delta (ask absorption)
    candles[32]["open"], candles[32]["high"], candles[32]["low"], candles[32]["close"] = 104.3, 106.4, 104.1, 105.3
    candles[32]["volume"], candles[32]["quote_volume"], candles[32]["taker_buy_quote"] = 2400.0, 252000.0, 105000.0
    candles[33]["open"], candles[33]["high"], candles[33]["low"], candles[33]["close"] = 105.3, 105.8, 103.9, 104.1
    candles[33]["volume"], candles[33]["quote_volume"], candles[33]["taker_buy_quote"] = 2200.0, 230000.0, 82000.0

    closes = np.array([c["close"] for c in candles], dtype=float)
    highs = np.array([c["high"] for c in candles], dtype=float)
    lows = np.array([c["low"] for c in candles], dtype=float)
    vols = np.array([c["volume"] for c in candles], dtype=float)
    sh, sl = detect_pivots(candles, left=2, right=2)
    rsi = compute_rsi(closes, 14)
    atr = float(compute_atr(highs, lows, closes, 14)[-1])
    vsma = compute_sma(vols, 20)

    rev = detect_whale_reversals(candles, sh, sl, vsma, rsi, atr)
    assert rev["signal"] == "TOP_REVERSAL"
    assert rev["kind"] == "UTAD_SFP"
    assert rev["score"] >= 70
    assert rev["invalidation_px"] > 106.4

    enriched = enrich_whale_reversal_with_intel(
        rev,
        price=104.1,
        atr=atr,
        deriv={"spot_perp_regime": "PERP_FOMO_BULL_TRAP", "oi_delta_15m_pct": -1.1, "whale_vs_crowd_diff_pct": -7.5},
        funding_rate_pct=0.035,
        ob_walls={"significant_ask_walls": [{"price": 104.5, "usd": 1_500_000}]},
        vwap_z=2.0,
    )
    assert enriched["score"] > rev["score"]
    assert "Perp FOMO Trap" in enriched["confirmations"]

    arch = classify_setup_archetype(
        "SHORT",
        {"whale_reversals": enriched, "bos_choch": [{"direction": "BEAR", "bars_ago": 2}]},
        {"last_close": 104.1},
        0.035,
        False,
    )
    assert arch == "🐋 WHALE TOP REVERSAL (UTAD)"


def test_v35_whale_spring_bottom_reversal_and_washout_enrichment():
    candles = _make_base_candles(34, base=100.0)
    # Create a clean prior swing low at index 18 (low = 95.0)
    candles[17]["low"], candles[17]["close"] = 96.8, 97.2
    candles[18]["open"], candles[18]["high"], candles[18]["low"], candles[18]["close"] = 97.2, 97.5, 95.0, 95.8
    candles[19]["low"], candles[19]["close"] = 96.4, 97.6
    candles[20]["low"], candles[20]["close"] = 97.2, 98.1

    # 2-bar Wyckoff Spring trap at indices 32-33: flushes below 95.0 to 93.6 on 2.5x vol, then reclaims 95.9 with strong positive delta (bid absorption)
    candles[32]["open"], candles[32]["high"], candles[32]["low"], candles[32]["close"] = 95.6, 95.8, 93.6, 94.7
    candles[32]["volume"], candles[32]["quote_volume"], candles[32]["taker_buy_quote"] = 2500.0, 237000.0, 145000.0
    candles[33]["open"], candles[33]["high"], candles[33]["low"], candles[33]["close"] = 94.7, 96.2, 94.5, 95.9
    candles[33]["volume"], candles[33]["quote_volume"], candles[33]["taker_buy_quote"] = 2300.0, 220000.0, 152000.0

    closes = np.array([c["close"] for c in candles], dtype=float)
    highs = np.array([c["high"] for c in candles], dtype=float)
    lows = np.array([c["low"] for c in candles], dtype=float)
    vols = np.array([c["volume"] for c in candles], dtype=float)
    sh, sl = detect_pivots(candles, left=2, right=2)
    rsi = compute_rsi(closes, 14)
    atr = float(compute_atr(highs, lows, closes, 14)[-1])
    vsma = compute_sma(vols, 20)

    rev = detect_whale_reversals(candles, sh, sl, vsma, rsi, atr)
    assert rev["signal"] == "BOTTOM_REVERSAL"
    assert rev["kind"] == "SPRING_SFP"
    assert rev["score"] >= 70
    assert rev["invalidation_px"] < 93.6

    enriched = enrich_whale_reversal_with_intel(
        rev,
        price=95.9,
        atr=atr,
        deriv={"spot_perp_regime": "SPOT_ACCUMULATION_BULL", "oi_washout_regime": "OI_FLUSH_WASHOUT", "whale_vs_crowd_diff_pct": 8.0},
        funding_rate_pct=-0.03,
        ob_walls={"significant_bid_walls": [{"price": 95.4, "usd": 1_800_000}]},
        vwap_z=-2.1,
    )
    assert enriched["score"] > rev["score"]
    assert "OI Flush Washout" in enriched["confirmations"]

    arch = classify_setup_archetype(
        "LONG",
        {"whale_reversals": enriched, "bos_choch": [{"direction": "BULL", "bars_ago": 2}]},
        {"last_close": 95.9},
        -0.03,
        False,
    )
    assert arch == "🐋 WHALE BOTTOM SPRING"


def test_v35_tp2_runner_overwrite_protection_and_ridge_persistence(tmp_path: Path):
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)

    # Active TP2_RUNNER must NOT be overwritten by a fresh verdict registration
    pred.signals["SOLUSDT_15m_LONG_1"] = {
        "id": "SOLUSDT_15m_LONG_1",
        "symbol": "SOLUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "lifecycle": "TP2_RUNNER",
        "fill_price": 100.0,
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "active_stop_loss": 103.5,
        "created_ms": now_ms - 600_000,
    }
    pred._maybe_register_signal_from_verdict(
        symbol="SOLUSDT",
        timeframe="15m",
        tab_target="main",
        live_price=105.5,
        price_precision=2,
        tf_pkg={"summary": {}, "structure": {}},
        verdict_pkg={"long_score": 82, "short_score": 20, "play_a": {"valid": True, "side": "LONG", "entry_price": 105.0, "stop_loss": 103.0, "tp1": 108.0, "tp2": 110.0, "prediction": {"grade": "A+", "win_prob_pct": 74.0}}},
        funding_pct=0.01,
        in_macro_zone=True,
    )
    assert pred.signals["SOLUSDT_15m_LONG_1"]["lifecycle"] == "TP2_RUNNER"
    assert pred.signals["SOLUSDT_15m_LONG_1"]["fill_price"] == 100.0
    assert pred.signals["SOLUSDT_15m_LONG_1"]["active_stop_loss"] == 103.5

    # OnlineTradingModelLearner must initialize and persist promoted_ridge across restarts
    lp = tmp_path / "l_v35.jsonl"
    mp = tmp_path / "m_v35.json"
    learner1 = OnlineTradingModelLearner(ledger_path=lp, model_path=mp, auto_bootstrap=False)
    assert learner1.promoted_ridge is False
    learner1.promoted_ridge = True
    learner1._save_model_state()

    learner2 = OnlineTradingModelLearner(ledger_path=lp, model_path=mp, auto_bootstrap=False)
    assert learner2.promoted_ridge is True
