"""
Unit tests for v4.0 (Batch 2 Institutional Quant & Batch 3 Pro Chart UX):
1. Wilder's ADX(14) + Choppiness Index CHOP(14) regime classification (TRENDING vs CHOPPY).
2. 8h-equivalent funding normalization (`equiv_8h_funding`) & Event-Anchored VWAP (`compute_anchored_vwap`).
3. Inversion FVG (`IFVG`) + 50% Consequent Encroachment (`ce_50`) detection.
4. BTC-Beta-Weighted Net Portfolio Heat (`net_beta_heat_pct`) in `MarketSignalPredictor`.
"""
from __future__ import annotations

import math

import numpy as np

from backend.analyzer import (
    compute_adx_and_chop,
    compute_anchored_vwap,
    detect_fvgs,
    equiv_8h_funding,
)
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.signal_predictor import MarketSignalPredictor


def test_v40_adx_chop_regime_avwap_and_8h_equiv_funding():
    # 1) Strong clean uptrend -> TRENDING (high ADX, low CHOP)
    n = 36
    highs_t = np.array([100.0 + i * 1.4 + 0.5 for i in range(n)], dtype=float)
    lows_t = np.array([100.0 + i * 1.4 - 0.5 for i in range(n)], dtype=float)
    closes_t = np.array([100.0 + i * 1.4 + 0.3 for i in range(n)], dtype=float)
    reg_t = compute_adx_and_chop(highs_t, lows_t, closes_t, period=14)
    assert reg_t["vol_regime"] == "TRENDING"
    assert reg_t["adx14"] >= 24.0
    assert reg_t["chop14"] <= 52.0

    # 2) Sideways ping-pong chop -> CHOPPY (high CHOP or low ADX)
    highs_c = np.array([101.0 + (0.2 if i % 2 == 0 else -0.1) for i in range(n)], dtype=float)
    lows_c = np.array([99.0 + (0.1 if i % 2 == 0 else -0.2) for i in range(n)], dtype=float)
    closes_c = np.array([100.5 if i % 2 == 0 else 99.5 for i in range(n)], dtype=float)
    reg_c = compute_adx_and_chop(highs_c, lows_c, closes_c, period=14)
    assert reg_c["vol_regime"] == "CHOPPY"

    # 3) 8h-equivalent funding: -0.025% on 1h perp == -0.200% 8h-equivalent!
    assert math.isclose(equiv_8h_funding(-0.025, 1), -0.200, rel_tol=1e-4)
    assert math.isclose(equiv_8h_funding(0.015, 4), 0.030, rel_tol=1e-4)
    assert math.isclose(equiv_8h_funding(0.010, 8), 0.010, rel_tol=1e-4)

    # 4) Event-Anchored VWAP from anchor_idx=1
    av_candles = [
        {"high": 90.0, "low": 88.0, "close": 89.0, "volume": 100.0},
        {"high": 102.0, "low": 98.0, "close": 100.0, "volume": 1000.0},  # tp = 100.0
        {"high": 112.0, "low": 108.0, "close": 110.0, "volume": 1000.0},  # tp = 110.0
    ]
    av = compute_anchored_vwap(av_candles, anchor_idx=1)
    assert av is not None
    assert math.isclose(av, 105.0, rel_tol=1e-4)


def test_v40_inversion_fvg_detection_and_btc_beta_portfolio_heat():
    # 1) Bullish FVG (100.0 -> 104.0) cleanly body-broken downward (close 98.5 < 100.0) becomes BEAR_IFVG!
    candles = [
        {"time": 1000, "open": 99.0, "high": 100.0, "low": 98.5, "close": 99.8},
        {"time": 1900, "open": 99.8, "high": 105.0, "low": 99.7, "close": 104.6},
        {"time": 2800, "open": 104.6, "high": 105.5, "low": 104.0, "close": 105.0},
        {"time": 3700, "open": 105.0, "high": 105.1, "low": 98.0, "close": 98.5},  # Clean body break below 100.0!
        {"time": 4600, "open": 98.5, "high": 101.2, "low": 98.2, "close": 99.2},   # Retests IFVG and holds below 104.0
    ]
    fvgs = detect_fvgs(candles)
    ifvgs = [f for f in fvgs if f["type"] == "BEAR_IFVG"]
    assert len(ifvgs) == 1
    assert ifvgs[0]["is_inversion"] is True
    assert ifvgs[0]["direction"] == "BEAR"

    # 2) BTC-Beta Portfolio Heat: 3 tracked altcoin LONGs at 1.0% risk each = 3.0% nominal, +4.65% net BTC-beta!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.update_manual_settings({"equity_usd": 1000.0, "risk_pct": 1.0, "max_heat_pct": 3.5})
    active = []
    for sym in ("ENAUSDT", "SUIUSDT", "LINKUSDT"):
        sid = f"{sym}_15m_LONG"
        pred.manual_state["tracked_signals"][sid] = {"tracked_ms": 1}
        active.append({"id": sid, "symbol": sym, "side": "LONG", "lifecycle": "IN_TRADE", "sizing": {"risk_pct_eff": 1.0}})
    heat = pred._compute_portfolio_heat(active)
    assert math.isclose(heat["open_heat_pct"], 3.0)
    assert math.isclose(heat["net_beta_heat_pct"], 4.65, rel_tol=1e-3)
    assert "BTC-Beta" in heat["warning"]


def test_v41_noise_wiggle_does_not_fire_false_utad_or_spring():
    from backend.analyzer import compute_atr, compute_rsi, compute_sma, detect_pivots, detect_whale_reversals

    candles = []
    for i in range(34):
        px = 100.0 + 0.15 * np.sin(i * 0.4)
        candles.append(
            {
                "time": 1_796_000_000 + i * 900,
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
    candles[18].update({"open": 101.0, "high": 102.0, "low": 100.8, "close": 101.5})
    # Tiny 0.06% wiggle above 102.0 on low 1.1x volume -> must NOT fire UTAD_SFP!
    candles[32].update({"open": 101.8, "high": 102.06, "low": 101.6, "close": 101.9, "volume": 1100.0, "quote_volume": 112000.0, "taker_buy_quote": 52000.0})
    candles[33].update({"open": 101.9, "high": 102.0, "low": 101.6, "close": 101.7, "volume": 1050.0, "quote_volume": 107000.0, "taker_buy_quote": 48000.0})

    closes = np.array([c["close"] for c in candles], dtype=float)
    highs = np.array([c["high"] for c in candles], dtype=float)
    lows = np.array([c["low"] for c in candles], dtype=float)
    vols = np.array([c["volume"] for c in candles], dtype=float)
    sh, sl = detect_pivots(candles, left=2, right=2)
    rev = detect_whale_reversals(candles, sh, sl, compute_sma(vols, 20), compute_rsi(closes, 14), float(compute_atr(highs, lows, closes, 14)[-1]))
    assert rev["signal"] == "NONE"
