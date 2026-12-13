"""
Regression suite for PerpPulse v4.2 Carbon Deep Precision & Anti-Saturation Audit:
1. 5m Scalp Score De-Saturation (<= 90 cap), Exhausted-OB filtering, and Anti-Climax RSI/VWAP penalty.
2. Elimination of blind `price - 0.12*ATR` mid-drop knife entries below the EMA(9/21) pocket.
3. Resting-limit pullback proximity calibration (0.18..1.15 ATR favored over < 0.18 ATR immediate fills).
4. Two-sided conflict veto (`counter_score >= 50` on 15m / `>= 48` on 5m) & 5m `LONG_LIQUIDATION_FLUSH` block.
5. Closed-bar walk-forward enforcement & `MarketRadar` 24h-ago volume roll-off immunity.
"""
from __future__ import annotations

from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.scalp_engine import generate_scalp_verdict
from backend.signal_predictor import (
    MarketSignalPredictor,
    calibrate_setup_prediction,
    walk_forward_backtest,
)


def _scalp_candles(n: int = 80, base: float = 100.0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    px = base
    t0 = 1_770_000_000
    for i in range(n):
        step = 0.25 if (i % 5 != 3) else -0.30
        px = max(10.0, px + step)
        rows.append(
            {
                "time": t0 + i * 300,
                "open_ms": (t0 + i * 300) * 1000,
                "close_ms": (t0 + i * 300 + 299) * 1000,
                "open": px - step * 0.6,
                "high": px + 0.45,
                "low": px - 0.45,
                "close": px,
                "volume": 1500.0 + (400.0 if step > 0 else 0.0),
                "quote_volume": (1500.0 + (400.0 if step > 0 else 0.0)) * px,
                "taker_buy_base": 900.0,
                "taker_buy_quote": 900.0 * px,
                "is_closed": True,
            }
        )
    return rows


def test_v42_scalp_desaturation_exhausted_ob_and_climax_guard() -> None:
    c5 = _scalp_candles(80, 100.0)
    price = float(c5[-1]["close"])
    tf_stacked = {
        "timeframe": "5m",
        "candles": c5,
        "summary": {
            "last_close": price,
            "ema9": price - 0.10,
            "ema21": price - 0.25,
            "atr14": 0.80,
            "atr_pct": 0.80,
            "ema_alignment": "BULL",
            "vwap": price - 0.30,
            "vwap_zscore": 0.6,
            "rsi14": 56.0,
            "rvol": 1.6,
        },
        "structure": {
            "sweeps": [{"direction": "LONG", "label": "SSL Sweep Reclaim"}],
            "order_blocks": [
                {"direction": "BULL", "bottom": price - 0.20, "top": price + 0.05, "mid": price - 0.075, "label": "Bull OB", "status": "ACTIVE"}
            ],
            "fvgs": [],
            "volume_profile": {"price_position": "ABOVE_VAH"},
            "whale_reversals": {"signal": "BOTTOM_REVERSAL", "score": 82, "bars_ago": 2, "badge": "SPRING"},
        },
    }
    guard = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "projected_zones": []}
    cvd = {"divergence": "BULL_ABSORPTION", "delta_last_bar": 50000.0}

    v_max = generate_scalp_verdict("BTCUSDT", tf_stacked, tf_stacked, cvd, guard, {"obi": 0.0, "spread_warning": False}, tick_size=0.01)
    assert v_max["long_score"] <= 90

    # Climax RSI (>= 68.5) / VWAP Z (>= 1.90) without bottom reversal must penalize long_score by 12 pts
    tf_calm = {
        **tf_stacked,
        "structure": {**tf_stacked["structure"], "whale_reversals": {"signal": "NONE", "score": 0}},
    }
    tf_climax = {
        **tf_calm,
        "summary": {**tf_calm["summary"], "rsi14": 73.0, "vwap_zscore": 2.2},
    }
    v_calm = generate_scalp_verdict("BTCUSDT", tf_calm, tf_calm, cvd, guard, {"obi": 0.0, "spread_warning": False}, tick_size=0.01)
    v_climax = generate_scalp_verdict("BTCUSDT", tf_climax, tf_climax, cvd, guard, {"obi": 0.0, "spread_warning": False}, tick_size=0.01)
    assert v_climax["long_score"] <= v_calm["long_score"] - 10


def test_v42_no_mid_drop_knife_fill_below_ema_pocket() -> None:
    c5 = _scalp_candles(70, 100.0)
    # Price (99.45) has already slipped below EMA9 (99.90) & EMA21 (99.75) with NO structural OB/FVG/sweep
    tf_slip = {
        "timeframe": "5m",
        "candles": c5,
        "summary": {
            "last_close": 99.45,
            "ema9": 99.90,
            "ema21": 99.75,
            "atr14": 0.80,
            "atr_pct": 0.80,
            "ema_alignment": "BULL",
            "vwap": 99.40,
            "rsi14": 48.0,
            "rvol": 1.2,
        },
        "structure": {"sweeps": [], "order_blocks": [], "fvgs": []},
    }
    guard = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "projected_zones": []}
    v_slip = generate_scalp_verdict("INITUSDT", tf_slip, tf_slip, {"divergence": "NONE"}, guard, {"obi": 0.0, "spread_warning": False}, tick_size=0.01)
    assert v_slip["play_a"]["valid"] is False


def test_v42_resting_pullback_proximity_and_conflict_flush_vetoes() -> None:
    wf_good = {"posterior_win_prob": 0.64, "sample_trades": 10, "profit_factor": 1.65, "wins": 7, "losses": 3, "win_rate_pct": 70.0}
    instant_fill = calibrate_setup_prediction(
        confluence_score=78,
        counter_score=28,
        rr_ratio=2.2,
        entry_distance_atr=0.05,
        atr_pct=1.0,
        rvol=1.5,
        wf_stats=wf_good,
        trap_codes=[],
        side="LONG",
        use_online_ml=False,
    )
    resting_pullback = calibrate_setup_prediction(
        confluence_score=78,
        counter_score=28,
        rr_ratio=2.2,
        entry_distance_atr=0.55,
        atr_pct=1.0,
        rvol=1.5,
        wf_stats=wf_good,
        trap_codes=[],
        side="LONG",
        use_online_ml=False,
    )
    assert resting_pullback["win_prob_pct"] > instant_fill["win_prob_pct"]

    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"PORTALUSDT", "ALLOUSDT"})
    pred = MarketSignalPredictor(client, radar, persist=False)

    # 1) 15m high counter_score (92 vs 55) must be blocked as two-sided whipsaw conflict
    pred._maybe_register_signal_from_verdict(
        symbol="PORTALUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=1.00,
        price_precision=4,
        verdict_pkg={
            "long_score": 55,
            "short_score": 92,
            "play_b": {
                "valid": True,
                "side": "SHORT",
                "entry_price": 1.01,
                "entry_zone": [1.005, 1.015],
                "stop_loss": 1.025,
                "tp1": 0.985,
                "tp2": 0.965,
                "prediction": {"grade": "A+", "win_prob_pct": 74.0, "walk_forward": wf_good},
                "checklist": {"passed": 6, "tier": "READY"},
            },
        },
        tf_pkg={"summary": {"atr14": 0.015, "rsi14": 52.0}, "structure": {}},
        funding_pct=0.0,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("PORTALUSDT", "15m") is None

    # 2) 5m LONG during LONG_LIQUIDATION_FLUSH (price dropping + OI flushing without capitulation Spring) must be blocked
    c5_drop = _scalp_candles(80, 100.0)
    for j in range(1, 13):
        c5_drop[-j]["close"] = 100.0 - j * 0.0
    c5_drop[-12]["close"] = 104.0
    c5_drop[-1]["close"] = 100.0
    tf5_flush = {
        "timeframe": "5m",
        "candles": c5_drop,
        "summary": {"last_close": 100.0, "atr14": 1.0, "atr_pct": 1.0, "rsi14": 46.0, "rvol": 1.5, "vwap_zscore": -0.6},
        "structure": {"sweeps": [], "bos_choch": []},
    }
    verdict5_flush = {
        "long_score": 78,
        "short_score": 28,
        "play_a": {
            "valid": True,
            "side": "LONG",
            "entry_price": 99.50,
            "stop_loss": 98.40,
            "tp1": 101.20,
            "tp2": 102.40,
            "net_rr": 2.35,
            "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
        },
    }
    pred._maybe_register_scalp_signal(
        symbol="ALLOUSDT",
        live_price=100.0,
        price_precision=2,
        k5m=c5_drop,
        tf5=tf5_flush,
        verdict5=verdict5_flush,
        funding_pct=0.0,
        trap_codes=[],
        in_htf_zone=True,
        deriv={"oi_delta_1h_pct": -3.2, "oi_washout_regime": "NEUTRAL"},
    )
    assert pred._has_open_signal("ALLOUSDT", "5m") is None


def test_v42_walk_forward_strips_unclosed_bar_and_radar_rolloff_immunity() -> None:
    closed = _scalp_candles(90, 100.0)
    wf_closed = walk_forward_backtest(closed, side="LONG", horizon_bars=12)
    with_unclosed = list(closed) + [{**closed[-1], "close": 180.0, "high": 185.0, "is_closed": False}]
    wf_unclosed = walk_forward_backtest(with_unclosed, side="LONG", horizon_bars=12)
    assert wf_closed == wf_unclosed

    # MarketRadar 24h-ago single-step roll-off drop must not blind a live 5m volume surge
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"ENAUSDT"})
    t0 = 1_780_000_000
    # Feed 15 steps x 25s = 375s; step 3 drops -$4M (24h-ago spike rolling off), steps 4..15 add +$2.5M fresh buying
    qvol = 50_000_000.0
    for step in range(16):
        if step == 3:
            qvol -= 4_000_000.0
        elif step >= 4:
            qvol += 220_000.0
        radar.ingest_ticker_array([{"s": "ENAUSDT", "c": "0.85", "P": "5.0", "q": str(qvol)}], now_ms=(t0 + step * 25) * 1000)

    pace = radar.market_state["ENAUSDT"]["vol_pace_5m_mult"]
    assert pace >= 3.0
