"""Verification suite for Signal Predictor: Walk-Forward Backtest, Bayesian Calibration & Live Lifecycle."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.signal_predictor import (
    MarketSignalPredictor,
    calibrate_setup_prediction,
    walk_forward_backtest,
)


def _trend_pullback_candles(n: int = 120) -> List[Dict[str, Any]]:
    candles: List[Dict[str, Any]] = []
    px = 100.0
    t0 = 1_760_000_000
    for i in range(n):
        # Sawtooth uptrend with periodic dips to EMA21 followed by strong continuation
        phase = i % 10
        if phase in (3, 4, 5):
            px -= 0.55
            o, h, l, c = px + 0.4, px + 0.5, px - 0.8, px
            vol = 1100.0
        elif phase == 6:
            # Bullish reclaim candle bouncing off EMA9/21 pocket on volume
            px += 0.65
            o, h, l, c = px - 0.6, px + 0.3, px - 1.2, px + 0.1
            vol = 2200.0
        else:
            px += 0.45
            o, h, l, c = px - 0.3, px + 0.5, px - 0.35, px
            vol = 1200.0
        t = t0 + i * 900
        candles.append(
            {
                "time": t,
                "open_ms": t * 1000,
                "close_ms": (t + 899) * 1000,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
                "quote_volume": vol * c,
                "trades": 150,
                "taker_buy_base": vol * 0.56,
                "taker_buy_quote": vol * c * 0.56,
                "is_closed": True,
            }
        )
    return candles


def test_walk_forward_backtest_and_bayesian_calibration() -> None:
    candles = _trend_pullback_candles(130)
    wf_long = walk_forward_backtest(candles, side="LONG", horizon_bars=18)
    assert wf_long["sample_trades"] >= 1
    assert 0.30 <= wf_long["posterior_win_prob"] <= 0.90

    a_plus = calibrate_setup_prediction(
        confluence_score=84,
        counter_score=28,
        rr_ratio=2.45,
        entry_distance_atr=0.25,
        atr_pct=1.1,
        rvol=1.9,
        wf_stats={"posterior_win_prob": 0.68, "sample_trades": 12, "wins": 9, "losses": 3, "win_rate_pct": 75.0},
        trap_codes=[],
        side="LONG",
        funding_rate_pct=-0.08,
    )
    assert a_plus["grade"] in ("A+", "A")
    assert a_plus["win_prob_pct"] >= 70.0
    assert a_plus["expected_r"] >= 0.65
    assert a_plus["execution_mode"] == "ENTER_NOW"

    # Liquidity magnet tailwind boosts calibrated probability over neutral liquidity
    boosted = calibrate_setup_prediction(
        confluence_score=84,
        counter_score=28,
        rr_ratio=2.45,
        entry_distance_atr=0.25,
        atr_pct=1.1,
        rvol=1.9,
        wf_stats={"posterior_win_prob": 0.68, "sample_trades": 12, "wins": 9, "losses": 3, "win_rate_pct": 75.0},
        trap_codes=[],
        side="LONG",
        funding_rate_pct=-0.08,
        liquidity_bonus_logit=0.20,
    )
    assert boosted["win_prob_pct"] >= a_plus["win_prob_pct"]

    # Whipsaw trap + poor R:R must downgrade to C
    poor = calibrate_setup_prediction(
        confluence_score=48,
        counter_score=52,
        rr_ratio=1.3,
        entry_distance_atr=2.8,
        atr_pct=0.5,
        rvol=0.6,
        wf_stats={"posterior_win_prob": 0.42},
        trap_codes=["FUNDING_WHIPSAW"],
        side="LONG",
    )
    assert poor["grade"] == "C"


def test_signal_lifecycle_fill_tp1_breakeven_and_tp2_resolution() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT", "ETHUSDT"})
    predictor = MarketSignalPredictor(client, radar, persist=False)
    predictor.signals.clear()

    now_ms = int(time.time() * 1000)
    sig_id = "SOLUSDT_15m_LONG_TEST"
    predictor.signals[sig_id] = {
        "id": sig_id,
        "symbol": "SOLUSDT",
        "timeframe": "15m",
        "tab_target": "swing",
        "side": "LONG",
        "archetype": "LIQUIDITY SWEEP REVERSAL",
        "grade": "A+",
        "win_prob_pct": 76.5,
        "expected_r": 0.92,
        "confluence_score": 82,
        "walk_forward": {"sample_trades": 10, "wins": 7, "losses": 3, "win_rate_pct": 70.0, "profit_factor": 2.4},
        "entry_zone": [99.5, 100.5],
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,  # +1.5R
        "tp2": 105.0,  # +2.5R
        "rr_ratio": 2.5,
        "max_leverage": 4,
        "trigger": "Sweep & reclaim 100",
        "rationale": ["1D BULLISH"],
        "price_precision": 2,
        "created_ms": now_ms,
        "updated_ms": now_ms,
        "expires_ms": now_ms + 3600_000,
        "lifecycle": "ARMED",
        "live_price": 101.2,
        "fill_price": None,
        "filled_ms": None,
        "resolved_ms": None,
        "unrealized_r": 0.0,
        "realized_r": None,
    }

    # 1. Dip into entry zone (100.0) => fills -> IN_TRADE
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "100.0", "P": "4.0", "q": "90000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 1000)
    assert predictor.signals[sig_id]["lifecycle"] == "IN_TRADE"
    assert math.isclose(predictor.signals[sig_id]["fill_price"], 100.0)

    # 2. Surge to TP1 (103.2 >= 103.0) => TP1_LOCKED & active_stop_loss moved to Breakeven (100.0)!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "103.2", "P": "6.5", "q": "95000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 2000)
    assert predictor.signals[sig_id]["lifecycle"] == "TP1_LOCKED"
    assert math.isclose(predictor.signals[sig_id]["active_stop_loss"], 100.0)

    # 3. Continue to TP2 (105.2 >= 105.0) => TP2_WON with +2.0R realized (0.5*1.5R + 0.5*2.5R)!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "105.2", "P": "8.5", "q": "100000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 3000)
    assert predictor.signals[sig_id]["lifecycle"] == "TP2_WON"
    assert math.isclose(predictor.signals[sig_id]["realized_r"], 2.0)

    dash = predictor.get_dashboard_payload()
    assert dash["stats"]["verified_win_rate_pct"] == 100.0
    assert math.isclose(dash["stats"]["cumulative_realized_r"], 2.0)


def test_predictable_first_sniper_gates_and_manual_checklist() -> None:
    from backend.analyzer import analyze_silent_macro, analyze_timeframe, evaluate_derivatives_traps, generate_master_verdict

    candles = _trend_pullback_candles(120)
    tf15 = analyze_timeframe(candles, "15m")
    tf1h = analyze_timeframe(candles, "1h")
    assert "coil_squeeze" in tf15["summary"]

    px = float(candles[-1]["close"])
    macro = analyze_silent_macro(candles, candles[-35:], current_price=px)
    traps = evaluate_derivatives_traps(px, px, -0.31, int(time.time() * 1000) + 3600_000)
    # Extreme negative funding (-0.31%) + parabolic +380% 24h OI must mark Short checklist flow unsafe!
    verdict = generate_master_verdict(
        "MEMEUSDT",
        tf15,
        tf1h,
        macro,
        traps,
        {"oi_delta_24h_pct": 380.0, "taker_buy_sell_ratio": 1.15},
        funding_rate_pct=-0.31,
        tick_size=0.01,
    )
    chk_b = verdict["play_b"]["checklist"]
    assert chk_b["total"] == 6
    assert chk_b["tier"] == "WAIT"
    flow_item = next(c for c in chk_b["checks"] if c["id"] == "flow")
    assert flow_item["ok"] is False

    # 60-minute post-loss cooldown blocks immediate revenge signals on a stopped coin
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    predictor = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)
    predictor.signals["ARIA_STOPPED"] = {
        "id": "ARIA_STOPPED",
        "symbol": "ARIAUSDT",
        "lifecycle": "STOPPED",
        "resolved_ms": now_ms - 5 * 60_000,
    }
    assert predictor._is_on_loss_cooldown("ARIAUSDT") is True
    assert predictor._is_on_loss_cooldown("SOLUSDT") is False


def test_5m_net_rr_grade_a_unlock_and_true_resting_limit_fills() -> None:
    # 5m scalp with realistic after-fee net_rr = 1.68 (gross ~2.18) must achieve Grade A (no 1.95 lockout!)
    pred_5m = calibrate_setup_prediction(
        confluence_score=74,
        counter_score=34,
        rr_ratio=1.68,
        entry_distance_atr=0.22,
        atr_pct=0.45,
        rvol=1.55,
        wf_stats={"posterior_win_prob": 0.58, "sample_trades": 10, "wins": 6, "losses": 4, "profit_factor": 1.45},
        trap_codes=[],
        side="LONG",
        timeframe="5m",
        use_online_ml=False,
    )
    assert pred_5m["grade"] in ("A+", "A")
    assert pred_5m["win_prob_pct"] >= 63.0

    # True Resting Limit Fill Guard: LONG @ 100.0 (zone [99.5, 100.5]) must NOT chase at 100.4!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"LINKUSDT"})
    predictor = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)
    predictor.signals["LINK_TEST"] = {
        "id": "LINK_TEST",
        "symbol": "LINKUSDT",
        "timeframe": "15m",
        "tab_target": "swing",
        "side": "LONG",
        "archetype": "MULTI-TF CONFLUENCE PULLBACK",
        "grade": "A",
        "win_prob_pct": 66.0,
        "expected_r": 0.55,
        "confluence_score": 72,
        "entry_zone": [99.5, 100.5],
        "entry_price": 100.0,
        "stop_loss": 99.0,
        "active_stop_loss": 99.0,
        "tp1": 101.5,
        "tp2": 102.4,
        "rr_ratio": 2.4,
        "max_leverage": 4,
        "trigger": "EMA/VWAP pocket",
        "rationale": ["1H UPTREND"],
        "price_precision": 2,
        "created_ms": now_ms,
        "updated_ms": now_ms,
        "expires_ms": now_ms + 3600_000,
        "lifecycle": "ARMED",
        "live_price": 100.4,
        "fill_price": None,
        "filled_ms": None,
        "resolved_ms": None,
        "unrealized_r": 0.0,
        "realized_r": None,
    }
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "100.40", "P": "3.0", "q": "40000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 500)
    assert predictor.signals["LINK_TEST"]["lifecycle"] == "ARMED"
    assert predictor.signals["LINK_TEST"]["fill_price"] is None

    # Retest to 99.95 fills resting limit at <= 100.0!
    radar.ingest_ticker_array([{"s": "LINKUSDT", "c": "99.95", "P": "2.6", "q": "41000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 1500)
    assert predictor.signals["LINK_TEST"]["lifecycle"] == "IN_TRADE"
    assert predictor.signals["LINK_TEST"]["fill_price"] <= 100.0
