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


def test_v29_ratchet_trailing_e1_frontrun_and_thesis_flip_invalidation() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"XMRUSDT", "ETHUSDT"})
    predictor = MarketSignalPredictor(client, radar, persist=False)
    now_ms = int(time.time() * 1000)

    # 1. Multi-stage ratchet: XMR SHORT filled @ 355.0, SL @ 360.0 (risk=5), TP1 @ 348.0 (+1.4R), TP2 @ 338.0 (+3.4R)
    predictor.signals["XMR_RATCHET"] = {
        "id": "XMR_RATCHET",
        "engine_version": "2.9",
        "symbol": "XMRUSDT",
        "timeframe": "15m",
        "tab_target": "swing",
        "side": "SHORT",
        "archetype": "⏳ CROWDED LONGS COILING",
        "grade": "A+",
        "win_prob_pct": 72.4,
        "expected_r": 0.85,
        "confluence_score": 78,
        "entry_zone": [354.0, 356.0],
        "entry_price": 355.0,
        "stop_loss": 360.0,
        "active_stop_loss": 355.0,
        "tp1": 348.0,
        "tp2": 338.0,
        "rr_ratio": 3.4,
        "max_leverage": 3,
        "trigger": "Supply rejection",
        "rationale": ["4H DOWNTREND"],
        "price_precision": 2,
        "created_ms": now_ms,
        "updated_ms": now_ms,
        "expires_ms": now_ms + 3600_000,
        "lifecycle": "TP1_LOCKED",
        "live_price": 347.5,
        "fill_price": 355.0,
        "filled_ms": now_ms - 60_000,
        "resolved_ms": None,
        "unrealized_r": 1.5,
        "realized_r": None,
    }
    # Drop to 344.0 (+2.20R >= 2.05R) => runner stop must ratchet from 355.0 (BE) down to TP1 (348.0)!
    radar.ingest_ticker_array([{"s": "XMRUSDT", "c": "344.0", "P": "-4.2", "q": "55000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 1000)
    assert predictor.signals["XMR_RATCHET"]["ratchet_stage"] == "LOCKED_TP1"
    assert math.isclose(predictor.signals["XMR_RATCHET"]["active_stop_loss"], 348.0)

    # Bounce back to 348.2 hits ratcheted runner stop at 348.0 => banks full +1.40R (instead of +0.70R BE)!
    radar.ingest_ticker_array([{"s": "XMRUSDT", "c": "348.2", "P": "-3.1", "q": "56000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 2000)
    assert predictor.signals["XMR_RATCHET"]["lifecycle"] == "TP1_BE_WIN"
    assert math.isclose(predictor.signals["XMR_RATCHET"]["realized_r"], 1.4)

    # 2. 2-Tranche E1 (40% Zone Edge) catches fast bounce to TP1 without E2 touch (prevents MISSED_RUN!)
    predictor.signals["ETH_LADDER"] = {
        "id": "ETH_LADDER",
        "engine_version": "2.9",
        "symbol": "ETHUSDT",
        "timeframe": "5m",
        "tab_target": "scalp",
        "side": "LONG",
        "archetype": "TREND FVG RETEST",
        "grade": "A",
        "win_prob_pct": 66.0,
        "expected_r": 0.50,
        "confluence_score": 72,
        "entry_zone": [1995.0, 2004.0],
        "entry_price": 2000.0,
        "entry_ladder": {"e1_label": "40% Zone Edge", "e1_price": 2003.0, "e2_label": "60% Core Anchor", "e2_price": 2000.0},
        "stop_loss": 1990.0,
        "active_stop_loss": 1990.0,
        "tp1": 2016.0,
        "tp2": 2025.0,
        "rr_ratio": 2.5,
        "max_leverage": 4,
        "trigger": "FVG edge",
        "rationale": ["Spot accumulating"],
        "price_precision": 2,
        "created_ms": now_ms,
        "updated_ms": now_ms,
        "expires_ms": now_ms + 1800_000,
        "lifecycle": "ARMED",
        "live_price": 2008.0,
        "fill_price": None,
        "filled_ms": None,
        "resolved_ms": None,
        "unrealized_r": 0.0,
        "realized_r": None,
    }
    # Dips to 2002.8 (touches E1=2003.0, misses E2=2000.0), then rips to 2017.0 (>= TP1)!
    radar.ingest_ticker_array([{"s": "ETHUSDT", "c": "2002.8", "P": "1.5", "q": "400000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 3000)
    assert predictor.signals["ETH_LADDER"]["e1_touched"] is True
    radar.ingest_ticker_array([{"s": "ETHUSDT", "c": "2017.0", "P": "2.2", "q": "410000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 4000)
    assert predictor.signals["ETH_LADDER"]["lifecycle"] == "TP1_LOCKED"
    assert predictor.signals["ETH_LADDER"]["tranche_mode"] == "E1_40PCT_FRONTRUN"

    # 3. Pre-fill Thesis Flip invalidates ARMED order before SL
    predictor.signals["ETH_FLIP"] = {
        **predictor.signals["ETH_LADDER"],
        "id": "ETH_FLIP",
        "timeframe": "15m",
        "lifecycle": "ARMED",
        "fill_price": None,
        "e1_touched": False,
    }
    predictor._maybe_register_signal_from_verdict(
        symbol="ETHUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=2006.0,
        price_precision=2,
        verdict_pkg={"long_score": 38, "short_score": 74, "squeeze_intel": {"phase": "FIRING_LONG_SQUEEZE"}},
        tf_pkg={},
        funding_pct=0.02,
        in_macro_zone=False,
    )
    assert predictor.signals["ETH_FLIP"]["lifecycle"] == "INVALIDATED"
    assert "CANCEL LIMIT" in predictor.signals["ETH_FLIP"]["cancel_reason"]


def test_v30_tracked_trades_presizing_portfolio_heat_and_attribution() -> None:
    client = BinanceFuturesClient()
    client.symbols_meta["SOLUSDT"] = {"symbol": "SOLUSDT", "stepSize": 0.1, "quantityPrecision": 1, "pricePrecision": 2}
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT"})
    predictor = MarketSignalPredictor(client, radar, persist=False)
    predictor.update_manual_settings({"equity_usd": 2000.0, "risk_pct": 1.0, "max_heat_pct": 3.0})

    now_ms = int(time.time() * 1000)
    predictor.signals["SOL_MAN"] = {
        "id": "SOL_MAN",
        "engine_version": "2.9",
        "symbol": "SOLUSDT",
        "timeframe": "15m",
        "tab_target": "swing",
        "side": "LONG",
        "archetype": "4H/1D ZONE LIQ SWEEP",
        "grade": "A+",
        "win_prob_pct": 73.0,
        "expected_r": 0.88,
        "confluence_score": 80,
        "entry_zone": [99.5, 100.2],
        "entry_price": 100.0,
        "entry_ladder": {"e1_label": "40% Zone Edge", "e1_price": 100.2, "e2_label": "60% Core Anchor", "e2_price": 100.0},
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,
        "tp2": 105.0,
        "rr_ratio": 2.5,
        "max_leverage": 4,
        "trigger": "PDL sweep",
        "rationale": ["PDL reclaimed"],
        "price_precision": 2,
        "created_ms": now_ms,
        "updated_ms": now_ms,
        "expires_ms": now_ms + 3600_000,
        "lifecycle": "IN_TRADE",
        "live_price": 100.5,
        "fill_price": 100.0,
        "filled_ms": now_ms - 10_000,
        "resolved_ms": None,
        "unrealized_r": 0.25,
        "realized_r": None,
    }
    dash1 = predictor.set_signal_tracked("SOL_MAN", True)
    sig_out = dash1["active_signals"][0]
    # $2,000 equity * 1% = $20 risk / $2.00 stop = 10.0 SOL (E1 40% = 4.0 SOL, E2 60% = 6.0 SOL)
    assert sig_out["is_tracked"] is True
    assert math.isclose(sig_out["sizing"]["risk_usd"], 20.0)
    assert math.isclose(sig_out["sizing"]["total_qty"], 10.0)
    assert math.isclose(sig_out["sizing"]["e1_qty"], 4.0)
    assert math.isclose(sig_out["sizing"]["e2_qty"], 6.0)
    assert math.isclose(dash1["manual_portfolio"]["open_heat_pct"], 1.0)

    # Hit TP1 (103.2) => emits TP1 alert AND drops open downside risk to 0.0% (BE-free)!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "103.2", "P": "4.2", "q": "120000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 2000)
    assert len(predictor._pending_manual_alerts) == 1
    assert "TP1 HIT" in predictor._pending_manual_alerts[0]["title"]
    dash2 = predictor.get_dashboard_payload()
    assert math.isclose(dash2["manual_portfolio"]["open_heat_pct"], 0.0)
    assert dash2["manual_portfolio"]["risk_free_locked_count"] == 1

    # Hit TP2 (105.5) => resolves and populates Strategy & Session Attribution board!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "105.5", "P": "6.0", "q": "130000000"}])
    predictor.update_live_lifecycles(now_ms=now_ms + 4000)
    dash3 = predictor.get_dashboard_payload()
    assert dash3["attribution"]["by_archetype"][0]["label"] == "4H/1D ZONE LIQ SWEEP"
    assert dash3["attribution"]["by_archetype"][0]["win_rate_pct"] == 100.0
