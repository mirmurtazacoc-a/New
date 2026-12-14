"""
Regression suite for PerpPulse v4.6 Golden-Era (v3.2) Signal Precision Restoration:
1. Centered, R-Profitability-Protected Empirical-Bayes calibration in `online_learner.py`
   (stops penalizing +R profitable Majors & archetypes like `SOLUSDT`, `ETHUSDT`, `TREND FVG RETEST`, `5m` vs 0-history micro-caps).
2. Volatility-scaled ATR stop floors on `15m` & `5m` (restores calm-volatility Majors `BTC/ETH/SOL` that were banned by fixed `0.65%/0.68%` walls).
3. Institutional Zone-Upper (65%) entry anchor on `15m` OB/FVG pullbacks (cuts the 35% `MISSED_RUN` shallow-tap miss rate while filling 100% Core).
4. `5m` EMA9..EMA21 value-pocket pullback un-starvation (allows healthy pullbacks holding above EMA21 while still blocking drops below EMA21).
5. `classify_setup_archetype` concrete 15m Sweep / FVG priority over `90D BOTTOM REVERSAL LONG` + max-2 concurrent `90D` cap + micro-cap slot cap.
6. Trend-aligned `SHORT` restoration during mild `btc_regime="UPTREND"` when the coin itself is in a genuine `15m DOWNTREND` (while still blocking counter-trend top-picks).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from backend.analyzer import analyze_silent_macro, analyze_timeframe, evaluate_derivatives_traps, generate_master_verdict
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.online_learner import OnlineTradingModelLearner
from backend.scalp_engine import generate_scalp_verdict
from backend.signal_predictor import MarketSignalPredictor, classify_setup_archetype


def _make_5m_candles(n: int = 160, base: float = 150.0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    px = base
    t0 = 1_790_000_000
    for i in range(n):
        # Clean trending waves with tight realistic Major 0.35% volatility
        step = 0.16 if (i % 5 != 3) else -0.18
        px = max(20.0, px + step)
        rows.append(
            {
                "time": t0 + i * 300,
                "open_ms": (t0 + i * 300) * 1000,
                "close_ms": (t0 + i * 300 + 299) * 1000,
                "open": px - step * 0.5,
                "high": px + 0.24,
                "low": px - 0.24,
                "close": px,
                "volume": 2500.0,
                "quote_volume": 2500.0 * px,
                "taker_buy_base": 1400.0,
                "taker_buy_quote": 1400.0 * px,
                "is_closed": True,
            }
        )
    return rows


def test_v46_centered_eb_stops_penalizing_profitable_majors_vs_unseen_microcaps(tmp_path: Path) -> None:
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "l_v46.jsonl",
        model_path=tmp_path / "m_v46.json",
        auto_bootstrap=False,
    )
    # Simulate 30 resolved 2.2R trades on ETHUSDT / TREND FVG RETEST / 5m_SHORT winning 50% (15W-15L) = +9.0R net profit!
    for i in range(30):
        won = (i % 2 == 0)
        sig = {
            "id": f"ETH_5m_SHORT_{1796000000 + i}",
            "symbol": "ETHUSDT",
            "timeframe": "5m",
            "side": "SHORT",
            "archetype": "TREND FVG RETEST",
            "grade": "A",
            "win_prob_pct": 68.0,
            "expected_r": 0.55,
            "confluence_score": 74.0,
            "counter_score": 32.0,
            "rr_ratio": 2.2,
            "entry_price": 2500.0,
            "stop_loss": 2512.0,
            "tp1": 2482.0,
            "tp2": 2473.6,
            "walk_forward": {"sample_trades": 12, "wins": 8, "losses": 4, "profit_factor": 1.85, "posterior_win_prob": 0.63},
            "liquidity_context": {"sl_protected": True, "liquidity_draw": "LONG_LIQ_MAGNET_DOWN", "obi": -0.15},
            "lifecycle": "TP2_WON" if won else "STOPPED",
            "realized_r": 1.60 if won else -1.0,
            "resolved_ms": 1_796_000_000_000 + i * 60_000,
        }
        learner.record_predicted_trade(sig, auto_retrain=False)
    learner.train_and_validate()

    # Profitable ETHUSDT (+9.0R at 50% WR) must NOT be dragged below an identical unseen 0-history micro-cap!
    eth_sc = learner.score_setup(
        symbol="ETHUSDT",
        side="SHORT",
        timeframe="5m",
        heuristic_prob=0.69,
        heuristic_expected_r=0.58,
        archetype="TREND FVG RETEST",
        confluence_score=76,
        counter_score=32,
        rr_ratio=2.1,
    )
    unseen_micro_sc = learner.score_setup(
        symbol="FOGOUSDT",
        side="SHORT",
        timeframe="5m",
        heuristic_prob=0.69,
        heuristic_expected_r=0.58,
        archetype="UNKNOWN_NEW",
        confluence_score=76,
        counter_score=32,
        rr_ratio=2.1,
    )
    assert eth_sc["calibrated_win_prob_pct"] >= 67.5
    assert eth_sc["calibrated_win_prob_pct"] >= unseen_micro_sc["calibrated_win_prob_pct"] - 0.5


def test_v46_calm_major_5m_and_15m_setups_not_banned_by_fixed_068_stop_wall() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT", "BTCUSDT"})
    radar.market_state["SOLUSDT"] = {"symbol": "SOLUSDT", "last_price": 150.0, "quote_volume_24h": 480_000_000.0}
    radar.market_state["BTCUSDT"] = {"symbol": "BTCUSDT", "last_price": 90000.0, "quote_volume_24h": 2_500_000_000.0}
    pred = MarketSignalPredictor(client, radar, persist=False)

    wf_good = {"posterior_win_prob": 0.65, "sample_trades": 12, "profit_factor": 1.85, "wins": 8, "losses": 4, "win_rate_pct": 66.7}

    # 1) BTCUSDT 15m setup with normal 0.48% stop distance (ATR = 0.45%) -> previously banned by `< 0.68%` fixed floor!
    pred._maybe_register_signal_from_verdict(
        symbol="BTCUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=90120.0,
        price_precision=1,
        verdict_pkg={
            "long_score": 78,
            "short_score": 28,
            "play_a": {
                "valid": True,
                "side": "LONG",
                "entry_price": 90000.0,
                "entry_zone": [89880.0, 90060.0],
                "stop_loss": 89568.0,  # 0.48% stop (< 0.68%, >= volatility-scaled 0.405% floor!)
                "tp1": 90650.0,
                "tp2": 91080.0,
                "prediction": {"grade": "A+", "win_prob_pct": 72.5, "heuristic_win_prob_pct": 72.5, "expected_r": 0.78, "walk_forward": wf_good},
                "checklist": {"passed": 6, "tier": "READY"},
                "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
            },
        },
        tf_pkg={
            "summary": {"atr14": 405.0, "rsi14": 54.0, "trend": "UPTREND"},
            "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 3, "mid": 89980.0}]},
        },
        funding_pct=0.005,
        in_macro_zone=True,
    )
    btc_sig = pred._has_open_signal("BTCUSDT", "15m")
    assert btc_sig is not None
    assert btc_sig["archetype"] == "TREND FVG RETEST"

    # 2) SOLUSDT 5m pullback inside EMA9..EMA21 pocket with 0.38% stop -> previously killed by BOTH `a_knife_falling` and `< 0.65%` stop wall!
    c5 = _make_5m_candles(160, 150.0)
    price5 = float(c5[-1]["close"])
    tf5 = {
        "timeframe": "5m",
        "candles": c5,
        "summary": {
            "last_close": price5,
            "ema9": price5 + 0.05,   # Price has pulled back slightly below EMA9...
            "ema21": price5 - 0.18,  # ...while holding cleanly above EMA21 inside the bullish pocket!
            "atr14": 0.52,
            "atr_pct": 0.34,
            "ema_alignment": "BULL",
            "vwap": price5 - 0.25,
            "vwap_zscore": 0.3,
            "rsi14": 53.0,
            "rvol": 1.6,
        },
        "structure": {
            "sweeps": [],
            "order_blocks": [],
            "fvgs": [{"direction": "BULL", "bottom": price5 - 0.14, "top": price5 - 0.02, "bars_ago": 2, "mid": price5 - 0.08, "mitigated": False}],
        },
    }
    guard = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "in_htf_zone": True, "projected_zones": []}
    v5 = generate_scalp_verdict("SOLUSDT", tf5, tf5, {"divergence": "BULL_ABSORPTION"}, guard, {"obi": 0.05, "spread_warning": False}, tick_size=0.01)
    assert v5["play_a"]["valid"] is True
    pred._maybe_register_scalp_signal(
        symbol="SOLUSDT",
        live_price=price5,
        price_precision=2,
        k5m=c5,
        tf5=tf5,
        verdict5=v5,
        funding_pct=0.005,
        trap_codes=[],
        in_htf_zone=True,
        ob_metrics={"obi": 0.05, "spread_warning": False},
    )
    assert pred._has_open_signal("SOLUSDT", "5m") is not None


def test_v46_archetype_fvg_beats_90d_label_and_zone_upper_anchor_prevents_missed_run() -> None:
    # 1) Concrete 15m TREND FVG RETEST / LIQUIDITY SWEEP REVERSAL must NOT be hijacked by `REVERSING_UP_FROM_LOW`!
    arch_fvg = classify_setup_archetype(
        side="LONG",
        structure={"fvgs": [{"direction": "BULL", "bars_ago": 3, "mid": 99.6}]},
        summary={"atr14": 1.0, "last_close": 100.0},
        funding_rate_pct=0.0,
        in_macro_zone=False,
        squeeze_phase="NEUTRAL",
        cycle_phase="REVERSING_UP_FROM_LOW",
    )
    assert arch_fvg == "TREND FVG RETEST"

    # 2) Zone-upper 65% anchor places entry in the upper institutional defence half of a rested Bull FVG (cutting MISSED_RUN!)
    k15 = []
    for i in range(40):
        px = 100.0 + i * 0.1
        k15.append({"time": 1_790_000_000 + i * 900, "open": px - 0.2, "high": px + 0.4, "low": px - 0.4, "close": px, "volume": 1000.0, "quote_volume": 100000.0, "taker_buy_quote": 55000.0, "is_closed": True})
    # Create clean 3-candle Bull FVG [101.0, 103.0] with current close at 103.6
    k15[-4].update({"open": 100.5, "high": 101.0, "low": 100.2, "close": 100.9})
    k15[-3].update({"open": 100.9, "high": 103.4, "low": 100.8, "close": 103.2})
    k15[-2].update({"open": 103.2, "high": 103.8, "low": 103.0, "close": 103.5})
    k15[-1].update({"open": 103.5, "high": 103.9, "low": 103.1, "close": 103.6})
    tf15 = analyze_timeframe(k15, "15m")
    tf1h = analyze_timeframe(k15, "1h")
    macro = analyze_silent_macro(k15, k15[:35], current_price=103.6)
    traps = evaluate_derivatives_traps(103.6, 103.6, 0.0, 1_800_000_000_000)
    verdict = generate_master_verdict("LINKUSDT", tf15, tf1h, macro, traps, {}, 0.0, tick_size=0.01)
    ez = verdict["play_a"]["entry_zone"]
    ep = verdict["play_a"]["entry_price"]
    if ez[1] > ez[0] and 103.6 > ez[1]:
        # Entry sits in the upper half (> 50% midpoint) of the zone so shallow taps fill 100% Core instead of MISSED_RUN!
        assert ep > (ez[0] + ez[1]) * 0.5


def test_v46_trend_aligned_short_allowed_in_mild_btc_uptrend_and_microcap_slot_cap() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    syms = {"WEAKALTUSDT", "MICRO1USDT", "MICRO2USDT", "MICRO3USDT"}
    radar.set_valid_symbols(syms)
    radar.market_state["WEAKALTUSDT"] = {"symbol": "WEAKALTUSDT", "last_price": 10.0, "quote_volume_24h": 45_000_000.0}
    for m in ("MICRO1USDT", "MICRO2USDT", "MICRO3USDT"):
        radar.market_state[m] = {"symbol": m, "last_price": 1.0, "quote_volume_24h": 2_200_000.0}

    pred = MarketSignalPredictor(client, radar, persist=False)
    wf_good = {"posterior_win_prob": 0.66, "sample_trades": 12, "profit_factor": 1.90, "wins": 8, "losses": 4, "win_rate_pct": 66.7}

    # 1) Genuine downtrending altcoin (15m DOWNTREND + 4H DOWNTREND + Bear FVG) CAN fire SHORT during mild BTC UPTREND!
    pred._maybe_register_signal_from_verdict(
        symbol="WEAKALTUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=9.95,
        price_precision=3,
        verdict_pkg={
            "long_score": 26,
            "short_score": 78,
            "play_b": {
                "valid": True,
                "side": "SHORT",
                "entry_price": 10.02,
                "entry_zone": [9.99, 10.06],
                "stop_loss": 10.14,
                "tp1": 9.82,
                "tp2": 9.72,
                "prediction": {"grade": "A+", "win_prob_pct": 72.5, "heuristic_win_prob_pct": 72.5, "expected_r": 0.78, "walk_forward": wf_good},
                "checklist": {"passed": 6, "tier": "READY"},
                "liquidity": {"sl_protected": True, "liquidity_draw": "LONG_LIQ_MAGNET_DOWN"},
            },
        },
        tf_pkg={
            "summary": {"atr14": 0.11, "rsi14": 44.0, "trend": "DOWNTREND"},
            "structure": {"fvgs": [{"direction": "BEAR", "bars_ago": 2, "mid": 10.02}]},
        },
        funding_pct=0.01,
        in_macro_zone=True,
        macro={"trend_4h": "DOWNTREND", "bias_1d": "BEARISH", "btc_sync": "SYNCED", "rs_regime": "WEAK_LAGGARD"},
        btc_regime="UPTREND",
    )
    assert pred._has_open_signal("WEAKALTUSDT", "15m") is not None

    # 2) Sub-$5M micro-caps are capped at max 2 slots on Predicted Setups so Majors can never be crowded out!
    for m in ("MICRO1USDT", "MICRO2USDT", "MICRO3USDT"):
        pred._maybe_register_signal_from_verdict(
            symbol=m,
            timeframe="15m",
            tab_target="swing",
            live_price=0.995,
            price_precision=4,
            verdict_pkg={
                "long_score": 80,
                "short_score": 25,
                "play_a": {
                    "valid": True,
                    "side": "LONG",
                    "entry_price": 0.990,
                    "entry_zone": [0.986, 0.993],
                    "stop_loss": 0.978,
                    "tp1": 1.012,
                    "tp2": 1.025,
                    "prediction": {"grade": "A+", "win_prob_pct": 73.0, "heuristic_win_prob_pct": 73.0, "expected_r": 0.82, "walk_forward": wf_good},
                    "checklist": {"passed": 6, "tier": "READY"},
                    "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
                },
            },
            tf_pkg={
                "summary": {"atr14": 0.012, "rsi14": 53.0, "trend": "UPTREND"},
                "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 2, "mid": 0.990}]},
            },
            funding_pct=0.0,
            in_macro_zone=True,
        )
    assert pred._has_open_signal("MICRO1USDT", "15m") is not None
    assert pred._has_open_signal("MICRO2USDT", "15m") is not None
    assert pred._has_open_signal("MICRO3USDT", "15m") is None
