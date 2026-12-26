"""
Regression tests for v5.8 Surgical Bleeding-Archetype Cures:
  1. 15m TREND FVG RETEST: blocks Grade-A (<70%), 90D bottom-quartile downtrend relief bounces (<26%),
     and ADX > 38 climax tops + engages Pullback Velocity Brake on -0.55% 5m dumps.
  2. CONTINUOUS_TREND_LONG: blocks decelerating top-of-range micro-cap chases, enforces 60m post-TP2
     same-direction exhaustion cooldown, and cuts 90m failed mid-bounces early.
  3. BEAR_FLAG_COIL_SHORT & PRE_PUMP_ACCUMULATION_LONG: puts BEAR_FLAG_COIL_SHORT on true outside-coil
     STOP_TRIGGER and expires instant wick-poke fakeouts at 0.00R.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any, Dict

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover
from backend.online_learner import OnlineTradingModelLearner
from backend.signal_predictor import MarketSignalPredictor


def _make_15m_fvg_inputs(
    grade: str = "A+",
    prob: float = 73.5,
    adx: float = 26.0,
    cyc_pos: float = 54.0,
) -> Dict[str, Any]:
    wf_good = {
        "sample_trades": 14,
        "wins": 10,
        "posterior_win_prob": 0.68,
        "profit_factor": 1.95,
        "avg_r": 0.55,
    }
    return {
        "verdict_pkg": {
            "verdict": "LONG",
            "long_score": 78,
            "short_score": 32,
            "play_a": {
                "valid": True,
                "side": "LONG",
                "entry_price": 100.0,
                "entry_zone": [99.8, 100.1],
                "stop_loss": 99.0,
                "tp1": 101.4,
                "tp2": 102.5,
                "prediction": {
                    "grade": grade,
                    "win_prob_pct": prob,
                    "heuristic_win_prob_pct": prob,
                    "expected_r": 0.72,
                    "walk_forward": wf_good,
                },
                "checklist": {"passed": 6, "tier": "READY"},
                "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
            },
        },
        "tf_pkg": {
            "summary": {
                "atr14": 0.80,
                "rsi14": 53.0,
                "trend": "UPTREND",
                "adx14": adx,
                "chop14": 44.0,
                "market_regime": "TRENDING",
            },
            "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 3, "mid": 100.0}]},
        },
        "macro": {
            "trend_4h": "UPTREND",
            "bias_1d": "BULLISH",
            "cycle_90d": {"cycle_pos_90d_pct": cyc_pos},
        },
    }


def test_v58_15m_trend_fvg_retest_blocks_knife_traps_and_brakes_5m_dumps(tmp_path: Path) -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "l58.jsonl",
        model_path=tmp_path / "m58.json",
        auto_bootstrap=False,
    )
    pred.mover_engine = eng

    # 1) Grade A (<70% prob) 15m FVG limit -> BLOCKED
    inp_low_prob = _make_15m_fvg_inputs(grade="A", prob=66.5, adx=26.0, cyc_pos=54.0)
    pred._maybe_register_signal_from_verdict(
        symbol="FILUSDT",
        timeframe="15m",
        tab_target="main",
        price_precision=2,
        live_price=100.3,
        verdict_pkg=inp_low_prob["verdict_pkg"],
        tf_pkg=inp_low_prob["tf_pkg"],
        macro=inp_low_prob["macro"],
        funding_pct=0.005,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("FILUSDT", "15m") is None

    # 2) 90D bottom-quartile macro downtrend relief bounce (cyc90 = 14.0%) -> BLOCKED
    inp_low_cyc = _make_15m_fvg_inputs(grade="A+", prob=72.0, adx=26.0, cyc_pos=14.0)
    pred._maybe_register_signal_from_verdict(
        symbol="ZESTUSDT",
        timeframe="15m",
        tab_target="main",
        price_precision=2,
        live_price=100.3,
        verdict_pkg=inp_low_cyc["verdict_pkg"],
        tf_pkg=inp_low_cyc["tf_pkg"],
        macro=inp_low_cyc["macro"],
        funding_pct=0.005,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("ZESTUSDT", "15m") is None

    # 3) Overextended late climax ADX = 44.0 -> BLOCKED
    inp_climax = _make_15m_fvg_inputs(grade="A+", prob=73.0, adx=44.0, cyc_pos=58.0)
    pred._maybe_register_signal_from_verdict(
        symbol="SOLUSDT",
        timeframe="15m",
        tab_target="main",
        price_precision=2,
        live_price=100.3,
        verdict_pkg=inp_climax["verdict_pkg"],
        tf_pkg=inp_climax["tf_pkg"],
        macro=inp_climax["macro"],
        funding_pct=0.005,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("SOLUSDT", "15m") is None

    # 4) Clean A+ UPTREND (ADX 26.0, 90D cycle 54%) -> REGISTERED
    inp_clean = _make_15m_fvg_inputs(grade="A+", prob=73.5, adx=26.0, cyc_pos=54.0)
    pred._maybe_register_signal_from_verdict(
        symbol="AEROUSDT",
        timeframe="15m",
        tab_target="main",
        price_precision=2,
        live_price=100.3,
        verdict_pkg=inp_clean["verdict_pkg"],
        tf_pkg=inp_clean["tf_pkg"],
        macro=inp_clean["macro"],
        funding_pct=0.005,
        in_macro_zone=True,
    )
    sig = pred._has_open_signal("AEROUSDT", "15m")
    assert sig is not None
    assert sig["archetype"] == "TREND FVG RETEST"

    # 5) Pullback Velocity Brake pauses resting limit fill when 5m dumps -0.55% with sellers & low CLV
    now_ms = int(time.time() * 1000)
    eng.micro_cache["AEROUSDT"] = (
        now_ms / 1000.0,
        {"k_chg_5m_cur": -0.58, "clv_last": 0.22, "taker_buy_pct": 43.0},
    )
    braked, reason = pred._is_velocity_brake_triggered(sig, now_ms)
    assert braked is True
    assert "Velocity Brake" in reason


def test_v58_continuous_trend_deceleration_post_tp2_cooldown_and_90m_exit(tmp_path: Path) -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(
        client,
        radar,
        persist_outcomes=False,
        outcomes_file=tmp_path / "mov_v58.json",
    )

    # 1) Decelerating +18% 24h micro-cap stalling at 92% of 24h range (chg15m = +0.25% after +1.8% 30m) -> VETOED
    st_decel = {
        "symbol": "LATEPUMPUSDT",
        "last_price": 1.92,
        "high_24h": 2.00,
        "low_24h": 1.00,
        "vwap_24h": 1.65,
        "change_5m_pct": 0.05,
        "change_15m_pct": 0.25,
        "change_24h_pct": 18.0,
        "quote_volume_24h": 9_000_000.0,
        "oi_delta_1h_pct": 1.5,
    }
    mc_decel = {
        "has_kline_continuity": True,
        "er_12": 0.52,
        "er_6": 0.48,
        "bars_above_e21_8": 7,
        "green_bars_6": 4,
        "chop_alternations_6": 2,
        "e21_slope_30m_pct": 0.35,
        "k_chg_5m_cur": 0.05,
        "k_chg_15m": 0.25,   # < 0.26 * 1.80 (= 0.468%) -> decelerating top!
        "k_chg_30m": 1.80,
        "k_chg_1h": 3.10,
        "ema21": 1.89,
        "ema_bull": True,
        "ema_ribbon_bull": True,
        "sustained_buy_pct_6": 54.0,
        "sustained_buy_pct_12": 54.0,
        "rsi_5m": 68.0,
        "clv_last": 0.45,
    }
    res_decel = evaluate_directional_mover(st_decel, micro=mc_decel)
    assert res_decel["setup_type"] != "CONTINUOUS_TREND_LONG"

    # 2) Post-TP2_WON 60-minute same-direction exhaustion cooldown prevents re-buying top of BASEDUSDT
    now_ms = 1_700_000_000_000
    eng.tracked_outcomes["MOV_BASED_WIN1"] = {
        "id": "MOV_BASED_WIN1",
        "engine_version": "5.8",
        "symbol": "BASEDUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "TP2_WON",
        "realized_r": 1.85,
        "created_ms": now_ms - 40 * 60 * 1000,
        "resolved_ms": now_ms - 20 * 60 * 1000,
    }
    assert eng._is_mover_on_loss_cooldown(
        "BASEDUSDT", now_ms, direction="LONG", setup_type="CONTINUOUS_TREND_LONG"
    ) is True
    # After 65 minutes, cooldown expires cleanly
    assert eng._is_mover_on_loss_cooldown(
        "BASEDUSDT", now_ms + 50 * 60 * 1000, direction="LONG", setup_type="CONTINUOUS_TREND_LONG"
    ) is False

    # 3) 95-minute failed mid-bounce (mfe = +0.72R, faded to -0.28R) cuts early instead of drifting 3h to -1.05R
    eng.tracked_outcomes["MOV_STALE_BOUNCE"] = {
        "id": "MOV_STALE_BOUNCE",
        "engine_version": "5.8",
        "order_kind": "LIMIT",
        "symbol": "WOOUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "badge": "CONT",
        "score": 88,
        "entry_price": 1.000,
        "stop_loss": 0.980,
        "tp1": 1.027,
        "tp2": 1.049,
        "status": "IN_TRADE",
        "mfe_r": 0.72,
        "realized_r": None,
        "created_ms": now_ms - 100 * 60 * 1000,
        "filled_ms": now_ms - 95 * 60 * 1000,
        "resolved_ms": None,
    }
    radar.market_state["WOOUSDT"] = {"last_price": 0.994}  # -0.30R (above 0.980 full SL)
    eng.step_and_register_mover_outcomes([], now_ms=now_ms)
    assert eng.tracked_outcomes["MOV_STALE_BOUNCE"]["status"] == "STOPPED"
    assert float(eng.tracked_outcomes["MOV_STALE_BOUNCE"]["realized_r"]) > -0.45


def test_v58_bear_flag_coil_uses_outside_coil_stop_trigger_and_rejects_wick_fakeout() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    radar.market_state["BEARCOILUSDT"] = {
        "symbol": "BEARCOILUSDT",
        "last_price": 0.8600,
        "high_24h": 1.0500,
        "low_24h": 0.8200,
        "vwap_24h": 0.9100,
        "change_5m_pct": -0.28,
        "change_15m_pct": -0.65,
        "change_24h_pct": -14.0,
        "quote_volume_24h": 25_000_000.0,
        "open_interest_usdt": 8_000_000.0,
        "vol_pace_5m_mult": 1.55,
        "funding_rate_pct": 0.028,
        "oi_delta_15m_pct": 1.1,
        "oi_delta_1h_pct": 2.4,
    }
    client.symbols_meta["BEARCOILUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    eng.micro_cache["BEARCOILUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0100,
            "ema9": 0.8640,
            "ema21": 0.8720,
            "ema_bear": True,
            "compression_ratio": 0.66,
            "lower_highs_3": True,
            "coil_pressing_low": True,
            "breakout_down_12": True,
            "upthrust_trap_short": True,
            "bear_cvd_exhaustion": True,
            "k_chg_5m_cur": -0.28,
            "k_chg_15m": -0.65,
            "taker_buy_pct": 43.0,
            "sustained_buy_pct_6": 43.5,
            "rvol_5m": 1.55,
            "rsi_5m": 42.0,
            "hi_6": 0.8710,
            "lo_6": 0.8550,
            "hi_12": 0.8740,
            "lo_12": 0.8540,
            "regime_15m": "TRENDING",
            "adx_15m": 25.0,
            "chop_15m": 45.0,
            "htf_15m_bear": True,
            "htf_15m_chop": False,
        },
    )
    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True, read_only=True)
    bf_rows = [r for r in snap["going_short"] if r["symbol"] == "BEARCOILUSDT"]
    assert len(bf_rows) == 1
    assert bf_rows[0]["order_kind"] == "STOP_TRIGGER"
    # Trigger must sit strictly below the 12-bar coil floor (0.8540 - 0.06*0.01 = 0.8534), never above live 0.8600!
    assert bf_rows[0]["entry_price"] <= 0.8540

    # Instant wick-poke fakeout on STOP_TRIGGER: wick pokes 1.008 but live price slammed back to 0.998 -> EXPIRED (0.00R)!
    base_ms = 50_000_000
    eng.tracked_outcomes["MOV_WICK_FAKE"] = {
        "id": "MOV_WICK_FAKE",
        "engine_version": "5.8",
        "order_kind": "STOP_TRIGGER",
        "symbol": "FAKECOILUSDT",
        "direction": "LONG",
        "setup_type": "PRE_PUMP_ACCUMULATION_LONG",
        "status": "ARMED",
        "entry_price": 1.008,
        "stop_loss": 0.988,  # risk = 0.020 -> entry - 0.25*risk = 1.003
        "tp1": 1.035,
        "tp2": 1.060,
        "created_ms": base_ms,
    }
    radar.market_state["FAKECOILUSDT"] = {"last_price": 0.998}
    eng.kline_5m_buffers["FAKECOILUSDT"] = deque(
        [{"open_ms": base_ms + 5_000, "open": 1.001, "high": 1.009, "low": 0.996, "close": 0.998}],
        maxlen=60,
    )
    eng.step_and_register_mover_outcomes([], now_ms=base_ms + 20_000)
    assert eng.tracked_outcomes["MOV_WICK_FAKE"]["status"] == "EXPIRED"
    assert eng.tracked_outcomes["MOV_WICK_FAKE"].get("realized_r") is None
