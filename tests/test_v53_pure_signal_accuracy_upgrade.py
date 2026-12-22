"""
Regression & Precision Suite for PerpPulse v5.3 Pure Signal Accuracy Upgrade (Longs & Shorts):
1. Anti-Choke Payoff Engine: Signals reaching +0.85R..+1.25R breathe through minor pullbacks to hit TP1 (+0.72R+) & TP2 (+1.90R+)
   instead of prematurely choking at BE+0.03R/0.08R (+0.01R..+0.04R), in BOTH `signal_predictor.py` and `mover_radar.py`.
2. Hard `CHOPPY` Regime Veto (`adx14 < 17.5` or `chop14 >= 60.0` or `market_regime == "CHOPPY"`):
   Eliminates 46.2%-WR chop bleeders (`TREND FVG RETEST`, `COILING SHORT SQUEEZE`, Grade-A sweeps) while preserving
   77.8%-WR `TRENDING` and 64.3%-WR `TRANSITION` setups (and allowing only A+ Liquidity Sweep Reversals in mild range).
3. `PRE_PUMP` / `PRE_DUMP` Flood Elimination & Score De-Saturation + `CONTINUOUS_TREND` (70.7% WR / +20.64R) Priority Restoration:
   - Blocks weak 2-footprint / sub-$8M low-conviction sideways micro-caps and counter-trend 15m bleeds.
   - Caps concurrent tracked `PRE_PUMP` / `PRE_DUMP` slots to max 5 each out of 24 so `CONTINUOUS_TREND` & `IGNITING_NOW` shine.
   - Restores `CONTINUOUS_TREND` to Tier-1 priority with balanced 3.2% EMA21 / 6.0% 1h room while keeping RSI climax veto.
"""
from __future__ import annotations

from collections import deque
import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover
from backend.signal_predictor import MarketSignalPredictor


def test_v53_no_premature_085r_be_choke_allows_winners_to_reach_tp1_and_tp2() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)

    # 1) Predicted Setup reaches +1.15R (10.23 < TP1 10.30), pulls back to 9.99 (above SL 9.80), then rallies to TP2 (10.52)!
    # In v5.2 this was prematurely choked out at +0.04R (`BE_085R_LOCKED`). In v5.3 it breathes and banks full `TP2_WON`!
    sig = {
        "id": "HYPEUSDT_5m_LONG_1000",
        "engine_version": "5.3",
        "symbol": "HYPEUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "entry_price": 10.00,
        "fill_price": 10.00,
        "filled_weight": 1.0,
        "stop_loss": 9.80,
        "active_stop_loss": 9.80,
        "tp1": 10.30,
        "tp2": 10.50,
        "price_precision": 3,
        "created_ms": 1_000_000,
        "filled_ms": 1_005_000,
        "lifecycle": "IN_TRADE",
    }
    pred._step_single_signal(sig, live_px=10.23, now_ms=1_020_000, mark_px=10.23)
    assert sig["lifecycle"] == "IN_TRADE"
    assert not bool(sig.get("be_locked"))

    # Normal pullback near entry (10.01 -> +0.05R) triggers only the -0.35R downside cushion (9.93), NOT a +0.03R BE choke!
    pred._step_single_signal(sig, live_px=10.01, now_ms=1_035_000, mark_px=10.01)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["half_risk_locked"] is True
    assert sig["active_stop_loss"] == 9.93

    # Setup resumes impulse -> hits TP1 (10.31 -> locks BE at 10.00) -> hits TP2 (10.52 -> TP2_WON ~ +1.96R net!)
    pred._step_single_signal(sig, live_px=10.31, now_ms=1_050_000, mark_px=10.31)
    assert sig["lifecycle"] == "TP1_LOCKED"
    assert sig["active_stop_loss"] == 10.00

    pred._step_single_signal(sig, live_px=10.52, now_ms=1_065_000, mark_px=10.52)
    assert sig["lifecycle"] == "TP2_WON"
    assert float(sig["realized_r_net"]) >= 1.90

    # 2) Mover Outcome Tracker: reaching +0.95R then dipping to entry-0.05R does NOT choke at +0.01R; runs to TP1/TP2!
    movers = MarketDirectionalMoverEngine(client, radar)
    base_ms = 2_000_000
    movers.tracked_outcomes["MOV_SHORT_1"] = {
        "id": "MOV_SHORT_1",
        "symbol": "XRPUSDT",
        "direction": "SHORT",
        "setup_type": "CONTINUOUS_TREND_SHORT",
        "status": "IN_TRADE",
        "entry_price": 2.000,
        "stop_loss": 2.020,
        "tp1": 1.971,
        "tp2": 1.953,
        "created_ms": base_ms,
        "filled_ms": base_ms + 5_000,
    }
    radar.market_state["XRPUSDT"] = {"last_price": 1.981}  # +0.95R favorable
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 20_000)
    assert movers.tracked_outcomes["MOV_SHORT_1"]["status"] == "IN_TRADE"

    # Breathes back to 2.002 (-0.10R, well below 2.020 SL) -> stays IN_TRADE instead of choking at +0.01R!
    radar.market_state["XRPUSDT"] = {"last_price": 2.002}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 40_000)
    assert movers.tracked_outcomes["MOV_SHORT_1"]["status"] == "IN_TRADE"

    # Hits TP1 (1.970) then bounces to entry (2.000) -> banks real +0.65R+ `TP1_BE_WIN`, NOT +0.01R!
    radar.market_state["XRPUSDT"] = {"last_price": 1.970}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 60_000)
    assert movers.tracked_outcomes["MOV_SHORT_1"]["status"] == "TP1_LOCKED"

    radar.market_state["XRPUSDT"] = {"last_price": 2.001}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 80_000)
    assert movers.tracked_outcomes["MOV_SHORT_1"]["status"] == "TP1_BE_WIN"
    assert float(movers.tracked_outcomes["MOV_SHORT_1"]["realized_r"]) >= 0.60


def test_v53_hard_choppy_regime_veto_blocks_chop_fvg_and_keeps_trending_winners() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"CHOPALTUSDT", "TRENDALTUSDT"})
    radar.market_state["CHOPALTUSDT"] = {"symbol": "CHOPALTUSDT", "last_price": 10.0, "quote_volume_24h": 65_000_000.0}
    radar.market_state["TRENDALTUSDT"] = {"symbol": "TRENDALTUSDT", "last_price": 10.0, "quote_volume_24h": 65_000_000.0}
    pred = MarketSignalPredictor(client, radar, persist=False)

    wf_strong = {
        "posterior_win_prob": 0.67,
        "sample_trades": 12,
        "profit_factor": 1.95,
        "wins": 8,
        "losses": 4,
        "win_rate_pct": 66.7,
    }
    base_verdict = {
        "long_score": 82,
        "short_score": 24,
        "play_a": {
            "valid": True,
            "side": "LONG",
            "entry_price": 9.92,
            "entry_zone": [9.88, 9.95],
            "stop_loss": 9.80,
            "tp1": 10.12,
            "tp2": 10.26,
            "prediction": {
                "grade": "A+",
                "win_prob_pct": 74.0,
                "heuristic_win_prob_pct": 74.0,
                "expected_r": 0.85,
                "walk_forward": wf_strong,
            },
            "checklist": {"passed": 6, "tier": "READY"},
            "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
        },
    }

    # 1) CHOPPY regime (ADX 13.5, CHOP 62.8 — like live LUNA2 / INIT losers) -> TREND FVG RETEST is HARD-BLOCKED!
    pred._maybe_register_signal_from_verdict(
        symbol="CHOPALTUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=10.00,
        price_precision=3,
        verdict_pkg=base_verdict,
        tf_pkg={
            "summary": {"atr14": 0.14, "rsi14": 52.0, "trend": "UPTREND", "adx14": 13.5, "chop14": 62.8, "market_regime": "CHOPPY"},
            "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 2, "mid": 9.92}]},
        },
        funding_pct=-0.01,
        in_macro_zone=True,
        macro={"trend_4h": "UPTREND", "bias_1d": "BULLISH"},
    )
    assert pred._has_open_signal("CHOPALTUSDT", "15m") is None

    # 2) Identical setup in TRENDING regime (ADX 28.5, CHOP 44.0 — 77.8% live WR slice!) -> ACCEPTED!
    pred._maybe_register_signal_from_verdict(
        symbol="TRENDALTUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=10.00,
        price_precision=3,
        verdict_pkg=base_verdict,
        tf_pkg={
            "summary": {"atr14": 0.14, "rsi14": 54.0, "trend": "UPTREND", "adx14": 28.5, "chop14": 44.0, "market_regime": "TRENDING"},
            "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 2, "mid": 9.92}]},
        },
        funding_pct=-0.01,
        in_macro_zone=True,
        macro={"trend_4h": "UPTREND", "bias_1d": "BULLISH"},
    )
    sig_ok = pred._has_open_signal("TRENDALTUSDT", "15m")
    assert sig_ok is not None
    assert sig_ok["engine_version"] == "5.3"


def test_v53_prepump_microcap_noise_blocked_and_continuous_trend_short_restored() -> None:
    # 1) Weak 2-footprint sub-$8M sideways micro-cap ($2.4M vol, +0.85% 15m OI, 52.4% buyers, comp 0.88) MUST NOT fire PRE_PUMP!
    weak_micro_st = {
        "symbol": "NOISEMICROUSDT",
        "last_price": 0.500,
        "high_24h": 0.525,
        "low_24h": 0.480,
        "vwap_24h": 0.499,
        "change_5m_pct": 0.08,
        "change_15m_pct": -1.45,
        "change_24h_pct": 1.5,
        "quote_volume_24h": 2_400_000.0,
        "vol_pace_5m_mult": 1.05,
        "funding_rate_pct": -0.015,
        "oi_delta_15m_pct": 0.85,
        "oi_delta_1h_pct": 0.90,
    }
    weak_micro_mc = {
        "compression_ratio": 0.88,
        "taker_buy_pct": 52.4,
        "sustained_buy_pct_6": 52.3,
        "ema_bull_stack": True,
        "higher_lows_3": True,
        "rsi_5m": 49.0,
    }
    res_weak = evaluate_directional_mover(weak_micro_st, micro=weak_micro_mc)
    assert res_weak["is_pre_pump"] is False

    # 2) Healthy -5.1% 1h / 2.8% EMA21 distance CONTINUOUS_TREND_SHORT (starved by v5.2's 4.5% / 2.35% wall) is RESTORED!
    st_short_trend = {
        "symbol": "STEADYSHORTUSDT",
        "last_price": 9.52,
        "high_24h": 10.15,
        "low_24h": 9.40,
        "vwap_24h": 9.85,
        "change_5m_pct": -0.35,
        "change_15m_pct": -1.15,
        "change_24h_pct": -5.8,
        "quote_volume_24h": 32_000_000.0,
        "vol_pace_5m_mult": 1.25,
        "funding_rate_pct": 0.018,
        "oi_delta_1h_pct": 1.4,
    }
    mc_short_trend = {
        "atr_5m": 0.07,
        "ema9": 9.62,
        "ema21": 9.79,  # ~2.76% above price (was blocked by v5.2's 2.35% cap!)
        "ema_bear_stack": True,
        "ema_ribbon_bear": True,
        "e21_slope_30m_pct": -0.45,
        "er_12": 0.64,
        "er_6": 0.68,
        "bars_below_e21_8": 8,
        "red_bars_6": 5,
        "chop_alternations_6": 1,
        "k_chg_5m_cur": -0.35,
        "k_chg_15m": -1.15,
        "k_chg_30m": -2.40,
        "k_chg_1h": -5.10,  # -5.1% 1h smooth downtrend (was blocked by v5.2's -4.5% cap!)
        "taker_buy_pct": 45.0,
        "sustained_buy_pct_6": 45.5,
        "sustained_buy_pct_12": 46.0,
        "rsi_5m": 31.0,
        "clv_last": 0.25,
    }
    res_ct_s = evaluate_directional_mover(st_short_trend, micro=mc_short_trend)
    assert res_ct_s["direction"] == "SHORT"
    assert res_ct_s["setup_type"] == "CONTINUOUS_TREND_SHORT"
    assert res_ct_s["score"] >= 82

    # 3) Tracked outcomes slot cap: max 5 concurrent PRE_PUMP_ACCUMULATION_LONG so CONTINUOUS_TREND is never crowded out!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)
    now_ms = int(time.time() * 1000)
    rows_flood: List[Dict[str, Any]] = []
    for i in range(8):
        sym = f"PREP{i}USDT"
        radar.market_state[sym] = {"last_price": 1.02}
        rows_flood.append(
            {
                "symbol": sym,
                "direction": "LONG",
                "setup_type": "PRE_PUMP_ACCUMULATION_LONG",
                "badge": "🐋 PRE-PUMP",
                "is_pre_pump": True,
                "score": 84,
                "entry_price": 1.00,
                "stop_loss": 0.99,
                "tp1": 1.015,
                "tp2": 1.026,
            }
        )
    radar.market_state["STEADYSHORTUSDT"] = {"last_price": 9.52}
    rows_flood.append(
        {
            "symbol": "STEADYSHORTUSDT",
            "direction": "SHORT",
            "setup_type": "CONTINUOUS_TREND_SHORT",
            "badge": "🌊 CONTINUOUS SHORT",
            "is_pre_pump": False,
            "score": 85,
            "entry_price": 9.65,
            "stop_loss": 9.75,
            "tp1": 9.50,
            "tp2": 9.41,
        }
    )
    eng.step_and_register_mover_outcomes(rows_flood, now_ms=now_ms)
    pre_tracked = [r for r in eng.tracked_outcomes.values() if r["setup_type"] == "PRE_PUMP_ACCUMULATION_LONG"]
    ct_tracked = [r for r in eng.tracked_outcomes.values() if r["setup_type"] == "CONTINUOUS_TREND_SHORT"]
    assert len(pre_tracked) == 5
    assert len(ct_tracked) == 1


def test_v53_ml_learner_excludes_085r_choke_artifacts_and_centers_base_rate_veto(tmp_path) -> None:
    from backend.online_learner import FEATURE_NAMES, OnlineTradingModelLearner
    import numpy as np

    lr = OnlineTradingModelLearner(
        ledger_path=tmp_path / "l_v53.jsonl",
        model_path=tmp_path / "m_v53.json",
        auto_bootstrap=False,
    )
    # 1) v5.2 BE_085R_LOCKED (+0.03R) prematurely-choked artifacts must NOT be ingested as win=0 losses!
    choked_sig = {
        "id": "SOL_5m_LONG_100",
        "engine_version": "5.2",
        "symbol": "SOLUSDT",
        "timeframe": "5m",
        "side": "LONG",
        "lifecycle": "TP1_BE_WIN",
        "ratchet_stage": "BE_085R_LOCKED",
        "realized_r": 0.04,
        "realized_r_net": 0.03,
    }
    assert lr.record_predicted_trade(choked_sig, auto_retrain=False) is None

    # 2) Base-rate centered ML calibration: even if promoted linear intercept sits at -0.25 (~43.8% raw 2.3R base WR),
    # an average/good A+ setup (`ml_raw_prob_pct` ~44%, `ml_centered_prob_pct` ~72%) is NOT falsely vetoed!
    lr.promoted_linear = True
    lr.log_intercept = -0.25
    lr.log_weights = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    lr.log_weights[FEATURE_NAMES.index("confluence_norm")] = 0.35
    sc_good = lr.score_setup(
        symbol="BTCUSDT",
        side="LONG",
        timeframe="15m",
        heuristic_prob=0.72,
        heuristic_expected_r=0.80,
        archetype="TREND FVG RETEST",
        confluence_score=80.0,
        counter_score=26.0,
        rr_ratio=2.3,
    )
    assert sc_good["ml_centered_prob_pct"] >= 70.0
    assert sc_good["ml_edge_vs_base_pct"] > -5.0
