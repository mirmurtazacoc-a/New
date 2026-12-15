"""
Regression suite for PerpPulse v4.7 God-Level Predictive Oracle Engine:
1. De-noises fake 0-OI / 0-absorption "Pre-Pumps" while predicting true Wyckoff 5m Liquidity Springs & CVD Bid Absorption BEFORE breakout.
2. Kills the bar-2 Shooting-Star Wick-Rejection trap (stops flashing `IGNITING LONG` on rejected wicks) & predicts `🪤 UPTHRUST TRAP → SHORT` BEFORE dumps.
3. Fuses live `BTCUSDT` Relative-Strength Divergence (`rs_15m_vs_btc`) + `_deriv_cache` institutional OI/Trapped-OI into `Next Long / Short` & `Liquid Majors`.
4. Wires leading institutional flow logits (Trapped-OI, Spot-vs-Perp Accumulation, Smart-Money, Coil Squeeze, RS Alpha) into 15m/5m `Predicted Setups` and blocks walking `LONG`s into live 5m Upthrust ceilings.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from backend.analyzer import analyze_silent_macro, analyze_timeframe, evaluate_derivatives_traps, generate_master_verdict
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover
from backend.signal_predictor import MarketSignalPredictor


def _base_5m_klines(n: int = 24, base: float = 100.0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    t0 = int(time.time()) - n * 300
    px = base
    for i in range(n):
        rng = 0.90 if i < 14 else 0.26
        step = (-0.05 if i % 2 == 0 else 0.06)
        px = px + step
        rows.append(
            {
                "time": t0 + i * 300,
                "open": px - 0.03,
                "high": px + rng * 0.5,
                "low": px - rng * 0.5,
                "close": px,
                "volume": 2000.0,
                "quote_volume": 2000.0 * px,
                "taker_buy_quote": 1020.0 * px,
                "trades": 120,
                "is_closed": True,
            }
        )
    return rows


def test_v47_denoises_zero_fuel_chop_and_predicts_wyckoff_spring_and_upthrust() -> None:
    # 1) Sleepy 0-OI, neutral-funding (+0.006%), 0-CVD-absorption chop must NOT be mislabeled `is_pre_pump`!
    dead_chop_st = {
        "symbol": "SLEEPYUSDT",
        "last_price": 10.02,
        "high_24h": 10.50,
        "low_24h": 9.60,
        "vwap_24h": 10.00,
        "change_5m_pct": 0.06,
        "change_15m_pct": 0.12,
        "change_24h_pct": 0.8,
        "quote_volume_24h": 2_500_000.0,
        "vol_pace_5m_mult": 0.95,
        "funding_rate_pct": 0.006,
        "oi_delta_15m_pct": 0.0,
        "oi_delta_1h_pct": 0.0,
    }
    dead_chop_mc = {
        "compression_ratio": 0.76,
        "taker_buy_pct": 53.3,
        "sustained_buy_pct_6": 52.4,
        "ema_bull_stack": True,
        "higher_lows_3": True,
        "bull_cvd_absorption": False,
        "spring_reclaim_long": False,
        "rsi_5m": 52.0,
    }
    res_dead = evaluate_directional_mover(dead_chop_st, micro=dead_chop_mc)
    assert res_dead["is_pre_pump"] is False

    # 2) True Wyckoff 5m Liquidity Spring + CVD Bid Absorption PREDICTS LONG before breakout!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SPRINGUSDT", "WICKTRAPUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)

    kl_spring = _base_5m_klines(24, 100.0)
    sup_floor = min(c["low"] for c in kl_spring[-13:-2])
    # Bar -2 sweeps below 10-bar support floor & closes back above with heavy buyer absorption!
    kl_spring[-2].update(
        {
            "open": sup_floor + 0.06,
            "low": sup_floor - 0.35,
            "high": sup_floor + 0.25,
            "close": sup_floor + 0.18,
            "quote_volume": 350_000.0,
            "taker_buy_quote": 215_000.0,
        }
    )
    kl_spring[-1].update(
        {
            "open": sup_floor + 0.18,
            "low": sup_floor + 0.12,
            "high": sup_floor + 0.30,
            "close": sup_floor + 0.26,
            "quote_volume": 320_000.0,
            "taker_buy_quote": 195_000.0,
        }
    )
    eng._update_micro_from_klines("SPRINGUSDT", kl_spring)
    mc_spr = eng.micro_cache["SPRINGUSDT"][1]
    assert mc_spr["spring_reclaim_long"] is True

    spr_res = evaluate_directional_mover(
        {
            **dead_chop_st,
            "symbol": "SPRINGUSDT",
            "last_price": float(kl_spring[-1]["close"]),
            "high_24h": 103.0,
            "low_24h": 98.0,
            "vwap_24h": float(kl_spring[-1]["close"]) - 0.10,
        },
        micro=mc_spr,
    )
    assert spr_res["direction"] == "LONG"
    assert spr_res["is_pre_pump"] is True
    assert spr_res["score"] >= 76

    # 3) Shooting-Star Bar-2 Wick Rejection + Upthrust sweeps 10-bar high and rejects -> kills fake LONG & predicts SHORT!
    kl_utad = _base_5m_klines(24, 100.0)
    res_ceil = max(c["high"] for c in kl_utad[-13:-2])
    # Bar -2 spiked +1.8% above resistance but got slammed back down (massive upper shooting-star wick!)
    kl_utad[-2].update(
        {
            "open": res_ceil - 0.30,
            "high": res_ceil + 1.40,
            "low": res_ceil - 0.35,
            "close": res_ceil - 0.05,  # Upper wick > 80% of bar!
            "quote_volume": 500_000.0,
            "taker_buy_quote": 210_000.0,
        }
    )
    kl_utad[-1].update(
        {
            "open": res_ceil - 0.05,
            "high": res_ceil + 0.05,
            "low": res_ceil - 0.32,
            "close": res_ceil - 0.24,
            "quote_volume": 420_000.0,
            "taker_buy_quote": 165_000.0,  # ~39% buyers = 61% aggressive sellers!
        }
    )
    eng._update_micro_from_klines("WICKTRAPUSDT", kl_utad)
    mc_utad = eng.micro_cache["WICKTRAPUSDT"][1]
    assert mc_utad["upthrust_trap_short"] is True
    assert mc_utad["upper_wick_rejection"] is True

    utad_res = evaluate_directional_mover(
        {
            "symbol": "WICKTRAPUSDT",
            "last_price": float(kl_utad[-1]["close"]),
            "high_24h": res_ceil + 1.40,
            "low_24h": 97.5,
            "vwap_24h": float(kl_utad[-1]["close"]) + 0.15,
            "change_5m_pct": -0.20,
            "change_15m_pct": 0.25,
            "change_24h_pct": 3.5,
            "quote_volume_24h": 18_000_000.0,
            "funding_rate_pct": 0.022,
        },
        micro=mc_utad,
    )
    assert utad_res["direction"] == "SHORT"
    assert utad_res["is_pre_pump"] is True
    assert "TRAP" in utad_res["badge"] or "DISTRIB" in utad_res["badge"]


def test_v47_btc_relative_strength_divergence_and_deriv_cache_oi_fusion() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"BTCUSDT", "ALPHAUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()

    # BTC dipped -0.65% over 15m, while ALPHAUSDT held +0.25% (RS = +0.90% vs BTC!)
    radar.market_state["BTCUSDT"] = {
        "symbol": "BTCUSDT",
        "last_price": 90000.0,
        "high_24h": 91500.0,
        "low_24h": 89000.0,
        "vwap_24h": 90300.0,
        "change_5m_pct": -0.25,
        "change_15m_pct": -0.65,
        "change_24h_pct": -0.8,
        "quote_volume_24h": 2_000_000_000.0,
    }
    radar.market_state["ALPHAUSDT"] = {
        "symbol": "ALPHAUSDT",
        "last_price": 2.04,
        "high_24h": 2.12,
        "low_24h": 1.94,
        "vwap_24h": 2.02,
        "change_5m_pct": 0.15,
        "change_15m_pct": 0.25,
        "change_24h_pct": 2.2,
        "quote_volume_24h": 22_000_000.0,
        "funding_rate_pct": -0.005,
        # Simulate cold-start OI ring (0.0 in radar.market_state), while client._deriv_cache already has +2.4% 1h OI!
        "oi_delta_15m_pct": 0.0,
        "oi_delta_1h_pct": 0.0,
    }
    client._deriv_cache["ALPHAUSDT"] = (
        now_s,
        {
            "open_interest_usdt": 14_000_000.0,
            "oi_delta_15m_pct": 1.15,
            "oi_delta_1h_pct": 2.40,
            "trapped_oi_regime": "TRAPPED_SHORTS_UNDERWATER",
            "spot_perp_regime": "SPOT_ACCUMULATION_BULL",
        },
    )
    eng.micro_cache["ALPHAUSDT"] = (
        now_s,
        {
            "atr_5m": 0.018,
            "ema9": 2.034,
            "ema21": 2.026,
            "ema_bull_stack": True,
            "k_chg_5m_cur": 0.15,
            "k_chg_15m": 0.25,
            "compression_ratio": 0.70,
            "taker_buy_pct": 54.5,
            "sustained_buy_pct_6": 54.2,
            "higher_lows_3": True,
            "rsi_5m": 55.0,
            "lo_6": 2.018,
            "hi_6": 2.048,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=0.0)
    alpha_rows = [r for r in snap["going_long"] if r["symbol"] == "ALPHAUSDT"]
    assert len(alpha_rows) == 1
    assert alpha_rows[0]["is_pre_pump"] is True
    assert alpha_rows[0]["oi_delta_1h_pct"] == 2.40
    assert alpha_rows[0]["rs_15m_vs_btc"] >= 0.85
    assert alpha_rows[0]["score"] >= 86


def test_v47_leading_institutional_flow_logits_and_5m_upthrust_shield() -> None:
    # 1) 15m setup backed by Trapped Shorts + Spot Accumulation + RS Alpha outscores identical chart with Perp FOMO Trap!
    k15 = []
    for i in range(42):
        px = 100.0 + i * 0.12
        k15.append(
            {
                "time": 1_795_000_000 + i * 900,
                "open": px - 0.15,
                "high": px + 0.40,
                "low": px - 0.40,
                "close": px,
                "volume": 1500.0,
                "quote_volume": 150_000.0,
                "taker_buy_quote": 82_000.0,
                "is_closed": True,
            }
        )
    tf15 = analyze_timeframe(k15, "15m")
    tf1h = analyze_timeframe(k15, "1h")
    macro_base = analyze_silent_macro(k15, k15[:35], current_price=float(k15[-1]["close"]))
    traps = evaluate_derivatives_traps(float(k15[-1]["close"]), float(k15[-1]["close"]), -0.01, 1_800_000_000_000)

    v_whale = generate_master_verdict(
        "SOLUSDT",
        tf15,
        tf1h,
        {**macro_base, "rs_regime": "ALPHA_LEADER", "rs_zscore": 1.8},
        traps,
        {
            "trapped_oi_regime": "TRAPPED_SHORTS_UNDERWATER",
            "spot_perp_regime": "SPOT_ACCUMULATION_BULL",
            "smart_money_bias": "WHALES_LONG_VS_CROWD",
        },
        -0.015,
        tick_size=0.01,
    )
    v_fomo_trap = generate_master_verdict(
        "SOLUSDT",
        tf15,
        tf1h,
        {**macro_base, "rs_regime": "WEAK_LAGGARD", "rs_zscore": -1.6},
        traps,
        {
            "trapped_oi_regime": "TRAPPED_LONGS_UNDERWATER",
            "spot_perp_regime": "PERP_FOMO_BULL_TRAP",
            "smart_money_bias": "BALANCED",
        },
        0.02,
        tick_size=0.01,
    )
    assert v_whale["play_a"]["prediction"]["win_prob_pct"] >= v_fomo_trap["play_a"]["prediction"]["win_prob_pct"] + 8.0

    # 2) SignalPredictor blocks registering a 15m LONG if live 5m Micro-Oracle detects active Upthrust + Bear CVD Exhaustion!
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"TRAPCOINUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = eng
    eng.micro_cache["TRAPCOINUSDT"] = (
        time.time(),
        {"upthrust_trap_short": True, "bear_cvd_exhaustion": True},
    )
    wf_good = {"posterior_win_prob": 0.66, "sample_trades": 12, "profit_factor": 1.90, "wins": 8, "losses": 4, "win_rate_pct": 66.7}
    pred._maybe_register_signal_from_verdict(
        symbol="TRAPCOINUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=10.05,
        price_precision=3,
        verdict_pkg={
            "long_score": 78,
            "short_score": 28,
            "play_a": {
                "valid": True,
                "side": "LONG",
                "entry_price": 10.00,
                "entry_zone": [9.95, 10.02],
                "stop_loss": 9.88,
                "tp1": 10.22,
                "tp2": 10.35,
                "prediction": {"grade": "A+", "win_prob_pct": 73.0, "heuristic_win_prob_pct": 73.0, "expected_r": 0.80, "walk_forward": wf_good},
                "checklist": {"passed": 6, "tier": "READY"},
                "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
            },
        },
        tf_pkg={"summary": {"atr14": 0.11, "rsi14": 55.0, "trend": "UPTREND"}, "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 2, "mid": 10.00}]}},
        funding_pct=0.0,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("TRAPCOINUSDT", "15m") is None
