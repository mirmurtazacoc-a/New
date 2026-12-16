"""
Regression & Precision Suite for PerpPulse v5.1 De-Noised Continuous Trend & Signal Persistence Engine:
1. Detects smooth multi-candle institutional trends (`🌊 CONTINUOUS LONG` & `🌊 CONTINUOUS SHORT`) via
   Kaufman Directional Efficiency Ratio (`er_12`, `er_6`) + 8-bar EMA21 spine adherence (`bars_above_e21_8`).
2. Vetoes sawtooth green/red whipsaw chop & uncompressed baseline-funding fake coils.
3. Enforces >= 74 entry conviction, smooth hold hysteresis down to 70, and 12-minute opposite-side anti-flip lock.
"""
from __future__ import annotations

from collections import deque
import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    evaluate_directional_mover,
)


def _build_smooth_trend_klines(direction: str = "LONG", n: int = 36) -> List[Dict[str, Any]]:
    klines: List[Dict[str, Any]] = []
    px = 100.0
    step_pct = 0.0022 if direction == "LONG" else -0.0022
    for i in range(n):
        o = px
        # Occasional tiny pause bar every 5th candle, otherwise steady smooth trend progression
        delta = (step_pct * 0.15) if (i % 5 == 2) else step_pct
        c = o * (1.0 + delta)
        hi = max(o, c) * 1.0008
        lo = min(o, c) * 0.9992
        qvol = 250_000.0
        tb_q = qvol * (0.56 if direction == "LONG" else 0.43)
        klines.append(
            {
                "open_time": 1_750_000_000_000 + i * 300_000,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": round(qvol / c, 3),
                "quote_volume": qvol,
                "taker_buy_quote": tb_q,
                "trades": 320,
                "is_closed": i < (n - 1),
            }
        )
        px = c
    return klines


def _build_sawtooth_chop_klines(n: int = 36) -> List[Dict[str, Any]]:
    klines: List[Dict[str, Any]] = []
    px = 50.0
    for i in range(n):
        o = px
        # Alternating +0.65% / -0.64% green-red-green-red sawtooth chop ending on a +0.68% green bar!
        is_up = (i % 2 == 1) or (i == n - 1)
        if i == n - 2:
            is_up = False
        c = o * (1.0068 if is_up else 0.9933)
        hi = max(o, c) * 1.0025
        lo = min(o, c) * 0.9975
        qvol = 180_000.0
        klines.append(
            {
                "open_time": 1_750_000_000_000 + i * 300_000,
                "open": round(o, 5),
                "high": round(hi, 5),
                "low": round(lo, 5),
                "close": round(c, 5),
                "volume": round(qvol / c, 3),
                "quote_volume": qvol,
                "taker_buy_quote": qvol * (0.54 if is_up else 0.46),
                "trades": 210,
                "is_closed": i < (n - 1),
            }
        )
        px = c
    return klines


def test_v51_continuous_multi_candle_long_and_short_trends_detected() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)

    # 1) Smooth Continuous LONG Trend (no violent 2.5x volume spike, no <0.75 coil — pure smooth staircase!)
    kl_long = _build_smooth_trend_klines("LONG", 36)
    eng._update_micro_from_klines("TRENDLONGUSDT", kl_long)
    mc_l = eng.micro_cache["TRENDLONGUSDT"][1]
    assert mc_l["er_12"] >= 0.55
    assert mc_l["bars_above_e21_8"] >= 7

    px_l = float(kl_long[-1]["close"])
    st_l = {
        "symbol": "TRENDLONGUSDT",
        "last_price": px_l,
        "high_24h": px_l * 1.002,
        "low_24h": 98.5,
        "vwap_24h": 102.0,
        "change_1m_pct": 0.08,
        "change_5m_pct": mc_l["k_chg_5m_cur"],
        "change_15m_pct": mc_l["k_chg_15m"],
        "change_24h_pct": 6.4,
        "quote_volume_24h": 28_000_000.0,
        "vol_pace_5m_mult": 1.12,
        "funding_rate_pct": 0.005,
        "oi_delta_1h_pct": 1.4,
    }
    res_l = evaluate_directional_mover(st_l, micro=mc_l)
    assert res_l["direction"] == "LONG"
    assert res_l["stage"] == "CONTINUOUS_TREND"
    assert res_l["setup_type"] == "CONTINUOUS_TREND_LONG"
    assert res_l["score"] >= 82
    assert "Bars > EMA21" in res_l["continuity_badge"]

    # 2) Smooth Continuous SHORT Trend
    kl_short = _build_smooth_trend_klines("SHORT", 36)
    eng._update_micro_from_klines("TRENDSHORTUSDT", kl_short)
    mc_s = eng.micro_cache["TRENDSHORTUSDT"][1]
    assert mc_s["er_12"] >= 0.55
    assert mc_s["bars_below_e21_8"] >= 7

    px_s = float(kl_short[-1]["close"])
    st_s = {
        "symbol": "TRENDSHORTUSDT",
        "last_price": px_s,
        "high_24h": 101.2,
        "low_24h": px_s * 0.998,
        "vwap_24h": 98.0,
        "change_1m_pct": -0.08,
        "change_5m_pct": mc_s["k_chg_5m_cur"],
        "change_15m_pct": mc_s["k_chg_15m"],
        "change_24h_pct": -6.2,
        "quote_volume_24h": 24_000_000.0,
        "vol_pace_5m_mult": 1.15,
        "funding_rate_pct": 0.016,
        "oi_delta_1h_pct": 1.1,
    }
    res_s = evaluate_directional_mover(st_s, micro=mc_s)
    assert res_s["direction"] == "SHORT"
    assert res_s["stage"] == "CONTINUOUS_TREND"
    assert res_s["setup_type"] == "CONTINUOUS_TREND_SHORT"
    assert res_s["score"] >= 82
    assert "Bars < EMA21" in res_s["continuity_badge"]


def test_v51_sawtooth_chop_and_uncompressed_funding_fake_coils_eliminated() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)

    # 1) Sawtooth green/red alternating chop ending on a +0.68% green bar MUST return NEUTRAL!
    kl_chop = _build_sawtooth_chop_klines(36)
    eng._update_micro_from_klines("CHOPNOISEUSDT", kl_chop)
    mc_c = eng.micro_cache["CHOPNOISEUSDT"][1]
    assert mc_c["er_12"] < 0.20
    assert mc_c["chop_alternations_6"] >= 4

    px_c = float(kl_chop[-1]["close"])
    st_chop = {
        "symbol": "CHOPNOISEUSDT",
        "last_price": px_c,
        "high_24h": px_c * 1.015,
        "low_24h": px_c * 0.965,
        "vwap_24h": px_c * 0.995,
        "change_1m_pct": 0.45,
        "change_5m_pct": 0.68,
        "change_15m_pct": 0.62,
        "change_24h_pct": 2.4,
        "quote_volume_24h": 15_000_000.0,
        "vol_pace_5m_mult": 1.5,
        "funding_rate_pct": 0.005,
    }
    res_chop = evaluate_directional_mover(st_chop, micro=mc_c)
    assert res_chop["direction"] == "NEUTRAL"

    # 2) Uncompressed flat coin with -0.018% funding and 50.2% buyers MUST NOT trigger a fake #2 COILING LONG!
    fake_coil_st = {
        "symbol": "DEADCOILUSDT",
        "last_price": 1.08,
        "high_24h": 1.10,
        "low_24h": 1.00,
        "vwap_24h": 1.05,
        "change_5m_pct": 0.02,
        "change_15m_pct": 0.05,
        "change_24h_pct": 3.0,
        "quote_volume_24h": 8_000_000.0,
        "vol_pace_5m_mult": 1.0,
        "funding_rate_pct": -0.018,
    }
    res_fake = evaluate_directional_mover(
        fake_coil_st,
        micro={"compression_ratio": 0.96, "taker_buy_pct": 50.2, "sustained_buy_pct_6": 50.1, "ema_bull_stack": False, "rsi_5m": 52.0},
    )
    assert res_fake["direction"] == "NEUTRAL"


def test_v51_hysteresis_persistence_holds_active_trend_and_blocks_opposite_flip_flop() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()

    kl_long = _build_smooth_trend_klines("LONG", 36)
    eng.kline_5m_buffers["STEADYUSDT"] = deque(kl_long, maxlen=192)
    eng._update_micro_from_klines("STEADYUSDT", kl_long, now_s=now_s)
    mc_l = eng.micro_cache["STEADYUSDT"][1]
    px_l = float(kl_long[-1]["close"])

    radar.market_state["STEADYUSDT"] = {
        "symbol": "STEADYUSDT",
        "last_price": px_l,
        "high_24h": px_l * 1.002,
        "low_24h": 98.5,
        "vwap_24h": 102.0,
        "change_5m_pct": mc_l["k_chg_5m_cur"],
        "change_15m_pct": mc_l["k_chg_15m"],
        "change_24h_pct": 6.4,
        "quote_volume_24h": 35_000_000.0,
        "vol_pace_5m_mult": 1.2,
        "funding_rate_pct": 0.005,
        "oi_delta_1h_pct": 1.5,
    }
    snap1 = eng.get_session_snapshot(min_vol_usdt=0.0)
    assert any(r["symbol"] == "STEADYUSDT" and r["stage"] == "CONTINUOUS_TREND" for r in snap1["going_long"])
    assert snap1["summary"]["continuous_trend_count"] >= 1

    # Simulate temporary minor cooling (raw score ~71-73) -> hysteresis holds it on the board smoothly (scans_held == 2)!
    eng._snap_cache = (0.0, -1.0, {})
    eng.micro_cache["STEADYUSDT"] = (
        now_s + 5.0,
        {
            "atr_5m": 0.3,
            "ema9": px_l * 0.999,
            "ema21": px_l * 0.997,
            "compression_ratio": 0.72,
            "taker_buy_pct": 53.0,
            "sustained_buy_pct_6": 53.0,
            "ema_bull_stack": True,
            "rsi_5m": 58.0,
        },
    )
    snap2 = eng.get_session_snapshot(min_vol_usdt=0.0)
    held_rows = [r for r in snap2["going_long"] if r["symbol"] == "STEADYUSDT"]
    assert len(held_rows) == 1
    assert held_rows[0]["scans_held"] == 2

    # Simulate sudden noisy sub-86 opposite SHORT blip 30s later -> 12m anti-flip lock blocks flip-flopping!
    eng._snap_cache = (0.0, -1.0, {})
    radar.market_state["STEADYUSDT"].update(
        {
            "last_price": 100.8,
            "vwap_24h": 102.0,
            "change_5m_pct": -0.65,
            "change_15m_pct": -0.60,
            "change_24h_pct": -1.5,
            "vol_pace_5m_mult": 1.45,
            "oi_delta_1h_pct": 0.0,
        }
    )
    eng.micro_cache["STEADYUSDT"] = (
        now_s + 10.0,
        {
            "atr_5m": 0.3,
            "ema9": 101.0,
            "ema21": 101.3,
            "rvol_5m": 1.45,
            "taker_buy_pct": 46.5,
            "sustained_buy_pct_6": 48.0,
            "ema_bear_stack": True,
            "rsi_5m": 44.0,
        },
    )
    snap3 = eng.get_session_snapshot(min_vol_usdt=0.0)
    assert not any(r["symbol"] == "STEADYUSDT" for r in snap3["going_short"])
