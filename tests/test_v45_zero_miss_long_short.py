"""
Regression suite for PerpPulse v4.5 Zero-Miss Long & Short Precision Upgrade:
1. Closes below-VWAP bottom-breakout LONG (-4.2% 24h) and above-VWAP top-crash SHORT (+5.5% 24h) dead zones.
2. Vetoes suicide counter-squeeze SHORTs (-0.14% funding rocket) and blow-off top LONGs (+68% 24h, RSI 82, +0.095% fund).
3. Detects `🐋 MAJOR PRE-PUMP → LONG` OI-loading coils on Liquid Majors (`evaluate_liquid_major_mover`).
4. Eliminates Top-20 backend truncation (all 32+ qualifying coins returned) & enforces >= 0.68% noise-safe stops.
5. Unlocks sub-$5M squeezing altcoins on `get_squeeze_page_snapshot(min_vol_override=0.0)`.
"""
from __future__ import annotations

import time

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    evaluate_directional_mover,
    evaluate_liquid_major_mover,
)


def test_v45_closes_below_vwap_long_and_above_vwap_short_dead_zones() -> None:
    # 1) Coin down -4.2% 24h (still slightly below 24h VWAP, pos24=38%) fires a +2.1% 5m breakout on 2.6x vol & 62% buyers
    below_vwap_long = {
        "symbol": "DYMUSDT",
        "last_price": 1.380,
        "high_24h": 1.480,
        "low_24h": 1.320,
        "vwap_24h": 1.405,  # Price is below 24h VWAP from earlier red hours!
        "change_1m_pct": 0.55,
        "change_5m_pct": 2.10,
        "change_15m_pct": 1.85,
        "change_24h_pct": -4.2,
        "quote_volume_24h": 6_500_000.0,
        "vol_pace_5m_mult": 2.6,
        "funding_rate_pct": -0.012,
    }
    res_l = evaluate_directional_mover(
        below_vwap_long,
        micro={"rvol_5m": 2.7, "taker_buy_pct": 62.0, "breakout_up_12": True, "rsi_5m": 59.0},
    )
    assert res_l["direction"] == "LONG"
    assert res_l["score"] >= 76

    # 2) Coin up +5.5% 24h (still slightly above 24h VWAP, off_hi=-2.4%) crashes -2.2% in 5m on 2.5x dump vol & 63% sellers
    above_vwap_short = {
        "symbol": "CRACKUSDT",
        "last_price": 2.440,
        "high_24h": 2.500,
        "low_24h": 2.260,
        "vwap_24h": 2.410,  # Still slightly above 24h VWAP!
        "change_1m_pct": -0.50,
        "change_5m_pct": -2.20,
        "change_15m_pct": -1.90,
        "change_24h_pct": 5.5,
        "quote_volume_24h": 9_000_000.0,
        "vol_pace_5m_mult": 2.5,
        "funding_rate_pct": 0.022,
    }
    res_s = evaluate_directional_mover(
        above_vwap_short,
        micro={"rvol_5m": 2.6, "taker_buy_pct": 37.0, "breakout_down_12": True, "rsi_5m": 41.0},
    )
    assert res_s["direction"] == "SHORT"
    assert res_s["score"] >= 76


def test_v45_vetoes_counter_squeeze_shorts_and_blowoff_top_longs() -> None:
    # Extreme -0.14% negative funding short-squeeze rocket dipping -0.70% must NOT flash SHORT!
    sqz_rocket = {
        "symbol": "ROCKETUSDT",
        "last_price": 0.94,
        "high_24h": 0.97,
        "low_24h": 0.78,
        "vwap_24h": 0.95,
        "change_5m_pct": -0.75,
        "change_15m_pct": -0.65,
        "change_24h_pct": 16.0,
        "quote_volume_24h": 25_000_000.0,
        "vol_pace_5m_mult": 1.9,
        "funding_rate_pct": -0.14,
        "squeeze_intel": {"phase": "FIRING_SHORT_SQUEEZE"},
    }
    res_sqz = evaluate_directional_mover(sqz_rocket, micro={"taker_buy_pct": 43.0, "rsi_5m": 58.0})
    assert res_sqz["direction"] != "SHORT"

    # Blow-off top (+68% 24h, RSI 82, +0.095% crowded funding) must NOT flash fresh LONG!
    blowoff = {
        "symbol": "BLOWOFFUSDT",
        "last_price": 1.68,
        "high_24h": 1.70,
        "low_24h": 1.00,
        "vwap_24h": 1.42,
        "change_5m_pct": 1.40,
        "change_15m_pct": 2.80,
        "change_24h_pct": 68.0,
        "quote_volume_24h": 40_000_000.0,
        "vol_pace_5m_mult": 2.2,
        "funding_rate_pct": 0.095,
    }
    res_top = evaluate_directional_mover(blowoff, micro={"taker_buy_pct": 58.0, "rsi_5m": 82.0})
    assert res_top["direction"] != "LONG"


def test_v45_liquid_major_prepump_no_top20_truncation_safe_stops_and_sub5m_squeezes() -> None:
    # 1) Liquid Major ($150M vol) quiet pre-pump OI loading + tight coil + buyer absorption
    maj_pre = {
        "symbol": "ENAUSDT",
        "last_price": 0.4220,
        "high_24h": 0.4350,
        "low_24h": 0.4050,
        "vwap_24h": 0.4190,
        "quote_volume_24h": 150_000_000.0,
        "change_5m_pct": 0.18,
        "change_15m_pct": 0.30,
        "change_24h_pct": 1.4,
        "vol_pace_5m_mult": 1.35,
        "funding_rate_pct": -0.015,
        "oi_delta_15m_pct": 1.10,
        "oi_delta_1h_pct": 2.30,
    }
    maj_res = evaluate_liquid_major_mover(
        maj_pre,
        micro={
            "k_chg_5m_cur": 0.18,
            "k_chg_15m": 0.30,
            "compression_ratio": 0.68,
            "taker_buy_pct": 54.8,
            "sustained_buy_pct_6": 55.6,
            "ema_bull_stack": True,
            "higher_lows_3": True,
            "rsi_5m": 54.0,
        },
        min_vol_usdt=30_000_000.0,
    )
    assert maj_res["direction"] == "LONG"
    assert maj_res["is_pre_pump"] is True
    assert maj_res["setup_type"] == "MAJOR_PRE_PUMP_LONG"
    assert maj_res["score"] >= 78

    # 2) 32 qualifying LONG coins must ALL be returned (no Top-20 truncation!) with noise-safe >= 0.68% stop floors
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    syms = {f"LONG{i}USDT" for i in range(32)} | {"SMALLSQZUSDT"}
    radar.set_valid_symbols(syms)
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()

    for i in range(32):
        s = f"LONG{i}USDT"
        client.symbols_meta[s] = {"pricePrecision": 4}
        radar.market_state[s] = {
            "symbol": s,
            "last_price": 10.0,
            "high_24h": 10.2,
            "low_24h": 9.4,
            "vwap_24h": 9.8,
            "change_1m_pct": 0.50,
            "change_5m_pct": 1.60,
            "change_15m_pct": 2.10,
            "change_24h_pct": 6.5,
            "quote_volume_24h": 3_000_000.0 + i * 500_000.0,
            "vol_pace_5m_mult": 2.4,
            "funding_rate_pct": -0.01,
        }
        eng.micro_cache[s] = (
            now_s,
            {
                "atr_5m": 0.02,  # Very low 0.20% ATR -> must still enforce >= 0.68% stop floor!
                "ema9": 9.97,
                "rsi_5m": 62.0,
                "rvol_5m": 2.5,
                "taker_buy_pct": 58.0,
                "breakout_up_12": True,
                "ema_bull_stack": True,
                "trades_recent_3": 150,
            },
        )

    snap = eng.get_session_snapshot(min_vol_usdt=0.0)
    assert len(snap["going_long"]) == 32
    for row in snap["going_long"]:
        sl_pct = abs(row["entry_price"] - row["stop_loss"]) / row["entry_price"] * 100.0
        assert sl_pct >= 0.66

    # 3) Sub-$5M squeezing altcoin ($2.4M vol, -0.22% funding, +1.9% 15m) appears on Squeezes when min_vol_override=0.0
    radar.market_state["SMALLSQZUSDT"] = {
        "symbol": "SMALLSQZUSDT",
        "last_price": 0.55,
        "high_24h": 0.56,
        "low_24h": 0.48,
        "vwap_24h": 0.51,
        "change_5m_pct": 0.85,
        "change_15m_pct": 1.95,
        "change_24h_pct": 12.0,
        "quote_volume_24h": 2_400_000.0,
        "funding_rate_pct": -0.22,
        "basis_pct": -0.35,
        "short_liq_15m_usd": 9_500.0,
        "rsi_15m": 65.0,
    }
    sqz_snap = radar.get_squeeze_page_snapshot(min_vol_override=0.0)
    assert any(r["symbol"] == "SMALLSQZUSDT" for r in sqz_snap["going_long"])
