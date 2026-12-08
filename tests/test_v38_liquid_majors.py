"""
Unit tests for v3.8 Dedicated Liquid Majors Tab (`evaluate_liquid_major_mover` & `get_majors_session_snapshot`).
Ensures high-liquidity coins like ENAUSDT are detected on steady institutional grinds and mid-range reversals
without being crowded out by thin < $30M micro-caps.
"""
from __future__ import annotations

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_liquid_major_mover


def test_v38_liquid_major_catches_ena_steady_grind_and_blocks_thin_microcap():
    # ENAUSDT: $180M 24h volume, steady institutional grind (+1.15% in 15m, +0.30% in 5m, > VWAP, 54% buyers)
    ena_state = {
        "last_price": 0.4250,
        "high_24h": 0.4350,
        "low_24h": 0.4000,
        "vwap_24h": 0.4150,
        "quote_volume_24h": 180_000_000.0,
        "change_5m_pct": 0.30,
        "change_15m_pct": 1.15,
        "change_24h_pct": 3.2,
        "vol_pace_5m_mult": 1.25,
        "funding_rate_pct": 0.005,
        "oi_delta_1h_pct": 1.2,
    }
    ena_micro = {
        "k_chg_5m_cur": 0.30,
        "k_chg_5m_impulse": 0.35,
        "k_chg_15m": 1.15,
        "rvol_5m": 1.28,
        "taker_buy_pct": 54.5,
        "impulse_taker_buy_pct": 56.0,
        "ema_bull_stack": True,
        "ema_bear_stack": False,
        "rsi_5m": 61.0,
        "compression_ratio": 0.90,
        "breakout_up_12": False,
        "breakout_down_12": False,
    }
    res_ena = evaluate_liquid_major_mover(ena_state, micro=ena_micro, min_vol_usdt=30_000_000.0)
    assert res_ena["direction"] == "LONG"
    assert res_ena["setup_type"] == "WHALE_GRIND_LONG"
    assert res_ena["score"] >= 68

    # Thin $4M micro-cap must be excluded from Liquid Majors
    micro_state = {**ena_state, "quote_volume_24h": 4_000_000.0}
    res_micro = evaluate_liquid_major_mover(micro_state, micro=ena_micro, min_vol_usdt=30_000_000.0)
    assert res_micro["direction"] == "NEUTRAL"


def test_v38_liquid_major_closes_midrange_reversal_deadzone_and_snapshot_isolation():
    # ENAUSDT reversing cleanly at -2.5% 24h (inside the old -6%..+2.2% dead zone!)
    ena_rev_state = {
        "last_price": 0.4120,
        "high_24h": 0.4350,
        "low_24h": 0.4020,
        "vwap_24h": 0.4180,
        "quote_volume_24h": 210_000_000.0,
        "change_5m_pct": 0.42,
        "change_15m_pct": 0.38,
        "change_24h_pct": -2.5,
        "vol_pace_5m_mult": 1.45,
        "funding_rate_pct": -0.008,
    }
    ena_rev_micro = {
        "k_chg_5m_cur": 0.42,
        "k_chg_5m_impulse": 0.42,
        "k_chg_15m": 0.38,
        "rvol_5m": 1.50,
        "taker_buy_pct": 55.2,
        "impulse_taker_buy_pct": 56.5,
        "rsi_5m": 49.0,
        "atr_5m": 0.0025,
    }
    rev = evaluate_liquid_major_mover(ena_rev_state, micro=ena_rev_micro, min_vol_usdt=30_000_000.0)
    assert rev["direction"] == "LONG"
    assert rev["setup_type"] == "MAJOR_REVERSAL_LONG"

    client = BinanceFuturesClient()
    client.symbols_meta["ENAUSDT"] = {"pricePrecision": 4}
    client.symbols_meta["TINYUSDT"] = {"pricePrecision": 4}
    radar = MarketRadar(client)
    radar.market_state["ENAUSDT"] = ena_rev_state
    radar.market_state["TINYUSDT"] = {**ena_rev_state, "quote_volume_24h": 2_500_000.0}

    engine = MarketDirectionalMoverEngine(client, radar)
    import time
    engine.micro_cache["ENAUSDT"] = (time.time(), ena_rev_micro)
    engine.micro_cache["TINYUSDT"] = (time.time(), ena_rev_micro)

    snap = engine.get_majors_session_snapshot(min_vol_usdt=30_000_000.0)
    syms = [r["symbol"] for r in snap["rows"]]
    assert "ENAUSDT" in syms
    assert "TINYUSDT" not in syms
