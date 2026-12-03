"""
Unit Tests for Market-Wide Next-Long & Next-Short Ignition Radar (`tests/test_mover_radar.py`)
"""
from __future__ import annotations

from backend.mover_radar import evaluate_directional_mover


def test_tag_usdt_stealth_breakout_ignition_detected_with_neutral_funding():
    """Verify TAG/USDT-style mid-cap breakout ($2.8M vol, neutral funding, 5m velocity + buyer surge) flags IGNITING_NOW LONG."""
    tag_state = {
        "symbol": "TAGUSDT",
        "last_price": 0.000468,
        "high_24h": 0.000470,
        "low_24h": 0.000420,
        "vwap_24h": 0.000442,
        "change_1m_pct": 0.75,
        "change_5m_pct": 2.35,
        "change_15m_pct": 3.40,
        "change_24h_pct": 8.2,
        "quote_volume_24h": 2_800_000.0,
        "vol_pace_5m_mult": 3.1,
        "funding_rate_pct": 0.005,  # Neutral funding — missed by classic funding squeeze scanners!
    }
    micro = {
        "rvol_5m": 3.4,
        "taker_buy_pct": 63.5,
        "compression_ratio": 0.68,
        "breakout_up_12": True,
        "breakout_down_12": False,
        "ema_bull_stack": True,
        "ema_bear_stack": False,
        "rsi_5m": 67.0,
    }
    res = evaluate_directional_mover(tag_state, micro=micro, min_vol_usdt=1_500_000.0)
    assert res["direction"] == "LONG"
    assert res["stage"] == "IGNITING_NOW"
    assert res["score"] >= 80


def test_pre_breakout_stealth_coil_long_and_breakdown_short():
    coil_long = {
        "symbol": "AEROUSDT",
        "last_price": 1.185,
        "high_24h": 1.200,
        "low_24h": 1.100,
        "vwap_24h": 1.155,
        "change_1m_pct": 0.12,
        "change_5m_pct": 0.28,
        "change_15m_pct": 0.45,
        "change_24h_pct": 5.1,
        "quote_volume_24h": 18_000_000.0,
        "vol_pace_5m_mult": 1.4,
        "funding_rate_pct": -0.018,
        "oi_delta_1h_pct": 1.8,
    }
    res_l = evaluate_directional_mover(
        coil_long,
        micro={"compression_ratio": 0.64, "taker_buy_pct": 56.5, "ema_bull_stack": True, "rsi_5m": 58.0},
    )
    assert res_l["direction"] == "LONG"
    assert res_l["stage"] == "GETTING_READY"
    assert res_l["score"] >= 70

    dump_short = {
        "symbol": "WEAKUSDT",
        "last_price": 0.412,
        "high_24h": 0.460,
        "low_24h": 0.410,
        "vwap_24h": 0.438,
        "change_1m_pct": -0.62,
        "change_5m_pct": -1.85,
        "change_15m_pct": -2.90,
        "change_24h_pct": -7.4,
        "quote_volume_24h": 12_000_000.0,
        "vol_pace_5m_mult": 2.6,
        "funding_rate_pct": 0.025,
    }
    res_s = evaluate_directional_mover(
        dump_short,
        micro={"rvol_5m": 2.8, "taker_buy_pct": 37.0, "breakout_down_12": True, "ema_bear_stack": True, "rsi_5m": 34.0},
    )
    assert res_s["direction"] == "SHORT"
    assert res_s["stage"] == "IGNITING_NOW"
    assert res_s["score"] >= 80


def test_idol_usdt_multi_wave_leader_above_28pct_24h_and_bull_flag_caught():
    """Verify IDOL/USDT (+29.1% 24h, $52M vol, -4.7% flag pullback, +2.79% 5m impulse bar) is caught Going LONG!"""
    idol_state = {
        "symbol": "IDOLUSDT",
        "last_price": 0.020642,
        "high_24h": 0.021660,
        "low_24h": 0.014394,
        "vwap_24h": 0.018285,
        "change_1m_pct": 0.0,
        "change_5m_pct": -0.05,  # Ring buffer quiet right after 5m bar rollover
        "change_15m_pct": 3.10,
        "change_24h_pct": 29.12,
        "quote_volume_24h": 52_490_465.0,
        "vol_pace_5m_mult": 1.8,
        "funding_rate_pct": 0.005,
    }
    idol_micro = {
        "rvol_5m": 2.1,
        "k_chg_5m_cur": -0.05,
        "k_chg_5m_impulse": 2.79,  # Just-closed +2.79% 5m breakout bar!
        "k_chg_15m": 3.25,
        "taker_buy_pct": 51.2,
        "impulse_taker_buy_pct": 56.4,
        "compression_ratio": 0.78,
        "breakout_up_12": False,
        "ema_bull_stack": True,
        "rsi_5m": 66.0,
    }
    res = evaluate_directional_mover(idol_state, micro=idol_micro, min_vol_usdt=1_500_000.0)
    assert res["direction"] == "LONG"
    assert res["stage"] in ("IGNITING_NOW", "GETTING_READY")
    assert res["score"] >= 75


def test_mid_range_trend_pullback_continuation_long_caught():
    """Verify healthy uptrend pullback into 42% of 24h range (formerly dead zone) flags TREND_PULLBACK_LONG."""
    dip_state = {
        "symbol": "SUIUSDT",
        "last_price": 3.42,
        "high_24h": 3.56,
        "low_24h": 3.22,
        "vwap_24h": 3.39,
        "change_1m_pct": 0.15,
        "change_5m_pct": 0.42,
        "change_15m_pct": 0.10,
        "change_24h_pct": 6.8,
        "quote_volume_24h": 95_000_000.0,
        "vol_pace_5m_mult": 1.3,
        "funding_rate_pct": 0.004,
    }
    res = evaluate_directional_mover(
        dip_state,
        micro={"taker_buy_pct": 54.5, "ema_bull_stack": True, "rsi_5m": 51.0, "compression_ratio": 0.88},
    )
    assert res["direction"] == "LONG"
    assert res["setup_type"] == "TREND_PULLBACK_LONG"
    assert res["score"] >= 68

