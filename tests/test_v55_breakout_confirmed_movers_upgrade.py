"""
Regression & Precision Suite for PerpPulse v5.5 Breakout-Confirmed Pure Futures Upgrade:
1. Eliminates the 4W-50L (-42.39R) Flat Pre-Coil Limit-Trap Bleed:
   - Dormant flat Pre-Pump / Pre-Coil setups sitting passively mid-range are excluded from `pure_only=True`.
   - Active breakout-pressing / Spring-reclaim coils emit `order_kind == "STOP_TRIGGER"` with `entry_price > last_price`
     (LONG) / `entry_price < last_price` (SHORT).
   - Wrong-way breakdowns on `STOP_TRIGGER` expire UNFILLED (`EXPIRED`, 0.00R loss instead of -1.05R!), filling ONLY
     when price breaks through `entry_price` in the trade direction.
2. Expands Pure Confirmed Mover Coverage:
   - Unlocks $2M+ liquid mid-cap & major confirmed movers (`78-84` early breakout winners) up to 24 setups per side
     (up from 8/side at $5M+) while vetoing <$2M micro-cap noise and >=2.65% 5m late climax spikes.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine
from tests.test_v54_pure_futures_next_long_short import _build_64_smooth_5m_trend_klines


def test_v55_dormant_flat_precoil_blocked_while_active_breakout_trigger_uses_stop_entry() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"DORMANTCOILUSDT", "TRIGGERCOILUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()

    # 1) Dormant flat pre-pump coil sitting mid-range (k_chg_5m_cur = -0.05%, not pressing highs, no spring) -> EXCLUDED in pure_only!
    client.symbols_meta["DORMANTCOILUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["DORMANTCOILUSDT"] = {
        "symbol": "DORMANTCOILUSDT",
        "last_price": 1.440,
        "high_24h": 1.500,
        "low_24h": 1.400,
        "vwap_24h": 1.432,
        "change_5m_pct": -0.04,
        "change_15m_pct": 0.25,
        "change_24h_pct": 1.2,
        "quote_volume_24h": 12_000_000.0,
        "open_interest_usdt": 4_000_000.0,
        "vol_pace_5m_mult": 1.10,
        "funding_rate_pct": -0.022,
        "oi_delta_15m_pct": 1.20,
        "oi_delta_1h_pct": 2.40,
    }
    eng.micro_cache["DORMANTCOILUSDT"] = (
        now_s,
        {
            "atr_5m": 0.012,
            "rsi_5m": 52.0,
            "ema9": 1.438,
            "ema21": 1.434,
            "ema_bull_stack": True,
            "k_chg_5m_cur": -0.04,
            "k_chg_15m": 0.25,
            "taker_buy_pct": 54.5,
            "sustained_buy_pct_6": 54.8,
            "rvol_5m": 1.10,
            "compression_ratio": 0.68,
            "higher_lows_3": True,
            "coil_pressing_high": False,
            "spring_reclaim_long": False,
            "lo_6": 1.425,
            "hi_6": 1.452,
        },
    )

    # 2) Active breakout-pressing coil (coil_pressing_high=True, k_chg_5m_cur=+0.32%, 1.55x vol, 56.5% buyers) -> ACCEPTED as STOP_TRIGGER!
    client.symbols_meta["TRIGGERCOILUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["TRIGGERCOILUSDT"] = {
        "symbol": "TRIGGERCOILUSDT",
        "last_price": 1.448,
        "high_24h": 1.500,
        "low_24h": 1.400,
        "vwap_24h": 1.432,
        "change_5m_pct": 0.32,
        "change_15m_pct": 0.55,
        "change_24h_pct": 1.8,
        "quote_volume_24h": 14_000_000.0,
        "open_interest_usdt": 4_500_000.0,
        "vol_pace_5m_mult": 1.55,
        "funding_rate_pct": -0.024,
        "oi_delta_15m_pct": 1.40,
        "oi_delta_1h_pct": 2.80,
    }
    eng.micro_cache["TRIGGERCOILUSDT"] = (
        now_s,
        {
            "atr_5m": 0.012,
            "rsi_5m": 56.0,
            "ema9": 1.444,
            "ema21": 1.438,
            "ema_bull_stack": True,
            "k_chg_5m_cur": 0.32,
            "k_chg_15m": 0.55,
            "taker_buy_pct": 56.5,
            "sustained_buy_pct_6": 56.8,
            "rvol_5m": 1.55,
            "compression_ratio": 0.65,
            "higher_lows_3": True,
            "coil_pressing_high": True,
            "spring_reclaim_long": False,
            "lo_6": 1.432,
            "hi_6": 1.450,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    syms_out = [r["symbol"] for r in snap["going_long"]]
    assert "DORMANTCOILUSDT" not in syms_out
    assert syms_out == ["TRIGGERCOILUSDT"]
    trig_row = snap["going_long"][0]
    assert trig_row["order_kind"] == "STOP_TRIGGER"
    assert trig_row["entry_price"] > trig_row["last_price"]


def test_v55_stop_trigger_wrong_way_dump_expires_unfilled_zero_loss() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    movers = MarketDirectionalMoverEngine(client, radar)
    base_ms = 9_000_000

    # 1) Wrong-way coil breakdown: live price at 1.000, trigger entry above at 1.008, SL at 0.985 -> dumps straight to 0.975!
    movers.tracked_outcomes["MOV_STOP_WRONG"] = {
        "id": "MOV_STOP_WRONG",
        "engine_version": "5.5",
        "order_kind": "STOP_TRIGGER",
        "symbol": "OPUSDT",
        "direction": "LONG",
        "setup_type": "PRE_PUMP_ACCUMULATION_LONG",
        "status": "ARMED",
        "entry_price": 1.008,
        "stop_loss": 0.985,
        "tp1": 1.039,
        "tp2": 1.068,
        "created_ms": base_ms,
    }
    radar.market_state["OPUSDT"] = {"last_price": 0.975}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 30_000)
    # Must expire UNFILLED (0.00R loss!) instead of filling a passive limit into -1.05R STOPPED!
    assert movers.tracked_outcomes["MOV_STOP_WRONG"]["status"] == "EXPIRED"
    assert movers.tracked_outcomes["MOV_STOP_WRONG"].get("realized_r") is None

    # 2) Confirmed breakout: breaks UP through 1.008 -> fills IN_TRADE -> runs to TP2 (1.070) -> TP2_WON!
    movers.tracked_outcomes["MOV_STOP_RIGHT"] = {
        "id": "MOV_STOP_RIGHT",
        "engine_version": "5.5",
        "order_kind": "STOP_TRIGGER",
        "symbol": "NEARUSDT",
        "direction": "LONG",
        "setup_type": "PRE_BREAKOUT_COIL_LONG",
        "status": "ARMED",
        "entry_price": 1.008,
        "stop_loss": 0.985,
        "tp1": 1.039,
        "tp2": 1.068,
        "created_ms": base_ms,
    }
    radar.market_state["NEARUSDT"] = {"last_price": 1.012}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 20_000)
    assert movers.tracked_outcomes["MOV_STOP_RIGHT"]["status"] == "IN_TRADE"

    radar.market_state["NEARUSDT"] = {"last_price": 1.072}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 50_000)
    assert movers.tracked_outcomes["MOV_STOP_RIGHT"]["status"] == "TP2_WON"
    assert float(movers.tracked_outcomes["MOV_STOP_RIGHT"]["realized_r"]) >= 1.85


def test_v55_expanded_2m_pure_coverage_shows_more_confirmed_coins_above_8_cap() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    syms = {f"CONF{i}USDT" for i in range(14)}
    radar.set_valid_symbols(syms)
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()
    kl = _build_64_smooth_5m_trend_klines(50.0, 0.0020)
    px = float(kl[-1]["close"])

    # Seed 14 clean $2.6M-$18M confirmed trend/breakout coins (previously capped at 8 and blocked <$5M!)
    for i in range(14):
        sym = f"CONF{i}USDT"
        client.symbols_meta[sym] = {"pricePrecision": 3, "tickSize": 0.001}
        eng._update_micro_from_klines(sym, kl, now_s=now_s)
        radar.market_state[sym] = {
            "symbol": sym,
            "last_price": px,
            "high_24h": px * 1.005,
            "low_24h": 48.5,
            "vwap_24h": 51.2,
            "change_5m_pct": 0.35,
            "change_15m_pct": 0.85,
            "change_24h_pct": 6.5,
            "quote_volume_24h": 2_600_000.0 + i * 1_100_000.0,
            "open_interest_usdt": 1_100_000.0 + i * 300_000.0,
            "oi_delta_15m_pct": 0.90,
            "oi_delta_1h_pct": 1.80,
            "vol_pace_5m_mult": 1.45,
            "funding_rate_pct": -0.008,
        }

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert len(snap["going_long"]) == 14
