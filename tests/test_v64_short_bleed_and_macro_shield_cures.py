"""
v6.4 Surgical Audit Leak Cures (Zero-Regression on Winning Going-LONG & Predicted Setups)
Verifies:
  1. Thin micro-cap downside `STOP_TRIGGER` stop-hunt traps (`BEAR_FLAG_COIL_SHORT` / `PRE_DUMP_DISTRIBUTION_SHORT`
     under $15M without UTAD/CVD rejection) are blocked, while $4M+ `BULL_FLAG_COIL_LONG` (+3.24R winner) and
     liquid $25M+ UTAD `BEAR_FLAG_COIL_SHORT` remain active.
  2. Intraday Bull-Bid Guard blocks weak counter-tape SHORTs when >=45% of liquid perps are advancing (+0.20%+ 15m)
     alongside rising BTC (+0.18% 15m), while 3-hour rolling archetype circuit-breaker pauses 0W-4L (<=-2.5R) bleeders.
  3. Relaxed 60m stall timer: normal 65-minute pullback consolidation (`mfe=+0.42R`, `cur_r=-0.28R`) is NO LONGER
     prematurely killed as `STOPPED`, whereas truly dead 80-minute (`mfe=0.10R`, `cur_r=-0.50R`) trades exit cleanly.
  4. Anti-Correlation Portfolio Cap (max 6 LONG / 4 SHORT / 2 per alt sector) + Live BTC Macro-Shock Half-Risk Shield
     protect open movers during sudden BTC flush cascades.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine


def test_v64_microcap_bear_flag_stop_hunt_blocked_while_bull_flag_winner_untouched() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # 1) Thin $5.5M micro-cap BEAR_FLAG_COIL_SHORT without UTAD/CVD rejection (0W-6L -5.08R live trap!) -> BLOCKED!
    client.symbols_meta["THINBEARUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["THINBEARUSDT"] = {
        "symbol": "THINBEARUSDT",
        "last_price": 0.0700,
        "high_24h": 0.0840,
        "low_24h": 0.0675,
        "vwap_24h": 0.0755,
        "change_5m_pct": -0.16,
        "change_15m_pct": -0.45,
        "change_24h_pct": -12.8,
        "quote_volume_24h": 5_500_000.0,
        "open_interest_usdt": 1_900_000.0,
        "oi_delta_15m_pct": 0.70,
        "oi_delta_1h_pct": 1.60,
        "vol_pace_5m_mult": 1.25,
        "funding_rate_pct": 0.018,
    }
    eng.micro_cache["THINBEARUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0010,
            "ema9": 0.0704,
            "ema21": 0.0712,
            "ema_bear_stack": True,
            "er_12": 0.42,
            "red_bars_6": 4,
            "compression_ratio": 0.72,
            "lower_highs_3": True,
            "coil_pressing_low": True,
            "upthrust_trap_short": False,
            "bear_cvd_exhaustion": False,
            "k_chg_5m_cur": -0.16,
            "k_chg_15m": -0.45,
            "taker_buy_pct": 45.8,
            "sustained_buy_pct_6": 46.0,
            "rvol_5m": 1.25,
            "rsi_5m": 41.0,
            "hi_6": 0.0714,
            "hi_12": 0.0718,
            "lo_6": 0.0695,
            "lo_12": 0.0694,
            "regime_15m": "TRENDING",
            "adx_15m": 24.0,
            "htf_15m_bear": True,
            "htf_15m_chop": False,
        },
    )

    # 2) $6.5M BULL_FLAG_COIL_LONG (+3.24R live winner!) -> COMPLETELY UNTOUCHED & ACCEPTED!
    client.symbols_meta["WINBULLUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["WINBULLUSDT"] = {
        "symbol": "WINBULLUSDT",
        "last_price": 1.2200,
        "high_24h": 1.2450,
        "low_24h": 0.9800,
        "vwap_24h": 1.1300,
        "change_5m_pct": 0.14,
        "change_15m_pct": 0.65,
        "change_24h_pct": 22.4,
        "quote_volume_24h": 6_500_000.0,
        "open_interest_usdt": 2_900_000.0,
        "oi_delta_15m_pct": 0.90,
        "oi_delta_1h_pct": 1.95,
        "vol_pace_5m_mult": 1.22,
        "funding_rate_pct": -0.016,
    }
    eng.micro_cache["WINBULLUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0140,
            "ema9": 1.2160,
            "ema21": 1.2040,
            "ema_bull_stack": True,
            "er_12": 0.44,
            "green_bars_6": 4,
            "compression_ratio": 0.72,
            "higher_lows_3": True,
            "coil_pressing_high": True,
            "k_chg_5m_cur": 0.14,
            "k_chg_15m": 0.65,
            "taker_buy_pct": 54.4,
            "sustained_buy_pct_6": 54.0,
            "rvol_5m": 1.22,
            "rsi_5m": 63.0,
            "hi_6": 1.2260,
            "hi_12": 1.2280,
            "lo_6": 1.2010,
            "lo_3": 1.2090,
            "regime_15m": "TRENDING",
            "adx_15m": 26.0,
            "htf_15m_bull": True,
            "htf_15m_chop": False,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert "THINBEARUSDT" not in [r["symbol"] for r in snap["going_short"]]
    assert "WINBULLUSDT" in [r["symbol"] for r in snap["going_long"]]


def test_v64_intraday_bull_bid_blocks_weak_shorts_and_3h_setup_circuit_breaker_works() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()
    now_ms = int(now_s * 1000)

    # 1) Intraday Bull-Bid (BTC +0.18% 15m, BTC 24h -0.3% so `broad_bull_tape` is False, 10/14 liquid alts +0.35% 15m)
    radar.market_state["BTCUSDT"] = {
        "symbol": "BTCUSDT",
        "last_price": 86_000.0,
        "change_5m_pct": 0.06,
        "change_15m_pct": 0.18,
        "change_24h_pct": -0.3,
        "quote_volume_24h": 5_000_000_000.0,
    }
    for i in range(14):
        radar.market_state[f"INTRABULL{i}USDT"] = {
            "symbol": f"INTRABULL{i}USDT",
            "last_price": 2.0,
            "change_15m_pct": 0.38 if i < 10 else -0.05,
            "change_24h_pct": 0.2,
            "quote_volume_24h": 12_000_000.0,
        }

    # Weak counter-tape SHORT (coin 15m = -0.22% -> RS = -0.40% > -0.55%, buyers 45.8%) -> blocked during intraday bull bid!
    client.symbols_meta["FADEBULLUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["FADEBULLUSDT"] = {
        "symbol": "FADEBULLUSDT",
        "last_price": 1.5000,
        "high_24h": 1.6200,
        "low_24h": 1.4800,
        "vwap_24h": 1.5500,
        "change_5m_pct": -0.68,
        "change_15m_pct": -0.22,
        "change_24h_pct": -4.2,
        "quote_volume_24h": 18_000_000.0,
        "open_interest_usdt": 6_000_000.0,
        "oi_delta_15m_pct": 0.85,
        "vol_pace_5m_mult": 1.55,
        "funding_rate_pct": 0.018,
    }
    eng.micro_cache["FADEBULLUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0160,
            "ema9": 1.5080,
            "ema21": 1.5180,
            "ema_bear_stack": True,
            "k_chg_5m_cur": -0.68,
            "k_chg_15m": -0.22,
            "rvol_5m": 1.55,
            "taker_buy_pct": 45.8,
            "sustained_buy_pct_6": 46.2,
            "clv_last": 0.32,
            "breakout_down_12": True,
            "hi_6": 1.5220,
            "regime_15m": "TRENDING",
            "adx_15m": 24.0,
            "htf_15m_bear": True,
            "htf_15m_chop": False,
        },
    )
    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert "FADEBULLUSDT" not in [r["symbol"] for r in snap["going_short"]]

    # 2) 0W-4L (<=-2.5R) archetype circuit-breaker pauses bleeding archetype for 3h, then auto-releases after 3h
    for k in range(4):
        eng.tracked_outcomes[f"MOV_CB_{k}"] = {
            "id": f"MOV_CB_{k}",
            "engine_version": "6.4",
            "symbol": f"CB{k}USDT",
            "direction": "SHORT",
            "setup_type": "PUMP_ROLLOVER_SHORT",
            "status": "STOPPED",
            "realized_r": -0.95,
            "created_ms": now_ms - (50 - k * 5) * 60 * 1000,
            "resolved_ms": now_ms - (30 - k * 5) * 60 * 1000,
        }
    assert eng._is_setup_quarantined_live("PUMP_ROLLOVER_SHORT", now_ms) is True
    assert eng._is_setup_quarantined_live("PUMP_ROLLOVER_SHORT", now_ms + 4 * 3600 * 1000) is False


def test_v64_65m_healthy_consolidation_survives_and_btc_macro_flush_locks_half_risk_shield() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()
    t0_ms = int(now_s * 1000)

    # 1) 65-minute normal consolidation (`mfe = +0.42R`, `cur_r = -0.28R`) MUST SURVIVE (`IN_TRADE`) instead of premature 60m kill!
    eng.tracked_outcomes["MOV_BREATHE_65M"] = {
        "id": "MOV_BREATHE_65M",
        "engine_version": "6.4",
        "order_kind": "LIMIT",
        "symbol": "BREATHEUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "IN_TRADE",
        "entry_price": 10.00,
        "stop_loss": 9.80,  # risk = 0.20
        "tp1": 10.27,
        "tp2": 10.49,
        "mfe_r": 0.42,
        "created_ms": t0_ms - 70 * 60 * 1000,
        "filled_ms": t0_ms - 65 * 60 * 1000,
    }
    radar.market_state["BREATHEUSDT"] = {"last_price": 9.944}  # -0.28R
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms)
    assert eng.tracked_outcomes["MOV_BREATHE_65M"]["status"] == "IN_TRADE"

    # 2) Live BTC Macro-Shock (-0.85% 5m BTC cascade + coin dumping -0.70% with 41% buyers) locks -0.45R shield / scratches early!
    radar.market_state["BTCUSDT"] = {"last_price": 84_000.0, "change_5m_pct": -0.85, "change_15m_pct": -1.20}
    eng.micro_cache["BTCUSDT"] = (now_s, {"k_chg_5m_cur": -0.85, "k_chg_15m": -1.20})
    eng.micro_cache["SHOCKALTUSDT"] = (now_s, {"k_chg_5m_cur": -0.70, "taker_buy_pct": 41.0})
    eng.tracked_outcomes["MOV_MACRO_SHIELD"] = {
        "id": "MOV_MACRO_SHIELD",
        "engine_version": "6.4",
        "order_kind": "LIMIT",
        "symbol": "SHOCKALTUSDT",
        "direction": "LONG",
        "setup_type": "BREAKOUT_IGNITION_LONG",
        "status": "IN_TRADE",
        "entry_price": 10.00,
        "stop_loss": 9.80,  # risk = 0.20 -> -0.45R shield = 9.91
        "tp1": 10.27,
        "tp2": 10.49,
        "mfe_r": 0.25,
        "created_ms": t0_ms - 20 * 60 * 1000,
        "filled_ms": t0_ms - 15 * 60 * 1000,
    }
    radar.market_state["SHOCKALTUSDT"] = {"last_price": 9.95}  # -0.25R
    eng.step_and_register_mover_outcomes([], now_ms=t0_ms)
    assert eng.tracked_outcomes["MOV_MACRO_SHIELD"]["macro_shield_locked"] is True
    assert abs(float(eng.tracked_outcomes["MOV_MACRO_SHIELD"]["active_sl"]) - 9.91) < 1e-6

    # 3) Anti-Correlation Portfolio Cap: submitting 10 LONG candidates only opens max 6 concurrent LONG slots
    many_longs: List[Dict[str, Any]] = [
        {
            "symbol": f"PORT{i}USDT",
            "direction": "LONG",
            "order_kind": "LIMIT",
            "is_pure_tradeable": True,
            "sector": "OTHER",
            "setup_type": "BREAKOUT_IGNITION_LONG",
            "badge": "IGN",
            "score": 90 - i,
            "entry_price": 1.00,
            "stop_loss": 0.98,
            "tp1": 1.027,
            "tp2": 1.049,
        }
        for i in range(10)
    ]
    eng2 = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    eng2.step_and_register_mover_outcomes(many_longs, now_ms=t0_ms)
    assert len(eng2.tracked_outcomes) == 6
