"""
v6.2 Next Long/Short Signal Flow & Precision Restoration Suite (Restoring v5.8 Balanced Flow + Trap Elimination)
Verifies:
  1. Smooth institutional `CONTINUOUS_TREND_LONG` ($18M vol, 1.00x steady pace, 3-bar buyer flow 51.8%,
     impulse flow 55.8%) passes `pure_only=True` even when yesterday's 24h market breadth has >55% red coins
     (stale 24h breadth no longer triggers intraday `soft_bear_pullback` lockout when live intraday BTC is stable).
  2. Dead-cat bounce `SWEEP_RECLAIM_LONG` on a beaten-down waterfall coin (-9.5% 24h, below VWAP, 4H DOWNTREND,
     no Wyckoff spring reclaim) is strictly blocked from `Going LONG`.
  3. Already-dumped 24h bottom coins (`pos24=6%`, `-10.2%` 24h, wide prior 24-bar range `7.5%`) are NOT hijacked
     into `WAVE1_BASE_BREAKDOWN_SHORT` via `comp_ratio` alone.
  4. Direction-scoped live board cooldown (`_is_mover_on_loss_cooldown` with `direction="LONG"` vs `"SHORT"`)
     blocks same-direction stop-outs for 45m while allowing an immediate opposite-side reversal onto the board.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover


def test_v62_smooth_continuous_trend_long_passes_despite_stale_24h_red_breadth() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # Populate BTC stable intraday (+0.05% 15m, +0.02% 5m) and 25 background coins with negative 24h % from yesterday
    # so 24h `breadth_red_ratio` > 0.65 (which previously triggered a perpetual `soft_bear_pullback` lockout in v6.1).
    radar.market_state["BTCUSDT"] = {
        "symbol": "BTCUSDT",
        "last_price": 84_500.0,
        "change_5m_pct": 0.02,
        "change_15m_pct": 0.05,
        "change_24h_pct": -1.8,
        "quote_volume_24h": 8_000_000_000.0,
    }
    for idx in range(25):
        sym_bg = f"BGRED{idx}USDT"
        radar.market_state[sym_bg] = {
            "symbol": sym_bg,
            "last_price": 1.0,
            "high_24h": 1.08,
            "low_24h": 0.98,
            "vwap_24h": 1.02,
            "change_5m_pct": 0.01,
            "change_15m_pct": 0.02,
            "change_24h_pct": -3.2,
            "quote_volume_24h": 6_000_000.0,
        }

    # Smooth institutional $18M trend leader (`RENDERUSDT`) staircase-climbing on 1.00x steady volume
    client.symbols_meta["RENDERUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["RENDERUSDT"] = {
        "symbol": "RENDERUSDT",
        "last_price": 4.2400,
        "high_24h": 4.2900,
        "low_24h": 3.9600,
        "vwap_24h": 4.1200,
        "change_5m_pct": 0.24,
        "change_15m_pct": 0.68,
        "change_24h_pct": 4.8,
        "quote_volume_24h": 18_500_000.0,
        "open_interest_usdt": 9_200_000.0,
        "oi_delta_15m_pct": 0.62,
        "oi_delta_1h_pct": 1.35,
        "vol_pace_5m_mult": 1.00,
        "funding_rate_pct": 0.004,
        "trend_4h": "UPTREND",
        "bias_1d": "BULLISH",
    }
    eng.micro_cache["RENDERUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0280,
            "er_12": 0.56,
            "er_6": 0.54,
            "bars_above_e21_8": 7,
            "green_bars_6": 5,
            "chop_alternations_6": 1,
            "e21_slope_30m_pct": 0.34,
            "k_chg_5m_cur": 0.24,
            "k_chg_5m_impulse": 0.42,
            "k_chg_15m": 0.68,
            "k_chg_30m": 1.15,
            "k_chg_1h": 1.85,
            "ema9": 4.2280,
            "ema21": 4.2050,
            "ema50": 4.1650,
            "ema_bull_stack": True,
            "ema_ribbon_bull": True,
            "rvol_5m": 1.00,
            "taker_buy_pct": 51.8,
            "sustained_buy_pct_6": 51.2,
            "sustained_buy_pct_12": 51.5,
            "impulse_taker_buy_pct": 55.8,
            "rsi_5m": 61.0,
            "clv_last": 0.72,
            "htf_15m_bull": True,
            "lo_6": 4.1950,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    long_syms = [r["symbol"] for r in snap["going_long"]]
    assert "RENDERUSDT" in long_syms
    row = next(r for r in snap["going_long"] if r["symbol"] == "RENDERUSDT")
    assert row["setup_type"] == "CONTINUOUS_TREND_LONG"
    assert row["is_pure_tradeable"] is True
    assert float(row["taker_buy_pct"]) >= 53.2


def test_v62_dead_cat_bounce_sweep_reclaim_long_blocked() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # Beaten-down waterfall coin (-9.5% 24h, below VWAP, 4H DOWNTREND, no real Wyckoff spring) doing a 1-bar +0.65% bounce
    client.symbols_meta["DEADCATUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["DEADCATUSDT"] = {
        "symbol": "DEADCATUSDT",
        "last_price": 0.8520,
        "high_24h": 0.9650,
        "low_24h": 0.8380,
        "vwap_24h": 0.8950,
        "change_5m_pct": 0.65,
        "change_15m_pct": 0.25,
        "change_24h_pct": -9.5,
        "quote_volume_24h": 14_000_000.0,
        "open_interest_usdt": 6_000_000.0,
        "oi_delta_15m_pct": 0.35,
        "vol_pace_5m_mult": 1.45,
        "funding_rate_pct": -0.012,
        "trend_4h": "DOWNTREND",
        "bias_1d": "BEARISH",
    }
    eng.micro_cache["DEADCATUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0095,
            "ema9": 0.8545,  # still below EMA9
            "ema21": 0.8640,
            "ema_bull_stack": False,
            "ema_bear_stack": True,
            "rvol_5m": 1.45,
            "taker_buy_pct": 54.0,
            "sustained_buy_pct_6": 48.2,
            "impulse_taker_buy_pct": 55.5,
            "k_chg_5m_cur": 0.65,
            "k_chg_15m": 0.25,
            "clv_last": 0.58,
            "spring_reclaim_long": False,
            "lower_wick_spring": False,
            "htf_15m_bull": False,
            "htf_15m_bear": True,
            "lo_6": 0.8390,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    assert "DEADCATUSDT" not in [r["symbol"] for r in snap["going_long"]]


def test_v62_dumped_bottom_not_misclassified_as_wave1_base_breakdown_short() -> None:
    # Already-dumped 24h bottom coin (`pos24 ~ 6%`, `chg24h = -10.2%`, wide `base_24_rng_pct = 7.5%`, `comp_ratio = 0.74`)
    # MUST NOT trigger `WAVE1_BASE_BREAKDOWN_SHORT`!
    st_dumped: Dict[str, Any] = {
        "symbol": "DUMPEDBOTUSDT",
        "last_price": 0.4530,
        "high_24h": 0.5250,
        "low_24h": 0.4480,
        "vwap_24h": 0.4860,
        "change_5m_pct": -0.58,
        "change_15m_pct": -0.95,
        "change_24h_pct": -10.2,
        "quote_volume_24h": 16_000_000.0,
        "vol_pace_5m_mult": 1.65,
        "oi_delta_15m_pct": 0.75,
        "funding_rate_pct": 0.008,
    }
    mc_dumped: Dict[str, Any] = {
        "atr_5m": 0.0055,
        "ema9": 0.4560,
        "ema21": 0.4620,
        "ema_bear_stack": True,
        "rvol_5m": 1.65,
        "taker_buy_pct": 43.5,
        "sustained_buy_pct_6": 44.5,
        "k_chg_5m_cur": -0.58,
        "k_chg_15m": -0.95,
        "clv_last": 0.22,
        "breakout_dn_24": True,
        "base_24_range_pct": 7.50,  # Wide multi-hour waterfall, NOT a tight <=3.85% Wave-1 base!
        "compression_ratio": 0.74,  # Previously hijacked `brk_dn_24 or comp_ratio <= 0.80`!
        "base_24_hi": 0.4890,
        "base_24_lo": 0.4540,
        "hi_6": 0.4610,
    }
    res = evaluate_directional_mover(st_dumped, micro=mc_dumped)
    assert res["setup_type"] != "WAVE1_BASE_BREAKDOWN_SHORT"


def test_v62_direction_scoped_cooldown_allows_immediate_opposite_side_reversal() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_ms = int(time.time() * 1000)

    # Virtual SHORT stopped out 15 minutes ago because coin reversed sharply upward
    eng.tracked_outcomes["MOV_ETHFI_SHORT_STOP"] = {
        "id": "MOV_ETHFI_SHORT_STOP",
        "engine_version": "6.2",
        "symbol": "ETHFIUSDT",
        "direction": "SHORT",
        "setup_type": "BREAKDOWN_IGNITION_SHORT",
        "status": "STOPPED",
        "realized_r": -1.05,
        "created_ms": now_ms - 25 * 60 * 1000,
        "resolved_ms": now_ms - 15 * 60 * 1000,
    }

    # Same-side SHORT remains on 45m cooldown at +15m, released after +50m
    assert eng._is_mover_on_loss_cooldown("ETHFIUSDT", now_ms, direction="SHORT") is True
    assert eng._is_mover_on_loss_cooldown("ETHFIUSDT", now_ms + 35 * 60 * 1000, direction="SHORT") is False

    # Opposite-side LONG reversal is NOT hidden by the failed SHORT!
    assert eng._is_mover_on_loss_cooldown("ETHFIUSDT", now_ms, direction="LONG") is False
