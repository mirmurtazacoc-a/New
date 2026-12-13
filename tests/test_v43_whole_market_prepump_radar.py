"""
Regression tests for v4.3 Whole-Market ("No Coin Ignored") Pre-Pump Stealth Accumulation Radar:
1. Catches DYMUSDT-style quiet base accumulation (38% 24h range, flat price, rising OI + tight coil + buyer absorption) BEFORE breakout.
2. Scans 100% of coins including sub-$1.5M small-cap gems while blocking dead <$120K 2-trade ghost tickers.
3. Verifies whole-market @kline_5m WS ingestion, 1-weight OI ring delta tracking, >=70 de-noising, and PRE_PUMP-first ranking.
"""
from __future__ import annotations

import time

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover


def test_v43_dymusdt_quiet_base_prepump_caught_before_breakout() -> None:
    # DYMUSDT sitting quietly at 38% of 24h range (+0.35% 15m) before pumping, while OI loads +2.9% and buyers absorb a tight coil
    dym_state = {
        "symbol": "DYMUSDT",
        "last_price": 1.438,
        "high_24h": 1.500,
        "low_24h": 1.400,
        "vwap_24h": 1.432,
        "change_1m_pct": 0.08,
        "change_5m_pct": 0.22,
        "change_15m_pct": 0.35,
        "change_24h_pct": 1.10,
        "quote_volume_24h": 4_200_000.0,
        "vol_pace_5m_mult": 1.45,
        "funding_rate_pct": -0.016,
        "oi_delta_15m_pct": 1.35,
        "oi_delta_1h_pct": 2.90,
    }
    dym_micro = {
        "atr_5m": 0.012,
        "rsi_5m": 54.0,
        "ema9": 1.435,
        "ema21": 1.430,
        "ema_bull_stack": True,
        "k_chg_5m_cur": 0.22,
        "k_chg_5m_impulse": 0.28,
        "k_chg_15m": 0.35,
        "taker_buy_pct": 55.8,
        "sustained_buy_pct_6": 56.4,
        "rvol_5m": 1.50,
        "compression_ratio": 0.66,
        "higher_lows_3": True,
        "trades_recent_3": 240,
        "lo_6": 1.426,
        "hi_6": 1.442,
    }
    res = evaluate_directional_mover(dym_state, micro=dym_micro, min_vol_usdt=0.0)
    assert res["direction"] == "LONG"
    assert res["is_pre_pump"] is True
    assert res["setup_type"] == "PRE_PUMP_ACCUMULATION_LONG"
    assert res["score"] >= 80


def test_v43_no_coin_ignored_sub_1m_gem_caught_while_dead_ghost_blocked() -> None:
    # Sub-$1.5M coin ($480K 24h vol) waking up with real trades, OI loading & tight buyer coil -> NOT ignored!
    small_gem = {
        "symbol": "SMALLGEMUSDT",
        "last_price": 0.0820,
        "high_24h": 0.0860,
        "low_24h": 0.0780,
        "vwap_24h": 0.0812,
        "change_5m_pct": 0.30,
        "change_15m_pct": 0.45,
        "change_24h_pct": 2.4,
        "quote_volume_24h": 480_000.0,
        "vol_pace_5m_mult": 1.65,
        "funding_rate_pct": -0.020,
        "oi_delta_1h_pct": 3.10,
    }
    gem_micro = {
        "compression_ratio": 0.65,
        "taker_buy_pct": 57.0,
        "sustained_buy_pct_6": 56.5,
        "ema_bull_stack": True,
        "higher_lows_3": True,
        "trades_recent_3": 95,
        "rsi_5m": 55.0,
    }
    res_gem = evaluate_directional_mover(small_gem, micro=gem_micro, min_vol_usdt=0.0)
    assert res_gem["direction"] == "LONG"
    assert res_gem["is_pre_pump"] is True
    assert res_gem["score"] >= 78

    # Dead $45K ghost ticker with only 3 trades & 1.0x volume -> blocked so noise never pollutes the board!
    ghost_state = {
        **small_gem,
        "symbol": "GHOSTUSDT",
        "quote_volume_24h": 45_000.0,
        "vol_pace_5m_mult": 1.0,
    }
    res_ghost = evaluate_directional_mover(ghost_state, micro={**gem_micro, "rvol_5m": 1.0, "trades_recent_3": 3}, min_vol_usdt=0.0)
    assert res_ghost["direction"] == "NEUTRAL"


def test_v43_ws_5m_ingest_oi_ring_and_prepump_first_ranking() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"DYMUSDT", "LATEPUMPUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)

    t0 = int(time.time()) - 21 * 300
    radar.ingest_ticker_array(
        [
            {"s": "DYMUSDT", "c": "1.440", "h": "1.500", "l": "1.400", "w": "1.430", "P": "1.2", "q": "3800000"},
            {"s": "LATEPUMPUSDT", "c": "2.180", "h": "2.200", "l": "1.950", "w": "2.050", "P": "11.5", "q": "9500000"},
        ]
    )

    # Track whole-market OI buildup on DYMUSDT (+3.5% over 15m/1h)
    now_s = time.time()
    eng._record_oi_sample("DYMUSDT", 2_000_000.0, now_s=now_s - 900.0)
    eng._record_oi_sample("DYMUSDT", 2_070_000.0, now_s=now_s)
    assert radar.market_state["DYMUSDT"]["oi_delta_15m_pct"] == 3.5

    # Feed 22 closed 5m WS candles into DYMUSDT: wide early bars followed by tight oscillating buyer-absorbed coil (RSI ~56)
    px = 1.432
    for idx in range(22):
        ts_ms = (t0 + idx * 300) * 1000
        wide = idx < 15
        rng = 0.024 if wide else 0.004
        step = ((-0.0012 if idx % 2 == 0 else 0.0014) if wide else (-0.0003 if idx == 16 else 0.0004))
        px = px + step
        eng._ingest_ws_5m_kline(
            {
                "e": "kline",
                "s": "DYMUSDT",
                "k": {
                    "t": ts_ms,
                    "T": ts_ms + 299_999,
                    "o": str(px - 0.0004),
                    "h": str(px + rng * 0.5),
                    "l": str(px - rng * 0.5),
                    "c": str(px),
                    "v": "15000",
                    "q": "21500",
                    "n": 85,
                    "V": "9200",
                    "Q": "13200",  # ~61.4% taker buy absorption
                    "x": True,
                },
            }
        )

    assert len(eng.get_5m_klines("DYMUSDT", min_bars=18)) == 22
    assert "DYMUSDT" in eng.micro_cache

    # Add an ordinary score~76 IGNITING_NOW mover and verify DYMUSDT PRE_PUMP ranks ABOVE it!
    radar.market_state["LATEPUMPUSDT"]["change_1m_pct"] = 0.45
    radar.market_state["LATEPUMPUSDT"]["change_5m_pct"] = 0.85
    radar.market_state["LATEPUMPUSDT"]["change_15m_pct"] = 1.10
    radar.market_state["LATEPUMPUSDT"]["vol_pace_5m_mult"] = 1.6
    eng.micro_cache["LATEPUMPUSDT"] = (
        now_s,
        {
            "atr_5m": 0.02,
            "rsi_5m": 65.0,
            "ema9": 2.16,
            "ema21": 2.13,
            "ema_bull_stack": True,
            "k_chg_5m_cur": 0.85,
            "k_chg_5m_impulse": 0.85,
            "k_chg_15m": 1.10,
            "taker_buy_pct": 53.0,
            "sustained_buy_pct_6": 52.5,
            "rvol_5m": 1.6,
            "compression_ratio": 0.95,
            "breakout_up_12": False,
            "trades_recent_3": 120,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=0.0)
    assert snap["summary"]["pre_pump_count"] >= 1
    assert snap["going_long"][0]["symbol"] == "DYMUSDT"
    assert snap["going_long"][0]["is_pre_pump"] is True
