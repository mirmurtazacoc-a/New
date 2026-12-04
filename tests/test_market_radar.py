"""Verification suite for Add-On Module 2: Market Radar, COIN-M filter, Liquidations & 30-coin Roster."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Dict

import pytest

from backend.binance_client import BinanceFuturesClient, is_valid_usdt_perpetual
from backend.market_radar import MarketRadar, classify_radar_anomalies, evaluate_squeeze_lifecycle


def test_coin_m_and_non_trading_filtering() -> None:
    assert is_valid_usdt_perpetual(
        {"symbol": "BTCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING"}
    ) is True
    # Block COIN-M perpetuals
    assert is_valid_usdt_perpetual(
        {"symbol": "BTCUSD_PERP", "contractType": "PERPETUAL", "quoteAsset": "USD", "status": "TRADING"}
    ) is False
    # Block quarterly delivery futures
    assert is_valid_usdt_perpetual(
        {"symbol": "BTCUSDT_261225", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT", "status": "TRADING"}
    ) is False
    # Block USDC or non-trading delisted pairs
    assert is_valid_usdt_perpetual(
        {"symbol": "BTCUSDC", "contractType": "PERPETUAL", "quoteAsset": "USDC", "status": "TRADING"}
    ) is False
    assert is_valid_usdt_perpetual(
        {"symbol": "LUNAUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "SETTLING"}
    ) is False

    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"BTCUSDT", "BIGTIMEUSDT"})

    accepted = radar.ingest_ticker_array(
        [
            {"s": "BTCUSDT", "c": "95000", "P": "3.2", "q": "1500000000"},
            {"s": "BTCUSD_PERP", "c": "95100", "P": "3.3", "q": "500000000"},
            {"s": "BIGTIMEUSDT", "c": "0.0058", "P": "14.5", "q": "85000000", "st": 2},  # st==2 blocked
        ]
    )
    assert accepted == 1
    assert "BTCUSDT" in radar.market_state
    assert "BTCUSD_PERP" not in radar.market_state
    assert "BIGTIMEUSDT" not in radar.market_state


def test_short_vs_long_liquidation_side_mapping_and_rolling_window() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"BIGTIMEUSDT"})

    t0 = 1_760_000_000.0
    # S == "BUY" means shorts getting liquidated (forced buy-to-cover): 20,000,000 * 0.006 = $120,000
    radar.ingest_force_order(
        {"e": "forceOrder", "E": int(t0 * 1000), "o": {"s": "BIGTIMEUSDT", "S": "BUY", "q": "20000000", "ap": "0.006"}},
        ts_sec=t0,
    )
    # S == "SELL" means longs getting liquidated (forced sell): 10,000,000 * 0.006 = $60,000
    radar.ingest_force_order(
        {"e": "forceOrder", "E": int((t0 + 60) * 1000), "o": {"s": "BIGTIMEUSDT", "S": "SELL", "q": "10000000", "ap": "0.006"}},
        ts_sec=t0 + 60,
    )

    st = radar.market_state["BIGTIMEUSDT"]
    assert st["short_liq_15m_usd"] == 120_000.0
    assert st["long_liq_15m_usd"] == 60_000.0
    assert st["short_liq_5m_usd"] == 120_000.0

    # Advance 6 minutes (360s): 5m window drops the t0 event, 15m window keeps both
    totals_6m = radar.liq_windows["BIGTIMEUSDT"].totals(now_sec=t0 + 360)
    assert totals_6m["short_liq_5m_usd"] == 0.0
    assert totals_6m["short_liq_15m_usd"] == 120_000.0
    assert totals_6m["long_liq_15m_usd"] == 60_000.0

    # Advance >16 minutes past both events (t0 + 970s): 15m window prunes all old events
    totals_16m = radar.liq_windows["BIGTIMEUSDT"].totals(now_sec=t0 + 970)
    assert totals_16m["short_liq_15m_usd"] == 0.0
    assert totals_16m["long_liq_15m_usd"] == 0.0


def test_short_squeeze_and_long_squeeze_thresholds() -> None:
    now_ms = 1_760_000_000_000
    short_sq_state: Dict[str, Any] = {
        "change_24h_pct": 12.4,
        "change_15m_pct": 3.5,
        "quote_volume_24h": 45_000_000.0,
        "funding_rate_pct": -0.08,  # <= -0.05%
        "basis_pct": -0.95,
        "next_funding_ms": now_ms + 3600_000,
        "short_liq_15m_usd": 140_000.0,  # >= $100K
        "long_liq_15m_usd": 5_000.0,
        "short_liq_5m_usd": 260_000.0,   # >= $250K => LIQ_CASCADE too
        "long_liq_5m_usd": 0.0,
    }
    tags_ss = classify_radar_anomalies(short_sq_state, now_ms=now_ms)
    assert "SHORT_SQUEEZE" in tags_ss
    assert "LIQ_CASCADE" in tags_ss

    long_sq_state: Dict[str, Any] = {
        "change_24h_pct": -11.5,
        "change_15m_pct": -3.8,
        "quote_volume_24h": 60_000_000.0,
        "funding_rate_pct": 0.07,  # >= +0.05%
        "basis_pct": 0.2,
        "next_funding_ms": now_ms + 3600_000,
        "short_liq_15m_usd": 2_000.0,
        "long_liq_15m_usd": 180_000.0,  # >= $150K
        "short_liq_5m_usd": 0.0,
        "long_liq_5m_usd": 120_000.0,
    }
    tags_ls = classify_radar_anomalies(long_sq_state, now_ms=now_ms)
    assert "LONG_SQUEEZE" in tags_ls

    # Verify VOL_BREAKOUT, BASIS_TRAP, FUNDING_WHIPSAW, and SWEEP_CONFIRMED tags
    combo_state: Dict[str, Any] = {
        "change_24h_pct": 6.2,
        "change_15m_pct": 2.4,
        "quote_volume_24h": 32_000_000.0,
        "funding_rate_pct": -0.14,  # |Funding| >= 0.10%
        "basis_pct": -1.75,         # |Basis| >= 1.50%
        "next_funding_ms": now_ms + 9 * 60 * 1000,  # 9m < 15m settlement
        "short_liq_15m_usd": 25_000.0,
        "long_liq_15m_usd": 0.0,
        "short_liq_5m_usd": 25_000.0,
        "long_liq_5m_usd": 0.0,
        "rvol_15m": 3.6,            # >= 3x 20-bar SMA
        "local_breakout_15m": "BULL_BREAKOUT",
        "in_macro_zone": True,
        "has_15m_sweep": True,
    }
    tags_combo = classify_radar_anomalies(combo_state, now_ms=now_ms)
    assert "VOL_BREAKOUT" in tags_combo
    assert "BASIS_TRAP" in tags_combo
    assert "FUNDING_WHIPSAW" in tags_combo
    assert "SWEEP_CONFIRMED" in tags_combo


def test_dynamic_30_coin_roster_rotation_and_volume_floor() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)

    valid = {f"COIN{i}USDT" for i in range(50)} | {"BTCUSDT", "ETHUSDT", "SOLUSDT", "BIGTIMEUSDT", "MICROUSDT"}
    radar.set_valid_symbols(valid)
    radar.pinned_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BIGTIMEUSDT"]
    radar.min_volume_usdt = 20_000_000.0

    # Populate 50 liquid coins (25 gainers, 25 losers) + 1 illiquid micro-cap +200% pump
    ticker_batch = [
        {"s": "MICROUSDT", "c": "0.01", "P": "200.0", "q": "3000000"},  # < $20M => must be excluded
    ]
    for i in range(25):
        ticker_batch.append({"s": f"COIN{i}USDT", "c": "10.0", "P": str(5.0 + i), "q": str(30_000_000 + i * 1_000_000)})
    for i in range(25, 50):
        ticker_batch.append({"s": f"COIN{i}USDT", "c": "10.0", "P": str(-(5.0 + (i - 25))), "q": str(35_000_000 + i * 1_000_000)})

    radar.ingest_ticker_array(ticker_batch)

    # Trigger a live SHORT_SQUEEZE on COIN0USDT so it promotes as AUTO-SQUEEZE
    radar.ingest_mark_price_array([{"s": "COIN0USDT", "p": "10.0", "i": "10.15", "r": "-0.0012", "T": int(time.time() * 1000) + 3600_000}])
    radar.market_state["COIN0USDT"]["change_24h_pct"] = 14.0
    radar.ingest_force_order({"o": {"s": "COIN0USDT", "S": "BUY", "q": "15000", "ap": "10.0"}})

    roster = radar.rebuild_active_roster()
    assert len(roster) <= 60
    assert "MICROUSDT" not in roster
    for p in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BIGTIMEUSDT"):
        assert roster[p] == "PINNED"
    assert roster["COIN0USDT"] == "AUTO-SQUEEZE"


def test_six_state_squeeze_coiling_and_exhaustion_lifecycle() -> None:
    # 1. FIRING_SHORT_SQUEEZE -> GOING LONG (mid-cap altcoin with -0.65% funding + $12K short liq + upward velocity)
    firing_ss = evaluate_squeeze_lifecycle(
        {
            "last_price": 1.32,
            "high_24h": 1.33,
            "low_24h": 1.00,
            "vwap_24h": 1.18,
            "change_24h_pct": 28.0,
            "change_15m_pct": 1.85,
            "quote_volume_24h": 28_000_000.0,
            "funding_rate_pct": -0.65,
            "basis_pct": -0.45,
            "short_liq_15m_usd": 12_500.0,
            "rsi_15m": 68.0,
        }
    )
    assert firing_ss["phase"] == "FIRING_SHORT_SQUEEZE"
    assert firing_ss["action_side"] == "LONG"
    assert firing_ss["stage"] == "FIRING"

    # 2. GETTING_READY_LONG -> Coiling negative funding shorts holding above VWAP
    ready_long = evaluate_squeeze_lifecycle(
        {
            "last_price": 0.425,
            "high_24h": 0.440,
            "low_24h": 0.405,
            "vwap_24h": 0.420,
            "change_24h_pct": 2.4,
            "change_15m_pct": 0.15,
            "quote_volume_24h": 24_000_000.0,
            "funding_rate_pct": -0.085,
            "basis_pct": -0.32,
            "oi_delta_1h_pct": 2.1,
        }
    )
    assert ready_long["phase"] == "GETTING_READY_LONG"
    assert ready_long["action_side"] == "LONG"
    assert ready_long["stage"] == "GETTING_READY"

    # 3. EXHAUSTED_UP_SHORT_NEXT -> Pumped +22%, rejected -5% off 24h high with positive FOMO funding -> GOING SHORT
    exh_top = evaluate_squeeze_lifecycle(
        {
            "last_price": 0.095,
            "high_24h": 0.101,
            "low_24h": 0.078,
            "vwap_24h": 0.091,
            "change_24h_pct": 22.0,
            "change_15m_pct": -2.40,
            "quote_volume_24h": 35_000_000.0,
            "funding_rate_pct": 0.045,
            "rsi_15m": 78.0,
        }
    )
    assert exh_top["phase"] == "EXHAUSTED_UP_SHORT_NEXT"
    assert exh_top["action_side"] == "SHORT"
    assert exh_top["stage"] == "EXHAUSTED"

    # 4. FIRING_LONG_SQUEEZE -> Active long liquidation flush -> GOING SHORT
    firing_ls = evaluate_squeeze_lifecycle(
        {
            "last_price": 2.12,
            "high_24h": 2.45,
            "low_24h": 2.10,
            "vwap_24h": 2.28,
            "change_24h_pct": -11.2,
            "change_15m_pct": -2.10,
            "quote_volume_24h": 40_000_000.0,
            "funding_rate_pct": 0.038,
            "long_liq_15m_usd": 18_000.0,
            "rsi_15m": 32.0,
        }
    )
    assert firing_ls["phase"] == "FIRING_LONG_SQUEEZE"
    assert firing_ls["action_side"] == "SHORT"
    assert firing_ls["stage"] == "FIRING"

    # 5. GETTING_READY_SHORT -> Crowded positive-funding longs stalling below VWAP
    ready_short = evaluate_squeeze_lifecycle(
        {
            "last_price": 4.92,
            "high_24h": 5.12,
            "low_24h": 4.80,
            "vwap_24h": 5.01,
            "change_24h_pct": 1.2,
            "change_15m_pct": -0.25,
            "quote_volume_24h": 30_000_000.0,
            "funding_rate_pct": 0.055,
            "basis_pct": 0.30,
            "oi_delta_1h_pct": 2.4,
        }
    )
    assert ready_short["phase"] == "GETTING_READY_SHORT"
    assert ready_short["action_side"] == "SHORT"
    assert ready_short["stage"] == "GETTING_READY"

    # 6. EXHAUSTED_DOWN_LONG_NEXT -> Dumped -24%, late shorts -0.50% funding, bouncing +4% off 24h low -> GOING LONG
    exh_bot = evaluate_squeeze_lifecycle(
        {
            "last_price": 0.52,
            "high_24h": 0.68,
            "low_24h": 0.495,
            "vwap_24h": 0.55,
            "change_24h_pct": -23.5,
            "change_15m_pct": 0.85,
            "quote_volume_24h": 26_000_000.0,
            "funding_rate_pct": -0.50,
            "rsi_15m": 24.0,
        }
    )
    assert exh_bot["phase"] == "EXHAUSTED_DOWN_LONG_NEXT"
    assert exh_bot["action_side"] == "LONG"
    assert exh_bot["stage"] == "EXHAUSTED"


def test_v30_market_breadth_regime_and_funding_velocity() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    valid = {f"C{i}USDT" for i in range(20)}
    radar.set_valid_symbols(valid)

    # 18 of 20 coins above VWAP & green => BULL_TREND_DAY
    batch = [
        {
            "s": f"C{i}USDT",
            "c": "105.0" if i < 18 else "96.0",
            "w": "100.0",
            "P": "6.5" if i < 18 else "-2.0",
            "q": "25000000",
        }
        for i in range(20)
    ]
    radar.ingest_ticker_array(batch)
    b = radar.compute_market_breadth()
    assert b["regime"] == "BULL_TREND_DAY"
    assert b["above_vwap_pct"] >= 85.0

    # Funding velocity: -0.005% -> -0.032% over 1 hour => RAPID_SHORT_CROWDING
    t0_ms = 1_796_000_000_000
    radar.ingest_mark_price_array([{"s": "C0USDT", "p": "105.0", "i": "105.1", "r": "-0.00005", "T": t0_ms + 3600_000}], now_ms=t0_ms)
    radar.ingest_mark_price_array(
        [{"s": "C0USDT", "p": "105.2", "i": "105.3", "r": "-0.00032", "T": t0_ms + 7200_000}],
        now_ms=t0_ms + 3700_000,
    )
    assert radar.market_state["C0USDT"]["funding_trend"] == "RAPID_SHORT_CROWDING"
    assert radar.market_state["C0USDT"]["funding_vel_1h_pct"] <= -0.025


@pytest.mark.asyncio
async def test_live_market_radar_routed_stream_handshake() -> None:
    """Verify live /market/stream receives real frames from !ticker@arr and !markPrice@arr@1s."""
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    try:
        await radar.start()
        # Allow ~6 seconds to receive live all-market frames
        deadline = time.time() + 12.0
        while time.time() < deadline:
            if radar.frame_counts["ticker"] > 0 and radar.frame_counts["markPrice"] > 0:
                break
            await asyncio.sleep(0.5)

        assert "/market/stream" in radar.tier1_connected_url
        assert "/ws/" not in radar.tier1_connected_url
        assert radar.frame_counts["ticker"] > 0
        assert radar.frame_counts["markPrice"] > 0
        assert len(radar.market_state) >= 50
        roster = radar.rebuild_active_roster()
        await radar._sync_tier2_subscriptions()
        assert 20 <= len(roster) <= 60
        assert len(radar.subscribed_15m) == len(roster)
    finally:
        await radar.stop()
        await client.close()
