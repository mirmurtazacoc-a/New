"""Verification suite for Base Cockpit: Binance REST connectivity & deterministic analyzer math."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List

import pytest

from backend.analyzer import (
    analyze_liquidity_map,
    analyze_silent_macro,
    analyze_timeframe,
    calculate_position_size,
    cluster_sr_zones,
    compute_volume_profile,
    detect_bos_choch,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
    detect_pivots,
    evaluate_derivatives_traps,
    generate_master_verdict,
)
from backend.binance_client import BinanceFuturesClient


def _make_candle(
    idx: int,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float = 1000.0,
    base_ts: int = 1_760_000_000,
    step_sec: int = 900,
) -> Dict[str, Any]:
    t = base_ts + idx * step_sec
    return {
        "time": t,
        "open_ms": t * 1000,
        "close_ms": (t + step_sec - 1) * 1000,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "quote_volume": v * c,
        "trades": 100,
        "taker_buy_base": v * 0.52,
        "taker_buy_quote": v * c * 0.52,
        "is_closed": True,
    }


def test_sr_clustering_creates_multi_touch_bands() -> None:
    candles: List[Dict[str, Any]] = []
    # Construct two clear rejection swing highs near 105.0 and two swing lows near 95.0
    prices = [
        100, 102, 105.0, 102, 99,
        97, 95.0, 98, 101, 103,
        105.1, 102, 99, 96.5, 95.1,
        97.5, 100.0, 101.0, 100.5, 100.2,
    ]
    for i, px in enumerate(prices):
        candles.append(_make_candle(i, px - 0.3, px + 0.4, px - 0.4, px))

    zones = cluster_sr_zones(candles, timeframe="15m", atr_val=1.2, max_zones=5)
    assert len(zones) >= 2
    roles = {z["role"] for z in zones}
    assert "RESISTANCE" in roles
    assert "SUPPORT" in roles
    for z in zones:
        assert z["top"] > z["bottom"]
        assert z["touches"] >= 1


def test_fvg_detection_and_mitigation() -> None:
    # 3-candle Bullish FVG: c[0].high = 101, c[1] impulse, c[2].low = 104 => gap [101, 104]
    candles = [
        _make_candle(0, 99.0, 101.0, 98.5, 100.5),
        _make_candle(1, 100.5, 105.0, 100.4, 104.8),
        _make_candle(2, 104.5, 106.0, 104.0, 105.5),
        _make_candle(3, 105.5, 106.2, 104.5, 105.8),
    ]
    fvgs = detect_fvgs(candles)
    assert len(fvgs) == 1
    assert fvgs[0]["type"] == "BULL_FVG"
    assert math.isclose(fvgs[0]["bottom"], 101.0)
    assert math.isclose(fvgs[0]["top"], 104.0)

    # Add a candle whose wick completely fills below 101.0 => FVG should disappear
    candles.append(_make_candle(4, 105.0, 105.2, 100.5, 102.0))
    fvgs_after = detect_fvgs(candles)
    assert all(f["type"] != "BULL_FVG" for f in fvgs_after)


def test_liquidity_sweep_detection() -> None:
    candles: List[Dict[str, Any]] = []
    # Build baseline with a clear swing low at index 5 (low = 95.0)
    base = [100, 99, 98, 97, 96.5, 95.5, 97, 98, 99, 98.5, 98, 97.5, 97.0]
    for i, px in enumerate(base):
        lo = 95.0 if i == 5 else px - 0.3
        candles.append(_make_candle(i, px, px + 0.4, lo, px, v=1000.0))

    # Append sweep candle: pierces 95.0 down to 94.1 on 2.8x volume, closes back above at 96.2
    candles.append(_make_candle(len(candles), 96.8, 97.0, 94.1, 96.2, v=2800.0))

    tf = analyze_timeframe(candles, "15m")
    sweeps = tf["structure"]["sweeps"]
    assert any(s["type"] == "BULL_SWEEP" and math.isclose(s["swept_level"], 95.0) for s in sweeps)


def test_derivatives_trap_and_squeeze_flags() -> None:
    now_ms = 1_760_000_000_000
    next_funding_soon = now_ms + 8 * 60 * 1000  # 8 minutes away (< 15m whipsaw window)

    res = evaluate_derivatives_traps(
        mark_price=102.0,
        index_price=100.0,  # +2.0% basis (> 1.5% BASIS_DIVERGENCE)
        funding_rate_pct=-0.12,  # Extreme negative funding
        next_funding_ms=next_funding_soon,
        oi_delta_1h_pct=3.5,  # Rising OI => SQUEEZE_ALERT + SHORT_SQUEEZE_RISK
        price_change_1h_pct=2.4,
        stretch_4h_ma25_pct=10.5,  # > 8% => 4H_OVEREXTENDED
        stretch_4h_ma99_pct=16.0,
        now_ms=now_ms,
    )
    codes = set(res["flag_codes"])
    assert "EXTREME_FUNDING" in codes
    assert "SQUEEZE_ALERT" in codes
    assert "FUNDING_WHIPSAW" in codes
    assert "BASIS_DIVERGENCE" in codes
    assert "SHORT_SQUEEZE_RISK" in codes
    assert "4H_OVEREXTENDED" in codes

    # Test OI Flush separately
    flush = evaluate_derivatives_traps(
        mark_price=98.0,
        index_price=98.0,
        funding_rate_pct=0.01,
        next_funding_ms=now_ms + 3600_000,
        oi_delta_1h_pct=-4.2,
        price_change_1h_pct=-2.5,
        now_ms=now_ms,
    )
    assert "OI_FLUSH" in flush["flag_codes"]


def test_position_size_and_leverage_throttling() -> None:
    # Normal regime: $1,000 balance, 1% risk ($10), entry $100, SL $98 ($2 stop => 5 coins, $500 notional)
    normal = calculate_position_size(
        account_balance=1000.0,
        risk_pct=1.0,
        entry_price=100.0,
        stop_loss=98.0,
        step_size=0.1,
        atr_15m_pct=0.9,
        funding_rate_pct=0.01,
        funding_interval_hours=8,
    )
    assert normal["valid"] is True
    assert normal["side"] == "LONG"
    assert math.isclose(normal["qty_coins"], 5.0)
    assert math.isclose(normal["notional_usdt"], 500.0)
    assert normal["recommended_leverage"] == 5
    assert normal["liq_buffer_safe"] is True

    # High volatility / extreme funding: leverage must throttle down to 2x
    volatile = calculate_position_size(
        account_balance=1000.0,
        risk_pct=1.0,
        entry_price=0.00600,
        stop_loss=0.00570,
        step_size=1.0,
        atr_15m_pct=3.8,
        funding_rate_pct=-0.15,
        funding_interval_hours=4,
    )
    assert volatile["recommended_leverage"] == 2
    assert volatile["qty_coins"] == 33333.0


def test_silent_macro_and_rr_rejection() -> None:
    k4h = [_make_candle(i, 100 + i * 0.2, 101 + i * 0.2, 99.5 + i * 0.2, 100.5 + i * 0.2, step_sec=14400) for i in range(40)]
    k1d = [_make_candle(i, 95 + i * 0.5, 97 + i * 0.5, 94 + i * 0.5, 96 + i * 0.5, step_sec=86400) for i in range(35)]
    macro = analyze_silent_macro(k4h, k1d, current_price=108.0)
    assert "candles" not in macro  # Strict rule: never emit raw 4H/1D candle arrays
    assert macro["bias_1d"] in ("BULLISH", "BEARISH", "RANGE")

    # Force a compressed macro ceiling right above entry so Play A has R:R < 2.0 and gets rejected
    k15 = [_make_candle(i, 100.0, 100.6, 99.4, 100.1) for i in range(35)]
    tf15 = analyze_timeframe(k15, "15m")
    tf1h = analyze_timeframe(k15, "1h")
    tight_macro = {
        **macro,
        "nearest_ceiling": {
            "timeframe": "4H",
            "role": "RESISTANCE",
            "bottom": 100.9,
            "top": 101.2,
            "mid": 101.05,
            "distance_pct": 0.8,
            "label": "4H Resistance",
        },
    }
    traps = evaluate_derivatives_traps(100.1, 100.1, 0.01, int(time.time() * 1000) + 3600_000)
    verdict = generate_master_verdict("TESTUSDT", tf15, tf1h, tight_macro, traps, {}, 0.01, tick_size=0.01)
    assert verdict["play_a"]["rr_ratio"] < 2.0
    assert verdict["play_a"]["valid"] is False
    assert "REJECTED" in verdict["play_a"]["status"]
    assert "liquidity" in verdict["play_a"]
    assert "management" in verdict["play_a"]
    assert "liquidity_overview" in verdict


def test_whale_liquidity_map_eqh_eql_and_liquidation_clusters() -> None:
    candles: List[Dict[str, Any]] = []
    # Build Equal Highs (EQH Short Stops) near 105.0 and Equal Lows (EQL Long Stops) near 95.0, then settle at 100.0
    series = [
        100.0, 102.0, 103.5, 105.0, 103.0, 101.0, 99.0,
        97.0, 95.0, 97.5, 100.0, 103.0, 104.95, 102.5,
        100.0, 97.0, 95.05, 97.5, 99.0, 100.5, 101.0,
        100.4, 99.8, 100.1, 100.0, 100.2, 100.0, 100.1,
    ]
    for i, px in enumerate(series):
        hi = 105.0 if px >= 104.9 else px + 0.35
        lo = 95.0 if px <= 95.1 else px - 0.35
        candles.append(_make_candle(i, px - 0.2, hi, lo, px, v=1500.0))

    lmap = analyze_liquidity_map(
        candles,
        current_price=100.1,
        atr_val=1.1,
        timeframe="15m",
        funding_rate_pct=-0.06,
        oi_delta_1h_pct=2.5,
    )
    assert len(lmap["short_liq_pools"]) >= 2
    assert len(lmap["long_liq_pools"]) >= 2
    assert all(p["price"] > 100.1 for p in lmap["short_liq_pools"])
    assert all(p["price"] < 100.1 for p in lmap["long_liq_pools"])
    assert any("EQH" in p["leverage_tag"] or "50x" in p["leverage_tag"] for p in lmap["short_liq_pools"])
    assert any("EQL" in p["leverage_tag"] or "50x" in p["leverage_tag"] for p in lmap["long_liq_pools"])
    assert lmap["nearest_short_liq"] is not None
    assert lmap["nearest_long_liq"] is not None


def test_order_block_detection_mitigation_and_breaker_flip() -> None:
    candles: List[Dict[str, Any]] = []
    # Quiet consolidation around 100.0
    for i in range(10):
        candles.append(_make_candle(i, 100.2, 100.5, 99.7, 100.0, v=1000.0))

    # Index 10: Bearish Order Block candle (open=100.1, high=100.3, low=99.0, close=99.2)
    candles.append(_make_candle(10, 100.1, 100.3, 99.0, 99.2, v=1300.0))
    # Index 11-13: Strong bullish displacement + FVG (c[12].low = 101.2 > c[10].high = 100.3)
    candles.append(_make_candle(11, 99.2, 102.6, 99.2, 102.4, v=3200.0))
    candles.append(_make_candle(12, 102.4, 103.5, 101.2, 103.1, v=2400.0))
    candles.append(_make_candle(13, 103.1, 103.6, 102.5, 103.0, v=1400.0))

    obs_fresh = detect_order_blocks(candles, atr_val=1.0, max_blocks=5)
    # Price is 103.0, Bull OB is around [99.0, 100.1] -> check raw detection when price pulls back closer
    candles.append(_make_candle(14, 102.8, 102.9, 99.6, 100.4, v=1200.0))
    obs_retest = detect_order_blocks(candles, atr_val=1.0, max_blocks=5)
    bull_obs = [b for b in obs_retest if b["type"] == "BULL_OB"]
    assert len(bull_obs) >= 1
    ob = bull_obs[0]
    assert math.isclose(ob["bottom"], 99.0)
    assert ob["has_fvg"] is True
    assert ob["mitigated_pct"] > 0.0

    # Decisive breakdown below 99.0 flips failed Bull OB into a Bearish Breaker Block
    candles.append(_make_candle(15, 100.2, 100.3, 97.6, 97.9, v=2900.0))
    obs_breaker = detect_order_blocks(candles, atr_val=1.0, max_blocks=5)
    assert any(b["type"] == "BEAR_BREAKER" and b["is_breaker"] is True for b in obs_breaker)


def test_volume_profile_poc_value_area_and_buy_sell_split() -> None:
    candles: List[Dict[str, Any]] = []
    # Concentrate heavy volume at 100.0 (POC), light volume at 95 and 105
    for i in range(20):
        candles.append(_make_candle(i, 99.8, 100.3, 99.7, 100.1, v=5000.0))
    for i in range(20, 26):
        candles.append(_make_candle(i, 95.0, 96.0, 94.8, 95.5, v=400.0))
    for i in range(26, 32):
        candles.append(_make_candle(i, 104.0, 105.2, 103.8, 104.8, v=400.0))

    vp = compute_volume_profile(candles, num_bins=20, lookback_bars=50)
    assert vp["poc"] is not None
    assert 99.2 <= vp["poc"] <= 100.8
    assert vp["val"] <= vp["poc"] <= vp["vah"]
    assert vp["price_position"] == "ABOVE_VAH"
    assert len(vp["bins"]) == 20
    assert any(b["is_poc"] for b in vp["bins"])


def test_90d_cycle_bottom_reversal_and_proven_accumulation_floor() -> None:
    from backend.analyzer import analyze_90d_cycle_and_bottoms, analyze_silent_macro

    k4h: List[Dict[str, Any]] = []
    base_ms = 1_750_000_000_000
    step_4h_ms = 4 * 3600 * 1000

    # 540 x 4H bars = 90.0 days (3 months):
    # Peak near 150 -> multi-month floor bounces near 100.0 (at bars 180 and 360) -> fresh turn UP from 100.4 to 105.0
    for i in range(540):
        if i < 90:
            px = 132.0 + 18.0 * math.sin(i / 28.0)
        elif i < 180:
            px = 148.0 - (i - 90) * (48.0 / 90.0)
        elif i < 230:
            px = 100.0 + (i - 180) * (16.0 / 50.0)  # +16% rally off 100 floor
        elif i < 360:
            px = 116.0 - (i - 230) * (16.0 / 130.0)  # retest 100 floor
        elif i < 420:
            px = 100.0 + (i - 360) * (15.0 / 60.0)  # +15% second rally off 100 floor
        elif i < 528:
            px = 115.0 - (i - 420) * (14.6 / 108.0)  # third dip into 100.4 floor
        else:
            px = 100.4 + (i - 528) * 0.42  # fresh higher-low reversal up to ~105.0

        op = px - 0.25 if i >= 528 else px + 0.15
        hi = max(op, px) + 0.9
        lo = min(op, px) - (0.3 if i >= 528 else 0.7)
        t_open = base_ms + i * step_4h_ms
        k4h.append(
            {
                "time": t_open // 1000,
                "open_ms": t_open,
                "close_ms": t_open + step_4h_ms - 1,
                "open": round(op, 4),
                "high": round(hi, 4),
                "low": round(lo, 4),
                "close": round(px, 4),
                "volume": 2500.0 if abs(px - 101.0) < 2.5 else 1100.0,
                "quote_volume": 250_000.0,
                "taker_buy_base": 1400.0,
                "taker_buy_quote": 140_000.0,
                "is_closed": True,
            }
        )

    live_px = k4h[-1]["close"]
    deriv_mock = {
        "oi_delta_24h_pct": 6.4,
        "oi_delta_1h_pct": 1.5,
        "taker_buy_sell_ratio": 1.14,
        "smart_money_bias": "WHALES_LONG_VS_CROWD",
    }
    cyc = analyze_90d_cycle_and_bottoms(k4h, [], live_px, deriv=deriv_mock)
    assert cyc["available"] is True
    assert math.isclose(cyc["history_days"], 90.0, abs_tol=0.2)
    assert cyc["low_90d"] < 101.0
    assert cyc["high_90d"] > 148.0
    assert 0.0 <= cyc["cycle_pos_90d_pct"] <= 25.0
    assert cyc["accumulation_floor"] is not None
    assert cyc["accumulation_floor"]["bounces"] >= 2
    assert cyc["accumulation_floor"]["avg_rally_pct"] >= 6.0
    assert cyc["going_up_from_price"] is not None
    assert cyc["cycle_phase"] == "REVERSING_UP_FROM_LOW"

    macro = analyze_silent_macro(k4h, [], live_px, deriv=deriv_mock)
    assert "cycle_90d" in macro
    assert macro["wf_90d_long"] is not None
    assert "win_rate_pct" in macro["wf_90d_long"]


def test_90d_cycle_short_history_new_listing_safety() -> None:
    from backend.analyzer import analyze_90d_cycle_and_bottoms

    short_4h = [_make_candle(i, 10.0, 10.5, 9.8, 10.2, v=500.0) for i in range(18)]
    res = analyze_90d_cycle_and_bottoms(short_4h, [], 10.2)
    assert res["available"] is True
    assert math.isclose(res["history_days"], 3.0, abs_tol=0.2)
    assert 0.0 <= res["cycle_pos_90d_pct"] <= 100.0


def test_v29_oi_quadrants_pdh_pdl_killzones_rs_and_settlement_guard() -> None:
    from backend.analyzer import analyze_pdh_pdl_and_killzones, classify_price_oi_quadrant

    q_fl = classify_price_oi_quadrant(1.4, 2.2)
    assert q_fl["quadrant"] == "FRESH_LONGS_BUILDING"
    assert q_fl["long_pts"] > 0

    q_sc = classify_price_oi_quadrant(1.2, -1.5)
    assert q_sc["quadrant"] == "SHORT_COVERING_BOUNCE"
    assert q_sc["short_pts"] > 0

    q_fs = classify_price_oi_quadrant(-1.5, 2.4)
    assert q_fs["quadrant"] == "FRESH_SHORTS_BUILDING"
    assert q_fs["short_pts"] > 0

    # PDL sweep & reclaim during London Open Killzone (08:30 UTC)
    london_ms = (20_000 * 86400 + int(8.5 * 3600)) * 1000
    c15 = [_make_candle(i, 101.0, 101.5, 100.5, 101.0) for i in range(6)]
    c15.append(_make_candle(6, 100.4, 100.8, 98.4, 99.6))  # Sweeps PDL=99.0 and closes back above at 99.6!
    kz = analyze_pdh_pdl_and_killzones([], c15, current_price=99.8, now_ms=london_ms, pdh_override=105.0, pdl_override=99.0)
    assert kz["killzone"] == "LONDON_OPEN"
    assert kz["sweep_signal"] == "PDL_SWEEP_RECLAIM_LONG"
    assert kz["long_pts"] >= 8

    # 1H/4H interval high-APR funding payout trap (<18m to funding)
    now_ms = 1_760_000_000_000
    traps_1h = evaluate_derivatives_traps(
        mark_price=10.0,
        index_price=10.0,
        funding_rate_pct=-0.042,
        next_funding_ms=now_ms + 12 * 60_000,
        now_ms=now_ms,
        funding_interval_hours=1,
    )
    assert "FUNDING_SETTLEMENT_TRAP" in traps_1h["flag_codes"]

    # RS vs BTC beta-adjusted alpha leader
    btc_1h = [100.0 + i * 0.05 for i in range(24)]
    coin_1h = [10.0 + i * 0.01 for i in range(18)] + [10.2, 10.4, 10.65, 10.9, 11.2, 11.5]
    macro = analyze_silent_macro(c15, [], current_price=11.5, coin_1h_closes=coin_1h, btc_1h_closes=btc_1h)
    assert macro["rs_regime"] == "ALPHA_LEADER"
    assert macro["rs_zscore"] >= 0.75


def test_v30_pwh_pwl_vwap_2sd_bands_and_orderbook_wall_placement() -> None:
    from backend.analyzer import adjust_levels_for_orderbook_walls, analyze_weekly_levels, compute_session_vwap_bands

    # 1. Session VWAP ±2σ overextension detection
    c_vwap = [_make_candle(i, 100.0, 100.4, 99.6, 100.0, v=2000.0, step_sec=900) for i in range(20)]
    c_vwap.append(_make_candle(20, 101.0, 106.5, 101.0, 106.0, v=600.0, step_sec=900))
    vb = compute_session_vwap_bands(c_vwap)
    assert vb["upper_2sd"] > vb["vwap"] > vb["lower_2sd"]
    assert vb["zscore"] >= 2.0
    assert vb["regime"] == "EXTREME_ABOVE_2SD"

    # 2. PWL Weekly Low sweep & reclaim
    c15 = [_make_candle(i, 95.0, 95.5, 94.5, 95.0) for i in range(6)]
    c15.append(_make_candle(6, 94.6, 95.0, 91.2, 93.1))  # Sweeps PWL=92.0 and closes back above at 93.1!
    wk = analyze_weekly_levels([], c15, current_price=93.4, pwh_override=104.0, pwl_override=92.0, weekly_open_override=93.0)
    assert wk["weekly_signal"] == "PWL_SWEEP_RECLAIM_LONG"
    assert wk["long_pts"] >= 10

    # 3. Order Book Whale Wall placement: tuck SL behind $250K Bid Wall & front-run $300K Ask Wall ahead of TP1
    adj = adjust_levels_for_orderbook_walls(
        side="LONG",
        entry=100.0,
        sl=99.0,
        tp1=101.50,
        tp2=102.60,
        atr=1.0,
        tick_size=0.01,
        bid_walls=[{"price": 98.90, "usd": 250_000.0}],
        ask_walls=[{"price": 101.42, "usd": 300_000.0}],
    )
    assert adj["sl_wall_guarded"] is True
    assert math.isclose(adj["sl"], 98.88)
    assert adj["tp1_front_ran"] is True
    assert math.isclose(adj["tp1"], 101.40)


@pytest.mark.asyncio
async def test_live_binance_rest_connectivity_btc_and_bigtime() -> None:
    client = BinanceFuturesClient()
    try:
        meta = await client.get_exchange_info()
        assert "BTCUSDT" in meta
        intervals = await client.get_funding_info()
        assert isinstance(intervals, dict)

        target_symbols = ["BTCUSDT"]
        if "BIGTIMEUSDT" in meta:
            target_symbols.append("BIGTIMEUSDT")
        else:
            # Fallback to another active altcoin if BIGTIMEUSDT is ever delisted on exchange
            alt = next(s for s in meta if s not in ("BTCUSDT", "ETHUSDT"))
            target_symbols.append(alt)

        for sym in target_symbols:
            prem = await client.get_premium_index(sym)
            assert prem["symbol"] == sym
            assert prem["mark_price"] > 0
            assert prem["index_price"] > 0
            assert prem["funding_interval_hours"] in (1, 2, 4, 8)

            klines = await client.get_klines(sym, "15m", limit=30)
            assert len(klines) == 30
            assert klines[-1]["close"] > 0
    finally:
        await client.close()
