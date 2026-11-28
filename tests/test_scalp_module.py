"""Verification suite for Tab 2: 3m/5m Scalping Engine, CVD, OBI, Fee Sizer & On-Demand Routed WS."""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Dict, List

import pytest

from backend.binance_client import BinanceFuturesClient
from backend.scalp_engine import (
    OnDemandScalpStreamManager,
    analyze_scalp_timeframe,
    analyze_silent_scalp_guardrails,
    calculate_fee_adjusted_scalp_size,
    compute_cvd_from_klines,
    evaluate_orderbook_and_spread,
    generate_scalp_verdict,
    get_effective_fee_rates,
    is_allowed_stream_status,
)


def _mk(i: int, o: float, h: float, l: float, c: float, qv: float = 100_000.0, tbq: float = 60_000.0) -> Dict[str, Any]:
    t = 1_760_000_000 + i * 180
    return {
        "time": t,
        "open_ms": t * 1000,
        "close_ms": (t + 179) * 1000,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": qv / c,
        "quote_volume": qv,
        "trades": 120,
        "taker_buy_base": tbq / c,
        "taker_buy_quote": tbq,
        "is_closed": True,
    }


def test_ema_and_cvd_calculation_and_absorption() -> None:
    candles: List[Dict[str, Any]] = []
    for i in range(30):
        px = 100.0 + i * 0.15
        # Positive delta (+20K per bar: 60K buy vs 40K sell)
        candles.append(_mk(i, px - 0.1, px + 0.2, px - 0.2, px, qv=100_000.0, tbq=60_000.0))

    tf3 = analyze_scalp_timeframe(candles, "3m")
    assert tf3["summary"]["ema_alignment"] == "BULL"
    assert tf3["summary"]["ema9"] > tf3["summary"]["ema21"]

    cvd_series, meta = compute_cvd_from_klines(candles)
    assert len(cvd_series) == 30
    assert math.isclose(cvd_series[0]["delta"], 20_000.0)
    assert meta["cvd_now"] > 0


def test_spread_guard_and_top10_obi() -> None:
    # Tight spread (0.01% <= 0.04%) + strong Bid Wall (80% bids)
    bids = [(100.00 - i * 0.01, 80.0) for i in range(10)]
    asks = [(100.01 + i * 0.01, 20.0) for i in range(10)]
    tight = evaluate_orderbook_and_spread(100.00, 100.01, bids, asks)
    assert tight["spread_warning"] is False
    assert tight["obi"] > 0.50
    assert tight["obi_state"] == "BID_WALL"

    # Wide illiquid spread (0.10% > 0.04% threshold) => SPREAD GUARD warning
    wide = evaluate_orderbook_and_spread(100.00, 100.10, bids, asks)
    assert wide["spread_warning"] is True
    assert wide["spread_pct"] > 0.04


def test_fee_adjusted_scalp_calculator_maker_taker_and_bnb() -> None:
    # Standard Maker (0.02%) + Taker (0.05%) = 0.07% round-trip; with BNB 10% discount => 0.063%
    e1, x1, rt1 = get_effective_fee_rates("MAKER", "TAKER", bnb_discount=False)
    assert math.isclose(rt1, 0.07)
    e2, x2, rt2 = get_effective_fee_rates("MAKER", "TAKER", bnb_discount=True)
    assert math.isclose(rt2, 0.063)

    # $1,000 equity, 0.5% risk ($5.00 max total loss including fees!)
    # Entry $100.00, SL $99.60 ($0.40 price stop = 0.40%), TP $101.00 ($1.00 gross reward = 2.5R gross)
    sized = calculate_fee_adjusted_scalp_size(
        account_balance=1000.0,
        risk_pct=0.5,
        entry_price=100.0,
        stop_loss=99.60,
        take_profit=101.00,
        entry_mode="MAKER",
        exit_mode="TAKER",
        bnb_discount=False,
        step_size=0.01,
    )
    assert sized["valid"] is True
    # Total net risk including round-trip fees must not exceed $5.00 target!
    assert sized["net_risk_including_fees_usd"] <= 5.01
    assert sized["round_trip_fee_usd"] > 0
    assert sized["net_rr"] < sized["gross_rr"]
    assert sized["net_rr"] > 1.8


def test_silent_guardrails_and_st_filter() -> None:
    k = [_mk(i, 100 + i * 0.2, 100.5 + i * 0.2, 99.5 + i * 0.2, 100.2 + i * 0.2) for i in range(30)]
    guard = analyze_silent_scalp_guardrails(k, k, k, current_price=106.0)
    assert "candles" not in guard
    assert guard["bias_15m"] == "BULLISH"

    assert is_allowed_stream_status({"e": "aggTrade", "s": "BTCUSDT"}) is True
    assert is_allowed_stream_status({"e": "aggTrade", "s": "BTCUSDT", "st": 1}) is True
    assert is_allowed_stream_status({"e": "aggTrade", "s": "BTCUSD_PERP", "st": 2}) is False


def test_scalp_verdict_includes_micro_liquidity_and_management() -> None:
    candles = [_mk(i, 100 + i * 0.12, 100.4 + i * 0.12, 99.7 + i * 0.12, 100.15 + i * 0.12) for i in range(60)]
    tf3 = analyze_scalp_timeframe(candles, "3m")
    tf5 = analyze_scalp_timeframe(candles, "5m")
    assert "liquidity_map" in tf3["structure"]
    _, cvd_meta = compute_cvd_from_klines(candles)
    guard = analyze_silent_scalp_guardrails(candles, candles, candles, current_price=candles[-1]["close"])
    bids = [(candles[-1]["close"] - 0.01 * i, 60.0) for i in range(10)]
    asks = [(candles[-1]["close"] + 0.01 * (i + 1), 25.0) for i in range(10)]
    ob = evaluate_orderbook_and_spread(bids[0][0], asks[0][0], bids, asks)

    verdict = generate_scalp_verdict("SOLUSDT", tf3, tf5, cvd_meta, guard, ob, tick_size=0.01, funding_rate_pct=-0.04)
    assert "liquidity_overview" in verdict
    assert "prediction" in verdict["play_a"]
    assert "liquidity" in verdict["play_a"]
    assert "management" in verdict["play_a"]
    assert verdict["play_a"]["prediction"]["win_prob_pct"] > 0


@pytest.mark.asyncio
async def test_live_on_demand_routed_scalp_streams_lifecycle() -> None:
    """Verify Tab 2 routed /market/stream & /public/stream activate on demand and cleanly stop."""
    client = BinanceFuturesClient()
    events: List[str] = []

    async def _cb(ev_type: str, data: Dict[str, Any]) -> None:
        events.append(ev_type)

    mgr = OnDemandScalpStreamManager(client, on_scalp_event=_cb)
    try:
        assert mgr.is_running is False
        await mgr.activate("BTCUSDT")
        assert mgr.is_running is True

        deadline = time.time() + 10.0
        while time.time() < deadline:
            fc = mgr.frame_counts
            if fc["aggTrade"] > 0 and (fc["bookTicker"] > 0 or fc["depth10"] > 0):
                break
            await asyncio.sleep(0.3)

        assert "/market/stream" in mgr.market_url
        assert "/public/stream" in mgr.public_url or "/stream" in mgr.public_url
        assert mgr.frame_counts["aggTrade"] > 0
        assert (mgr.frame_counts["bookTicker"] + mgr.frame_counts["depth10"]) > 0

        # Switch back to Tab 1 => must cleanly deactivate
        await mgr.deactivate()
        assert mgr.is_running is False
        count_after_stop = mgr.frame_counts["aggTrade"]
        await asyncio.sleep(0.8)
        assert mgr.frame_counts["aggTrade"] == count_after_stop
    finally:
        await mgr.deactivate()
        await client.close()
