"""Unit tests for the Binance Spot Trading Engine (backend/spot_engine.py)."""
from __future__ import annotations

import math

from backend.spot_engine import (
    calculate_spot_allocation,
    classify_spot_opportunity,
    is_tradable_spot_usdt,
)


def test_spot_pair_filter_blocks_stablecoins_and_leveraged_tokens() -> None:
    assert is_tradable_spot_usdt(
        {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT", "status": "TRADING", "isSpotTradingAllowed": True}
    ) is True
    assert is_tradable_spot_usdt(
        {"symbol": "USDCUSDT", "baseAsset": "USDC", "quoteAsset": "USDT", "status": "TRADING", "isSpotTradingAllowed": True}
    ) is False
    assert is_tradable_spot_usdt(
        {"symbol": "BTCUPUSDT", "baseAsset": "BTCUP", "quoteAsset": "USDT", "status": "TRADING", "isSpotTradingAllowed": True}
    ) is False
    assert is_tradable_spot_usdt(
        {"symbol": "EURUSDT", "baseAsset": "EUR", "quoteAsset": "USDT", "status": "TRADING", "isSpotTradingAllowed": True}
    ) is False


def test_spot_allocation_zero_liquidation_and_bnb_fee_discount() -> None:
    # $1,000 portfolio, 20% allocation ($200), BNB 25% discount (0.075% fee vs 0.100% standard)
    bnb_res = calculate_spot_allocation(
        portfolio_usdt=1000.0,
        allocation_pct=20.0,
        entry_price=100.0,
        stop_loss=94.0,
        tp1=108.0,
        tp2=116.0,
        bnb_discount=True,
        step_size=0.001,
    )
    std_res = calculate_spot_allocation(
        portfolio_usdt=1000.0,
        allocation_pct=20.0,
        entry_price=100.0,
        stop_loss=94.0,
        tp1=108.0,
        tp2=116.0,
        bnb_discount=False,
        step_size=0.001,
    )
    assert bnb_res["valid"] is True
    assert bnb_res["liquidation_price"] is None
    assert math.isclose(bnb_res["fee_rate_pct"], 0.075)
    assert math.isclose(std_res["fee_rate_pct"], 0.10)
    assert bnb_res["round_trip_fees_usd"] < std_res["round_trip_fees_usd"]
    assert bnb_res["net_profit_tp2_usd"] > std_res["net_profit_tp2_usd"] > 0


def test_spot_opportunity_phases_and_whale_spot_accumulation() -> None:
    # Dip buy with negative perp funding => WHALE SPOT ACCUMULATION + ACCUMULATION_DIP_BUY
    dip = classify_spot_opportunity(
        {
            "lastPrice": "94.5",
            "highPrice": "104.0",
            "lowPrice": "92.0",
            "weightedAvgPrice": "98.0",
            "priceChangePercent": "-5.2",
            "quoteVolume": "85000000",
        },
        perp_state={"mark_price": 94.3, "funding_rate_pct": -0.045},
    )
    assert dip["phase"] == "ACCUMULATION_DIP_BUY"
    assert "WHALE SPOT ACCUMULATION" in dip["flow_tag"]

    # Overextended +28% rally => TAKE_PROFIT_ZONE
    ext = classify_spot_opportunity(
        {
            "lastPrice": "1.28",
            "highPrice": "1.35",
            "lowPrice": "0.98",
            "weightedAvgPrice": "1.18",
            "priceChangePercent": "28.5",
            "quoteVolume": "45000000",
        },
        perp_state={"mark_price": 1.28, "funding_rate_pct": 0.05},
    )
    assert ext["phase"] == "TAKE_PROFIT_ZONE"
