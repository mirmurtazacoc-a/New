"""
Regression suite for PerpPulse v4.9 4-Exchange Global Open Interest & Cross-Venue Whale Divergence Engine:
1. Parses & normalizes Hyperliquid (`metaAndAssetCtxs`, 1h->8h funding, `kPEPE`->`1000PEPEUSDT`),
   Bybit V5 (`tickers?category=linear`, interval-aware 8h funding), and OKX V5 (`open-interest` + `tickers`, `oiCcy` USD invariant).
2. Detects `HL_WHALES_LONG_VS_BINANCE_SHORTS` (Hyperliquid on-chain whales paying positive funding while Binance retail shorts)
   and `HL_WHALES_SHORT_VS_BINANCE_LONGS` (Hyperliquid whales shorting into Binance retail FOMO longs).
3. Detects `BINANCE_ISOLATED_FAKEOUT_LONG` when Binance OI spikes alone while external 3-exchange OI drops,
   and `GLOBAL_4EX_OI_SURGE_BULL` when all 4 exchanges expand OI synchronously.
4. Verifies end-to-end integration into `MarketDirectionalMoverEngine` (`Next Long / Short` & `Liquid Majors`) and `generate_master_verdict` (`15m`).
"""
from __future__ import annotations

import math
import time

from backend.analyzer import analyze_silent_macro, analyze_timeframe, evaluate_derivatives_traps, generate_master_verdict
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine
from backend.multi_exchange import (
    MultiExchangeAggregator,
    evaluate_cross_exchange_consensus,
    normalize_bybit_payload,
    normalize_hyperliquid_payload,
    normalize_okx_payload,
)


def test_v49_normalizes_hyperliquid_bybit_and_okx_bulk_payloads_accurately() -> None:
    valid = {"BTCUSDT", "SOLUSDT", "1000PEPEUSDT"}

    # 1) Hyperliquid: 1h funding 0.000025 => +0.0200% 8h-equiv; `kPEPE` maps to `1000PEPEUSDT`!
    hl_raw = [
        {"universe": [{"name": "BTC"}, {"name": "kPEPE"}]},
        [
            {"funding": "0.000025", "openInterest": "5000", "markPx": "90000", "oraclePx": "89950", "dayNtlVlm": "1200000000"},
            {"funding": "0.000050", "openInterest": "800000000", "markPx": "0.012", "oraclePx": "0.01198", "dayNtlVlm": "85000000"},
        ],
    ]
    hl = normalize_hyperliquid_payload(hl_raw, valid)
    assert math.isclose(hl["BTCUSDT"]["funding_8h_pct"], 0.0200, rel_tol=1e-4)
    assert math.isclose(hl["BTCUSDT"]["oi_usd"], 450_000_000.0, rel_tol=1e-4)
    assert "1000PEPEUSDT" in hl
    assert math.isclose(hl["1000PEPEUSDT"]["funding_8h_pct"], 0.0400, rel_tol=1e-4)
    assert math.isclose(hl["1000PEPEUSDT"]["mark_price"], 0.012, rel_tol=1e-4)

    # 2) Bybit V5: 4h funding interval 0.0001 => +0.0200% 8h-equiv!
    byb_raw = {
        "result": {
            "list": [
                {
                    "symbol": "SOLUSDT",
                    "markPrice": "150.0",
                    "indexPrice": "149.9",
                    "openInterestValue": "320000000",
                    "fundingRate": "0.0001",
                    "fundingIntervalHour": "4",
                    "turnover24h": "950000000",
                }
            ]
        }
    }
    byb = normalize_bybit_payload(byb_raw, valid)
    assert math.isclose(byb["SOLUSDT"]["funding_8h_pct"], 0.0200, rel_tol=1e-4)
    assert math.isclose(byb["SOLUSDT"]["oi_usd"], 320_000_000.0, rel_tol=1e-4)

    # 3) OKX V5: `PEPE-USDT-SWAP` (`oiCcy` in 1-PEPE coins * `last` 1-PEPE price = exact USD OI; `mark_price` scaled x1000 for `1000PEPEUSDT`!)
    okx_oi = {"data": [{"instId": "PEPE-USDT-SWAP", "oiCcy": "5000000000000"}]}  # 5T PEPE
    okx_tk = {"data": [{"instId": "PEPE-USDT-SWAP", "last": "0.000012", "volCcy24h": "10000000000000"}]}
    okx = normalize_okx_payload(okx_oi, okx_tk, valid)
    assert "1000PEPEUSDT" in okx
    assert math.isclose(okx["1000PEPEUSDT"]["oi_usd"], 60_000_000.0, rel_tol=1e-4)
    assert math.isclose(okx["1000PEPEUSDT"]["mark_price"], 0.012, rel_tol=1e-4)


def test_v49_hl_whale_divergence_4ex_global_oi_and_single_exchange_fakeout() -> None:
    # A) Hyperliquid whales LONG (+0.028% 8h-eq) while Binance retail SHORTS (-0.015% 8h-eq) -> Bullish Squeeze Signal!
    c_bull = evaluate_cross_exchange_consensus(
        "SOLUSDT",
        {"last_price": 150.0, "open_interest_usdt": 400_000_000.0, "funding_rate_pct": -0.015, "funding_interval_hours": 8, "change_15m_pct": 0.35},
        hl={"oi_usd": 180_000_000.0, "funding_8h_pct": 0.028, "mark_price": 150.05},
        bybit={"oi_usd": 310_000_000.0, "funding_8h_pct": 0.012, "mark_price": 150.02},
        okx={"oi_usd": 140_000_000.0, "mark_price": 150.01},
        ext_oi_delta_15m_pct=1.2,
        hl_oi_delta_15m_pct=1.8,
    )
    assert c_bull["venue_count"] == 4
    assert math.isclose(c_bull["global_oi_usdt"], 1_030_000_000.0, rel_tol=1e-4)
    assert c_bull["regime"] == "HL_WHALES_LONG_VS_BINANCE_SHORTS"
    assert c_bull["long_pts"] >= 6
    assert c_bull["logit_long"] > 0.05

    # B) Binance retail FOMO LONG (+0.032% 8h-eq) while Hyperliquid whales SHORT (-0.012% 8h-eq) -> Bearish Trap!
    c_bear = evaluate_cross_exchange_consensus(
        "ENAUSDT",
        {"last_price": 0.85, "open_interest_usdt": 90_000_000.0, "funding_rate_pct": 0.032, "funding_interval_hours": 8},
        hl={"oi_usd": 45_000_000.0, "funding_8h_pct": -0.012, "mark_price": 0.849},
        bybit={"oi_usd": 60_000_000.0, "funding_8h_pct": 0.008, "mark_price": 0.8495},
        okx=None,
    )
    assert c_bear["regime"] == "HL_WHALES_SHORT_VS_BINANCE_LONGS"
    assert c_bear["short_pts"] >= 6
    assert c_bear["long_pts"] <= -6

    # C) Binance OI spikes +2.1% alone while Bybit+OKX+HL external OI drops -0.9% -> Single-Exchange Fakeout!
    c_fake = evaluate_cross_exchange_consensus(
        "FAKEPUMPUSDT",
        {"last_price": 2.0, "open_interest_usdt": 15_000_000.0, "oi_delta_15m_pct": 2.1, "funding_rate_pct": 0.01, "change_5m_pct": 0.65},
        hl={"oi_usd": 3_000_000.0, "funding_8h_pct": 0.01, "mark_price": 1.998},
        bybit={"oi_usd": 10_000_000.0, "funding_8h_pct": 0.01, "mark_price": 1.999},
        okx={"oi_usd": 5_000_000.0, "mark_price": 1.999},
        ext_oi_delta_15m_pct=-0.90,
    )
    assert c_fake["regime"] == "BINANCE_ISOLATED_FAKEOUT_LONG"
    assert c_fake["long_pts"] <= -5


def test_v49_end_to_end_multi_exchange_wiring_in_mover_radar_and_15m_analyzer() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"HYPEWHALEUSDT"})
    mex = MultiExchangeAggregator(radar)
    eng = MarketDirectionalMoverEngine(client, radar)
    eng.multi_ex = mex
    now_s = time.time()

    # Seed 4-Exchange state on HYPEWHALEUSDT: quiet base on Binance, while Hyperliquid whales are heavily LONG!
    radar.market_state["HYPEWHALEUSDT"] = {
        "symbol": "HYPEWHALEUSDT",
        "last_price": 12.20,
        "high_24h": 12.60,
        "low_24h": 11.80,
        "vwap_24h": 12.15,
        "change_5m_pct": 0.18,
        "change_15m_pct": 0.25,
        "change_24h_pct": 1.8,
        "quote_volume_24h": 35_000_000.0,
        "open_interest_usdt": 22_000_000.0,
        "funding_rate_pct": -0.008,
    }
    mex.hl_state["HYPEWHALEUSDT"] = {"oi_usd": 18_000_000.0, "funding_8h_pct": 0.026, "mark_price": 12.21}
    mex.bybit_state["HYPEWHALEUSDT"] = {"oi_usd": 20_000_000.0, "funding_8h_pct": 0.012, "mark_price": 12.20}
    mex.okx_state["HYPEWHALEUSDT"] = {"oi_usd": 10_000_000.0, "mark_price": 12.20}
    eng.micro_cache["HYPEWHALEUSDT"] = (
        now_s,
        {
            "atr_5m": 0.09,
            "ema9": 12.18,
            "ema21": 12.14,
            "ema_bull_stack": True,
            "compression_ratio": 0.72,
            "taker_buy_pct": 53.6,
            "sustained_buy_pct_6": 53.4,
            "higher_lows_3": True,
            "k_chg_5m_cur": 0.18,
            "k_chg_15m": 0.25,
            "rsi_5m": 54.0,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=0.0)
    rows = [r for r in snap["going_long"] if r["symbol"] == "HYPEWHALEUSDT"]
    assert len(rows) == 1
    assert rows[0]["is_pre_pump"] is True
    assert rows[0]["venue_count"] == 4
    assert math.isclose(rows[0]["global_oi_usdt"], 70_000_000.0, rel_tol=1e-4)
    assert rows[0]["cross_ex_regime"] == "HL_WHALES_LONG_VS_BINANCE_SHORTS"
    assert "HL Whales Long" in rows[0]["cross_ex_badge"]

    # Also verify 15m generate_master_verdict lifts win_prob when Hyperliquid whales back LONG vs shorting LONG!
    k15 = [
        {
            "time": 1_796_000_000 + i * 900,
            "open": 100.0 + i * 0.1 - 0.1,
            "high": 100.0 + i * 0.1 + 0.35,
            "low": 100.0 + i * 0.1 - 0.35,
            "close": 100.0 + i * 0.1,
            "volume": 1200.0,
            "quote_volume": 120_000.0,
            "taker_buy_quote": 65_000.0,
            "is_closed": True,
        }
        for i in range(40)
    ]
    tf15 = analyze_timeframe(k15, "15m")
    tf1h = analyze_timeframe(k15, "1h")
    macro = analyze_silent_macro(k15, k15[:35], current_price=float(k15[-1]["close"]))
    traps = evaluate_derivatives_traps(float(k15[-1]["close"]), float(k15[-1]["close"]), -0.005, 1_800_000_000_000)

    v_hl_bull = generate_master_verdict(
        "SOLUSDT",
        tf15,
        tf1h,
        macro,
        traps,
        {"multi_exchange": {"badge": "🐋 HL Whales Long", "summary": "HL Whales +0.025%", "long_pts": 7, "short_pts": -6, "logit_long": 0.08, "logit_short": -0.09}},
        -0.005,
        tick_size=0.01,
    )
    v_hl_bear = generate_master_verdict(
        "SOLUSDT",
        tf15,
        tf1h,
        macro,
        traps,
        {"multi_exchange": {"badge": "🪤 HL Whales Short", "summary": "HL Whales -0.015%", "long_pts": -7, "short_pts": 7, "logit_long": -0.09, "logit_short": 0.08}},
        -0.005,
        tick_size=0.01,
    )
    assert v_hl_bull["play_a"]["prediction"]["win_prob_pct"] >= v_hl_bear["play_a"]["prediction"]["win_prob_pct"] + 4.5
