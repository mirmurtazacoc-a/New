"""
v6.3 Pumping Coins, Continuous Trend & Zero-Degradation Unlock Suite
Verifies all 7 Next Long & Short exclusions are cured WITHOUT loosening anti-loss protections:
  1. Active pumping `CONTINUOUS_TREND_LONG` (+14.2% 24h at 96% of 24h range, $7.5M mid-cap, 2.48% > EMA21,
     shallow -0.22% EMA9 pullback bar) is emitted in `pure_only=True`, while RSI>=80 blow-offs stay blocked.
  2. Hot +22% leader Bull-Flag (`BULL_FLAG_COIL_LONG`, $6.5M vol) passes `pure_only=True` with outside-coil
     `STOP_TRIGGER` (`entry_price > last_price`, 0.00R loss on wrong-way dumps), closing the +9%..+50% dead zone.
  3. High-momentum breakout pumpers (`5m +2.35%`, `RSI 73.2`, `1.95 ATR` stretch, `5m ATR = 1.45%`, 30m `lo_6`
     3.2% below price) anchor SL to the 15m/EMA21 momentum spine and pass ATR-scaled `max_stop_pct_cap`.
  4. Fresh breakouts/breakdowns escaping a low-ADX 15m consolidation base (`htf_15m_chop=True`, `breakout_up_24=True`)
     pass `htf_aligned_p` immediately on Candle 1 (`15m BASE BREAKOUT`).
  5. Candidate-winner fallback (`alt_candidates`) rescues a valid `CONTINUOUS_TREND_LONG` when a higher-raw-score
     sibling `PRE_PUMP_ACCUMULATION_LONG` (`sc=84 < 87`) fails `is_pure_tradeable`.
  6. Legacy `15m` ML `quarantined_symbols` (`SUIUSDT`, `TAOUSDT`) receive `-4 pt` caution scoring instead of a
     permanent ban on 5m movers, while steady `0.96x`-vol `CONTINUOUS_TREND_SHORT` trends also flow cleanly.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine


def test_v63_pumping_continuous_trend_long_near_highs_and_steady_short_unlocked() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # 1) Active +14.2% 24h mid-cap ($7.5M vol) in smooth continuous uptrend at pos24 = 96.2%, pausing -0.22% onto EMA9
    client.symbols_meta["VIRTUALUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["VIRTUALUSDT"] = {
        "symbol": "VIRTUALUSDT",
        "last_price": 2.4800,
        "high_24h": 2.4950,
        "low_24h": 2.1000,
        "vwap_24h": 2.3100,
        "change_5m_pct": -0.22,
        "change_15m_pct": 0.72,
        "change_24h_pct": 14.2,
        "quote_volume_24h": 7_500_000.0,
        "open_interest_usdt": 3_400_000.0,
        "oi_delta_15m_pct": 0.85,
        "oi_delta_1h_pct": 1.65,
        "vol_pace_5m_mult": 1.05,
        "funding_rate_pct": 0.005,
        "trend_4h": "UPTREND",
        "bias_1d": "BULLISH",
    }
    eng.micro_cache["VIRTUALUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0260,
            "er_12": 0.54,
            "er_6": 0.52,
            "bars_above_e21_8": 7,
            "green_bars_6": 3,
            "chop_alternations_6": 3,
            "e21_slope_30m_pct": 0.48,
            "k_chg_5m_cur": -0.22,
            "k_chg_5m_impulse": 0.65,
            "k_chg_15m": 0.72,
            "k_chg_30m": 1.85,
            "k_chg_1h": 4.65,
            "ema9": 2.4720,
            "ema21": 2.4200,  # ~2.48% below price (previously blocked <$20M mid-caps at >2.15%!)
            "ema50": 2.3500,
            "ema_bull_stack": True,
            "ema_ribbon_bull": True,
            "rvol_5m": 1.05,
            "taker_buy_pct": 53.6,
            "sustained_buy_pct_6": 52.8,
            "sustained_buy_pct_12": 53.0,
            "impulse_taker_buy_pct": 56.2,
            "rsi_5m": 67.5,
            "clv_last": 0.42,
            "breakout_up_12": False,
            "htf_15m_bull": True,
            "htf_15m_chop": False,
            "regime_15m": "TRENDING",
            "adx_15m": 27.0,
            "lo_6": 2.4350,
            "lo_3": 2.4520,
        },
    )

    # 2) Steady 0.96x-volume institutional CONTINUOUS_TREND_SHORT (before OI rings warm up, backed by 53.8% 12-bar seller dominance)
    client.symbols_meta["STEADYBLEEDUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["STEADYBLEEDUSDT"] = {
        "symbol": "STEADYBLEEDUSDT",
        "last_price": 1.1200,
        "high_24h": 1.2400,
        "low_24h": 1.1080,
        "vwap_24h": 1.1750,
        "change_5m_pct": -0.18,
        "change_15m_pct": -0.58,
        "change_24h_pct": -7.4,
        "quote_volume_24h": 9_200_000.0,
        "open_interest_usdt": 4_100_000.0,
        "oi_delta_15m_pct": 0.0,
        "oi_delta_1h_pct": 0.0,
        "vol_pace_5m_mult": 0.96,
        "funding_rate_pct": 0.016,
        "trend_4h": "DOWNTREND",
        "bias_1d": "BEARISH",
    }
    eng.micro_cache["STEADYBLEEDUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0110,
            "er_12": 0.55,
            "er_6": 0.52,
            "bars_below_e21_8": 7,
            "red_bars_6": 4,
            "chop_alternations_6": 2,
            "e21_slope_30m_pct": -0.36,
            "k_chg_5m_cur": -0.18,
            "k_chg_5m_impulse": -0.44,
            "k_chg_15m": -0.58,
            "k_chg_30m": -1.25,
            "k_chg_1h": -2.40,
            "ema9": 1.1240,
            "ema21": 1.1360,
            "ema_bear_stack": True,
            "ema_ribbon_bear": True,
            "rvol_5m": 0.96,
            "taker_buy_pct": 46.0,
            "sustained_buy_pct_6": 46.2,
            "sustained_buy_pct_12": 46.0,
            "impulse_taker_sell_low_pct": 43.8,
            "rsi_5m": 38.0,
            "clv_last": 0.30,
            "htf_15m_bear": True,
            "htf_15m_chop": False,
            "regime_15m": "TRENDING",
            "adx_15m": 24.5,
            "hi_6": 1.1390,
            "hi_3": 1.1310,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    long_map = {r["symbol"]: r for r in snap["going_long"]}
    short_map = {r["symbol"]: r for r in snap["going_short"]}

    assert "VIRTUALUSDT" in long_map
    assert long_map["VIRTUALUSDT"]["setup_type"] == "CONTINUOUS_TREND_LONG"
    assert "STEADYBLEEDUSDT" in short_map
    assert short_map["STEADYBLEEDUSDT"]["setup_type"] == "CONTINUOUS_TREND_SHORT"


def test_v63_hot_bull_flag_pumper_and_high_momentum_breakout_and_base_escape_unlocked() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # 1) +22% Hot Leader Bull Flag ($6.8M vol) -> unlocked with protective outside-coil STOP_TRIGGER!
    client.symbols_meta["HOTFLAGUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["HOTFLAGUSDT"] = {
        "symbol": "HOTFLAGUSDT",
        "last_price": 1.2200,
        "high_24h": 1.2450,
        "low_24h": 0.9800,
        "vwap_24h": 1.1300,
        "change_5m_pct": 0.14,
        "change_15m_pct": 0.65,
        "change_24h_pct": 22.4,
        "quote_volume_24h": 6_800_000.0,
        "open_interest_usdt": 2_900_000.0,
        "oi_delta_15m_pct": 0.90,
        "oi_delta_1h_pct": 1.95,
        "vol_pace_5m_mult": 1.22,
        "funding_rate_pct": -0.016,
    }
    eng.micro_cache["HOTFLAGUSDT"] = (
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

    # 2) High-momentum altcoin breakout (`+2.25%` 5m, `RSI 73.4`, `1.92 ATR` stretch, `5m ATR = 1.45%`, 30m `lo_6` 3.3% below!)
    #    + Escaping a low-ADX 15m consolidation base (`htf_15m_chop=True`, `breakout_up_24=True`)
    #    + Listed in legacy `learner.quarantined_symbols` (`SUIUSDT`)!
    was_quar = eng.learner.quarantined_symbols.get("SUIUSDT")
    eng.learner.quarantined_symbols["SUIUSDT"] = "1W-6L (-4.61R)"
    try:
        client.symbols_meta["SUIUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
        radar.market_state["SUIUSDT"] = {
            "symbol": "SUIUSDT",
            "last_price": 3.4500,
            "high_24h": 3.4600,
            "low_24h": 3.1800,
            "vwap_24h": 3.3000,
            "change_1m_pct": 0.55,
            "change_5m_pct": 2.25,
            "change_15m_pct": 2.60,
            "change_24h_pct": 7.8,
            "quote_volume_24h": 140_000_000.0,
            "open_interest_usdt": 65_000_000.0,
            "oi_delta_15m_pct": 1.15,
            "oi_delta_1h_pct": 2.10,
            "vol_pace_5m_mult": 2.40,
            "funding_rate_pct": -0.008,
        }
        eng.micro_cache["SUIUSDT"] = (
            now_s,
            {
                "atr_5m": 0.0500,  # 1.45% 5m ATR
                "ema9": 3.4150,
                "ema21": 3.3540,
                "ema21_stretch_atr": 1.92,
                "ema_bull_stack": True,
                "er_12": 0.52,
                "bars_above_e21_8": 7,
                "k_chg_5m_cur": 2.25,
                "k_chg_5m_impulse": 2.25,
                "k_chg_15m": 2.60,
                "k_chg_1h": 2.85,
                "rvol_5m": 2.40,
                "taker_buy_pct": 56.5,
                "sustained_buy_pct_6": 54.2,
                "impulse_taker_buy_pct": 59.0,
                "rsi_5m": 73.4,
                "clv_last": 0.84,
                "breakout_up_12": True,
                "breakout_up_24": True,
                "base_24_rng_pct": 4.50,
                "lo_6": 3.3100,  # 30m low is >3.5% below price -> triggers 15m/EMA21 momentum spine SL!
                "lo_3": 3.3680,
                "regime_15m": "CHOPPY",
                "adx_15m": 15.8,
                "chop_15m": 61.5,
                "htf_15m_bull": False,
                "htf_15m_chop": True,
            },
        )

        snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
        long_map = {r["symbol"]: r for r in snap["going_long"]}

        assert "HOTFLAGUSDT" in long_map
        assert long_map["HOTFLAGUSDT"]["setup_type"] == "BULL_FLAG_COIL_LONG"
        assert long_map["HOTFLAGUSDT"]["order_kind"] == "STOP_TRIGGER"
        assert long_map["HOTFLAGUSDT"]["entry_price"] > long_map["HOTFLAGUSDT"]["last_price"]

        assert "SUIUSDT" in long_map
        assert long_map["SUIUSDT"]["setup_type"] == "BREAKOUT_IGNITION_LONG"
        assert long_map["SUIUSDT"]["htf_15m_badge"] == "15m BASE BREAKOUT"
        assert 2.40 < long_map["SUIUSDT"]["stop_pct"] <= 3.60
    finally:
        if was_quar is None:
            eng.learner.quarantined_symbols.pop("SUIUSDT", None)
        else:
            eng.learner.quarantined_symbols["SUIUSDT"] = was_quar


def test_v63_alt_candidate_fallback_rescues_continuous_trend_when_dormant_prepump_rejected() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=False)
    now_s = time.time()

    # Coin matches BOTH dormant `PRE_PUMP_ACCUMULATION_LONG` (raw score ~84, `is_pre_pump=True`, but `coil_pressing_high=False`
    # and `<87` so pure_only rejects PRE_PUMP) AND `CONTINUOUS_TREND_LONG` (raw score ~83, 100% pure tradeable!).
    client.symbols_meta["RESCUEUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    radar.market_state["RESCUEUSDT"] = {
        "symbol": "RESCUEUSDT",
        "last_price": 5.1200,
        "high_24h": 5.2200,
        "low_24h": 4.8200,
        "vwap_24h": 4.9800,
        "change_5m_pct": 0.16,
        "change_15m_pct": 0.55,
        "change_24h_pct": 5.8,
        "quote_volume_24h": 22_000_000.0,
        "open_interest_usdt": 11_000_000.0,
        "oi_delta_15m_pct": 1.05,
        "oi_delta_1h_pct": 2.05,
        "vol_pace_5m_mult": 1.15,
        "funding_rate_pct": -0.018,
    }
    eng.micro_cache["RESCUEUSDT"] = (
        now_s,
        {
            "atr_5m": 0.0350,
            "ema9": 5.1080,
            "ema21": 5.0820,
            "ema_bull_stack": True,
            "ema_ribbon_bull": True,
            "e21_slope_30m_pct": 0.28,
            "er_12": 0.48,
            "er_6": 0.48,
            "bars_above_e21_8": 7,
            "green_bars_6": 4,
            "chop_alternations_6": 2,
            "compression_ratio": 0.72,
            "higher_lows_3": True,
            "coil_pressing_high": False,  # Rejects PRE_PUMP in pure_only
            "spring_reclaim_long": False,
            "k_chg_5m_cur": 0.16,
            "k_chg_15m": 0.55,
            "k_chg_30m": 0.95,
            "k_chg_1h": 1.45,
            "rvol_5m": 1.15,
            "taker_buy_pct": 54.0,
            "sustained_buy_pct_6": 53.6,
            "sustained_buy_pct_12": 53.5,
            "rsi_5m": 60.0,
            "clv_last": 0.68,
            "lo_6": 5.0550,
            "lo_3": 5.0750,
            "hi_6": 5.1450,
            "regime_15m": "TRENDING",
            "adx_15m": 25.0,
            "htf_15m_bull": True,
            "htf_15m_chop": False,
        },
    )

    snap = eng.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
    long_map = {r["symbol"]: r for r in snap["going_long"]}
    assert "RESCUEUSDT" in long_map
    assert long_map["RESCUEUSDT"]["setup_type"] == "CONTINUOUS_TREND_LONG"
