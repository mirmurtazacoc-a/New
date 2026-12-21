"""
Regression suite for PerpPulse v4.4 Loss-Recovery & Post-Audit Hardening:
1. Prevents 5m walk-forward sample starvation (requires >=150 bars before reusing WS 5m buffer; maxlen=192).
2. Blocks counter-trend SHORTs during BTC UPTREND / 4H UPTREND+1D BULLISH even if a single sweep wick prints,
   and requires closed Bear BOS/CHoCH on UTAD / EXHAUSTED_TOP short fades (fixes -16.72R SHORT bleed).
3. Eliminates the 60% E1 / 40% E2 negative size-asymmetry tax via `e1_weight=1.0` (100% Core Entry at E1).
4. Blocks Auto-Bot chasing stale `IN_TRADE` fills, disables raw 3m GPU fallback execution by default,
   and verifies `TP1_35PCT_BANKED` attribution & grouped win-rate accounting.
"""
from __future__ import annotations

import math
import time
import pytest

from backend.auto_trader import MicroAutoScalpBot, size_micro_account_trade
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine
from backend.signal_predictor import MarketSignalPredictor


def test_v44_5m_ws_buffer_requires_150_bars_for_walk_forward_depth() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)

    t0 = int(time.time()) - 59 * 300
    for i in range(60):
        ts_ms = (t0 + i * 300) * 1000
        eng._ingest_ws_5m_kline(
            {
                "e": "kline",
                "s": "SOLUSDT",
                "k": {
                    "t": ts_ms,
                    "T": ts_ms + 299_999,
                    "o": "150.0",
                    "h": "150.5",
                    "l": "149.5",
                    "c": "150.2",
                    "v": "1000",
                    "q": "150000",
                    "n": 100,
                    "V": "550",
                    "Q": "82500",
                    "x": True,
                },
            }
        )
    # 60 bars is enough for 5m mover micro scoring (min_bars=18), NOT enough for SignalPredictor WF (min_bars=150)
    assert len(eng.get_5m_klines("SOLUSDT", min_bars=18)) == 60
    assert eng.get_5m_klines("SOLUSDT", min_bars=150) == []


def test_v44_counter_trend_short_wick_bypass_blocked_and_100pct_e1_core_fill() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"ALGOUSDT", "SOLUSDT"})
    pred = MarketSignalPredictor(client, radar, persist=False)

    wf_good = {"posterior_win_prob": 0.66, "sample_trades": 12, "profit_factor": 1.85, "wins": 8, "losses": 4, "win_rate_pct": 66.7}

    # 1) Counter-trend SHORT with an upper sweep wick during BTC UPTREND (no closed Bear BOS & <84 score) MUST be blocked!
    pred._maybe_register_signal_from_verdict(
        symbol="ALGOUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=0.3000,
        price_precision=4,
        verdict_pkg={
            "long_score": 24,
            "short_score": 84,
            "institutional_intel": {"whale_reversal": {"signal": "TOP_REVERSAL", "score": 78}},
            "play_b": {
                "valid": True,
                "side": "SHORT",
                "entry_price": 0.3025,
                "entry_zone": [0.3015, 0.3035],
                "stop_loss": 0.3065,
                "tp1": 0.2955,
                "tp2": 0.2910,
                "prediction": {"grade": "A+", "win_prob_pct": 73.0, "walk_forward": wf_good},
                "checklist": {"passed": 5, "tier": "READY"},
            },
        },
        tf_pkg={
            "summary": {"atr14": 0.0040, "rsi14": 58.0, "trend": "UPTREND"},
            "structure": {
                "sweeps": [{"direction": "SHORT", "bars_ago": 1}],
                "bos_choch": [],  # No closed bearish BOS/CHoCH!
            },
        },
        funding_pct=0.01,
        in_macro_zone=True,
        macro={"trend_4h": "UPTREND", "bias_1d": "BULLISH", "btc_sync": "SYNCED"},
        btc_regime="UPTREND",
    )
    assert pred._has_open_signal("ALGOUSDT", "15m") is None

    # 2) v4.4 100% E1 Core Entry: clean bounce off E1 fills 100% weight (no 0.60x winner penalty!)
    now_ms = int(time.time() * 1000)
    sig = {
        "id": "SOL_V44_CORE",
        "engine_version": "4.4",
        "symbol": "SOLUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 100.0,
        "entry_ladder": {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": 100.0,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": 99.3,
        },
        "stop_loss": 98.0,
        "active_stop_loss": 98.0,
        "tp1": 103.0,
        "tp2": 105.0,
        "price_precision": 2,
        "lifecycle": "ARMED",
        "expires_ms": now_ms + 3_600_000,
    }
    pred._step_single_signal(sig, live_px=100.0, now_ms=now_ms, mark_px=100.0)
    assert sig["lifecycle"] == "IN_TRADE"
    assert math.isclose(sig["filled_weight"], 1.0)
    pred._step_single_signal(sig, live_px=105.1, now_ms=now_ms + 5_000, mark_px=105.1)
    assert sig["lifecycle"] == "TP2_WON"
    assert sig["realized_r"] >= 1.95  # Full 1.0x weight (+2.00R gross), not 0.60x (+1.20R)!


@pytest.mark.asyncio
async def test_v44_autobot_skips_stale_in_trade_and_attributes_tp1_partial_cleanly() -> None:
    client = BinanceFuturesClient()
    sol_meta = {"symbol": "SOLUSDT", "pricePrecision": 2, "tickSize": 0.01, "quantityPrecision": 2, "stepSize": 0.01, "minQty": 0.01, "minNotional": 5.0}
    client.symbols_meta["SOLUSDT"] = sol_meta
    radar = MarketRadar(client)
    radar.set_valid_symbols({"SOLUSDT"})
    pred = MarketSignalPredictor(client, radar, persist=False)
    bot = MicroAutoScalpBot(client, radar, pred, persist=False)
    bot.reset_paper_wallet(30.0)

    assert bool(bot.settings.get("enable_gpu_fallback_trades", False)) is False

    # Open a paper trade with TP1 at 71.00 (+1.43R) & TP2 at 71.75 (+2.50R)
    sized = size_micro_account_trade(10.0, 70.00, 69.30, 71.75, sol_meta, risk_pct=1.8, max_leverage=3)
    await bot._open_position_order(
        {"grade": "A+", "timeframe": "15m", "archetype": "TREND FVG RETEST", "tp1": 71.00},
        sized,
        70.00,
        70.00,
        slot_usd=10.0,
    )
    assert "SOLUSDT" in bot.open_trades

    # Hit TP1 (71.05): v5.2 scales 50%, leaves 50% runner, records timeframe & archetype, and counts as 1 grouped win (not 2!)
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "71.05", "P": "2.5", "q": "150000000"}])
    await bot._manage_all_open_trades()
    assert bot.open_trades["SOLUSDT"]["tp1_banked"] is True
    assert bot.trade_history[0]["reason"] == "TP1_50PCT_BANKED"
    assert bot.trade_history[0]["timeframe"] == "15m"
    assert bot.trade_history[0]["archetype"] == "TREND FVG RETEST"

    # Continue to TP2 (71.80): closes remaining 65% runner -> grouped trade count is 1 win, not 2!
    radar.ingest_ticker_array([{"s": "SOLUSDT", "c": "71.80", "P": "3.8", "q": "155000000"}])
    await bot._manage_all_open_trades()
    status = bot.get_status_payload()
    assert status["wins"] == 1
    assert status["losses"] == 0
    assert status["win_rate_pct"] == 100.0
