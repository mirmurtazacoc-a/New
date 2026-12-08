"""
Regression tests for v3.4:
1. Inverted Entry Ladder (E1 = 60% Core Entry, E2 = 40% Deep Discount) eliminating 0.40x winner adverse selection.
2. Removal of Top-10 positive OBI spoofing bonus + counter-move falling-knife entry rejection.
3. Auto-Bot `min_safe_stop` fee/tick floor and 45-minute post-STOP_LOSS anti-revenge coin cooldown.
4. `OnDemandScalpStreamManager` monotonic CVD seeding & symbol-switch accumulator reset.
"""
from __future__ import annotations

import time
from pathlib import Path

from backend.auto_trader import MicroAutoScalpBot, size_micro_account_trade
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.scalp_engine import OnDemandScalpStreamManager, generate_scalp_verdict
from backend.signal_predictor import MarketSignalPredictor


def _make_tf_bundle(tf: str, price: float, ema9: float, ema21: float, atr: float = 0.60, align: str = "BULL") -> dict:
    return {
        "timeframe": tf,
        "summary": {
            "last_close": price,
            "ema9": ema9,
            "ema21": ema21,
            "atr14": atr,
            "atr_pct": round((atr / max(price, 1e-9)) * 100.0, 3),
            "ema_alignment": align,
            "vwap": price - 0.15,
            "rsi14": 54.0,
            "rvol": 1.35,
        },
        "structure": {"trend": "UPTREND", "bos_events": [], "sweeps": []},
        "liquidity_map": {"short_liq_pools": [], "long_liq_pools": []},
    }


def test_v34_inverted_entry_ladder_no_obi_spoof_inflation_and_knife_guard():
    tf3 = _make_tf_bundle("3m", price=100.0, ema9=99.95, ema21=99.80, atr=0.60)
    tf5 = _make_tf_bundle("5m", price=100.0, ema9=99.92, ema21=99.75, atr=0.75)
    cvd_neutral = {"divergence": "NONE", "slope": "RISING"}
    guardrails = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "projected_zones": []}

    v_neutral_obi = generate_scalp_verdict(
        "SOLUSDT",
        tf3,
        tf5,
        cvd_neutral,
        guardrails,
        {"obi": 0.0, "spread_warning": False},
        tick_size=0.01,
    )
    v_spoof_obi = generate_scalp_verdict(
        "SOLUSDT",
        tf3,
        tf5,
        cvd_neutral,
        guardrails,
        {"obi": 0.42, "spread_warning": False},
        tick_size=0.01,
    )
    v_opposing_obi = generate_scalp_verdict(
        "SOLUSDT",
        tf3,
        tf5,
        cvd_neutral,
        guardrails,
        {"obi": -0.35, "spread_warning": False},
        tick_size=0.01,
    )

    # 1) Positive Top-10 OBI must NOT inflate long_score, whereas opposing heavy ask wall still penalizes
    assert v_spoof_obi["long_score"] == v_neutral_obi["long_score"]
    assert v_opposing_obi["long_score"] < v_neutral_obi["long_score"]

    # 2) Inverted Entry Ladder: E1 (60% Core Entry) is anchored at play_a.entry_price; E2 sits deeper toward SL
    play_a = v_neutral_obi["play_a"]
    ladder = play_a["entry_ladder"]
    assert ladder["e1_price"] == play_a["entry_price"]
    assert ladder["e2_price"] < ladder["e1_price"]
    assert ladder["e2_price"] > play_a["stop_loss"]

    # 3) Counter-move falling knife below EMA21 - 0.22*ATR without sweep reclaim cannot emit LONG_SCALP
    tf3_knife = _make_tf_bundle("3m", price=99.20, ema9=99.85, ema21=99.80, atr=0.60)
    v_knife = generate_scalp_verdict(
        "SOLUSDT",
        tf3_knife,
        tf5,
        cvd_neutral,
        guardrails,
        {"obi": 0.0, "spread_warning": False},
        tick_size=0.01,
    )
    assert v_knife["verdict"] != "LONG_SCALP"


def test_v34_autobot_min_safe_stop_and_post_sl_45m_cooldown(tmp_path: Path):
    sol_meta = {
        "symbol": "SOLUSDT",
        "pricePrecision": 2,
        "tickSize": 0.01,
        "quantityPrecision": 2,
        "stepSize": 0.01,
        "minQty": 0.01,
        "minNotional": 5.0,
    }
    # Razor-thin 0.24% stop (70.00 -> 69.83 = 17 ticks) gets eaten by fees/noise -> blocked!
    tight_res = size_micro_account_trade(
        equity_usdt=10.0,
        entry_price=70.00,
        stop_loss=69.83,
        take_profit=70.60,
        meta=sol_meta,
        risk_pct=1.6,
        max_leverage=3,
    )
    assert tight_res["eligible"] is False
    assert "too tight vs fees & tick size" in tight_res["reason"]

    # Healthy 1.0% stop (70.00 -> 69.30 = 70 ticks) passes cleanly
    good_res = size_micro_account_trade(
        equity_usdt=10.0,
        entry_price=70.00,
        stop_loss=69.30,
        take_profit=71.60,
        meta=sol_meta,
        risk_pct=1.6,
        max_leverage=3,
    )
    assert good_res["eligible"] is True

    # Post-STOP_LOSS cooldown must lock the coin out for 45 minutes (2,700,000 ms), not 90 seconds
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    predictor = MarketSignalPredictor(client, radar, persist=False)

    bot = MicroAutoScalpBot(client, radar, predictor, persist=False)
    now_ms = int(time.time() * 1000)
    bot.open_trades["SOLUSDT"] = {
        "id": "PAPER_SOL_1",
        "mode": "PAPER",
        "symbol": "SOLUSDT",
        "side": "LONG",
        "timeframe": "5m",
        "archetype": "4H/1D ZONE LIQ SWEEP",
        "grade": "A",
        "slot_usd": 10.0,
        "initial_risk_usd": 0.16,
        "entry_price": 70.00,
        "fill_price": 70.00,
        "qty": 0.22,
        "leverage": 2,
        "stop_loss": 69.30,
        "initial_stop_loss": 69.30,
        "tp1": 71.05,
        "take_profit": 71.60,
        "maker_fee_pct": 0.02,
        "taker_fee_pct": 0.05,
        "tick_size": 0.01,
        "price_precision": 2,
        "opened_ms": now_ms - 120_000,
    }
    bot._close_paper_trade("SOLUSDT", exit_price=69.30, reason="STOP_LOSS", is_taker_exit=True)
    rem_cd_ms = bot.symbol_cooldowns["SOLUSDT"] - int(time.time() * 1000)
    assert rem_cd_ms >= 44 * 60 * 1000


def test_v34_scalp_stream_monotonic_cvd_seeding():
    client = BinanceFuturesClient()

    async def _noop_sc(_ev: str, _d: dict) -> None:
        return None

    mgr = OnDemandScalpStreamManager(client, on_scalp_event=_noop_sc)
    mgr.seed_cvd_baseline([{"time": 1800, "value": 12500.0, "delta": 2500.0}])
    assert mgr.current_bar_open_sec == 1800
    assert mgr.cvd_base_prior_bars == 10000.0
    assert mgr.live_bar_agg_delta_usd == 2500.0

    # Simulate live WS advancing to bar 1980 before a slightly lagging REST snapshot arrives for bar 1800
    mgr.current_bar_open_sec = 1980
    mgr.cvd_base_prior_bars = 12500.0
    mgr.live_bar_agg_delta_usd = 900.0
    mgr.seed_cvd_baseline([{"time": 1800, "value": 12400.0, "delta": 2400.0}])

    # Must NOT roll current_bar_open_sec backwards to 1800!
    assert mgr.current_bar_open_sec == 1980
    assert mgr.live_bar_agg_delta_usd == 900.0
