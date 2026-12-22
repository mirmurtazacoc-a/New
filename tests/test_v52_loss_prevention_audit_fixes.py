"""
Comprehensive Regression Suite for PerpPulse v5.2 Capital-Protection & Loss-Prevention Overhaul:
1. Real Binance `open_ms` / `time` kline wick envelope detection across Radar, Predictor, and MoverRadar
2. Resting-limit fill price integrity (no wick-bottom fill distortion) + `+0.85R` BE+Fees lock + `+0.60R` half-risk shield
3. Altcoin noise-safe stop-loss floors, `market_regime` + 5m ADX/CHOP population, & `THESIS_ABORT` responsiveness
4. `OnlineTradingModelLearner` zeroed missingness weights (`has_obi == 0.0`) & negative-cumulative-R archetype quarantine
5. `CONTINUOUS_TREND` climax overextension veto, `htf_wall_blocked` hard veto, & structural `swing_sl` preservation
6. `Auto-Bot` noise-safe stop floor, `50%` TP1 banking, `+0.85R` BE lock, & `-5022` `GTX` passive re-quote
7. `multi_exchange.py` `10000SATS` / `1000000MOG` scaling, `150s` staleness TTL, & partial-dropout OI delta immunity
"""
from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from backend.auto_trader import BinanceSignedExecutor, MicroAutoScalpBot, size_micro_account_trade
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    _apply_institutional_post_overlays,
    evaluate_directional_mover,
)
from backend.multi_exchange import (
    MultiExchangeAggregator,
    evaluate_cross_exchange_consensus,
    map_base_to_binance_symbol,
)
from backend.online_learner import FEATURE_NAMES, OnlineTradingModelLearner
from backend.scalp_engine import analyze_scalp_timeframe
from backend.signal_predictor import MarketSignalPredictor


def test_v52_open_ms_kline_envelope_works_across_all_three_engines() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    movers = MarketDirectionalMoverEngine(client, radar)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = movers

    base_ms = 1_790_000_000_000
    # Real Binance klines use `open_ms` and `time` (NO `open_time` key!)
    radar.kline_15m_buffers["SOLUSDT"] = deque(
        [{"time": (base_ms + 60_000) // 1000, "open_ms": base_ms + 60_000, "high": 156.5, "low": 144.2, "is_closed": True}],
        maxlen=40,
    )
    env_r = radar.get_price_envelope_since("SOLUSDT", base_ms, fallback_px=150.0, fallback_mark=150.0, exclusive=True)
    assert env_r["high"] == 156.5
    assert env_r["low"] == 144.2
    assert env_r["mark_low"] == 144.2

    movers.kline_5m_buffers["ENAUSDT"] = deque(
        [{"time": (base_ms + 30_000) // 1000, "open_ms": base_ms + 30_000, "high": 1.09, "low": 0.91, "is_closed": True}],
        maxlen=40,
    )
    sig = {
        "id": "ENA_TEST",
        "symbol": "ENAUSDT",
        "lifecycle": "IN_TRADE",
        "filled_ms": base_ms,
        "created_ms": base_ms - 10_000,
    }
    env_p = pred._get_causal_signal_envelope(sig, live_px=1.00, sl_px_chk=1.00, now_ms=base_ms + 90_000)
    assert env_p["high"] == 1.09
    assert env_p["low"] == 0.91

    radar.market_state["ENAUSDT"] = {"last_price": 1.00}
    movers.tracked_outcomes["MOV_1"] = {
        "id": "MOV_1",
        "symbol": "ENAUSDT",
        "direction": "LONG",
        "setup_type": "PRE_PUMP_ACCUMULATION_LONG",
        "status": "IN_TRADE",
        "entry_price": 1.00,
        "stop_loss": 0.95,
        "tp1": 1.07,
        "tp2": 1.13,
        "created_ms": base_ms - 10_000,
        "filled_ms": base_ms,
    }
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 90_000)
    assert movers.tracked_outcomes["MOV_1"]["status"] == "STOPPED"
    # Includes fee deduction on realized_r (worse than -1.00 gross)
    assert float(movers.tracked_outcomes["MOV_1"]["realized_r"]) < -1.00


def test_v52_resting_limit_fill_and_085r_be_lock_and_060r_half_risk() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred = MarketSignalPredictor(client, radar, persist=False)

    # 1) Resting limit fills strictly at `entry_price` (NOT crash wick bottom `lo_px`)
    sig = {
        "id": "LINKUSDT_15m_LONG_1000",
        "symbol": "LINKUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 10.00,
        "entry_zone": [9.95, 10.05],
        "stop_loss": 9.80,
        "active_stop_loss": 9.80,
        "tp1": 10.30,
        "tp2": 10.50,
        "price_precision": 3,
        "created_ms": 1_000_000,
        "expires_ms": 2_000_000,
        "lifecycle": "ARMED",
    }
    # Drops to 9.85 (above SL 9.80, well below limit 10.00) -> fills at 10.00, NOT 9.85!
    pred._step_single_signal(sig, live_px=9.85, now_ms=1_010_000, mark_px=9.85)
    assert sig["lifecycle"] == "IN_TRADE"
    assert sig["fill_price"] == 10.00

    # 2) Reaches +0.90R (10.18 < TP1 10.30) -> v5.3 lets winners breathe (no premature +0.03R BE choke), then locks BE at TP1!
    pred._step_single_signal(sig, live_px=10.18, now_ms=1_030_000, mark_px=10.18)
    assert sig["lifecycle"] == "IN_TRADE"
    assert not bool(sig.get("be_locked"))

    pred._step_single_signal(sig, live_px=10.31, now_ms=1_045_000, mark_px=10.31)
    assert sig["lifecycle"] == "TP1_LOCKED"
    assert sig["active_stop_loss"] == 10.00

    # Reverses all the way back past entry after TP1 -> closes as real banked win `TP1_BE_WIN` (~+0.67R net)!
    pred._step_single_signal(sig, live_px=9.95, now_ms=1_060_000, mark_px=9.95)
    assert sig["lifecycle"] == "TP1_BE_WIN"
    assert float(sig["realized_r"]) >= 0.70
    assert float(sig["realized_r_net"]) >= 0.60

    # 3) Loose downside cushion shield (v5.3): reaches +1.10R then fades to +0.10R -> SL tightens to -0.35R (19.86)
    sig2 = {
        "id": "AVAXUSDT_15m_LONG_1000",
        "symbol": "AVAXUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 20.00,
        "fill_price": 20.00,
        "filled_weight": 1.0,
        "stop_loss": 19.60,
        "active_stop_loss": 19.60,
        "tp1": 20.60,
        "tp2": 21.00,
        "price_precision": 3,
        "created_ms": 1_000_000,
        "filled_ms": 1_005_000,
        "lifecycle": "IN_TRADE",
    }
    pred._step_single_signal(sig2, live_px=20.44, now_ms=1_015_000, mark_px=20.44)
    pred._step_single_signal(sig2, live_px=20.04, now_ms=1_025_000, mark_px=20.04)
    assert sig2["half_risk_locked"] is True
    assert sig2["ratchet_stage"] == "CUSHION_105R"
    assert sig2["active_stop_loss"] == 19.86
    pred._step_single_signal(sig2, live_px=19.84, now_ms=1_035_000, mark_px=19.84)
    assert sig2["lifecycle"] == "STOPPED"
    assert abs(float(sig2["realized_r"]) - (-0.35)) < 0.01


def test_v52_5m_scalp_summary_populates_adx_chop_and_market_regime() -> None:
    candles: List[Dict[str, Any]] = []
    px = 50.0
    for i in range(40):
        c = px * (1.002 if i % 3 != 0 else 0.999)
        candles.append(
            {
                "time": 1_750_000_000 + i * 300,
                "open_ms": (1_750_000_000 + i * 300) * 1000,
                "open": px,
                "high": max(px, c) * 1.001,
                "low": min(px, c) * 0.999,
                "close": c,
                "volume": 1000.0,
                "is_closed": True,
            }
        )
        px = c
    tf5 = analyze_scalp_timeframe(candles, "5m")
    s5 = tf5["summary"]
    assert s5["adx14"] is not None
    assert s5["chop14"] is not None
    assert s5["market_regime"] != ""
    assert s5["market_regime"] == s5["vol_regime"]


def test_v52_ml_missingness_weights_zeroed_and_bleed_archetype_quarantined(tmp_path: Path) -> None:
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "ledger.jsonl",
        model_path=tmp_path / "model.json",
        auto_bootstrap=False,
    )
    now_ms = 1_790_000_000_000
    # Seed 24 trades: 18 `WHALE BOTTOM SPRING` (5W/13L = 27.8% WR, -10.0R) + 6 strong winners with has_obi=1
    for i in range(24):
        is_spring = i < 18
        is_win = (i in (0, 4, 8, 12, 16)) if is_spring else True
        feats = {k: 0.0 for k in FEATURE_NAMES}
        feats["has_full_context"] = 1.0
        feats["has_walk_forward"] = 1.0
        feats["has_obi"] = 0.0 if (i % 2 == 0) else 1.0
        feats["confluence_norm"] = 0.8 if not is_spring else 0.3
        learner.samples_by_id[f"PRED_S{i}"] = {
            "sample_id": f"PRED_S{i}",
            "source": "PREDICTED_TRADES",
            "symbol": f"COIN{i % 6}USDT",
            "timeframe": "15m",
            "side": "LONG",
            "archetype": "🐋 WHALE BOTTOM SPRING" if is_spring else "LIQUIDITY SWEEP REVERSAL",
            "grade": "A",
            "heuristic_prob": 0.62,
            "realized_r": 1.1 if is_win else -1.15,
            "win": 1 if is_win else 0,
            "net_pnl_usd": 0.2 if is_win else -0.2,
            "resolved_ms": now_ms + i * 60_000,
            "features": feats,
        }
    learner.train_and_validate()
    for mf in ("has_full_context", "has_walk_forward", "has_obi"):
        assert float(learner.log_weights[FEATURE_NAMES.index(mf)]) == 0.0
        assert float(learner.ridge_weights[FEATURE_NAMES.index(mf)]) == 0.0
    assert "🐋 WHALE BOTTOM SPRING" in learner.quarantined_archetypes


def test_v52_mover_climax_veto_and_htf_wall_hard_block() -> None:
    # 1) Exhausted RSI 86 + +14% 24h + 99% pos24 MUST be vetoed on CONTINUOUS_TREND_LONG
    st_climax = {
        "symbol": "TOPPEDUSDT",
        "last_price": 1.20,
        "high_24h": 1.205,
        "low_24h": 1.00,
        "vwap_24h": 1.10,
        "change_5m_pct": 0.35,
        "change_15m_pct": 1.10,
        "change_24h_pct": 14.5,
        "quote_volume_24h": 18_000_000.0,
        "vol_pace_5m_mult": 1.3,
        "funding_rate_pct": 0.005,
        "oi_delta_1h_pct": 1.2,
    }
    mc_climax = {
        "atr_5m": 0.008,
        "ema9": 1.19,
        "ema21": 1.175,
        "ema_bull_stack": True,
        "ema_ribbon_bull": True,
        "e21_slope_30m_pct": 0.55,
        "er_12": 0.72,
        "er_6": 0.78,
        "bars_above_e21_8": 8,
        "green_bars_6": 6,
        "chop_alternations_6": 0,
        "k_chg_5m_cur": 0.35,
        "k_chg_15m": 1.10,
        "k_chg_30m": 1.90,
        "k_chg_1h": 3.40,
        "sustained_buy_pct_6": 55.0,
        "sustained_buy_pct_12": 54.0,
        "rsi_5m": 86.0,
        "clv_last": 0.70,
    }
    res = evaluate_directional_mover(st_climax, micro=mc_climax)
    assert res["setup_type"] != "CONTINUOUS_TREND_LONG"

    # 2) `htf_wall_blocked` (<0.75% under 4H ceiling) returns NEUTRAL instead of high-score UI trap!
    winner = {"direction": "LONG", "stage": "IGNITING_NOW", "setup_type": "BREAKOUT_IGNITION_LONG", "badge": "X", "score": 92, "readiness_pct": 92, "reason": "ok", "playbook": ""}
    blocked = _apply_institutional_post_overlays(winner, {"symbol": "ENAUSDT", "htf_ceiling_dist_pct": 0.35, "htf_ceiling_tf": "4H"}, {})
    assert blocked["direction"] == "NEUTRAL"
    assert blocked["score"] == 0
    assert blocked["htf_wall_blocked"] is True


def test_v52_autobot_stop_floor_50pct_tp1_085r_be_and_gtx_passive_requote(tmp_path: Path) -> None:
    meta = {
        "symbol": "ALTUSDT",
        "minNotional": 5.0,
        "stepSize": 1.0,
        "minQty": 1.0,
        "quantityPrecision": 0,
        "pricePrecision": 4,
        "tickSize": 0.0001,
    }
    # 0.65% stop on altcoin must now be rejected (altcoin floor is 0.80%)
    too_tight = size_micro_account_trade(30.0, 1.0000, 0.9935, 1.0200, meta, risk_pct=1.8, max_leverage=3)
    assert too_tight["eligible"] is False

    # BTC mega-major allows 0.50% stop (>=0.44% floor)
    btc_meta = {**meta, "symbol": "BTCUSDT", "pricePrecision": 1, "tickSize": 0.1, "stepSize": 0.001, "minQty": 0.001, "quantityPrecision": 3}
    btc_ok = size_micro_account_trade(300.0, 90000.0, 89550.0, 91000.0, btc_meta, risk_pct=1.8, max_leverage=3)
    assert btc_ok["eligible"] is True

    # Test +0.85R BE lock & 50% TP1 banking in `_step_paper_slot`
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    pred_b = MarketSignalPredictor(client, radar, persist=False)
    bot = MicroAutoScalpBot(client, radar, pred_b, persist=False)
    bot.paper_equity = 100.0
    bot.open_trades["ENAUSDT"] = {
        "id": "PAPER_ENA_1",
        "mode": "PAPER",
        "slot_usd": 30.0,
        "symbol": "ENAUSDT",
        "side": "LONG",
        "timeframe": "5m",
        "grade": "A",
        "archetype": "TREND FVG RETEST",
        "status": "IN_POSITION",
        "qty": 100.0,
        "qty_str": "100",
        "leverage": 3,
        "notional_usd": 100.0,
        "margin_usd": 33.3,
        "entry_price": 1.0000,
        "fill_price": 1.0000,
        "stop_loss": 0.9900,
        "initial_stop_loss": 0.9900,
        "tp1": 1.0145,
        "tp1_banked": False,
        "take_profit": 1.0235,
        "breakeven_price": 1.0008,
        "be_locked": False,
        "trailing_active": False,
        "price_precision": 4,
        "tick_size": 0.0001,
        "maker_fee_pct": 0.02,
        "taker_fee_pct": 0.05,
        "opened_ms": 1_000_000,
        "filled_ms": 1_000_000,
        "expires_ms": 2_000_000,
        "initial_risk_usd": 1.00,
        "tp1_realized_pnl_usd": 0.0,
    }
    # +0.90R -> locks BE+Fees
    bot._step_paper_slot("ENAUSDT", bot.open_trades["ENAUSDT"], 1.0090, 1_020_000)
    assert bot.open_trades["ENAUSDT"]["be_locked"] is True
    assert bot.open_trades["ENAUSDT"]["stop_loss"] == 1.0008

    # Hits TP1 (1.0145) -> banks 50% (50 qty left)
    bot._step_paper_slot("ENAUSDT", bot.open_trades["ENAUSDT"], 1.0145, 1_040_000)
    assert bot.open_trades["ENAUSDT"]["tp1_banked"] is True
    assert bot.open_trades["ENAUSDT"]["qty"] == 50.0
    assert bot.trade_history[0]["reason"] == "TP1_50PCT_BANKED"

    # `-5022` GTX Post-Only rejection re-quotes 1 tick passive as GTX (NEVER GTC taker!)
    async def _noop_session() -> Any:
        return None

    ex = BinanceSignedExecutor(_noop_session)
    calls: List[Dict[str, Any]] = []

    async def _fake_signed(method: str, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        calls.append(dict(params))
        if len(calls) == 1:
            raise RuntimeError("Binance -5022: Post Only order rejected")
        return {"orderId": 42}

    ex._signed_request = _fake_signed  # type: ignore[method-assign]
    resp = asyncio.run(
        ex.place_maker_limit_entry(
            "SOLUSDT", "LONG", "150.05", "1", tick_size=0.01, price_precision=2, best_bid=150.04, best_ask=150.05
        )
    )
    assert resp["orderId"] == 42
    assert calls[1]["timeInForce"] == "GTX"
    assert calls[1]["price"] == "150.03"


def test_v52_multi_exchange_10000x_scaling_ttl_and_dropout_immunity() -> None:
    valid = {"10000SATSUSDT", "1000000MOGUSDT", "1000PEPEUSDT", "SOLUSDT"}
    sym_s, mult_s = map_base_to_binance_symbol("10000SATS", valid)
    assert sym_s == "10000SATSUSDT" and abs(mult_s - 1.0) < 1e-6
    sym_m, mult_m = map_base_to_binance_symbol("MOG", valid)
    assert sym_m == "1000000MOGUSDT" and abs(mult_m - 1_000_000.0) < 1e-6

    # Residual >5% price discrepancy must be ignored so fakeout penalty never triggers
    cons = evaluate_cross_exchange_consensus(
        "MOGUSDT",
        {"mark_price": 1.00, "open_interest_usdt": 10_000_000.0, "change_15m_pct": 0.9, "oi_delta_15m_pct": 2.0},
        hl={"oi_usd": 2_000_000.0, "funding_8h_pct": 0.01, "mark_price": 0.0001},
        bybit=None,
        okx=None,
        ext_oi_delta_15m_pct=-1.0,
    )
    assert cons["regime"] != "BINANCE_ISOLATED_FAKEOUT_LONG"

    # Staleness TTL (>150s) drops frozen venue & partial-dropout OI ring compares like-for-like
    agg = MultiExchangeAggregator(radar=MarketRadar(BinanceFuturesClient()))
    now_s = 1_790_000_000.0
    agg.hl_state["SOLUSDT"] = {"oi_usd": 10_000_000.0, "funding_8h_pct": 0.01, "mark_price": 150.0}
    agg.bybit_state["SOLUSDT"] = {"oi_usd": 10_000_000.0, "funding_8h_pct": 0.01, "mark_price": 150.0}
    agg.venue_health["hyperliquid"] = {"ok": True, "symbols": 1, "updated_ms": int((now_s - 180.0) * 1000)}
    agg.venue_health["bybit"] = {"ok": True, "symbols": 1, "updated_ms": int((now_s - 10.0) * 1000)}
    # Stale HL must NOT be counted as active OI
    c_ttl = agg.get_symbol_consensus("SOLUSDT", {"mark_price": 150.0, "open_interest_usdt": 5_000_000.0}, now_s=now_s)
    assert c_ttl["hyperliquid_oi_usdt"] == 0.0

    # Partial venue dropout: old ring had only HL ($10M), now both HL ($10M) + Bybit ($10M) -> delta is 0%, NOT +100%!
    agg.ext_oi_rings["SOLUSDT"] = deque([(now_s - 900.0, 10_000_000.0, 0.0, 0.0)], maxlen=96)
    d15, _, _ = agg._get_ext_oi_deltas("SOLUSDT", 20_000_000.0, 10_000_000.0, 10_000_000.0, 0.0, now_s=now_s)
    assert abs(d15) < 1e-6
