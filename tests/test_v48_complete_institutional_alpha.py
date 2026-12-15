"""
Regression suite for PerpPulse v4.8 Complete Institutional Alpha Suite:
1. 4H / 1D Macro Ceiling & Floor Overhead Room Check (`htf_ceiling_dist_pct` / `htf_floor_dist_pct`) on `Next Long / Short` & `Liquid Majors`.
2. Persistent Win/Loss Outcome Tracker & Bayesian Per-Badge Self-Calibration (`mover_outcomes.json` / `step_and_register_mover_outcomes`).
3. Live Perp-vs-Spot Basis Divergence (`mark_price` vs `index_price`), Whale Block Print Concentration (`whale_ticket_mult`), & Global `BTC` Cascade Kill-Switch.
4. Real-Time `@aggTrade` Whale Sweep Prints (`ActiveExecutionStream` & `OnDemandScalpStreamManager`) + Order-Book Wall Eating vs Spoof Pulling detection.
5. Macro High-Impact Volatility / CPI / FOMC Two-Sided Whipsaw Shock Shield (`detect_macro_whipsaw_shock`).
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from backend.binance_client import ActiveExecutionStream, BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import (
    MarketDirectionalMoverEngine,
    detect_macro_whipsaw_shock,
    evaluate_directional_mover,
)
from backend.scalp_engine import OnDemandScalpStreamManager, generate_scalp_verdict
from backend.signal_predictor import MarketSignalPredictor


def test_v48_htf_4h_wall_guard_spot_basis_lead_and_whale_block_prints() -> None:
    base_st = {
        "symbol": "SOLUSDT",
        "last_price": 150.0,
        "high_24h": 153.0,
        "low_24h": 144.0,
        "vwap_24h": 148.5,
        "change_5m_pct": 0.65,
        "change_15m_pct": 0.90,
        "change_24h_pct": 3.5,
        "quote_volume_24h": 380_000_000.0,
        "vol_pace_5m_mult": 1.6,
        "funding_rate_pct": -0.005,
    }
    mc = {
        "rvol_5m": 1.6,
        "taker_buy_pct": 56.0,
        "breakout_up_12": True,
        "ema_bull_stack": True,
        "rsi_5m": 58.0,
        "whale_ticket_mult": 2.75,
    }

    # A) Open 4H Sky (+5.4% room) + Spot Whales Leading (negative basis: mark < index) + 2.75x Whale Blocks
    res_clear = evaluate_directional_mover(
        {
            **base_st,
            "htf_ceiling_dist_pct": 5.4,
            "htf_ceiling_tf": "4H",
            "mark_price": 149.85,
            "index_price": 150.00,  # -0.10% basis => Spot Whales Leading!
        },
        micro=mc,
    )
    # B) Slammed 0.35% directly underneath a 4H Resistance Wall + +0.30% Perp FOMO Basis!
    res_wall_fomo = evaluate_directional_mover(
        {
            **base_st,
            "htf_ceiling_dist_pct": 0.35,
            "htf_ceiling_tf": "4H",
            "mark_price": 150.45,
            "index_price": 150.00,  # +0.30% basis => Perp Retail FOMO!
        },
        micro={**mc, "whale_ticket_mult": 1.0},
    )

    assert res_clear["direction"] == "LONG"
    assert res_clear["htf_wall_blocked"] is False
    assert "4H Sky" in res_clear["htf_sky_badge"]
    assert "Spot Leading" in res_clear["basis_badge"]
    assert "Whale Blocks" in res_clear["whale_block_badge"]

    assert res_wall_fomo["htf_wall_blocked"] is True
    assert "Under 4H Wall" in res_wall_fomo["htf_sky_badge"]
    assert res_clear["score"] >= res_wall_fomo["score"] + 15


def test_v48_persistent_mover_outcome_tracker_and_btc_cascade_killswitch(tmp_path: Path) -> None:
    out_file = tmp_path / "mover_outcomes.json"
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"BTCUSDT", "WEAKBETAUSDT", "DECOUPLEDUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar, persist_outcomes=True, outcomes_file=out_file)
    now_s = time.time()
    now_ms = int(now_s * 1000)

    # 1) Simulate a -1.45% 15m BTC Flush Cascade: weak beta LONG is suppressed while Decoupled RS Alpha LONG survives!
    radar.market_state["BTCUSDT"] = {
        "symbol": "BTCUSDT",
        "last_price": 88500.0,
        "high_24h": 91000.0,
        "low_24h": 88000.0,
        "vwap_24h": 89800.0,
        "change_5m_pct": -0.90,
        "change_15m_pct": -1.45,
        "quote_volume_24h": 2_500_000_000.0,
    }
    radar.market_state["WEAKBETAUSDT"] = {
        "symbol": "WEAKBETAUSDT",
        "last_price": 1.02,
        "high_24h": 1.06,
        "low_24h": 0.96,
        "vwap_24h": 1.01,
        "change_5m_pct": -0.30,
        "change_15m_pct": -0.80,  # RS = +0.65% (< 0.80% threshold during BTC cascade)
        "change_24h_pct": 2.0,
        "quote_volume_24h": 12_000_000.0,
    }
    radar.market_state["DECOUPLEDUSDT"] = {
        "symbol": "DECOUPLEDUSDT",
        "last_price": 5.10,
        "high_24h": 5.20,
        "low_24h": 4.70,
        "vwap_24h": 4.95,
        "change_5m_pct": 0.85,
        "change_15m_pct": 1.20,  # RS = +2.65% vs BTC!! True Decoupled Alpha!
        "change_24h_pct": 7.5,
        "quote_volume_24h": 45_000_000.0,
        "vol_pace_5m_mult": 2.4,
        "funding_rate_pct": -0.02,
    }
    eng.micro_cache["DECOUPLEDUSDT"] = (
        now_s,
        {"atr_5m": 0.05, "ema9": 5.05, "ema21": 5.00, "rvol_5m": 2.4, "taker_buy_pct": 59.0, "breakout_up_12": True, "k_chg_5m_cur": 0.85, "k_chg_15m": 1.20, "rsi_5m": 62.0},
    )

    snap = eng.get_session_snapshot(min_vol_usdt=0.0)
    assert snap["market_guard"]["btc_regime_state"] == "BTC_FLUSH_CASCADE"
    assert any(r["symbol"] == "DECOUPLEDUSDT" for r in snap["going_long"])
    assert not any(r["symbol"] == "WEAKBETAUSDT" for r in snap["going_long"])
    assert snap["mover_performance"]["active_tracked"] >= 1
    assert out_file.exists()

    # 2) Step tracked DECOUPLEDUSDT outcome: Fill at entry -> Hit TP2 -> Persist resolved win & Net R!
    tracked_rec = next(iter(eng.tracked_outcomes.values()))
    radar.market_state["DECOUPLEDUSDT"]["last_price"] = tracked_rec["entry_price"]
    eng.step_and_register_mover_outcomes([], now_ms=now_ms + 30_000)
    assert tracked_rec["status"] == "IN_TRADE"

    radar.market_state["DECOUPLEDUSDT"]["last_price"] = tracked_rec["tp2"] * 1.002
    perf = eng.step_and_register_mover_outcomes([], now_ms=now_ms + 90_000)
    assert tracked_rec["status"] == "TP2_WON"
    assert perf["wins"] == 1
    assert perf["win_rate_pct"] == 100.0
    assert perf["net_r"] >= 1.8

    # Reload from disk into a brand-new engine instance -> outcome history survives restarts!
    eng_reloaded = MarketDirectionalMoverEngine(client, radar, persist_outcomes=True, outcomes_file=out_file)
    perf2 = eng_reloaded.get_mover_performance_summary()
    assert perf2["wins"] == 1
    assert math.isclose(perf2["net_r"], perf["net_r"], rel_tol=1e-4)


def test_v48_aggtrade_whale_tape_and_orderbook_wall_eating_vs_spoofing() -> None:
    client = BinanceFuturesClient()

    # 1) ActiveExecutionStream @aggTrade rolling 60s institutional whale print tracker
    async def _noop(ev: str, d: dict) -> None:
        return None

    exec_s = ActiveExecutionStream(client, on_event=_noop)
    exec_s.symbol = "SOLUSDT"
    t_ms = int(time.time() * 1000)
    assert exec_s.record_agg_trade("SOLUSDT", 150.0, 10.0, is_buyer_maker=False, ts_ms=t_ms) is None  # $1.5K retail skipped
    assert exec_s.record_agg_trade("SOLUSDT", 150.0, 400.0, is_buyer_maker=False, ts_ms=t_ms) is not None  # $60K whale buy!
    assert exec_s.record_agg_trade("SOLUSDT", 150.2, 500.0, is_buyer_maker=False, ts_ms=t_ms + 500) is not None  # $75.1K whale buy!
    wt = exec_s.get_whale_tape_summary(now_ms=t_ms + 600)
    assert wt["whale_tape_bias"] == "WHALE_SWEEPING_ASKS"
    assert wt["whale_buy_prints_60s"] == 2

    # 2) OnDemandScalpStreamManager: Ask Wall Eaten vs Ask Wall Spoof Pulled
    sc_mgr = OnDemandScalpStreamManager(client, on_scalp_event=_noop)
    sc_mgr.symbol = "SOLUSDT"
    now_s = time.time()
    sc_mgr.best_bid = 149.95
    sc_mgr.best_ask = 150.00
    bids_base = [(149.95 - i * 0.05, 50.0) for i in range(6)]
    # Dominant $90,000 Ask Wall at 150.00 (600 SOL vs 50 SOL median)
    asks_wall = [(150.00, 600.0)] + [(150.05 + i * 0.05, 50.0) for i in range(5)]
    sc_mgr.update_depth_and_detect_wall_action(bids_base, asks_wall, now_s=now_s)

    # Aggressive Whale BUY trades sweep $57,000 at 150.00 and the wall disappears -> ASK_WALL_EATEN!
    sc_mgr.record_trade_and_check_whale(150.00, 200.0, is_buyer_maker=False, now_s=now_s + 0.5)
    sc_mgr.record_trade_and_check_whale(150.01, 180.0, is_buyer_maker=False, now_s=now_s + 0.8)
    asks_after_eat = [(150.05 + i * 0.05, 50.0) for i in range(6)]
    ev_eat = sc_mgr.update_depth_and_detect_wall_action(bids_base, asks_after_eat, now_s=now_s + 1.0)
    assert ev_eat == "ASK_WALL_EATEN"

    live_mc = sc_mgr.get_live_microstructure()
    assert live_mc["wall_event"] == "ASK_WALL_EATEN"
    assert live_mc["whale_tape_bias"] == "WHALE_SWEEPING_ASKS"

    # Verify generate_scalp_verdict rewards ASK_WALL_EATEN + WHALE_SWEEPING_ASKS over SPOOF_PULLED!
    tf_stub = {
        "timeframe": "5m",
        "candles": [
            {"time": 1796000000 + i * 300, "open": 149.8, "high": 150.2, "low": 149.6, "close": 150.0, "volume": 1000.0, "is_closed": True}
            for i in range(25)
        ],
        "summary": {"last_close": 150.0, "ema9": 149.9, "ema21": 149.7, "atr14": 0.6, "atr_pct": 0.4, "ema_alignment": "BULL", "vwap": 149.6, "rsi14": 54.0},
        "structure": {"sweeps": [], "order_blocks": [], "fvgs": []},
    }
    guard = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "projected_zones": []}
    v_eaten = generate_scalp_verdict("SOLUSDT", tf_stub, tf_stub, {"divergence": "NONE"}, guard, live_mc, tick_size=0.01)
    v_spoof = generate_scalp_verdict(
        "SOLUSDT",
        tf_stub,
        tf_stub,
        {"divergence": "NONE"},
        guard,
        {**live_mc, "wall_event": "BID_WALL_SPOOF_PULLED", "whale_tape_bias": "BALANCED"},
        tick_size=0.01,
    )
    assert v_eaten["long_score"] >= v_spoof["long_score"] + 10


def test_v48_macro_whipsaw_shock_shield_protects_signal_predictor() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    radar.set_valid_symbols({"BTCUSDT", "ETHUSDT"})
    eng = MarketDirectionalMoverEngine(client, radar)
    pred = MarketSignalPredictor(client, radar, persist=False)
    pred.mover_engine = eng

    # Simulate a live CPI/FOMC 1.65% two-sided 5m BTC whipsaw candle!
    radar.market_state["BTCUSDT"] = {"symbol": "BTCUSDT", "last_price": 90000.0, "vol_pace_5m_mult": 3.4}
    eng.micro_cache["BTCUSDT"] = (
        time.time(),
        {"two_sided_whipsaw_bar": True, "last_bar_range_pct": 1.65, "rvol_5m": 3.5},
    )
    shk = detect_macro_whipsaw_shock(radar.market_state["BTCUSDT"], eng.micro_cache["BTCUSDT"][1])
    assert shk["active"] is True

    # Ordinary Grade A continuation setup on ETHUSDT is paused while the Macro Whipsaw Shield is active!
    wf_good = {"posterior_win_prob": 0.64, "sample_trades": 12, "profit_factor": 1.75, "wins": 8, "losses": 4, "win_rate_pct": 66.7}
    pred._maybe_register_signal_from_verdict(
        symbol="ETHUSDT",
        timeframe="15m",
        tab_target="swing",
        live_price=2510.0,
        price_precision=2,
        verdict_pkg={
            "long_score": 74,
            "short_score": 30,
            "play_a": {
                "valid": True,
                "side": "LONG",
                "entry_price": 2500.0,
                "entry_zone": [2495.0, 2503.0],
                "stop_loss": 2482.0,
                "tp1": 2528.0,
                "tp2": 2545.0,
                "prediction": {"grade": "A", "win_prob_pct": 66.0, "heuristic_win_prob_pct": 66.0, "expected_r": 0.52, "walk_forward": wf_good},
                "checklist": {"passed": 5, "tier": "READY"},
                "liquidity": {"sl_protected": True, "liquidity_draw": "SHORT_LIQ_MAGNET_UP"},
            },
        },
        tf_pkg={"summary": {"atr14": 16.0, "rsi14": 54.0, "trend": "UPTREND"}, "structure": {"fvgs": [{"direction": "BULL", "bars_ago": 2, "mid": 2500.0}]}},
        funding_pct=0.005,
        in_macro_zone=True,
    )
    assert pred._has_open_signal("ETHUSDT", "15m") is None
