import time

from backend.analyzer import (
    adjust_levels_for_orderbook_walls,
    analyze_pdh_pdl_and_killzones,
    analyze_weekly_levels,
    compute_session_vwap_bands,
)
from backend.online_learner import OnlineTradingModelLearner
from backend.scalp_engine import analyze_scalp_timeframe, compute_cvd_from_klines, generate_scalp_verdict


def test_v31_vwap_early_utc_min_bars_guard():
    # Fewer than 8 bars in the current UTC day must NOT fire extreme +/-2sd fades
    day_start = 1_796_083_200  # 00:00 UTC aligned
    candles = [
        {"time": day_start + i * 900, "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 1000.0}
        for i in range(4)
    ]
    candles.append(
        {"time": day_start + 4 * 900, "open": 100.0, "high": 105.0, "low": 100.0, "close": 105.0, "volume": 100.0}
    )
    res = compute_session_vwap_bands(candles)
    assert res["zscore"] == 0.0
    assert res["regime"] == "IN_BANDS"


def test_v31_pdh_pdl_and_weekly_require_closed_bar_reclaim():
    now_s = int(time.time())
    # Closed bars stayed BELOW PDL=100 (breakdown), only unclosed live price bounced to 101
    klines_15m = [
        {"time": now_s - (4 - i) * 900, "open": 99.5, "high": 99.8, "low": 98.5, "close": 99.0, "volume": 500.0, "is_closed": True}
        for i in range(4)
    ]
    pdh_res = analyze_pdh_pdl_and_killzones([], klines_15m, current_price=101.0, pdh_override=110.0, pdl_override=100.0)
    assert pdh_res["sweep_signal"] != "PDL_SWEEP_RECLAIM_LONG"

    wk_res = analyze_weekly_levels([], klines_15m, current_price=101.0, pwh_override=115.0, pwl_override=100.0, weekly_open_override=105.0)
    assert wk_res["weekly_signal"] != "PWL_SWEEP_RECLAIM_LONG"


def test_v31_orderbook_wall_ignores_small_spoofs_and_tracks_guard_honestly():
    # A $15k spoof wall must be ignored (< $50k floor)
    spoof = adjust_levels_for_orderbook_walls(
        side="LONG",
        entry=100.0,
        sl=98.5,
        tp1=102.0,
        tp2=104.0,
        atr=1.5,
        tick_size=0.01,
        bid_walls=[{"price": 99.0, "usd": 15_000.0}],
        ask_walls=[{"price": 101.8, "usd": 15_000.0}],
    )
    assert spoof["sl_wall_guarded"] is False
    assert spoof["tp1_front_ran"] is False

    # A $120k whale bid wall sitting between SL and entry guards SL honestly
    whale = adjust_levels_for_orderbook_walls(
        side="LONG",
        entry=100.0,
        sl=98.5,
        tp1=102.0,
        tp2=104.0,
        atr=1.5,
        tick_size=0.01,
        bid_walls=[{"price": 99.0, "usd": 120_000.0}],
        ask_walls=[{"price": 101.8, "usd": 120_000.0}],
    )
    assert whale["sl_wall_guarded"] is True
    assert whale["tp1_front_ran"] is True
    assert whale["tp1"] < 101.8


def test_v31_scalp_stops_anchor_to_5m_atr_floor():
    # Even if tf_3m has a tiny ATR (0.20) compared to tf_5m ATR (1.00), 5m stop must use atr5 floor
    base_t = 1_796_100_000
    k5 = []
    k3 = []
    px = 100.0
    for i in range(70):
        px += 0.15 if i % 2 == 0 else -0.05
        k5.append({"time": base_t + i * 300, "open": px - 0.3, "high": px + 0.6, "low": px - 0.6, "close": px, "volume": 1000.0, "is_closed": True})
        k3.append({"time": base_t + i * 180, "open": px - 0.05, "high": px + 0.12, "low": px - 0.12, "close": px, "volume": 400.0, "is_closed": True})

    tf5 = analyze_scalp_timeframe(k5, "5m")
    tf3 = analyze_scalp_timeframe(k3, "3m")
    _, cvd_meta = compute_cvd_from_klines(k5)
    guard = {"bias_15m": "BULLISH", "bias_1h": "BULLISH", "projected_zones": [], "nearest_ceiling": None, "nearest_floor": None}
    ob = {"obi": 0.25, "bid_share_pct": 62.0, "spread_pct": 0.01, "spread_warning": False}
    verdict = generate_scalp_verdict("TESTUSDT", tf3, tf5, cvd_meta, guard, ob, tick_size=0.01, funding_rate_pct=0.01)

    atr5 = float(tf5["summary"]["atr14"])
    play_a = verdict["play_a"]
    sl_dist = float(play_a["entry_price"]) - float(play_a["stop_loss"])
    assert sl_dist >= 0.95 * atr5


def test_v31_online_learner_accepts_e1_frontrun_and_skips_v29_v30(tmp_path):
    learner = OnlineTradingModelLearner(
        model_path=tmp_path / "ml_state.json",
        ledger_path=tmp_path / "ml_ledger.jsonl",
    )
    # 1) v2.9 / v3.0 saturation-era signal must be skipped
    old_sig = {
        "id": "TEST_15m_LONG_1",
        "engine_version": "2.9",
        "symbol": "TESTUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 100.0,
        "fill_price": 100.0,
        "realized_r": -1.0,
        "rr_ratio": 2.2,
        "confluence_score": 98,
    }
    assert learner._build_sample_from_predicted_signal(old_sig) is None

    # 2) v3.1 E1_40PCT_FRONTRUN winner filled at e1_price (above core entry_price on LONG) must be accepted!
    e1_sig = {
        "id": "TEST_15m_LONG_2",
        "engine_version": "3.1",
        "symbol": "TESTUSDT",
        "timeframe": "15m",
        "side": "LONG",
        "entry_price": 100.0,
        "entry_ladder": {"e1_price": 100.35, "e2_price": 100.0},
        "fill_price": 100.35,
        "fill_mode": "E1_40PCT_FRONTRUN",
        "realized_r": 1.65,
        "rr_ratio": 2.4,
        "confluence_score": 76,
        "counter_score": 44,
    }
    sample = learner._build_sample_from_predicted_signal(e1_sig)
    assert sample is not None
    assert sample["win"] == 1
