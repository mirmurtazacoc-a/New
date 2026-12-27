"""
v6.0 Full Main Engine Overhaul Verification Suite
Covers:
  1. Passive Maker Limit Entry Clamp (LONG < live price, SHORT > live price), 100% single-tranche E2 integrity, & fee-adjusted BE lock.
  2. 90D Cycle Top Exhaustion vs narrow-range REVERSING_UP_FROM_LOW fix.
  3. vol_spike_dir polarity pairing & time-paced forming-bar RVOL stability.
  4. 3-way Master Verdict, Play Status, and 6-Point Checklist unity (no contradictory SNIPER CONFIDENCE or backward HTF flip).
  5. Post-signal Whale Reversal retirement once invalidation_px is breached.
  6. Multi-interval (1h/4h) 8h-equivalent funding normalization, LONG (1 - MMR) liquidation math, & min_qty/min_notional validation.
  7. Native 1H Swing Verdict & Native 3m/5m Scalp Verdicts, <=8-bar sweep recency, cross-midnight CVD divergence, & depth10 scroll-out spoof guard.
  8. 1000x / 1Mx Spot-vs-Perp contract multiplier resolution & clean non-scientific price formatting.
"""

from typing import Any, Dict, List

import pytest

from backend.analyzer import (
    analyze_90d_cycle_and_bottoms,
    analyze_silent_macro,
    analyze_timeframe,
    calculate_position_size,
    detect_whale_reversals,
    evaluate_derivatives_traps,
    generate_master_verdict,
    recommend_isolated_leverage,
)
from backend.binance_client import BinanceFuturesClient, _fmt_clean_price
from backend.scalp_engine import (
    OnDemandScalpStreamManager,
    analyze_scalp_timeframe,
    analyze_silent_scalp_guardrails,
    calculate_fee_adjusted_scalp_size,
    compute_cvd_from_klines,
    evaluate_orderbook_and_spread,
    generate_scalp_verdict,
)


def _make_candles(
    n: int,
    start_px: float = 100.0,
    drift: float = 0.15,
    step_sec: int = 900,
    start_ts: int = 1_760_000_000,
    vol: float = 1000.0,
    last_closed: bool = True,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    px = start_px
    for i in range(n):
        wave = ((i % 7) - 3) * abs(drift) * 0.35
        o = px
        c = max(0.0001, px + drift + wave)
        hi = max(o, c) * 1.004
        lo = min(o, c) * 0.996
        q_vol = vol * c
        out.append(
            {
                "time": start_ts + i * step_sec,
                "open": round(o, 6),
                "high": round(hi, 6),
                "low": round(lo, 6),
                "close": round(c, 6),
                "volume": vol,
                "quote_volume": q_vol,
                "taker_buy_quote": q_vol * (0.56 if c >= o else 0.44),
                "is_closed": True if i < n - 1 else last_closed,
            }
        )
        px = c
    return out


def test_passive_limit_clamp_single_tranche_and_be_lock() -> None:
    k15 = _make_candles(140, start_px=100.0, drift=0.12, step_sec=900)
    k1h = _make_candles(120, start_px=95.0, drift=0.22, step_sec=3600)
    k4h = _make_candles(120, start_px=80.0, drift=0.35, step_sec=14400)
    k1d = _make_candles(95, start_px=65.0, drift=0.60, step_sec=86400)

    tf_15m = analyze_timeframe(k15, "15m")
    tf_1h = analyze_timeframe(k1h, "1h")
    live_px = float(tf_15m["summary"]["last_close"])
    macro = analyze_silent_macro(k4h, k1d, current_price=live_px)
    traps = evaluate_derivatives_traps(
        mark_price=live_px,
        index_price=live_px,
        funding_rate_pct=0.01,
        next_funding_ms=0,
        oi_delta_1h_pct=1.2,
        price_change_1h_pct=0.8,
        stretch_4h_ma25_pct=float(macro["stretch_4h_ma25_pct"]),
        stretch_4h_ma99_pct=float(macro["stretch_4h_ma99_pct"]),
    )

    v15 = generate_master_verdict(
        symbol="SOLUSDT",
        tf_15m=tf_15m,
        tf_1h=tf_1h,
        macro=macro,
        traps=traps,
        deriv={"taker_buy_sell_ratio": 1.08, "oi_delta_1h_pct": 1.5},
        funding_rate_pct=0.01,
        tick_size=0.01,
        primary_tf="15m",
    )
    play_a = v15["play_a"]
    play_b = v15["play_b"]

    # Passive limit orders MUST never sit at or across live market price
    assert float(play_a["entry_price"]) <= live_px - 0.01 + 1e-9
    assert float(play_b["entry_price"]) >= live_px + 0.01 - 1e-9

    # Single-tranche 100% Core Entry must not leak a phantom deep E2 price
    assert play_a["entry_ladder"]["e2_weight"] == 0.0
    assert play_a["entry_ladder"]["e2_price"] == play_a["entry_price"]
    assert play_b["entry_ladder"]["e2_weight"] == 0.0
    assert play_b["entry_ladder"]["e2_price"] == play_b["entry_price"]

    # Breakeven lock price must be fee-adjusted Entry (~Entry * 1.0008 / 0.9992), NEVER TP1!
    assert play_a["management"]["be_lock_price"] < play_a["tp1"]
    assert abs(play_a["management"]["be_lock_price"] - play_a["entry_price"] * 1.0008) <= 0.03
    assert play_b["management"]["be_lock_price"] > play_b["tp1"]
    assert abs(play_b["management"]["be_lock_price"] - play_b["entry_price"] * 0.9992) <= 0.03

    # Native 1H Verdict mode produces 1H-tagged primary_tf & distinct 1H trigger/levels
    v1h = generate_master_verdict(
        symbol="SOLUSDT",
        tf_15m=tf_15m,
        tf_1h=tf_1h,
        macro=macro,
        traps=traps,
        deriv={"taker_buy_sell_ratio": 1.08, "oi_delta_1h_pct": 1.5},
        funding_rate_pct=0.01,
        tick_size=0.01,
        primary_tf="1h",
    )
    assert v1h["primary_tf"] == "1h"
    assert "1H" in v1h["play_a"]["trigger"]


def test_90d_cycle_top_never_misclassified_as_reversing_up_from_low() -> None:
    # Tight <15% 90-day range where price sits at 96% of the 90D high (historically misclassified as REVERSING_UP_FROM_LOW!)
    k4h: List[Dict[str, Any]] = []
    for i in range(220):
        base = 100.0 + (i / 219.0) * 11.5  # 100.0 -> 111.5 (+11.5% total 90D range)
        k4h.append(
            {
                "time": 1_750_000_000 + i * 14400,
                "open": base - 0.15,
                "high": base + 0.25,
                "low": base - 0.25,
                "close": base,
                "volume": 500.0,
                "quote_volume": 500.0 * base,
                "is_closed": True,
            }
        )
    k1d = k4h[::6]
    cyc = analyze_90d_cycle_and_bottoms(k4h, k1d, current_price=111.35)
    assert cyc["available"] is True
    assert cyc["cycle_pos_90d_pct"] >= 88.0
    assert cyc["cycle_phase"] == "CYCLE_TOP_EXHAUSTION"
    assert cyc["reversal_up_score"] <= 40


def test_vol_spike_polarity_and_forming_bar_rvol_stability() -> None:
    candles = _make_candles(60, start_px=50.0, drift=0.05, step_sec=900, last_closed=True)
    # Bar -2: huge 3.5x volume BEARISH dump candle (closed)
    prev_c = candles[-2]
    prev_c["open"] = 53.50
    prev_c["high"] = 53.60
    prev_c["low"] = 51.40
    prev_c["close"] = 51.55
    prev_c["volume"] = 3800.0
    prev_c["is_closed"] = True

    # Bar -1: brand-new forming candle (opened 5s ago, tiny +0.02% green tick, 2% volume so far)
    now_open = int(prev_c["time"]) + 900
    candles[-1] = {
        "time": now_open,
        "open": 51.55,
        "high": 51.58,
        "low": 51.54,
        "close": 51.56,
        "volume": 25.0,
        "quote_volume": 25.0 * 51.56,
        "taker_buy_quote": 14.0 * 51.56,
        "is_closed": False,
    }

    tf = analyze_timeframe(candles, "15m")
    s = tf["summary"]
    assert s["vol_spike"] is True
    # Must attribute the spike strictly to the BEARISH bar that actually spiked!
    assert s["vol_spike_dir"] == "BEAR"
    # Display RVOL must reflect effective closed/paced volume rather than collapsing to 0.02x
    assert s["rvol"] >= 2.0


def test_verdict_checklist_play_unity_and_htf_resistance_no_backward_flip() -> None:
    k15 = _make_candles(140, start_px=100.0, drift=0.18, step_sec=900)
    k1h = _make_candles(120, start_px=92.0, drift=0.25, step_sec=3600)
    k4h = _make_candles(120, start_px=75.0, drift=0.40, step_sec=14400)
    k1d = _make_candles(95, start_px=60.0, drift=0.70, step_sec=86400)

    tf_15m = analyze_timeframe(k15, "15m")
    tf_1h = analyze_timeframe(k1h, "1h")
    px = float(tf_15m["summary"]["last_close"])
    macro = analyze_silent_macro(k4h, k1d, current_price=px)
    # Place a massive 4H ceiling directly overhead (+0.20% above live price) so LONG R:R is compressed < 2.0
    ceil_zone = {
        "timeframe": "4H",
        "role": "RESISTANCE",
        "bottom": round(px * 1.0015, 4),
        "top": round(px * 1.0060, 4),
        "mid": round(px * 1.0035, 4),
        "touches": 5,
        "strength": 92.0,
        "distance_pct": 0.15,
        "label": "4H Major Resistance",
    }
    macro["nearest_resistance"] = ceil_zone
    macro["projected_zones"] = [ceil_zone]

    traps = evaluate_derivatives_traps(px, px, -0.02, 0, 2.0, 1.0, 1.5, 3.0)
    res = generate_master_verdict(
        symbol="ETHUSDT",
        tf_15m=tf_15m,
        tf_1h=tf_1h,
        macro=macro,
        traps=traps,
        deriv={"taker_buy_sell_ratio": 1.14, "oi_delta_1h_pct": 2.5},
        funding_rate_pct=-0.02,
        tick_size=0.01,
    )
    if res["long_score"] > res["short_score"] and not res["play_a"]["valid"]:
        # Master Verdict MUST NOT flip backward to SHORT BIAS when LONG dominates!
        assert "SHORT" not in res["verdict"]
        assert "WAIT" in res["verdict"]
        # Opposing Play B must NOT be promoted to SNIPER_READY while LONG dominates
        assert res["play_b"]["checklist"]["tier"] not in ("SNIPER_READY", "HIGH_CONFIDENCE")


def test_broken_whale_reversal_retired_when_invalidation_breached() -> None:
    candles = _make_candles(65, start_px=120.0, drift=-0.25, step_sec=900)
    # Inject a textbook spring at bar -5 (sweeps below prior lows with huge lower wick & closes high)
    spring_idx = len(candles) - 5
    prior_min = min(c["low"] for c in candles[spring_idx - 15 : spring_idx])
    candles[spring_idx]["open"] = prior_min + 0.30
    candles[spring_idx]["low"] = prior_min - 1.80
    candles[spring_idx]["high"] = prior_min + 0.95
    candles[spring_idx]["close"] = prior_min + 0.85
    candles[spring_idx]["volume"] = 4500.0

    # Verify spring is detected before breakdown via full analyze_timeframe pipeline
    wr_intact = analyze_timeframe(candles[: spring_idx + 2], "15m")["structure"]["whale_reversals"]
    assert wr_intact["signal"] == "BOTTOM_REVERSAL"
    inv_px = float(wr_intact["invalidation_px"])

    # Now later bar -2 crashes well below invalidation_px -> stale broken spring MUST be retired!
    candles[-2]["low"] = inv_px - 1.25
    candles[-2]["close"] = inv_px - 0.90
    candles[-1]["low"] = inv_px - 1.10
    candles[-1]["close"] = inv_px - 0.80
    wr_broken = analyze_timeframe(candles, "15m")["structure"]["whale_reversals"]
    assert wr_broken["signal"] == "NONE"


def test_multi_interval_funding_normalization_liq_math_and_exchange_minimums() -> None:
    # -0.045% on a 1h funding contract == -0.36% per 8h -> must trigger EXTREME_FUNDING & 2x leverage throttle!
    traps_1h = evaluate_derivatives_traps(
        mark_price=10.0,
        index_price=10.0,
        funding_rate_pct=-0.045,
        next_funding_ms=0,
        oi_delta_1h_pct=4.0,
        price_change_1h_pct=1.8,
        stretch_4h_ma25_pct=2.0,
        stretch_4h_ma99_pct=3.0,
        funding_interval_hours=1,
    )
    assert "EXTREME_FUNDING" in traps_1h["flag_codes"]
    assert "SHORT_SQUEEZE_RISK" in traps_1h["flag_codes"]
    assert recommend_isolated_leverage(1.2, -0.045, traps_1h["flag_codes"], funding_interval_hours=1) == 2

    # Exchange minNotional ($5) & minQty rejection on tiny account
    tiny = calculate_position_size(
        account_balance=10.0,
        risk_pct=0.5,
        entry_price=100.0,
        stop_loss=95.0,
        step_size=0.01,
        min_qty=0.05,
        min_notional=5.0,
    )
    assert tiny["valid"] is False
    assert tiny["below_exchange_min"] is True

    tiny_sc = calculate_fee_adjusted_scalp_size(
        account_balance=10.0,
        risk_pct=0.5,
        entry_price=100.0,
        stop_loss=96.0,
        take_profit=108.0,
        step_size=0.01,
        min_qty=0.05,
        min_notional=5.0,
    )
    assert tiny_sc["valid"] is False
    assert tiny_sc["below_exchange_min"] is True


def test_scalp_3m_5m_verdicts_sweep_recency_midnight_cvd_and_depth10_scroll_guard() -> None:
    # 1. Cross-midnight continuous CVD divergence (bars straddling 00:00 UTC)
    midnight = 1_760_054_400  # exact multiple of 86400
    assert midnight % 86400 == 0
    cvd_candles: List[Dict[str, Any]] = []
    for i in range(24):
        t = midnight - 12 * 180 + i * 180  # 12 bars before 00:00 UTC, 12 bars after 00:00 UTC
        # Lower price low in second half, but strongly positive buyer absorption delta
        low_px = 98.0 if i == 5 else (97.2 if i == 18 else 100.0)
        tb_share = 0.30 if i <= 5 else 0.72
        cvd_candles.append(
            {
                "time": t,
                "open": 100.5,
                "high": 101.0,
                "low": low_px,
                "close": 100.2,
                "volume": 100.0,
                "quote_volume": 10_000.0,
                "taker_buy_quote": 10_000.0 * tb_share,
                "is_closed": True,
            }
        )
    _, cvd_meta = compute_cvd_from_klines(cvd_candles)
    assert cvd_meta["divergence"] == "BULL_ABSORPTION"

    # 2. Stale 3m sweep (bars_ago = 30) must NOT award +9 micro points, and 3m vs 5m primary_tf work natively
    k3 = _make_candles(90, start_px=20.0, drift=0.02, step_sec=180)
    k5 = _make_candles(90, start_px=19.8, drift=0.03, step_sec=300)
    k15 = _make_candles(60, start_px=19.5, drift=0.05, step_sec=900)
    k1h = _make_candles(60, start_px=19.0, drift=0.08, step_sec=3600)
    k4h = _make_candles(60, start_px=18.0, drift=0.15, step_sec=14400)
    tf3 = analyze_scalp_timeframe(k3, "3m")
    tf5 = analyze_scalp_timeframe(k5, "5m")
    tf3["structure"]["sweeps"] = [
        {"time": k3[20]["time"], "direction": "LONG", "swept_level": 19.5, "rvol": 2.0, "bars_ago": 35, "label": "Stale SSL Sweep"}
    ]
    guard = analyze_silent_scalp_guardrails(k15, k1h, k4h, float(k3[-1]["close"]))
    ob = evaluate_orderbook_and_spread(21.79, 21.80, [(21.79, 500.0)] * 10, [(21.80, 500.0)] * 10)

    v3 = generate_scalp_verdict("LINKUSDT", tf3, tf5, {"divergence": "NONE", "delta_last_bar": 0.0}, guard, ob, tick_size=0.001, primary_tf="3m")
    tf3["structure"]["sweeps"] = []
    v3_clean = generate_scalp_verdict("LINKUSDT", tf3, tf5, {"divergence": "NONE", "delta_last_bar": 0.0}, guard, ob, tick_size=0.001, primary_tf="3m")
    assert v3["long_score"] == v3_clean["long_score"]  # Stale 35-bars-ago sweep completely ignored!
    assert v3["primary_tf"] == "3m"
    assert "3m limit" in v3["play_a"]["trigger"]

    v5 = generate_scalp_verdict("LINKUSDT", tf3, tf5, {"divergence": "NONE", "delta_last_bar": 0.0}, guard, ob, tick_size=0.001, primary_tf="5m")
    assert v5["primary_tf"] == "5m"
    assert "5m limit" in v5["play_a"]["trigger"]

    # 3. depth10 scroll-out on price rally must NOT fire false BID_WALL_SPOOF_PULLED
    async def _noop(_ev: str, _d: Dict[str, Any]) -> None:
        return None

    mgr = OnDemandScalpStreamManager(BinanceFuturesClient(), _noop)
    mgr.best_bid = 100.00
    mgr.best_ask = 100.01
    # Dominant bid wall at 99.91 (10th level)
    bids_t0 = [(100.00 - i * 0.01, 10.0) for i in range(9)] + [(99.91, 1500.0)]
    asks_t0 = [(100.01 + i * 0.01, 10.0) for i in range(10)]
    mgr.update_depth_and_detect_wall_action(bids_t0, asks_t0, now_s=1000.0)
    assert mgr._tracked_bid_wall is not None

    # Price rallies to 100.15 -> top-10 bids now span 100.15..100.06 (99.91 scrolled below 10th bid, NOT pulled!)
    mgr.best_bid = 100.15
    mgr.best_ask = 100.16
    bids_t1 = [(100.15 - i * 0.01, 10.0) for i in range(10)]
    asks_t1 = [(100.16 + i * 0.01, 10.0) for i in range(10)]
    ev_rally = mgr.update_depth_and_detect_wall_action(bids_t1, asks_t1, now_s=1001.0)
    assert ev_rally != "BID_WALL_SPOOF_PULLED"

    # When 99.98 wall IS still inside visible top-10 bids (100.00..99.91) and vanishes with 0 sells, it IS a spoof pull!
    mgr.best_bid = 100.00
    mgr.best_ask = 100.01
    bids_spoof = [(100.00, 10.0), (99.99, 10.0), (99.98, 1600.0)] + [(99.97 - i * 0.01, 10.0) for i in range(7)]
    mgr.update_depth_and_detect_wall_action(bids_spoof, asks_t0, now_s=1005.0)
    bids_pulled = [(100.00 - i * 0.01, 10.0) for i in range(10)]
    ev_pulled = mgr.update_depth_and_detect_wall_action(bids_pulled, asks_t0, now_s=1006.0)
    assert ev_pulled == "BID_WALL_SPOOF_PULLED"


def test_1000x_spot_multiplier_resolution_and_clean_price_fmt() -> None:
    spot_sym, mult = BinanceFuturesClient._extract_contract_multiplier("1000PEPEUSDT")
    assert spot_sym == "PEPEUSDT"
    assert mult == 1000.0

    spot_sym_m, mult_m = BinanceFuturesClient._extract_contract_multiplier("1MBABYDOGEUSDT")
    assert spot_sym_m == "BABYDOGEUSDT"
    assert mult_m == 1_000_000.0

    spot_sym_norm, mult_norm = BinanceFuturesClient._extract_contract_multiplier("BTCUSDT")
    assert spot_sym_norm == "BTCUSDT"
    assert mult_norm == 1.0

    # Micro-price formatting must never emit scientific notation like '8.12e-06'
    fmt_micro = _fmt_clean_price(0.000008124)
    assert "e" not in fmt_micro.lower()
    assert fmt_micro.startswith("0.00000812")
