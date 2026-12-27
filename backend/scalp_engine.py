"""
Tab 2 Backend Module: 3m / 5m Scalping Engine, CVD, Order Book Imbalance (OBI),
Spread Guard, Fee-Adjusted Position Sizer, and On-Demand Routed WebSocket Manager.

Strictly separated from Tab 1 (15m/1H): high-frequency aggTrade, bookTicker, and
depth10@100ms streams are subscribed ONLY while Tab 2 is active.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import aiohttp
import numpy as np

from backend import config
from backend.analyzer import (
    _series_points,
    analyze_liquidity_map,
    cluster_sr_zones,
    compute_adx_and_chop,
    compute_atr,
    compute_rsi,
    compute_session_vwap,
    compute_session_vwap_bands,
    compute_sma,
    compute_volume_profile,
    detect_bos_choch,
    detect_cvd_divergence,
    detect_fvgs,
    detect_liquidity_sweeps,
    detect_order_blocks,
    detect_pivots,
    detect_rsi_divergence,
    detect_whale_reversals,
    enrich_whale_reversal_with_intel,
)
from backend.binance_client import BinanceFuturesClient, parse_ws_kline

logger = logging.getLogger("perppulse.scalp")


# ---------------------------------------------------------------------------
# 1. Scalping Indicators: EMA(9), EMA(21), Session VWAP & Cumulative Volume Delta (CVD)
# ---------------------------------------------------------------------------

def compute_ema(values: np.ndarray, period: int) -> np.ndarray:
    """Standard Exponential Moving Average seeded with initial SMA."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n == 0 or period <= 0:
        return out
    if n < period:
        out[-1] = float(np.mean(values))
        return out
    sma_seed = float(np.mean(values[:period]))
    out[period - 1] = sma_seed
    k = 2.0 / (period + 1.0)
    for i in range(period, n):
        out[i] = values[i] * k + out[i - 1] * (1.0 - k)
    return out


def compute_cvd_from_klines(candles: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Compute Cumulative Volume Delta (in USDT notional) anchored to 00:00 UTC session
    using Binance kline taker_buy_quote vs total quote_volume.
    bar_delta_usdt = taker_buy_quote - taker_sell_quote = 2 * taker_buy_quote - quote_volume
    """
    series: List[Dict[str, Any]] = []
    if not candles:
        return series, {"cvd_now": 0.0, "delta_last_bar": 0.0, "divergence": "NONE"}

    cum_cvd = 0.0
    cum_cont = 0.0
    current_day: Optional[int] = None
    cvd_vals: List[float] = []
    cont_vals: List[float] = []

    for c in candles:
        day_bucket = int(c["time"]) // 86400
        if day_bucket != current_day:
            current_day = day_bucket
            cum_cvd = 0.0
        q_vol = float(c.get("quote_volume", 0.0) or 0.0)
        tb_raw = c.get("taker_buy_quote")
        tb_quote = float(tb_raw) if tb_raw is not None else (q_vol * 0.5)
        bar_delta = 2.0 * tb_quote - q_vol
        cum_cvd += bar_delta
        cum_cont += bar_delta
        cvd_vals.append(cum_cvd)
        cont_vals.append(cum_cont)
        series.append(
            {
                "time": int(c["time"]),
                "value": round(cum_cvd, 2),
                "delta": round(bar_delta, 2),
            }
        )

    # Detect micro CVD absorption / exhaustion over recent 12 bars vs 12 bars prior
    # using continuous non-resetting delta (eliminates 72m UTC midnight blind spot) & bar-aligned swing extrema
    divergence = "NONE"
    if len(candles) >= 24:
        n_c = len(candles)
        idx_low_prev = min(range(n_c - 24, n_c - 12), key=lambda i: float(candles[i]["low"]))
        idx_low_rec = min(range(n_c - 12, n_c), key=lambda i: float(candles[i]["low"]))
        idx_hi_prev = max(range(n_c - 24, n_c - 12), key=lambda i: float(candles[i]["high"]))
        idx_hi_rec = max(range(n_c - 12, n_c), key=lambda i: float(candles[i]["high"]))
        if float(candles[idx_low_rec]["low"]) < float(candles[idx_low_prev]["low"]) and cont_vals[idx_low_rec] > cont_vals[idx_low_prev]:
            divergence = "BULL_ABSORPTION"
        elif float(candles[idx_hi_rec]["high"]) > float(candles[idx_hi_prev]["high"]) and cont_vals[idx_hi_rec] < cont_vals[idx_hi_prev]:
            divergence = "BEAR_EXHAUSTION"

    last_qvol = float(candles[-1].get("quote_volume", 0.0) or 0.0)
    avg_qvol = float(np.mean([float(x.get("quote_volume", 0.0) or 0.0) for x in candles[-18:-1]])) if len(candles) >= 3 else last_qvol
    eff_delta = (
        round(series[-2]["delta"], 2)
        if (len(series) >= 2 and not bool(candles[-1].get("is_closed", True)) and avg_qvol > 0 and last_qvol < 0.25 * avg_qvol)
        else round(series[-1]["delta"], 2)
    )
    return series, {
        "cvd_now": round(cvd_vals[-1], 2),
        "delta_last_bar": eff_delta,
        "delta_live_bar": round(series[-1]["delta"], 2),
        "divergence": divergence,
    }


def analyze_scalp_timeframe(candles: List[Dict[str, Any]], timeframe: str) -> Dict[str, Any]:
    """Compute EMA(9), EMA(21), Session VWAP, ATR(14), RSI(14), and micro Sweeps/BOS/FVGs for 3m or 5m."""
    if not candles:
        return {"timeframe": timeframe, "candles": [], "indicators": {}, "structure": {}, "summary": {}}

    closes = np.array([float(c["close"]) for c in candles], dtype=float)
    highs = np.array([float(c["high"]) for c in candles], dtype=float)
    lows = np.array([float(c["low"]) for c in candles], dtype=float)
    vols = np.array([float(c["volume"]) for c in candles], dtype=float)

    ema9 = compute_ema(closes, 9)
    ema21 = compute_ema(closes, 21)
    vwap = compute_session_vwap(candles)
    rsi14 = compute_rsi(closes, 14)
    atr14 = compute_atr(highs, lows, closes, 14)
    vol_sma20 = compute_sma(vols, 20)

    # Run micro Sweep, BOS/CHoCH, and FVG detectors strictly on CLOSED candles when live bar is still forming
    smc_candles = candles[:-1] if (len(candles) >= 12 and not bool(candles[-1].get("is_closed", True))) else candles
    sh, sl = detect_pivots(smc_candles, left=2, right=2)
    adx_chop = compute_adx_and_chop(highs, lows, closes, period=14)
    atr_now = float(atr14[-1]) if not np.isnan(atr14[-1]) else float(closes[-1]) * 0.0025
    sr_zones = cluster_sr_zones(smc_candles, timeframe=timeframe, atr_val=atr_now, max_zones=4)
    sweeps = detect_liquidity_sweeps(smc_candles, sh, sl, vol_sma20[: len(smc_candles)], lookback_bars=45)
    bos_events, micro_trend = detect_bos_choch(smc_candles, sh, sl)
    fvgs = detect_fvgs(smc_candles, max_zones=5)
    order_blocks = detect_order_blocks(smc_candles, atr_val=atr_now, bos_events=bos_events, max_blocks=4)
    volume_profile = compute_volume_profile(candles, num_bins=22, lookback_bars=100)
    liquidity_map = analyze_liquidity_map(smc_candles, float(closes[-1]), atr_now, timeframe=timeframe)
    vwap_bands = compute_session_vwap_bands(candles)
    rsi_div = detect_rsi_divergence(smc_candles, rsi14[: len(smc_candles)], sh, sl, max_age_bars=20)
    cvd_div = detect_cvd_divergence(smc_candles, sh, sl, max_age_bars=20)
    whale_reversals = detect_whale_reversals(
        smc_candles,
        sh,
        sl,
        vol_sma20[: len(smc_candles)],
        rsi14[: len(smc_candles)],
        atr_now,
        vwap_bands=vwap_bands,
        rsi_div=rsi_div,
        cvd_div=cvd_div,
        lookback_bars=30,
    )

    last_close = float(closes[-1])
    e9 = None if np.isnan(ema9[-1]) else float(ema9[-1])
    e21 = None if np.isnan(ema21[-1]) else float(ema21[-1])
    ema_cross = "BULL" if (e9 and e21 and e9 >= e21) else ("BEAR" if (e9 and e21) else "FLAT")
    v_base = float(np.mean(vols[-21:-1])) if len(vols) >= 22 else float(np.mean(vols))
    rvol_now = float(vols[-1]) / max(v_base, 1e-12)
    rvol_prev = (float(vols[-2]) / max(v_base, 1e-12)) if len(vols) >= 2 else rvol_now
    rvol = max(rvol_now, rvol_prev) if not bool(candles[-1].get("is_closed", True)) else rvol_now

    return {
        "timeframe": timeframe,
        "candles": candles,
        "indicators": {
            "ema9": _series_points(candles, ema9),
            "ema21": _series_points(candles, ema21),
            "vwap": _series_points(candles, vwap),
        },
        "structure": {
            "sr_zones": sr_zones,
            "sweeps": sweeps,
            "bos_choch": bos_events,
            "fvgs": fvgs,
            "order_blocks": order_blocks,
            "volume_profile": volume_profile,
            "rsi_divergence": rsi_div,
            "cvd_divergence": cvd_div,
            "whale_reversals": whale_reversals,
            "liquidity_map": liquidity_map,
        },
        "summary": {
            "last_close": last_close,
            "trend": micro_trend,
            "adx14": adx_chop["adx14"],
            "chop14": adx_chop["chop14"],
            "vol_regime": adx_chop["vol_regime"],
            "market_regime": adx_chop["vol_regime"],
            "ema_alignment": ema_cross,
            "ema9": e9,
            "ema21": e21,
            "vwap": None if np.isnan(vwap[-1]) else float(vwap[-1]),
            "vwap_zscore": vwap_bands["zscore"],
            "vwap_band_regime": vwap_bands["regime"],
            "rsi14": 50.0 if np.isnan(rsi14[-1]) else round(float(rsi14[-1]), 2),
            "atr14": atr_now,
            "atr_pct": round((atr_now / max(last_close, 1e-12)) * 100.0, 3),
            "rvol": round(rvol, 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. Silent 15m / 1H / 4H Guardrail Scanner (Zero Higher-TF Candles Sent to Tab 2)
# ---------------------------------------------------------------------------

def analyze_silent_scalp_guardrails(
    k15m: List[Dict[str, Any]],
    k1h: List[Dict[str, Any]],
    k4h: List[Dict[str, Any]],
    current_price: float,
) -> Dict[str, Any]:
    """Compute silent 15m, 1H, and 4H directional guardrails & nearest overhead/underfoot zones."""
    k15_cl = k15m[:-1] if (len(k15m) > 25 and not bool(k15m[-1].get("is_closed", True))) else k15m
    k1h_cl = k1h[:-1] if (len(k1h) > 25 and not bool(k1h[-1].get("is_closed", True))) else k1h
    k4h_cl = k4h[:-1] if (len(k4h) > 25 and not bool(k4h[-1].get("is_closed", True))) else k4h

    def _tf_bias(klines: List[Dict[str, Any]]) -> str:
        if len(klines) < 25:
            return "RANGE"
        c = np.array([float(x["close"]) for x in klines], dtype=float)
        e9 = compute_ema(c, 9)
        e21 = compute_ema(c, 21)
        if np.isnan(e21[-1]):
            return "RANGE"
        if current_price > e21[-1] and e9[-1] >= e21[-1]:
            return "BULLISH"
        if current_price < e21[-1] and e9[-1] <= e21[-1]:
            return "BEARISH"
        return "RANGE"

    bias_15m = _tf_bias(k15_cl)
    bias_1h = _tf_bias(k1h_cl)
    bias_4h = _tf_bias(k4h_cl)

    zones_15m = cluster_sr_zones(k15_cl, timeframe="15m", max_zones=4) if k15_cl else []
    zones_1h = cluster_sr_zones(k1h_cl, timeframe="1H", max_zones=4) if k1h_cl else []
    zones_4h = cluster_sr_zones(k4h_cl, timeframe="4H", max_zones=4) if k4h_cl else []

    def _re_dist(z: Dict[str, Any], ref_edge: str = "mid") -> Dict[str, Any]:
        px_ref = float(z.get(ref_edge, z.get("mid", current_price)))
        d_pct = round(((px_ref - current_price) / max(current_price, 1e-12)) * 100.0, 3) if current_price > 0 else 0.0
        return {**z, "distance_pct": d_pct}

    all_htf = [_re_dist(z) for z in (zones_15m + zones_1h + zones_4h)]
    ceilings = sorted([_re_dist(z, "bottom") for z in all_htf if z["bottom"] > current_price], key=lambda z: z["bottom"] - current_price)
    floors = sorted([_re_dist(z, "top") for z in all_htf if z["top"] < current_price], key=lambda z: current_price - z["top"])
    inside = [z for z in all_htf if z["bottom"] <= current_price <= z["top"]]

    near_ceil = ceilings[0] if ceilings else (_re_dist(inside[0], "top") if inside else None)
    near_flr = floors[0] if floors else (_re_dist(inside[0], "bottom") if inside else None)
    projected = (inside[:2] + ceilings[:2] + floors[:2])[:5]
    return {
        "bias_15m": bias_15m,
        "bias_1h": bias_1h,
        "bias_4h": bias_4h,
        "in_htf_zone": len(inside) > 0,
        "nearest_ceiling": near_ceil,
        "nearest_floor": near_flr,
        "projected_zones": projected,
    }


# ---------------------------------------------------------------------------
# 3. Order Book Imbalance (Top-10 OBI) & Live Spread Guard
# ---------------------------------------------------------------------------

def evaluate_orderbook_and_spread(
    best_bid: float,
    best_ask: float,
    bids: List[Tuple[float, float]],
    asks: List[Tuple[float, float]],
) -> Dict[str, Any]:
    """Compute live Bid-Ask Spread % (>0.04% warning) and Top-10 Order Book Imbalance."""
    if best_bid <= 0 and bids:
        best_bid = bids[0][0]
    if best_ask <= 0 and asks:
        best_ask = asks[0][0]

    mid = (best_bid + best_ask) / 2.0 if (best_bid > 0 and best_ask > 0) else max(best_bid, best_ask, 0.0)
    spread_abs = max(0.0, best_ask - best_bid) if (best_bid > 0 and best_ask > 0) else 0.0
    spread_pct = (spread_abs / mid * 100.0) if mid > 0 else 0.0
    spread_warning = spread_pct > config.SCALP_SPREAD_WARN_PCT

    bid_10_usd = sum(float(p) * float(q) for p, q in bids[:10])
    ask_10_usd = sum(float(p) * float(q) for p, q in asks[:10])
    total_depth = bid_10_usd + ask_10_usd
    obi = ((bid_10_usd - ask_10_usd) / total_depth) if total_depth > 0 else 0.0
    bid_share_pct = ((bid_10_usd / total_depth) * 100.0) if total_depth > 0 else 50.0

    if obi >= 0.25:
        obi_state = "BID_WALL"
    elif obi <= -0.25:
        obi_state = "ASK_WALL"
    else:
        obi_state = "BALANCED"

    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_abs": spread_abs,
        "spread_pct": round(spread_pct, 5),
        "spread_warning": spread_warning,
        "bid_10_usd": round(bid_10_usd, 2),
        "ask_10_usd": round(ask_10_usd, 2),
        "obi": round(obi, 4),
        "bid_share_pct": round(bid_share_pct, 1),
        "obi_state": obi_state,
    }


# ---------------------------------------------------------------------------
# 4. Fee-Adjusted Scalp Position Calculator (0.5% Default Risk, Maker/Taker + BNB 10%)
# ---------------------------------------------------------------------------

def get_effective_fee_rates(
    entry_mode: str = "MAKER",
    exit_mode: str = "TAKER",
    bnb_discount: bool = False,
) -> Tuple[float, float, float]:
    """Return (entry_fee_pct, exit_fee_pct, round_trip_fee_pct) in percentage points."""
    e_pct = config.MAKER_FEE_PCT if entry_mode.upper() == "MAKER" else config.TAKER_FEE_PCT
    x_pct = config.MAKER_FEE_PCT if exit_mode.upper() == "MAKER" else config.TAKER_FEE_PCT
    if bnb_discount:
        e_pct *= config.BNB_DISCOUNT_MULT
        x_pct *= config.BNB_DISCOUNT_MULT
    return round(e_pct, 5), round(x_pct, 5), round(e_pct + x_pct, 5)


def calculate_fee_adjusted_scalp_size(
    account_balance: float,
    risk_pct: float = config.SCALP_DEFAULT_RISK_PCT,
    entry_price: float = 0.0,
    stop_loss: float = 0.0,
    take_profit: float = 0.0,
    entry_mode: str = "MAKER",
    exit_mode: str = "TAKER",
    bnb_discount: bool = False,
    step_size: float = 0.001,
    atr_3m_pct: float = 0.4,
    spread_pct: float = 0.01,
    min_qty: float = 0.0,
    min_notional: float = 0.0,
) -> Dict[str, Any]:
    """
    Fee-Adjusted Scalp Position Sizer:
    Sizes coin quantity so (Price Stop Distance + Entry/Exit Fees) <= Target Risk USD,
    and computes Net R:R after round-trip exchange fees.
    """
    if account_balance <= 0 or entry_price <= 0 or stop_loss <= 0 or entry_price == stop_loss:
        return {"valid": False, "error": "Equity, entry, and distinct stop-loss must be > 0."}

    side = "LONG" if entry_price > stop_loss else "SHORT"
    target_risk_usd = account_balance * (max(risk_pct, 0.05) / 100.0)
    stop_dist = abs(entry_price - stop_loss)
    stop_dist_pct = (stop_dist / entry_price) * 100.0

    e_fee_pct, x_fee_pct, rt_fee_pct = get_effective_fee_rates(entry_mode, exit_mode, bnb_discount)
    fee_per_coin = entry_price * (rt_fee_pct / 100.0)
    effective_loss_per_coin = stop_dist + fee_per_coin

    # Conservative scalp leverage (throttled on wide spread or volatile 3m ATR)
    if spread_pct > config.SCALP_SPREAD_WARN_PCT or atr_3m_pct > 1.2:
        rec_lev = 2
    elif atr_3m_pct > 0.7:
        rec_lev = 3
    elif atr_3m_pct > 0.4:
        rec_lev = 5
    else:
        rec_lev = 5

    raw_qty = target_risk_usd / effective_loss_per_coin
    max_notional = account_balance * 0.95 * rec_lev
    capped = False
    if raw_qty * entry_price > max_notional:
        raw_qty = max_notional / entry_price
        capped = True

    qty = math.floor((raw_qty + 1e-12) / step_size) * step_size if step_size > 0 else raw_qty
    notional_usdt = qty * entry_price
    round_trip_fee_usd = notional_usdt * (rt_fee_pct / 100.0)
    price_loss_usd = qty * stop_dist
    total_net_risk_usd = price_loss_usd + round_trip_fee_usd
    fee_drag_of_risk_pct = (round_trip_fee_usd / max(total_net_risk_usd, 1e-9)) * 100.0
    breakeven_move_pct = rt_fee_pct

    gross_rr = 0.0
    net_rr = 0.0
    if take_profit > 0:
        tp_dist = (take_profit - entry_price) if side == "LONG" else (entry_price - take_profit)
        if tp_dist > 0:
            gross_rr = tp_dist / max(stop_dist, 1e-12)
            net_profit_per_coin = max(0.0, tp_dist - fee_per_coin)
            net_rr = net_profit_per_coin / max(effective_loss_per_coin, 1e-12)

    below_min_qty = bool(min_qty > 0.0 and qty + 1e-12 < min_qty)
    below_min_notional = bool(min_notional > 0.0 and notional_usdt + 1e-9 < min_notional)
    is_valid_sz = qty > 0 and not below_min_qty and not below_min_notional
    err_msg = ""
    if below_min_qty or below_min_notional:
        err_msg = f"Order size below exchange minimum (minQty {min_qty:g}, minNotional ${min_notional:.2f})."

    return {
        "valid": is_valid_sz,
        "below_exchange_min": bool(below_min_qty or below_min_notional),
        "error": err_msg,
        "side": side,
        "target_risk_usd": round(target_risk_usd, 2),
        "qty_coins": round(qty, 8),
        "notional_usdt": round(notional_usdt, 2),
        "margin_required_usdt": round(notional_usdt / rec_lev, 2),
        "recommended_leverage": rec_lev,
        "stop_distance_pct": round(stop_dist_pct, 3),
        "entry_fee_pct": e_fee_pct,
        "exit_fee_pct": x_fee_pct,
        "round_trip_fee_pct": rt_fee_pct,
        "round_trip_fee_usd": round(round_trip_fee_usd, 3),
        "price_risk_usd": round(price_loss_usd, 2),
        "net_risk_including_fees_usd": round(total_net_risk_usd, 2),
        "fee_drag_pct": round(fee_drag_of_risk_pct, 1),
        "breakeven_move_pct": round(breakeven_move_pct, 4),
        "gross_rr": round(gross_rr, 2),
        "net_rr": round(net_rr, 2),
        "capped_by_margin": capped,
    }


# ---------------------------------------------------------------------------
# 5. Scalp Setup & Verdict Generator (3m / 5m + CVD + OBI + Guardrails)
# ---------------------------------------------------------------------------

def generate_scalp_verdict(
    symbol: str,
    tf_3m: Dict[str, Any],
    tf_5m: Dict[str, Any],
    cvd_meta: Dict[str, Any],
    guardrails: Dict[str, Any],
    ob_metrics: Dict[str, Any],
    tick_size: float = 0.01,
    funding_rate_pct: float = 0.0,
    primary_tf: str = "3m",
) -> Dict[str, Any]:
    tf_mode = "5m" if str(primary_tf or "3m").lower() == "5m" else "3m"
    tf_exec = tf_5m if tf_mode == "5m" else tf_3m
    s3 = tf_3m.get("summary", {})
    s5 = tf_5m.get("summary", {})
    s_exec = tf_exec.get("summary", {}) or s3
    st3 = tf_3m.get("structure", {})
    st5 = tf_5m.get("structure", {})
    st_exec = tf_exec.get("structure", {}) or st3

    price = float(s_exec.get("last_close", s3.get("last_close", 0.0)) or 0.0)
    atr3 = float(s3.get("atr14", price * 0.0025) or price * 0.0025)
    atr5 = float(s5.get("atr14", atr3 * 1.35) or atr3 * 1.35)

    from decimal import Decimal

    def _rt(v: float) -> float:
        if tick_size <= 0 or price <= 0:
            return round(v, 6)
        exp = Decimal(str(tick_size)).normalize().as_tuple().exponent
        prec = max(0, -exp) if isinstance(exp, int) else 6
        return round(round(v / tick_size) * tick_size, prec)

    stop_atr = max(atr5, 1.15 * atr3, tick_size)
    e9 = float(s_exec.get("ema9") or price)
    e21 = float(s_exec.get("ema21") or price)

    long_pts = 24
    short_pts = 24
    long_micro = 0
    short_micro = 0
    notes: List[str] = []

    # HTF 15m / 1H Guardrails (Core Trend Budget)
    if guardrails["bias_15m"] == "BULLISH":
        long_pts += 12
    elif guardrails["bias_15m"] == "BEARISH":
        short_pts += 12
    if guardrails["bias_1h"] == "BULLISH":
        long_pts += 8
    elif guardrails["bias_1h"] == "BEARISH":
        short_pts += 8

    # 3m / 5m EMA(9/21) + Session VWAP alignment (avoid double-counting & allow healthy 5m pullbacks on 3m)
    is_single_tf = (tf_3m is tf_5m) or (tf_3m.get("timeframe") == tf_5m.get("timeframe"))
    ema_stack_pts = 8 if is_single_tf else 10
    if s3.get("ema_alignment") == "BULL" and s5.get("ema_alignment") == "BULL":
        long_pts += ema_stack_pts
        notes.append("5m EMA(9 > 21) bullish stack" if (is_single_tf or tf_mode == "5m") else "3m & 5m EMA(9 > 21) bullish momentum stack")
    elif s3.get("ema_alignment") == "BEAR" and s5.get("ema_alignment") == "BEAR":
        short_pts += ema_stack_pts
        notes.append("5m EMA(9 < 21) bearish stack" if (is_single_tf or tf_mode == "5m") else "3m & 5m EMA(9 < 21) bearish momentum stack")
    elif not is_single_tf and s5.get("ema_alignment") == "BULL":
        long_pts += 5
        notes.append("5m EMA(9 > 21) bullish stack (3m pullback retest)")
    elif not is_single_tf and s5.get("ema_alignment") == "BEAR":
        short_pts += 5
        notes.append("5m EMA(9 < 21) bearish stack (3m bounce retest)")

    vwap_exec = s_exec.get("vwap")
    if vwap_exec:
        if price >= vwap_exec:
            long_pts += 6
        else:
            short_pts += 6

    # CVD + OBI Microstructure (clamped inside disciplined [-18, +26] micro-overlay budget to prevent 97-98 saturation)
    if cvd_meta.get("divergence") == "BULL_ABSORPTION":
        long_micro += 10
        notes.append("CVD Bullish Absorption (bids absorbing market sells)")
    elif cvd_meta.get("divergence") == "BEAR_EXHAUSTION":
        short_micro += 10
        notes.append("CVD Bearish Exhaustion (buyers stalling at highs)")
    elif float(cvd_meta.get("delta_last_bar", 0.0)) > 0:
        long_micro += 4
    elif float(cvd_meta.get("delta_last_bar", 0.0)) < 0:
        short_micro += 4

    obi = float(ob_metrics.get("obi", 0.0) or 0.0)
    # v3.4: Do NOT reward extreme same-side Top-10 OBI (>=0.20 lost -12.23R due to spoof liquidity); only penalize opposing walls!
    if obi <= -0.20:
        long_micro -= 8
        notes.append(f"Top-10 Book Ask-Heavy Headwind ({100 - float(ob_metrics.get('bid_share_pct', 50)):.0f}% Asks)")
    elif obi >= 0.20:
        short_micro -= 8
        notes.append(f"Top-10 Book Bid-Heavy Headwind ({ob_metrics.get('bid_share_pct', 50):.0f}% Bids)")

    # v4.8 Real-Time @aggTrade Whale Sweep Prints & Order-Book Wall Eating vs Spoof Pulling!
    wall_ev = str(ob_metrics.get("wall_event", "NONE"))
    whale_bias = str(ob_metrics.get("whale_tape_bias", "BALANCED"))
    if wall_ev == "ASK_WALL_EATEN":
        long_micro += 6
        short_micro -= 4
        notes.insert(0, "🐋 Overhead Ask Wall Eaten by Aggressive Whale Buys")
    elif wall_ev == "BID_WALL_EATEN":
        short_micro += 6
        long_micro -= 4
        notes.insert(0, "🐋 Support Bid Wall Eaten by Aggressive Whale Sells")
    elif wall_ev == "BID_WALL_SPOOF_PULLED":
        long_micro -= 5
        notes.append("⚠️ Spoof Bid Wall Pulled Without Fill")
    elif wall_ev == "ASK_WALL_SPOOF_PULLED":
        short_micro -= 5
        notes.append("⚠️ Spoof Ask Wall Pulled Without Fill")

    if whale_bias == "WHALE_SWEEPING_ASKS":
        long_micro += 5
        notes.append(f"🐋 Live Whale Ask Sweeps (+${float(ob_metrics.get('whale_net_flow_60s_usd', 0)):,.0f}/60s)")
    elif whale_bias == "WHALE_DUMPING_BIDS":
        short_micro += 5
        notes.append(f"🐋 Live Whale Bid Dumps (${float(ob_metrics.get('whale_net_flow_60s_usd', 0)):,.0f}/60s)")

    # v6.0: Enforce strict <= 8-bar recency gate on micro sweeps so 2-hour-old sweeps never inflate score or bypass knife guards!
    sweeps_exec = [sw for sw in st_exec.get("sweeps", []) if int(sw.get("bars_ago", 0) or 0) <= 8]
    if sweeps_exec:
        ls = sweeps_exec[-1]
        if ls["direction"] == "LONG":
            long_micro += 9
            notes.append(f"{tf_mode} {ls['label']}")
        else:
            short_micro += 9
            notes.append(f"{tf_mode} {ls['label']}")

    atr_exec = atr5 if tf_mode == "5m" else atr3
    obs_exec = [b for b in st_exec.get("order_blocks", []) if b.get("status") != "EXHAUSTED"]
    for b in obs_exec[:2]:
        if b.get("direction") == "BULL" and b["bottom"] <= price <= b["top"] + 0.50 * atr_exec:
            long_micro += 6
            notes.append(f"{tf_mode} {b['label']} hold")
            break
        if b.get("direction") == "BEAR" and b["bottom"] - 0.50 * atr_exec <= price <= b["top"]:
            short_micro += 6
            notes.append(f"{tf_mode} {b['label']} rejection")
            break

    vp_exec = st_exec.get("volume_profile") or {}
    if vp_exec.get("price_position") in ("ABOVE_VAH", "UPPER_VA"):
        long_micro += 3
    elif vp_exec.get("price_position") in ("BELOW_VAL", "LOWER_VA"):
        short_micro += 3

    # v3.5 Micro Whale Top & Bottom Reversal Engine (5m preferred if fresh, else 3m)
    wr3 = st3.get("whale_reversals") or {}
    wr5 = st5.get("whale_reversals") or {}
    base_sc_wr = wr5 if (wr5.get("signal") in ("TOP_REVERSAL", "BOTTOM_REVERSAL") and int(wr5.get("bars_ago", 99)) <= 5) else wr3
    vwap_z_sc = float(s5.get("vwap_zscore", s3.get("vwap_zscore", 0.0)) or 0.0)
    sc_whale_rev = enrich_whale_reversal_with_intel(
        base_sc_wr,
        price=price,
        atr=max(atr5, atr3),
        funding_rate_pct=funding_rate_pct,
        ob_walls=ob_metrics,
        vwap_z=vwap_z_sc,
    )
    sc_wr_sig = sc_whale_rev.get("signal", "NONE")
    sc_wr_score = int(sc_whale_rev.get("score", 0) or 0)
    if sc_wr_sig == "TOP_REVERSAL" and sc_wr_score >= 68:
        short_micro += 8 if sc_wr_score >= 80 else 6
        long_micro -= 8
        notes.insert(0, f"🐋 {sc_whale_rev.get('badge', 'WHALE TOP REVERSAL')} ({sc_wr_score})")
    elif sc_wr_sig == "BOTTOM_REVERSAL" and sc_wr_score >= 68:
        long_micro += 8 if sc_wr_score >= 80 else 6
        short_micro -= 8
        notes.insert(0, f"🐋 {sc_whale_rev.get('badge', 'WHALE BOTTOM REVERSAL')} ({sc_wr_score})")

    # Micro Whale Short / Long Liquidity Pools (strictly closed-bar causal 3m + 5m EQH/EQL + Liquidation Pockets)
    c3_raw = tf_3m.get("candles", [])
    c5_raw = tf_5m.get("candles", [])
    c3_closed = c3_raw[:-1] if (len(c3_raw) >= 12 and not bool(c3_raw[-1].get("is_closed", True))) else c3_raw
    c5_closed = c5_raw[:-1] if (len(c5_raw) >= 12 and not bool(c5_raw[-1].get("is_closed", True))) else c5_raw
    liq_3m = analyze_liquidity_map(c3_closed, price, atr3, timeframe="3m", funding_rate_pct=funding_rate_pct)
    liq_5m = liq_3m if is_single_tf else analyze_liquidity_map(c5_closed, price, atr5, timeframe="5m", funding_rate_pct=funding_rate_pct)
    if isinstance(st3, dict) and c3_closed:
        st3["liquidity_map"] = liq_3m
    if isinstance(st5, dict) and c5_closed and not is_single_tf:
        st5["liquidity_map"] = liq_5m

    liq_exec = liq_5m if tf_mode == "5m" else liq_3m
    sc_draw_pts = int(liq_exec.get("draw_bias_pts", 0))
    if sc_draw_pts > 0:
        long_micro += min(6, sc_draw_pts)
        if not is_single_tf and liq_5m.get("liquidity_draw") == "SHORT_LIQ_MAGNET_UP" and tf_mode == "3m":
            long_micro += 2
        notes.append(liq_exec["draw_summary"])
    elif sc_draw_pts < 0:
        short_micro += min(6, abs(sc_draw_pts))
        if not is_single_tf and liq_5m.get("liquidity_draw") == "LONG_LIQ_MAGNET_DOWN" and tf_mode == "3m":
            short_micro += 2
        notes.append(liq_exec["draw_summary"])

    long_pts += max(-18, min(26, long_micro))
    short_pts += max(-18, min(26, short_micro))

    # v4.2 Anti-Climax / Overextension Guard: penalize chasing stretched RSI / EMA21 / VWAP sigma extremes
    rsi_sc = float(s_exec.get("rsi14", s5.get("rsi14", s3.get("rsi14", 50.0))) or 50.0)
    if (rsi_sc >= 68.5 or (price - e21) > 1.45 * stop_atr or vwap_z_sc >= 1.90) and sc_wr_sig != "BOTTOM_REVERSAL":
        long_pts -= 12
        notes.append(f"{tf_mode} Climax Extension Guard (RSI {rsi_sc:.0f} • Z {vwap_z_sc:+.1f}σ)")
    if (rsi_sc <= 31.5 or (e21 - price) > 1.45 * stop_atr or vwap_z_sc <= -1.90) and sc_wr_sig != "TOP_REVERSAL":
        short_pts -= 12
        notes.append(f"{tf_mode} Climax Oversold Guard (RSI {rsi_sc:.0f} • Z {vwap_z_sc:+.1f}σ)")

    if ob_metrics.get("spread_warning"):
        long_pts -= 20
        short_pts -= 20
        notes.append(f"SPREAD GUARD ACTIVE ({ob_metrics['spread_pct']:.3f}% > 0.04%)")

    long_pts = int(max(5, min(90, long_pts)))
    short_pts = int(max(5, min(90, short_pts)))

    short_pools = liq_exec.get("short_liq_pools", []) or liq_5m.get("short_liq_pools", [])
    long_pools = liq_exec.get("long_liq_pools", []) or liq_5m.get("long_liq_pools", [])
    near_s_liq = liq_exec.get("nearest_short_liq") or liq_5m.get("nearest_short_liq")
    near_l_liq = liq_exec.get("nearest_long_liq") or liq_5m.get("nearest_long_liq")

    # Build Scalp Play A (Long) & Scalp Play B (Short) with Decoupled Stop-Hunt Guard & Realistic Magnet Targets
    ema_pocket_a = (e9 * 0.6 + e21 * 0.4) - 0.08 * stop_atr
    has_bull_swp = bool(
        (sweeps_exec and sweeps_exec[-1]["direction"] == "LONG")
        or (sc_wr_sig == "BOTTOM_REVERSAL" and sc_wr_score >= 68)
    )
    fvgs_exec = [f for f in st_exec.get("fvgs", []) if not f.get("mitigated")]
    bull_struct_anchors = [
        float(b.get("mid", (b["bottom"] + b["top"]) * 0.5))
        for b in obs_exec
        if b.get("direction") == "BULL" and (b["bottom"] - 0.15 * stop_atr) <= price <= (b["top"] + 0.40 * stop_atr)
    ] + [
        float(f.get("mid", (float(f.get("bottom", price)) + float(f.get("top", price))) * 0.5))
        for f in fvgs_exec
        if f.get("direction") == "BULL"
        and "bottom" in f
        and "top" in f
        and (float(f["bottom"]) - 0.10 * stop_atr) <= price <= (float(f["top"]) + 0.30 * stop_atr)
    ]
    near_htf_flr = guardrails.get("nearest_floor")
    if near_htf_flr and 0 < float(near_htf_flr.get("top", 0.0)) <= price + 0.20 * stop_atr and (price - float(near_htf_flr.get("top", 0.0))) <= 0.85 * stop_atr:
        bull_struct_anchors.append(float(near_htf_flr["top"]))

    if price >= ema_pocket_a:
        pullback_long = min(ema_pocket_a, price - 0.26 * stop_atr)
        a_knife_falling = False
    elif s5.get("ema_alignment") == "BULL" and price >= e21:
        # Healthy 5m pullback inside the EMA9..EMA21 value pocket (still holding above EMA21!)
        pullback_long = min(ema_pocket_a, price - 0.26 * stop_atr)
        a_knife_falling = False
    elif bull_struct_anchors:
        best_bull_anchor = min(bull_struct_anchors, key=lambda lv: abs(price - lv))
        pullback_long = min(price - 0.26 * stop_atr, best_bull_anchor)
        a_knife_falling = (price < e21 - 0.55 * stop_atr) and not has_bull_swp
    elif has_bull_swp:
        pullback_long = price - 0.26 * stop_atr
        a_knife_falling = False
    else:
        pullback_long = min(e21 - 0.26 * stop_atr, price - 0.28 * stop_atr)
        a_knife_falling = True
    pullback_long = min(pullback_long, price - max(tick_size, 0.08 * stop_atr))
    min_sc_pct_a = 0.0038 if (stop_atr / max(price, 1e-12)) < 0.0024 else 0.0072
    base_unit_a = max(1.18 * stop_atr, pullback_long * min_sc_pct_a, tick_size)
    sl_long = pullback_long - base_unit_a
    a_sl_protected = False
    a_sl_guard = f"Micro {min_sc_pct_a * 100:.2f}% / 1.18x ATR Invalidation"
    if sc_wr_sig == "BOTTOM_REVERSAL" and sc_wr_score >= 62 and sc_whale_rev.get("invalidation_px"):
        sc_inv_a = float(sc_whale_rev["invalidation_px"])
        if 0 < sc_inv_a < pullback_long and (pullback_long - sc_inv_a) <= 2.20 * stop_atr:
            sl_long = min(sl_long, sc_inv_a)
            a_sl_protected = True
            a_sl_guard = f"Protected below {sc_whale_rev.get('badge', 'Whale Spring')} Wick ({_rt(sc_inv_a)})"
    for lp in long_pools:
        lp_low = float(lp["band_low"])
        if lp_low > pullback_long:
            continue
        if (sl_long - 0.25 * stop_atr) <= lp_low <= pullback_long:
            cand_sl = lp_low - 0.20 * stop_atr
            if (pullback_long - cand_sl) <= 1.38 * stop_atr:
                sl_long = min(sl_long, cand_sl)
                a_sl_protected = True
                a_sl_guard = f"Protected 0.20x ATR below {lp['leverage_tag']} SSL ({_rt(lp['price'])})"
                break
        elif sl_long < lp_low - 0.08 * stop_atr:
            a_sl_protected = True
            a_sl_guard = f"Clear below {lp['leverage_tag']} SSL"
            break

    risk_a = max(pullback_long - sl_long, tick_size)
    ceil = guardrails.get("nearest_ceiling")
    higher_ceils = sorted(
        [z for z in guardrails.get("projected_zones", []) if z.get("bottom", 0) > pullback_long + 1.75 * risk_a],
        key=lambda z: z["bottom"],
    )
    # Anchor TP1/TP2 to realistic micro ATR volatility unit (do NOT inflate target distance when SL widens!)
    tp1_a = pullback_long + max(1.35 * base_unit_a, 1.15 * risk_a)
    a_mag_lbl = "2.35x ATR Micro Extension"
    if ceil and ceil["bottom"] >= pullback_long + 1.80 * risk_a:
        tp2_a = ceil["bottom"]
        a_mag_lbl = f"{ceil['timeframe']} Guardrail ({_rt(tp2_a)})"
    elif higher_ceils and long_pts >= 56:
        if ceil and ceil["bottom"] > pullback_long + 1.05 * risk_a:
            tp1_a = ceil["bottom"]
        tp2_a = higher_ceils[0]["bottom"]
        a_mag_lbl = f"{higher_ceils[0]['timeframe']} Liquidity Shelf"
    elif ceil and ceil["bottom"] > pullback_long and long_pts < 56:
        tp2_a = ceil["bottom"]
        a_mag_lbl = f"Capped by {ceil['timeframe']} Ceiling"
    else:
        tp2_a = pullback_long + max(2.45 * base_unit_a, 2.15 * risk_a)

    # Snap scalp TP1/TP2 to overhead Short Liquidity Pools (EQH / 100x-50x Short Liq) when clean
    if short_pools and tp2_a >= pullback_long + 1.85 * risk_a:
        s_tp1 = [p for p in short_pools if (pullback_long + 1.10 * base_unit_a) <= p["price"] <= (pullback_long + 1.85 * base_unit_a)]
        if s_tp1:
            tp1_a = s_tp1[0]["price"]
        s_tp2 = [p for p in short_pools if (pullback_long + 1.95 * risk_a) <= p["price"] <= (pullback_long + 3.40 * base_unit_a)]
        if s_tp2:
            best_s = max(s_tp2, key=lambda p: p["heat"])
            tp2_a = best_s["price"]
            a_mag_lbl = f"{best_s['label']} ({_rt(tp2_a)})"

    tp2_a = min(tp2_a, pullback_long + max(3.4 * base_unit_a, 2.65 * risk_a))
    tp1_a = min(tp1_a, pullback_long + 0.56 * max(tick_size, tp2_a - pullback_long))
    from backend.analyzer import adjust_levels_for_orderbook_walls

    w_adj_sc_a = adjust_levels_for_orderbook_walls(
        "LONG",
        pullback_long,
        sl_long,
        tp1_a,
        tp2_a,
        stop_atr,
        tick_size,
        ob_metrics.get("significant_bid_walls"),
        ob_metrics.get("significant_ask_walls"),
    )
    sl_long = w_adj_sc_a["sl"]
    tp1_a = w_adj_sc_a["tp1"]
    pullback_long_r = _rt(min(pullback_long, price - tick_size)) if price > tick_size else _rt(pullback_long)
    sl_long_r = _rt(min(sl_long, pullback_long_r - tick_size))
    tp1_a_r = _rt(max(tp1_a, pullback_long_r + tick_size))
    tp2_a_r = _rt(max(tp2_a, tp1_a_r + tick_size))
    risk_a = max(pullback_long_r - sl_long_r, tick_size)
    if w_adj_sc_a["sl_wall_guarded"]:
        a_sl_protected = True
        a_sl_guard = w_adj_sc_a["wall_note"]
    elif w_adj_sc_a["tp1_front_ran"] and w_adj_sc_a["wall_note"]:
        a_sl_guard = f"{a_sl_guard} • {w_adj_sc_a['wall_note']}"
    fee_calc_a = calculate_fee_adjusted_scalp_size(1000.0, 0.5, pullback_long_r, sl_long_r, tp2_a_r, "MAKER", "TAKER", False, 0.0001)
    a_in_zone = abs(price - pullback_long_r) <= 0.45 * stop_atr
    a_dist_atr = abs(price - pullback_long_r) / max(stop_atr, 1e-12)

    play_a = {
        "id": "SCALP_A",
        "side": "LONG",
        "timeframe": tf_mode,
        "valid": fee_calc_a["net_rr"] >= 1.45 and not ob_metrics.get("spread_warning") and not a_knife_falling,
        "status": ("ENTER NOW" if a_in_zone else "ARMED LIMIT")
        if (fee_calc_a["net_rr"] >= 1.45 and not ob_metrics.get("spread_warning") and not a_knife_falling)
        else ("WAIT RECLAIM (Below EMA21)" if a_knife_falling else f"FILTERED (Net R:R {fee_calc_a['net_rr']:.2f})"),
        "trigger": f"{tf_mode} limit bid on EMA(9/21) retest ({pullback_long_r}) + positive CVD delta",
        "entry_price": pullback_long_r,
        "entry_ladder": {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": pullback_long_r,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": _rt(min(pullback_long_r - tick_size, max(sl_long_r + 0.45 * risk_a, pullback_long_r - 0.20 * risk_a))),
        },
        "stop_loss": sl_long_r,
        "tp1": tp1_a_r,
        "tp2": tp2_a_r,
        "gross_rr": fee_calc_a["gross_rr"],
        "net_rr": fee_calc_a["net_rr"],
        "liquidity": {
            "short_liq_above": (
                {"price": _rt(near_s_liq["price"]), "label": near_s_liq["label"], "distance_pct": near_s_liq["distance_pct"], "heat": near_s_liq["heat"]}
                if near_s_liq else None
            ),
            "long_liq_below": (
                {"price": _rt(near_l_liq["price"]), "label": near_l_liq["label"], "distance_pct": near_l_liq["distance_pct"], "heat": near_l_liq["heat"]}
                if near_l_liq else None
            ),
            "target_magnet": a_mag_lbl,
            "sl_protected": a_sl_protected,
            "sl_guard": a_sl_guard,
            "liquidity_draw": liq_exec["liquidity_draw"],
        },
        "management": {
            "be_lock_price": _rt(pullback_long_r * 1.0008),
            "tp1_plan": f"Scale 50% at {tp1_a_r} & lock SL → BE+Fees ({_rt(pullback_long_r * 1.0008)})",
            "tp2_plan": f"Ride 50% into {tp2_a_r} ({a_mag_lbl})",
            "time_stop_label": "15m Stale-Scalp Guard",
        },
    }

    ema_pocket_b = (e9 * 0.6 + e21 * 0.4) + 0.08 * stop_atr
    has_bear_swp = bool(
        (sweeps_exec and sweeps_exec[-1]["direction"] == "SHORT")
        or (sc_wr_sig == "TOP_REVERSAL" and sc_wr_score >= 68)
    )
    bear_struct_anchors = [
        float(b.get("mid", (b["bottom"] + b["top"]) * 0.5))
        for b in obs_exec
        if b.get("direction") == "BEAR" and (b["bottom"] - 0.40 * stop_atr) <= price <= (b["top"] + 0.15 * stop_atr)
    ] + [
        float(f.get("mid", (float(f.get("bottom", price)) + float(f.get("top", price))) * 0.5))
        for f in fvgs_exec
        if f.get("direction") == "BEAR"
        and "bottom" in f
        and "top" in f
        and (float(f["bottom"]) - 0.30 * stop_atr) <= price <= (float(f["top"]) + 0.10 * stop_atr)
    ]
    near_htf_ceil = guardrails.get("nearest_ceiling")
    if near_htf_ceil and float(near_htf_ceil.get("bottom", 0.0)) >= price - 0.20 * stop_atr and (float(near_htf_ceil.get("bottom", 0.0)) - price) <= 0.85 * stop_atr:
        bear_struct_anchors.append(float(near_htf_ceil["bottom"]))

    if price <= ema_pocket_b:
        pullback_short = max(ema_pocket_b, price + 0.26 * stop_atr)
        b_knife_ripping = False
    elif s5.get("ema_alignment") == "BEAR" and price <= e21:
        # Healthy 5m bounce inside the EMA9..EMA21 bearish value pocket (still holding below EMA21!)
        pullback_short = max(ema_pocket_b, price + 0.26 * stop_atr)
        b_knife_ripping = False
    elif bear_struct_anchors:
        best_bear_anchor = min(bear_struct_anchors, key=lambda lv: abs(price - lv))
        pullback_short = max(price + 0.26 * stop_atr, best_bear_anchor)
        b_knife_ripping = (price > e21 + 0.55 * stop_atr) and not has_bear_swp
    elif has_bear_swp:
        pullback_short = price + 0.26 * stop_atr
        b_knife_ripping = False
    else:
        pullback_short = max(e21 + 0.26 * stop_atr, price + 0.28 * stop_atr)
        b_knife_ripping = True
    pullback_short = max(pullback_short, price + max(tick_size, 0.08 * stop_atr))
    min_sc_pct_b = 0.0038 if (stop_atr / max(price, 1e-12)) < 0.0024 else 0.0072
    base_unit_b = max(1.18 * stop_atr, pullback_short * min_sc_pct_b, tick_size)
    sl_short = pullback_short + base_unit_b
    b_sl_protected = False
    b_sl_guard = f"Micro {min_sc_pct_b * 100:.2f}% / 1.18x ATR Invalidation"
    if sc_wr_sig == "TOP_REVERSAL" and sc_wr_score >= 62 and sc_whale_rev.get("invalidation_px"):
        sc_inv_b = float(sc_whale_rev["invalidation_px"])
        if sc_inv_b > pullback_short and (sc_inv_b - pullback_short) <= 2.20 * stop_atr:
            sl_short = max(sl_short, sc_inv_b)
            b_sl_protected = True
            b_sl_guard = f"Protected above {sc_whale_rev.get('badge', 'Whale UTAD')} Wick ({_rt(sc_inv_b)})"
    for sp in short_pools:
        sp_high = float(sp["band_high"])
        if sp_high < pullback_short:
            continue
        if pullback_short <= sp_high <= (sl_short + 0.25 * stop_atr):
            cand_b_sl = sp_high + 0.20 * stop_atr
            if (cand_b_sl - pullback_short) <= 1.38 * stop_atr:
                sl_short = max(sl_short, cand_b_sl)
                b_sl_protected = True
                b_sl_guard = f"Protected 0.20x ATR above {sp['leverage_tag']} BSL ({_rt(sp['price'])})"
                break
        elif sl_short > sp_high + 0.08 * stop_atr:
            b_sl_protected = True
            b_sl_guard = f"Clear above {sp['leverage_tag']} BSL"
            break

    risk_b = max(sl_short - pullback_short, tick_size)
    flr = guardrails.get("nearest_floor")
    lower_floors = sorted(
        [z for z in guardrails.get("projected_zones", []) if 0 < z.get("top", 0) < pullback_short - 1.75 * risk_b],
        key=lambda z: z["top"],
        reverse=True,
    )
    tp1_b = pullback_short - max(1.35 * base_unit_b, 1.15 * risk_b)
    b_mag_lbl = "2.35x ATR Micro Extension"
    if flr and flr["top"] <= pullback_short - 1.80 * risk_b:
        tp2_b = flr["top"]
        b_mag_lbl = f"{flr['timeframe']} Guardrail ({_rt(tp2_b)})"
    elif lower_floors and short_pts >= 56:
        if flr and flr["top"] < pullback_short - 1.05 * risk_b:
            tp1_b = flr["top"]
        tp2_b = lower_floors[0]["top"]
        b_mag_lbl = f"{lower_floors[0]['timeframe']} Liquidity Shelf"
    elif flr and flr["top"] < pullback_short and short_pts < 56:
        tp2_b = flr["top"]
        b_mag_lbl = f"Capped by {flr['timeframe']} Floor"
    else:
        tp2_b = max(tick_size, pullback_short - max(2.45 * base_unit_b, 2.15 * risk_b))

    if long_pools and tp2_b <= pullback_short - 1.85 * risk_b:
        l_tp1 = [p for p in long_pools if (pullback_short - 1.85 * base_unit_b) <= p["price"] <= (pullback_short - 1.10 * base_unit_b)]
        if l_tp1:
            tp1_b = l_tp1[0]["price"]
        l_tp2 = [p for p in long_pools if max(tick_size, pullback_short - 3.40 * base_unit_b) <= p["price"] <= (pullback_short - 1.95 * risk_b)]
        if l_tp2:
            best_l = max(l_tp2, key=lambda p: p["heat"])
            tp2_b = best_l["price"]
            b_mag_lbl = f"{best_l['label']} ({_rt(tp2_b)})"

    tp2_b = max(tick_size, max(tp2_b, pullback_short - max(3.4 * base_unit_b, 2.65 * risk_b)))
    tp1_b = max(tp1_b, pullback_short - 0.56 * max(tick_size, pullback_short - tp2_b))
    w_adj_sc_b = adjust_levels_for_orderbook_walls(
        "SHORT",
        pullback_short,
        sl_short,
        tp1_b,
        tp2_b,
        stop_atr,
        tick_size,
        ob_metrics.get("significant_bid_walls"),
        ob_metrics.get("significant_ask_walls"),
    )
    sl_short = w_adj_sc_b["sl"]
    tp1_b = w_adj_sc_b["tp1"]
    pullback_short_r = _rt(max(pullback_short, price + tick_size))
    sl_short_r = _rt(max(sl_short, pullback_short_r + tick_size))
    tp1_b_r = _rt(min(tp1_b, pullback_short_r - tick_size))
    tp2_b_r = _rt(max(tick_size, min(tp2_b, tp1_b_r - tick_size)))
    risk_b = max(sl_short_r - pullback_short_r, tick_size)
    if w_adj_sc_b["sl_wall_guarded"]:
        b_sl_protected = True
        b_sl_guard = w_adj_sc_b["wall_note"]
    elif w_adj_sc_b["tp1_front_ran"] and w_adj_sc_b["wall_note"]:
        b_sl_guard = f"{b_sl_guard} • {w_adj_sc_b['wall_note']}"
    fee_calc_b = calculate_fee_adjusted_scalp_size(1000.0, 0.5, pullback_short_r, sl_short_r, tp2_b_r, "MAKER", "TAKER", False, 0.0001)
    b_in_zone = abs(price - pullback_short_r) <= 0.45 * stop_atr
    b_dist_atr = abs(price - pullback_short_r) / max(stop_atr, 1e-12)

    play_b = {
        "id": "SCALP_B",
        "side": "SHORT",
        "timeframe": tf_mode,
        "valid": fee_calc_b["net_rr"] >= 1.45 and not ob_metrics.get("spread_warning") and not b_knife_ripping,
        "status": ("ENTER NOW" if b_in_zone else "ARMED LIMIT")
        if (fee_calc_b["net_rr"] >= 1.45 and not ob_metrics.get("spread_warning") and not b_knife_ripping)
        else ("WAIT REJECT (Above EMA21)" if b_knife_ripping else f"FILTERED (Net R:R {fee_calc_b['net_rr']:.2f})"),
        "trigger": f"{tf_mode} limit ask at EMA(9/21) bounce ({pullback_short_r}) + negative CVD delta",
        "entry_price": pullback_short_r,
        "entry_ladder": {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": pullback_short_r,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": _rt(max(pullback_short_r + tick_size, min(sl_short_r - 0.45 * risk_b, pullback_short_r + 0.20 * risk_b))),
        },
        "stop_loss": sl_short_r,
        "tp1": tp1_b_r,
        "tp2": tp2_b_r,
        "gross_rr": fee_calc_b["gross_rr"],
        "net_rr": fee_calc_b["net_rr"],
        "liquidity": {
            "short_liq_above": (
                {"price": _rt(near_s_liq["price"]), "label": near_s_liq["label"], "distance_pct": near_s_liq["distance_pct"], "heat": near_s_liq["heat"]}
                if near_s_liq else None
            ),
            "long_liq_below": (
                {"price": _rt(near_l_liq["price"]), "label": near_l_liq["label"], "distance_pct": near_l_liq["distance_pct"], "heat": near_l_liq["heat"]}
                if near_l_liq else None
            ),
            "target_magnet": b_mag_lbl,
            "sl_protected": b_sl_protected,
            "sl_guard": b_sl_guard,
            "liquidity_draw": liq_exec["liquidity_draw"],
        },
        "management": {
            "be_lock_price": _rt(pullback_short_r * 0.9992),
            "tp1_plan": f"Scale 50% at {tp1_b_r} & lock SL → BE+Fees ({_rt(pullback_short_r * 0.9992)})",
            "tp2_plan": f"Ride 50% into {tp2_b_r} ({b_mag_lbl})",
            "time_stop_label": "15m Stale-Scalp Guard",
        },
    }

    # Walk-Forward Bayesian Calibration on 3m/5m Scalp Plays
    from backend.signal_predictor import calibrate_setup_prediction, walk_forward_backtest

    if tf_mode == "5m":
        wf_src = c5_closed if len(c5_closed) >= 50 else c3_closed
    else:
        wf_src = c3_closed if len(c3_closed) >= 55 else c5_closed
    wf_a = walk_forward_backtest(wf_src, side="LONG", horizon_bars=16, symbol=symbol)
    wf_b = walk_forward_backtest(wf_src, side="SHORT", horizon_bars=16, symbol=symbol)
    rvol_exec = float(s_exec.get("rvol", s3.get("rvol", 1.0)) or 1.0)
    atr_exec_pct = float(s_exec.get("atr_pct", s3.get("atr_pct", 0.4)) or 0.4)
    sc_traps = ["FUNDING_WHIPSAW"] if ob_metrics.get("spread_warning") else []
    a_sc_logit = (0.14 if liq_exec["liquidity_draw"] == "SHORT_LIQ_MAGNET_UP" else (-0.18 if liq_exec["liquidity_draw"] == "LONG_LIQ_MAGNET_DOWN" else 0.0)) + (-0.14 if obi <= -0.15 else 0.0)
    b_sc_logit = (0.14 if liq_exec["liquidity_draw"] == "LONG_LIQ_MAGNET_DOWN" else (-0.18 if liq_exec["liquidity_draw"] == "SHORT_LIQ_MAGNET_UP" else 0.0)) + (-0.14 if obi >= 0.15 else 0.0)

    play_a["prediction"] = calibrate_setup_prediction(
        confluence_score=long_pts,
        counter_score=short_pts,
        rr_ratio=float(fee_calc_a["net_rr"]),
        entry_distance_atr=a_dist_atr,
        atr_pct=atr_exec_pct,
        rvol=rvol_exec,
        wf_stats=wf_a,
        trap_codes=sc_traps,
        side="LONG",
        funding_rate_pct=funding_rate_pct,
        liquidity_bonus_logit=a_sc_logit,
        symbol=symbol,
        timeframe=tf_mode,
        liquidity_context=play_a["liquidity"],
        obi=obi,
    )
    play_b["prediction"] = calibrate_setup_prediction(
        confluence_score=short_pts,
        counter_score=long_pts,
        rr_ratio=float(fee_calc_b["net_rr"]),
        entry_distance_atr=b_dist_atr,
        atr_pct=atr_exec_pct,
        rvol=rvol_exec,
        wf_stats=wf_b,
        trap_codes=sc_traps,
        side="SHORT",
        funding_rate_pct=funding_rate_pct,
        liquidity_bonus_logit=b_sc_logit,
        symbol=symbol,
        timeframe=tf_mode,
        liquidity_context=play_b["liquidity"],
        obi=obi,
    )

    dom = max(long_pts, short_pts)
    is_long_dom_sc = long_pts >= short_pts
    if ob_metrics.get("spread_warning"):
        verdict = "SPREAD BLOCKED"
    elif dom < 50 or abs(long_pts - short_pts) < 5:
        verdict = "WAIT MICRO-SWEEP"
    elif is_long_dom_sc:
        verdict = ("EXECUTE SCALP LONG" if a_in_zone else "SCALP LONG") if play_a["valid"] else "WAIT MICRO-SWEEP"
    else:
        verdict = ("EXECUTE SCALP SHORT" if b_in_zone else "SCALP SHORT") if play_b["valid"] else "WAIT MICRO-SWEEP"

    # Unify opposing scalp play status so non-dominant side never flashes ENTER NOW against dominant scalp verdict
    if verdict in ("EXECUTE SCALP LONG", "SCALP LONG") and play_b["valid"]:
        play_b["status"] = "COUNTER-BIAS STANDBY"
    elif verdict in ("EXECUTE SCALP SHORT", "SCALP SHORT") and play_a["valid"]:
        play_a["status"] = "COUNTER-BIAS STANDBY"

    maj_s = liq_exec.get("major_short_magnet") or near_s_liq
    maj_l = liq_exec.get("major_long_magnet") or near_l_liq

    return {
        "symbol": symbol,
        "primary_tf": tf_mode,
        "confluence_score": dom,
        "long_score": long_pts,
        "short_score": short_pts,
        "verdict": verdict,
        "whale_reversal": sc_whale_rev,
        "rationale": notes[:4] if notes else ["Balanced 3m/5m tape; wait for OBI wall + sweep"],
        "liquidity_overview": {
            "liquidity_draw": liq_exec["liquidity_draw"],
            "draw_summary": liq_exec["draw_summary"],
            "htf_5m_draw": liq_5m["liquidity_draw"],
            "short_liq_magnet": (
                {"price": _rt(maj_s["price"]), "label": maj_s["label"], "distance_pct": maj_s["distance_pct"], "heat": maj_s["heat"]}
                if maj_s else None
            ),
            "long_liq_magnet": (
                {"price": _rt(maj_l["price"]), "label": maj_l["label"], "distance_pct": maj_l["distance_pct"], "heat": maj_l["heat"]}
                if maj_l else None
            ),
        },
        "play_a": play_a,
        "play_b": play_b,
    }


# ---------------------------------------------------------------------------
# 6. On-Demand Routed WebSocket Manager (Tab 2 ONLY — Zero Overhead on Tab 1)
# ---------------------------------------------------------------------------

def is_allowed_stream_status(payload: Dict[str, Any]) -> bool:
    """Respect Binance stream status filter: if 'st' is present, require st == 1 (TRADING)."""
    if "st" in payload and int(payload["st"]) != 1:
        return False
    return True


async def connect_routed_endpoint(
    session: aiohttp.ClientSession,
    primary_base: str,
    streams_query: str,
) -> Tuple[aiohttp.ClientWebSocketResponse, str]:
    """Connect to Binance routed endpoint (/market/stream or /public/stream) with clean fallback."""
    urls = [
        f"{primary_base}?streams={streams_query}",
        f"{config.BINANCE_WS_COMBINED_FALLBACK}?streams={streams_query}",
    ]
    last_exc: Optional[Exception] = None
    for url in urls:
        try:
            ws = await session.ws_connect(
                url,
                heartbeat=20.0,
                timeout=aiohttp.ClientWSTimeout(ws_receive=45.0),
            )
            return ws, url
        except Exception as exc:
            last_exc = exc
            logger.warning("Routed WS handshake failed on %s (%s)", url, exc)
    assert last_exc is not None
    raise last_exc


class OnDemandScalpStreamManager:
    """
    Subscribes to high-frequency Tab 2 streams ONLY when >=1 browser client is viewing Tab 2:
      - Market Routed: wss://fstream.binance.com/market/stream?streams=<sym>@kline_3m/<sym>@kline_5m/<sym>@aggTrade
      - Public Routed: wss://fstream.binance.com/public/stream?streams=<sym>@bookTicker/<sym>@depth10@100ms
    Cleanly closes both sockets immediately when switching back to Tab 1.
    """

    def __init__(
        self,
        client: BinanceFuturesClient,
        on_scalp_event: Callable[[str, Dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.client = client
        self.on_scalp_event = on_scalp_event
        self.symbol: str = "BTCUSDT"
        self.is_running: bool = False

        # Live microstructure accumulators
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0
        self.bids_10: List[Tuple[float, float]] = []
        self.asks_10: List[Tuple[float, float]] = []
        self.cvd_base_prior_bars: float = 0.0
        self.current_bar_open_sec: int = 0
        self.live_bar_agg_delta_usd: float = 0.0
        self.tape_buy_usd_60s: float = 0.0
        self.tape_sell_usd_60s: float = 0.0
        self.whale_prints_60s: List[Dict[str, Any]] = []
        self.recent_trades_3s: List[Tuple[float, float, float, str]] = []  # (ts_s, price, usd, side)
        self._tracked_ask_wall: Optional[Tuple[float, float, float]] = None  # (price, usd, ts_s)
        self._tracked_bid_wall: Optional[Tuple[float, float, float]] = None
        self.last_wall_event: str = "NONE"
        self.last_wall_event_ts: float = 0.0
        self._seeded_cvd_sym: str = ""
        self._seeded_cvd_ts: float = 0.0

        self.market_url: str = ""
        self.public_url: str = ""
        self.frame_counts: Dict[str, int] = {
            "kline_3m": 0,
            "kline_5m": 0,
            "aggTrade": 0,
            "bookTicker": 0,
            "depth10": 0,
        }

        self._tasks: List[asyncio.Task] = []
        self._stop_evt = asyncio.Event()

    def seed_cvd_baseline(self, cvd_series: List[Dict[str, Any]], symbol: str = "") -> None:
        sym_u = str(symbol or self.symbol or "").upper()
        if not cvd_series:
            self.cvd_base_prior_bars = 0.0
            self.live_bar_agg_delta_usd = 0.0
            self._seeded_cvd_sym = sym_u
            self._seeded_cvd_ts = time.time()
            return
        last_pt = cvd_series[-1]
        pt_t = int(last_pt["time"])
        if self._seeded_cvd_sym == sym_u and self.current_bar_open_sec > pt_t:
            return
        self.current_bar_open_sec = pt_t
        self.cvd_base_prior_bars = float(last_pt["value"]) - float(last_pt["delta"])
        self.live_bar_agg_delta_usd = float(last_pt["delta"])
        self._seeded_cvd_sym = sym_u
        self._seeded_cvd_ts = time.time()

    def record_trade_and_check_whale(self, px: float, qty: float, is_buyer_maker: bool, now_s: Optional[float] = None) -> None:
        ts = now_s if now_s is not None else time.time()
        usd = px * qty
        side = "SELL" if is_buyer_maker else "BUY"
        if is_buyer_maker:
            self.live_bar_agg_delta_usd -= usd
        else:
            self.live_bar_agg_delta_usd += usd
        self.recent_trades_3s = [t for t in self.recent_trades_3s if (ts - t[0]) <= 3.5]
        self.recent_trades_3s.append((ts, px, usd, side))
        min_w = 80_000.0 if self.symbol in ("BTCUSDT", "ETHUSDT") else 25_000.0
        self.whale_prints_60s = [w for w in self.whale_prints_60s if (ts - float(w["ts_s"])) <= 60.0]
        if usd >= min_w:
            self.whale_prints_60s.append({"ts_s": ts, "price": px, "usd": usd, "side": side})

    def update_depth_and_detect_wall_action(
        self,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
        now_s: Optional[float] = None,
    ) -> str:
        """Distinguish real Order-Book Wall Eating (breakout/breakdown) from Spoof Wall Pulling (trap)."""
        ts = now_s if now_s is not None else time.time()
        self.bids_10 = bids[:10]
        self.asks_10 = asks[:10]
        if self.bids_10 and self.best_bid <= 0:
            self.best_bid = self.bids_10[0][0]
        if self.asks_10 and self.best_ask <= 0:
            self.best_ask = self.asks_10[0][0]

        def _dominant_wall(levels: List[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
            if len(levels) < 3:
                return None
            notional = [(p, p * q) for p, q in levels if p > 0 and q > 0]
            if len(notional) < 3:
                return None
            vals = sorted(u for _, u in notional)
            med = max(vals[len(vals) // 2], 1.0)
            top_p, top_u = max(notional, key=lambda x: x[1])
            if top_u >= max(25_000.0, med * 2.8):
                return (top_p, top_u)
            return None

        # Check previously tracked Ask Wall
        if self._tracked_ask_wall is not None:
            wp, wu, wts = self._tracked_ask_wall
            if (ts - wts) <= 20.0:
                rem_u = sum(p * q for p, q in self.asks_10 if abs(p - wp) / max(wp, 1e-12) <= 0.0004)
                if rem_u < wu * 0.35:
                    traded_buy_u = sum(
                        u for t_s, t_p, u, sd in self.recent_trades_3s
                        if (ts - t_s) <= 3.5 and sd == "BUY" and t_p >= wp * 0.9996
                    )
                    if traded_buy_u >= wu * 0.28:
                        self.last_wall_event = "ASK_WALL_EATEN"
                        self.last_wall_event_ts = ts
                    elif (
                        traded_buy_u <= wu * 0.08
                        and self.best_ask > 0
                        and self.best_ask < wp
                        and (len(self.asks_10) < 10 or wp <= self.asks_10[-1][0])
                    ):
                        # Only fire SPOOF_PULLED when wp is STILL inside visible Top-10 ask window (not scrolled out on a drop!)
                        self.last_wall_event = "ASK_WALL_SPOOF_PULLED"
                        self.last_wall_event_ts = ts
                    self._tracked_ask_wall = None

        # Check previously tracked Bid Wall
        if self._tracked_bid_wall is not None:
            wp_b, wu_b, wts_b = self._tracked_bid_wall
            if (ts - wts_b) <= 20.0:
                rem_ub = sum(p * q for p, q in self.bids_10 if abs(p - wp_b) / max(wp_b, 1e-12) <= 0.0004)
                if rem_ub < wu_b * 0.35:
                    traded_sell_u = sum(
                        u for t_s, t_p, u, sd in self.recent_trades_3s
                        if (ts - t_s) <= 3.5 and sd == "SELL" and t_p <= wp_b * 1.0004
                    )
                    if traded_sell_u >= wu_b * 0.28:
                        self.last_wall_event = "BID_WALL_EATEN"
                        self.last_wall_event_ts = ts
                    elif (
                        traded_sell_u <= wu_b * 0.08
                        and self.best_bid > 0
                        and self.best_bid > wp_b
                        and (len(self.bids_10) < 10 or wp_b >= self.bids_10[-1][0])
                    ):
                        # Only fire SPOOF_PULLED when wp_b is STILL inside visible Top-10 bid window (not scrolled out on a rally!)
                        self.last_wall_event = "BID_WALL_SPOOF_PULLED"
                        self.last_wall_event_ts = ts
                    self._tracked_bid_wall = None

        dom_a = _dominant_wall(self.asks_10)
        if dom_a is not None:
            if (
                self._tracked_ask_wall is not None
                and (ts - self._tracked_ask_wall[2]) <= 20.0
                and abs(dom_a[0] - self._tracked_ask_wall[0]) / max(self._tracked_ask_wall[0], 1e-12) <= 0.0004
            ):
                # Preserve peak wall size while at the same price so gradual 1-3s sweeps trigger ASK_WALL_EATEN!
                self._tracked_ask_wall = (dom_a[0], max(self._tracked_ask_wall[1], dom_a[1]), self._tracked_ask_wall[2])
            else:
                self._tracked_ask_wall = (dom_a[0], dom_a[1], ts)
        dom_b = _dominant_wall(self.bids_10)
        if dom_b is not None:
            if (
                self._tracked_bid_wall is not None
                and (ts - self._tracked_bid_wall[2]) <= 20.0
                and abs(dom_b[0] - self._tracked_bid_wall[0]) / max(self._tracked_bid_wall[0], 1e-12) <= 0.0004
            ):
                self._tracked_bid_wall = (dom_b[0], max(self._tracked_bid_wall[1], dom_b[1]), self._tracked_bid_wall[2])
            else:
                self._tracked_bid_wall = (dom_b[0], dom_b[1], ts)

        if (ts - self.last_wall_event_ts) > 65.0:
            self.last_wall_event = "NONE"
        return self.last_wall_event

    def get_live_microstructure(self) -> Dict[str, Any]:
        now_s = time.time()
        ob = evaluate_orderbook_and_spread(self.best_bid, self.best_ask, self.bids_10, self.asks_10)
        active_w = [w for w in self.whale_prints_60s if (now_s - float(w["ts_s"])) <= 60.0]
        w_buy = sum(float(w["usd"]) for w in active_w if w["side"] == "BUY")
        w_sell = sum(float(w["usd"]) for w in active_w if w["side"] == "SELL")
        w_buy_n = sum(1 for w in active_w if w["side"] == "BUY")
        w_sell_n = sum(1 for w in active_w if w["side"] == "SELL")
        w_net = w_buy - w_sell
        if (w_buy_n >= 2 or w_buy >= 60_000.0) and w_net >= 40_000.0 and w_buy >= w_sell * 1.5:
            w_bias = "WHALE_SWEEPING_ASKS"
        elif (w_sell_n >= 2 or w_sell >= 60_000.0) and w_net <= -40_000.0 and w_sell >= w_buy * 1.5:
            w_bias = "WHALE_DUMPING_BIDS"
        else:
            w_bias = "BALANCED"
        wall_ev = self.last_wall_event if (now_s - self.last_wall_event_ts) <= 65.0 else "NONE"
        return {
            **ob,
            "cvd_live": round(self.cvd_base_prior_bars + self.live_bar_agg_delta_usd, 2),
            "bar_delta_live": round(self.live_bar_agg_delta_usd, 2),
            "whale_buy_prints_60s": w_buy_n,
            "whale_sell_prints_60s": w_sell_n,
            "whale_net_flow_60s_usd": round(w_net, 0),
            "whale_tape_bias": w_bias,
            "wall_event": wall_ev,
            "current_bar_time": self.current_bar_open_sec,
            "is_streaming": self.is_running,
            "market_url": self.market_url,
            "public_url": self.public_url,
            "frame_counts": dict(self.frame_counts),
        }

    async def activate(self, symbol: str) -> None:
        sym = symbol.upper()
        if self.is_running and sym == self.symbol:
            return
        prev_sym = self.symbol
        if self.is_running:
            await self.deactivate()

        self.symbol = sym
        # Always purge stale orderbook/wall state on re-activation; preserve fresh CVD seed if /api/scalp/snapshot just seeded it!
        self.best_bid = 0.0
        self.best_ask = 0.0
        self.bids_10 = []
        self.asks_10 = []
        self._tracked_ask_wall = None
        self._tracked_bid_wall = None
        self.recent_trades_3s = []
        if sym != prev_sym:
            self.whale_prints_60s = []
            self.last_wall_event = "NONE"
            self.last_wall_event_ts = 0.0
        has_fresh_cvd_seed = (self._seeded_cvd_sym == sym) and ((time.time() - self._seeded_cvd_ts) <= 20.0)
        if sym != prev_sym and not has_fresh_cvd_seed:
            self.cvd_base_prior_bars = 0.0
            self.current_bar_open_sec = 0
            self.live_bar_agg_delta_usd = 0.0
        self._stop_evt.clear()
        self.is_running = True
        logger.info("Activating Tab 2 On-Demand Scalp Streams for %s", sym)
        self._tasks = [
            asyncio.create_task(self._market_loop(sym), name=f"scalp-market-{sym}"),
            asyncio.create_task(self._public_loop(sym), name=f"scalp-public-{sym}"),
            asyncio.create_task(self._throttled_ui_emit_loop(sym), name=f"scalp-emit-{sym}"),
        ]

    async def deactivate(self) -> None:
        if not self.is_running and not self._tasks:
            return
        logger.info("Deactivating Tab 2 High-Frequency Scalp Streams (Tab 1 lightweight mode)")
        self.is_running = False
        self._stop_evt.set()
        for t in self._tasks:
            if not t.done():
                t.cancel()
        for t in self._tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        self.market_url = ""
        self.public_url = ""
        self.best_bid = 0.0
        self.best_ask = 0.0
        self.bids_10 = []
        self.asks_10 = []
        self._tracked_ask_wall = None
        self._tracked_bid_wall = None

    async def _market_loop(self, symbol: str) -> None:
        s_low = symbol.lower()
        streams = f"{s_low}@kline_3m/{s_low}@kline_5m/{s_low}@aggTrade"
        backoff = 1.0
        while not self._stop_evt.is_set():
            try:
                session = await self.client.ensure_session()
                ws, url = await connect_routed_endpoint(session, config.BINANCE_WS_MARKET_ROUTED, streams)
                self.market_url = url
                logger.info("Scalp Market Stream connected (%s) -> %s", symbol, url)
                backoff = 1.0
                try:
                    async for msg in ws:
                        if self._stop_evt.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            raw = json.loads(msg.data)
                            data = raw.get("data", raw)
                            if not isinstance(data, dict) or not is_allowed_stream_status(data):
                                continue
                            ev = data.get("e")
                            if ev == "kline":
                                k = data.get("k", {})
                                iv = k.get("i", "3m")
                                candle = parse_ws_kline(k)
                                if iv == "3m":
                                    self.frame_counts["kline_3m"] += 1
                                    q_c = float(candle.get("quote_volume", 0.0) or 0.0)
                                    tb_c = float(candle.get("taker_buy_quote", q_c * 0.5) if candle.get("taker_buy_quote") is not None else q_c * 0.5)
                                    k_delta_c = 2.0 * tb_c - q_c
                                    if candle["time"] > self.current_bar_open_sec:
                                        if self.current_bar_open_sec > 0:
                                            if (candle["time"] // 86400) != (self.current_bar_open_sec // 86400):
                                                self.cvd_base_prior_bars = 0.0
                                            else:
                                                self.cvd_base_prior_bars += self.live_bar_agg_delta_usd
                                        self.live_bar_agg_delta_usd = k_delta_c
                                        self.current_bar_open_sec = candle["time"]
                                    elif candle["time"] == self.current_bar_open_sec and candle.get("is_closed"):
                                        self.live_bar_agg_delta_usd = k_delta_c
                                else:
                                    self.frame_counts["kline_5m"] += 1
                                await self.on_scalp_event(
                                    "scalp_kline",
                                    {"symbol": symbol, "interval": iv, "candle": candle},
                                )
                            elif ev == "aggTrade":
                                self.frame_counts["aggTrade"] += 1
                                px = float(data.get("p", 0.0) or 0.0)
                                qty = float(data.get("q", 0.0) or 0.0)
                                usd = px * qty
                                # m == True => buyer is market maker => aggressive SELL
                                # m == False => buyer is taker => aggressive BUY
                                is_buyer_maker = bool(data.get("m", False))
                                self.record_trade_and_check_whale(px, qty, is_buyer_maker)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.debug("Scalp market stream retry (%s): %s", symbol, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.7, 10.0)

    async def _public_loop(self, symbol: str) -> None:
        s_low = symbol.lower()
        streams = f"{s_low}@bookTicker/{s_low}@depth10@100ms"
        backoff = 1.0
        while not self._stop_evt.is_set():
            try:
                session = await self.client.ensure_session()
                ws, url = await connect_routed_endpoint(session, config.BINANCE_WS_PUBLIC_ROUTED, streams)
                self.public_url = url
                logger.info("Scalp Public Book Stream connected (%s) -> %s", symbol, url)
                backoff = 1.0
                try:
                    async for msg in ws:
                        if self._stop_evt.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            raw = json.loads(msg.data)
                            stream_name = str(raw.get("stream", ""))
                            data = raw.get("data", raw)
                            if not isinstance(data, dict) or not is_allowed_stream_status(data):
                                continue
                            if "bookTicker" in stream_name or data.get("e") == "bookTicker":
                                self.frame_counts["bookTicker"] += 1
                                self.best_bid = float(data.get("b", self.best_bid) or 0.0)
                                self.best_ask = float(data.get("a", self.best_ask) or 0.0)
                            elif "depth10" in stream_name or data.get("e") == "depthUpdate":
                                self.frame_counts["depth10"] += 1
                                b_raw = data.get("b", data.get("bids", []))
                                a_raw = data.get("a", data.get("asks", []))
                                self.update_depth_and_detect_wall_action(
                                    [(float(p), float(q)) for p, q in b_raw[:10]],
                                    [(float(p), float(q)) for p, q in a_raw[:10]],
                                )
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.debug("Scalp public stream retry (%s): %s", symbol, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.7, 10.0)

    async def _throttled_ui_emit_loop(self, symbol: str) -> None:
        """Coalesce 100ms depth/aggTrade bursts into smooth 5Hz UI pushes."""
        while not self._stop_evt.is_set():
            await asyncio.sleep(0.20)
            if self._stop_evt.is_set():
                break
            if not (self.best_bid > 0 or self.bids_10 or self.current_bar_open_sec > 0):
                continue
            micro = self.get_live_microstructure()
            micro["symbol"] = symbol
            await self.on_scalp_event("scalp_micro", micro)
