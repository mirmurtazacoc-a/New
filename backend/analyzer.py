"""Deterministic Technical, SMC Structure, Silent 4H/1D Macro & Confluence Engine."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend import config


# ---------------------------------------------------------------------------
# 1. Core Technical Indicators (MA, UTC Session VWAP, RSI + Div, ATR, RVOL)
# ---------------------------------------------------------------------------

def compute_sma(values: np.ndarray, period: int) -> np.ndarray:
    """Compute Simple Moving Average with NaN padding for initial lookback."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < period or period <= 0:
        return out
    csum = np.cumsum(np.insert(values, 0, 0.0))
    out[period - 1 :] = (csum[period:] - csum[:-period]) / float(period)
    return out


def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's Average True Range (ATR)."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    tr = np.zeros(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    if n > 1:
        prev_c = closes[:-1]
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
        )
    if n < period:
        out[-1] = float(np.mean(tr))
        return out
    out[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / float(period)
    for i in range(period, n):
        out[i] = out[i - 1] * (1.0 - alpha) + tr[i] * alpha
    return out


def compute_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's Relative Strength Index (RSI)."""
    n = len(closes)
    out = np.full(n, np.nan, dtype=float)
    if n <= period:
        return out
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    out[period] = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            out[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    return out


def compute_session_vwap(candles: List[Dict[str, Any]]) -> np.ndarray:
    """Compute intraday Session VWAP anchored to 00:00 UTC daily open."""
    n = len(candles)
    vwap = np.full(n, np.nan, dtype=float)
    cum_pv = 0.0
    cum_v = 0.0
    current_day: Optional[int] = None

    for i, c in enumerate(candles):
        day_bucket = int(c["time"]) // 86400
        if day_bucket != current_day:
            current_day = day_bucket
            cum_pv = 0.0
            cum_v = 0.0
        typical = (float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0
        vol = max(float(c["volume"]), 0.0)
        cum_pv += typical * vol
        cum_v += vol
        vwap[i] = (cum_pv / cum_v) if cum_v > 0 else float(c["close"])
    return vwap


def compute_session_vwap_bands(candles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute intraday Session VWAP + ±1σ / ±2σ volume-weighted standard deviation bands (00:00 UTC anchor)."""
    if not candles:
        return {
            "vwap": None,
            "sd": 0.0,
            "upper_1sd": None,
            "lower_1sd": None,
            "upper_2sd": None,
            "lower_2sd": None,
            "zscore": 0.0,
            "regime": "IN_BANDS",
        }
    cum_pv = 0.0
    cum_p2v = 0.0
    cum_v = 0.0
    day_bars = 0
    current_day: Optional[int] = None
    vwap_now = float(candles[-1]["close"])
    sd_now = 0.0
    for c in candles:
        day_bucket = int(c["time"]) // 86400
        if day_bucket != current_day:
            current_day = day_bucket
            cum_pv = 0.0
            cum_p2v = 0.0
            cum_v = 0.0
            day_bars = 0
        day_bars += 1
        typical = (float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0
        vol = max(float(c["volume"]), 0.0)
        cum_pv += typical * vol
        cum_p2v += (typical * typical) * vol
        cum_v += vol
        vwap_now = (cum_pv / cum_v) if cum_v > 0 else float(c["close"])
        var = max(0.0, (cum_p2v / cum_v) - (vwap_now * vwap_now)) if cum_v > 0 else 0.0
        sd_now = math.sqrt(var)

    last_px = float(candles[-1]["close"])
    if day_bars < 8 or sd_now <= 1e-12:
        z = 0.0
        regime = "IN_BANDS"
    else:
        z = (last_px - vwap_now) / sd_now
        regime = "EXTREME_ABOVE_2SD" if z >= 2.0 else ("EXTREME_BELOW_2SD" if z <= -2.0 else "IN_BANDS")
    return {
        "vwap": vwap_now,
        "sd": sd_now,
        "upper_1sd": vwap_now + sd_now,
        "lower_1sd": vwap_now - sd_now,
        "upper_2sd": vwap_now + 2.0 * sd_now,
        "lower_2sd": vwap_now - 2.0 * sd_now,
        "zscore": round(z, 2),
        "regime": regime,
    }


def equiv_8h_funding(funding_rate_pct: float, funding_interval_hours: int = 8) -> float:
    """Normalize 1h / 4h / 8h funding rate percentage to an 8h-equivalent carry intensity."""
    iv = max(1, int(funding_interval_hours or 8))
    return round(float(funding_rate_pct or 0.0) * (8.0 / float(iv)), 5)


def compute_adx_and_chop(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> Dict[str, Any]:
    """Compute Wilder's ADX(14) and Choppiness Index CHOP(14) to classify TRENDING vs CHOPPY vs TRANSITION regimes."""
    n = len(closes)
    if n < period + 2:
        return {"adx14": 20.0, "plus_di": 20.0, "minus_di": 20.0, "chop14": 50.0, "vol_regime": "TRANSITION"}

    tr = np.zeros(n, dtype=float)
    plus_dm = np.zeros(n, dtype=float)
    minus_dm = np.zeros(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        up_move = float(highs[i] - highs[i - 1])
        dn_move = float(lows[i - 1] - lows[i])
        plus_dm[i] = up_move if (up_move > dn_move and up_move > 0.0) else 0.0
        minus_dm[i] = dn_move if (dn_move > up_move and dn_move > 0.0) else 0.0
        tr[i] = max(
            float(highs[i] - lows[i]),
            abs(float(highs[i] - closes[i - 1])),
            abs(float(lows[i] - closes[i - 1])),
        )

    # Wilder smoothing
    atr_s = float(np.sum(tr[1 : period + 1]))
    pdm_s = float(np.sum(plus_dm[1 : period + 1]))
    mdm_s = float(np.sum(minus_dm[1 : period + 1]))
    dx_vals: List[float] = []
    p_di = 20.0
    m_di = 20.0
    for i in range(period + 1, n):
        atr_s = atr_s - (atr_s / period) + float(tr[i])
        pdm_s = pdm_s - (pdm_s / period) + float(plus_dm[i])
        mdm_s = mdm_s - (mdm_s / period) + float(minus_dm[i])
        if atr_s > 1e-12:
            p_di = 100.0 * (pdm_s / atr_s)
            m_di = 100.0 * (mdm_s / atr_s)
            di_sum = p_di + m_di
            dx_vals.append(100.0 * abs(p_di - m_di) / di_sum if di_sum > 1e-12 else 0.0)

    adx_now = float(np.mean(dx_vals[-period:])) if dx_vals else 20.0
    if len(dx_vals) >= period:
        adx_val = float(np.mean(dx_vals[:period]))
        for d in dx_vals[period:]:
            adx_val = ((adx_val * (period - 1)) + d) / period
        adx_now = adx_val

    # Choppiness Index CHOP(14) = 100 * log10(sum(TR_14) / (HH_14 - LL_14)) / log10(14)
    sum_tr14 = float(np.sum(tr[-period:]))
    hh14 = float(np.max(highs[-period:]))
    ll14 = float(np.min(lows[-period:]))
    rng14 = hh14 - ll14
    if rng14 > 1e-12 and sum_tr14 > 0:
        chop_now = float(np.clip(100.0 * math.log10(max(sum_tr14 / rng14, 1.0)) / math.log10(period), 0.0, 100.0))
    else:
        chop_now = 65.0

    if adx_now >= 24.0 and chop_now <= 52.0:
        regime = "TRENDING"
    elif adx_now <= 18.0 or chop_now >= 61.8:
        regime = "CHOPPY"
    else:
        regime = "TRANSITION"

    return {
        "adx14": round(adx_now, 1),
        "plus_di": round(p_di, 1),
        "minus_di": round(m_di, 1),
        "chop14": round(chop_now, 1),
        "vol_regime": regime,
    }


def compute_anchored_vwap(candles: List[Dict[str, Any]], anchor_idx: int) -> Optional[float]:
    """Compute Event-Anchored VWAP (AVWAP) starting from a structural swing/impulse bar index."""
    if not candles or anchor_idx < 0 or anchor_idx >= len(candles):
        return None
    cum_pv = 0.0
    cum_v = 0.0
    for c in candles[anchor_idx:]:
        tp = (float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0
        vol = max(float(c.get("volume", 0.0) or 0.0), 0.0)
        cum_pv += tp * vol
        cum_v += vol
    return (cum_pv / cum_v) if cum_v > 0 else float(candles[-1]["close"])


def _series_points(candles: List[Dict[str, Any]], arr: np.ndarray) -> List[Dict[str, float]]:
    pts: List[Dict[str, float]] = []
    for c, val in zip(candles, arr):
        if not np.isnan(val) and np.isfinite(val):
            pts.append({"time": int(c["time"]), "value": float(val)})
    return pts


# ---------------------------------------------------------------------------
# 2. Structural SMC Detectors: Pivots, Clustered S/R, Sweeps, BOS/CHoCH, FVGs
# ---------------------------------------------------------------------------

def detect_pivots(
    candles: List[Dict[str, Any]], left: int = 3, right: int = 3
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Identify fractal Swing Highs and Swing Lows."""
    n = len(candles)
    swing_highs: List[Dict[str, Any]] = []
    swing_lows: List[Dict[str, Any]] = []
    if n < left + right + 1:
        return swing_highs, swing_lows

    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]

    for i in range(left, n - right):
        h = highs[i]
        l = lows[i]
        is_sh = all(h >= highs[j] for j in range(i - left, i + right + 1) if j != i) and any(
            h > highs[j] for j in range(i - left, i + right + 1) if j != i
        )
        is_sl = all(l <= lows[j] for j in range(i - left, i + right + 1) if j != i) and any(
            l < lows[j] for j in range(i - left, i + right + 1) if j != i
        )
        if is_sh:
            swing_highs.append({"index": i, "time": int(candles[i]["time"]), "price": h})
        if is_sl:
            swing_lows.append({"index": i, "time": int(candles[i]["time"]), "price": l})
    return swing_highs, swing_lows


def cluster_sr_zones(
    candles: List[Dict[str, Any]],
    timeframe: str = "15m",
    atr_val: Optional[float] = None,
    max_zones: int = 6,
) -> List[Dict[str, Any]]:
    """Cluster swing pivots into institutional horizontal S/R price bands (not thin lines)."""
    if len(candles) < 10:
        return []
    last_close = float(candles[-1]["close"])
    if atr_val is None or np.isnan(atr_val) or atr_val <= 0:
        atr_arr = compute_atr(
            np.array([c["high"] for c in candles], dtype=float),
            np.array([c["low"] for c in candles], dtype=float),
            np.array([c["close"] for c in candles], dtype=float),
            14,
        )
        atr_val = float(atr_arr[-1]) if not np.isnan(atr_arr[-1]) else last_close * 0.006

    left = 3 if timeframe in ("15m", "1h") else 2
    right = 3 if timeframe in ("15m", "1h") else 2
    sh, sl = detect_pivots(candles, left=left, right=right)
    pivots = [{"price": p["price"], "time": p["time"], "kind": "H"} for p in sh] + [
        {"price": p["price"], "time": p["time"], "kind": "L"} for p in sl
    ]
    if not pivots:
        # Fallback to recent extremes
        recent = candles[-min(len(candles), 40) :]
        hi = max(float(c["high"]) for c in recent)
        lo = min(float(c["low"]) for c in recent)
        half = max(atr_val * 0.25, last_close * 0.0015)
        return [
            {
                "timeframe": timeframe,
                "role": "RESISTANCE",
                "bottom": hi - half,
                "top": hi + half,
                "mid": hi,
                "touches": 1,
                "strength": 1.0,
                "distance_pct": round(((hi - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                "label": f"{timeframe} Resistance",
            },
            {
                "timeframe": timeframe,
                "role": "SUPPORT",
                "bottom": lo - half,
                "top": lo + half,
                "mid": lo,
                "touches": 1,
                "strength": 1.0,
                "distance_pct": round(((lo - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                "label": f"{timeframe} Support",
            },
        ]

    pivots.sort(key=lambda x: x["price"])
    cluster_tol = max(atr_val * 0.45, last_close * 0.0025)
    min_half_width = max(atr_val * 0.18, last_close * 0.0010)

    clusters: List[List[Dict[str, Any]]] = []
    for p in pivots:
        if not clusters:
            clusters.append([p])
            continue
        cur_mean = sum(x["price"] for x in clusters[-1]) / len(clusters[-1])
        if abs(p["price"] - cur_mean) <= cluster_tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    zones: List[Dict[str, Any]] = []
    for grp in clusters:
        prices = [x["price"] for x in grp]
        mid = float(sum(prices) / len(prices))
        raw_bot = float(min(prices))
        raw_top = float(max(prices))
        if (raw_top - raw_bot) < 2 * min_half_width:
            bot = mid - min_half_width
            top = mid + min_half_width
        else:
            bot = raw_bot - min_half_width * 0.3
            top = raw_top + min_half_width * 0.3

        touches = len(grp)
        latest_touch = max(x["time"] for x in grp)
        dist_pct = abs(mid - last_close) / max(last_close, 1e-12) * 100.0
        # Score favors multi-touch zones that are relevant to current price
        proximity_weight = 1.0 / (1.0 + dist_pct / 6.0)
        strength = round(touches * 1.4 * proximity_weight, 2)
        if last_close > top:
            role = "SUPPORT"
        elif last_close < bot:
            role = "RESISTANCE"
        else:
            role = "ACTIVE_ZONE"

        zones.append(
            {
                "timeframe": timeframe,
                "role": role,
                "bottom": bot,
                "top": top,
                "mid": mid,
                "touches": touches,
                "latest_time": latest_touch,
                "distance_pct": round(((mid - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                "strength": strength,
                "label": f"{timeframe} {'S/R Active' if role == 'ACTIVE_ZONE' else role.title()} ({touches}x)",
            }
        )

    zones.sort(key=lambda z: (z["role"] == "ACTIVE_ZONE", z["strength"]), reverse=True)
    return zones[:max_zones]


def detect_rsi_divergence(
    candles: List[Dict[str, Any]],
    rsi_arr: np.ndarray,
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    max_age_bars: int = 24,
) -> Dict[str, Any]:
    """Detect the most recent Bullish or Bearish RSI(14) divergence across the last 4 swing pivots."""
    n = len(candles)
    min_idx = max(0, n - max_age_bars)
    candidates: List[Tuple[int, Dict[str, Any]]] = []

    if len(swing_lows) >= 2:
        recent_l = swing_lows[-4:]
        p2 = recent_l[-1]
        if int(p2["index"]) >= min_idx:
            r2 = rsi_arr[p2["index"]]
            if not np.isnan(r2):
                for p1 in reversed(recent_l[:-1]):
                    span_l = int(p2["index"]) - int(p1["index"])
                    if not (3 <= span_l <= 55):
                        continue
                    r1 = rsi_arr[p1["index"]]
                    if not np.isnan(r1):
                        # Lower low (or tight double-bottom within 0.25%) with meaningfully higher RSI
                        if p2["price"] <= p1["price"] * 1.0025 and r2 > r1 + 1.8 and r1 < 44:
                            candidates.append(
                                (
                                    int(p2["index"]),
                                    {
                                        "type": "BULLISH_DIV",
                                        "label": f"Bullish RSI Div ({r1:.0f}->{r2:.0f})",
                                        "time": p2["time"],
                                        "price": p2["price"],
                                    },
                                )
                            )
                            break
    if len(swing_highs) >= 2:
        recent_h = swing_highs[-4:]
        p2 = recent_h[-1]
        if int(p2["index"]) >= min_idx:
            r2 = rsi_arr[p2["index"]]
            if not np.isnan(r2):
                for p1 in reversed(recent_h[:-1]):
                    span_h = int(p2["index"]) - int(p1["index"])
                    if not (3 <= span_h <= 55):
                        continue
                    r1 = rsi_arr[p1["index"]]
                    if not np.isnan(r1):
                        # Higher high (or tight double-top within 0.25%) with meaningfully lower RSI
                        if p2["price"] >= p1["price"] * 0.9975 and r2 < r1 - 1.8 and r1 > 56:
                            candidates.append(
                                (
                                    int(p2["index"]),
                                    {
                                        "type": "BEARISH_DIV",
                                        "label": f"Bearish RSI Div ({r1:.0f}->{r2:.0f})",
                                        "time": p2["time"],
                                        "price": p2["price"],
                                    },
                                )
                            )
                            break
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return {"type": "NONE", "label": "None"}


def compute_kline_cvd_arrays(candles: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-bar quote volume delta and cumulative volume delta (CVD) from Binance kline taker_buy_quote."""
    n = len(candles)
    deltas = np.zeros(n, dtype=float)
    for i, c in enumerate(candles):
        qv = float(c.get("quote_volume", 0.0) or 0.0)
        tbq = float(c.get("taker_buy_quote", 0.0) or 0.0)
        if qv > 0.0 and tbq > 0.0:
            deltas[i] = (2.0 * tbq) - qv
        else:
            # Fallback if synthetic test candles omit taker_buy_quote
            hi = float(c["high"])
            lo = float(c["low"])
            cl = float(c["close"])
            rng = max(hi - lo, 1e-12)
            pos = ((cl - lo) / rng) * 2.0 - 1.0
            deltas[i] = pos * float(c.get("volume", 0.0) or 0.0) * max(cl, 1e-9)
    return deltas, np.cumsum(deltas)


def detect_cvd_divergence(
    candles: List[Dict[str, Any]],
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    max_age_bars: int = 24,
) -> Dict[str, Any]:
    """Detect institutional Bullish (Accumulation) or Bearish (Distribution) CVD divergence across last 4 pivots."""
    n = len(candles)
    if n < 12:
        return {"type": "NONE", "label": "None"}
    _, cvd = compute_kline_cvd_arrays(candles)
    min_idx = max(0, n - max_age_bars)
    candidates: List[Tuple[int, Dict[str, Any]]] = []

    if len(swing_lows) >= 2:
        recent_l = swing_lows[-4:]
        p2 = recent_l[-1]
        if int(p2["index"]) >= min_idx:
            c2 = float(cvd[p2["index"]])
            for p1 in reversed(recent_l[:-1]):
                span_l = int(p2["index"]) - int(p1["index"])
                if not (3 <= span_l <= 55):
                    continue
                c1 = float(cvd[p1["index"]])
                if p2["price"] <= p1["price"] * 1.002 and c2 > c1:
                    candidates.append(
                        (
                            int(p2["index"]),
                            {
                                "type": "BULL_CVD_DIV",
                                "label": "Whale CVD Accumulation Div (Price LL / CVD HL)",
                                "time": int(p2["time"]),
                                "price": float(p2["price"]),
                            },
                        )
                    )
                    break

    if len(swing_highs) >= 2:
        recent_h = swing_highs[-4:]
        p2 = recent_h[-1]
        if int(p2["index"]) >= min_idx:
            c2 = float(cvd[p2["index"]])
            for p1 in reversed(recent_h[:-1]):
                span_h = int(p2["index"]) - int(p1["index"])
                if not (3 <= span_h <= 55):
                    continue
                c1 = float(cvd[p1["index"]])
                if p2["price"] >= p1["price"] * 0.998 and c2 < c1:
                    candidates.append(
                        (
                            int(p2["index"]),
                            {
                                "type": "BEAR_CVD_DIV",
                                "label": "Whale CVD Distribution Div (Price HH / CVD LH)",
                                "time": int(p2["time"]),
                                "price": float(p2["price"]),
                            },
                        )
                    )
                    break

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return {"type": "NONE", "label": "None"}


def detect_liquidity_sweeps(
    candles: List[Dict[str, Any]],
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    vol_sma20: np.ndarray,
    lookback_bars: int = 60,
) -> List[Dict[str, Any]]:
    """Detect wick sweeps of prior swing highs/lows that close back inside range with volume/wick rejection."""
    n = len(candles)
    if n < 10:
        return []
    sweeps: List[Dict[str, Any]] = []
    start_idx = max(5, n - lookback_bars)
    consumed_highs = set()
    consumed_lows = set()

    last_bull_idx = -10
    last_bear_idx = -10

    for i in range(start_idx, n):
        c = candles[i]
        hi = float(c["high"])
        lo = float(c["low"])
        cl = float(c["close"])
        op = float(c["open"])
        rng = max(hi - lo, 1e-12)
        v_avg = float(vol_sma20[i]) if not np.isnan(vol_sma20[i]) and vol_sma20[i] > 0 else float(c["volume"])
        rvol = float(c["volume"]) / max(v_avg, 1e-12)

        # Bullish Sweep: pierces prior swing low and closes back above it
        if i - last_bull_idx >= 4:
            prior_lows = [p for p in swing_lows if p["index"] < i - 1 and p["index"] not in consumed_lows]
            for pl in reversed(prior_lows[-4:]):
                lvl = float(pl["price"])
                lower_wick = min(op, cl) - lo
                if lo < lvl and cl > lvl and (rvol >= 1.25 or (lower_wick / rng) >= 0.40):
                    consumed_lows.add(pl["index"])
                    last_bull_idx = i
                    eq_cnt = sum(1 for x in prior_lows if abs(float(x["price"]) - lvl) / max(lvl, 1e-12) <= 0.0025)
                    is_eql = eq_cnt >= 2
                    sweeps.append(
                        {
                            "type": "BULL_SWEEP",
                            "direction": "LONG",
                            "pool_kind": "EQL_SWEEP" if is_eql else "SSL_SWEEP",
                            "index": i,
                            "time": int(c["time"]),
                            "pivot_index": int(pl["index"]),
                            "pivot_time": int(pl["time"]),
                            "swept_level": lvl,
                            "wick_extreme": lo,
                            "close": cl,
                            "rvol": round(rvol, 2),
                            "wick_ratio": round(lower_wick / rng, 2),
                            "sweep_depth_pct": round(((lvl - lo) / max(lvl, 1e-12)) * 100.0, 3),
                            "bars_ago": (n - 1) - i,
                            "label": f"{'EQL' if is_eql else 'Liq'} Sweep Low ({rvol:.1f}x Vol)",
                        }
                    )
                    break

        # Bearish Sweep: pierces prior swing high and closes back below it
        if i - last_bear_idx >= 4:
            prior_highs = [p for p in swing_highs if p["index"] < i - 1 and p["index"] not in consumed_highs]
            for ph in reversed(prior_highs[-4:]):
                lvl = float(ph["price"])
                upper_wick = hi - max(op, cl)
                if hi > lvl and cl < lvl and (rvol >= 1.25 or (upper_wick / rng) >= 0.40):
                    consumed_highs.add(ph["index"])
                    last_bear_idx = i
                    eq_cnt = sum(1 for x in prior_highs if abs(float(x["price"]) - lvl) / max(lvl, 1e-12) <= 0.0025)
                    is_eqh = eq_cnt >= 2
                    sweeps.append(
                        {
                            "type": "BEAR_SWEEP",
                            "direction": "SHORT",
                            "pool_kind": "EQH_SWEEP" if is_eqh else "BSL_SWEEP",
                            "index": i,
                            "time": int(c["time"]),
                            "pivot_index": int(ph["index"]),
                            "pivot_time": int(ph["time"]),
                            "swept_level": lvl,
                            "wick_extreme": hi,
                            "close": cl,
                            "rvol": round(rvol, 2),
                            "wick_ratio": round(upper_wick / rng, 2),
                            "sweep_depth_pct": round(((hi - lvl) / max(lvl, 1e-12)) * 100.0, 3),
                            "bars_ago": (n - 1) - i,
                            "label": f"{'EQH' if is_eqh else 'Liq'} Sweep High ({rvol:.1f}x Vol)",
                        }
                    )
                    break

    return sweeps[-5:]


def detect_whale_reversals(
    candles: List[Dict[str, Any]],
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    vol_sma20: np.ndarray,
    rsi_arr: np.ndarray,
    atr_val: float,
    vwap_bands: Optional[Dict[str, Any]] = None,
    rsi_div: Optional[Dict[str, Any]] = None,
    cvd_div: Optional[Dict[str, Any]] = None,
    lookback_bars: int = 36,
) -> Dict[str, Any]:
    """
    Institutional Whale Top & Bottom Reversal Engine (100% causal on closed bars):
      - TOP REVERSALS:
          1. Multi-bar Wyckoff UTAD / Swing Failure Pattern (1–3 bar trap above prior swing high + reclaim inside)
             with passive whale ask absorption (negative bar delta or upper rejection wick >= 38% or bearish engulfing).
          2. Buying Climax / Blow-Off Top (RVOL >= 1.9x + upper rejection wick >= 38% after >= 1.6 ATR rally
             at stretched RSI >= 67 or VWAP >= +1.6σ).
      - BOTTOM REVERSALS:
          1. Multi-bar Wyckoff Spring / SFP (1–3 bar trap below prior swing low + reclaim inside)
             with passive whale bid absorption (positive bar delta or lower rejection wick >= 38% or bullish engulfing).
          2. Selling Climax / Capitulation Flush Bottom (RVOL >= 1.9x + lower rejection wick >= 38% after >= 1.6 ATR drop
             at stretched RSI <= 33 or VWAP <= -1.6σ).
    """
    n = len(candles)
    empty = {
        "signal": "NONE",
        "kind": "NONE",
        "badge": "",
        "score": 0,
        "invalidation_px": None,
        "swept_level": None,
        "confirmations": [],
        "summary": "",
        "events": [],
        "active": None,
    }
    if n < 14 or atr_val <= 0:
        return empty

    deltas, _ = compute_kline_cvd_arrays(candles)
    vwap_z = float((vwap_bands or {}).get("zscore", 0.0) or 0.0)
    rsi_div_type = str((rsi_div or {}).get("type", "NONE"))
    cvd_div_type = str((cvd_div or {}).get("type", "NONE"))

    start_idx = max(6, n - lookback_bars)
    events: List[Dict[str, Any]] = []
    last_top_i = -6
    last_bot_i = -6

    for i in range(start_idx, n):
        c = candles[i]
        op = float(c["open"])
        hi = float(c["high"])
        lo = float(c["low"])
        cl = float(c["close"])
        rng = max(hi - lo, 1e-12)
        upper_wick_r = (hi - max(op, cl)) / rng
        lower_wick_r = (min(op, cl) - lo) / rng
        v_avg = float(vol_sma20[i]) if (i < len(vol_sma20) and not np.isnan(vol_sma20[i]) and vol_sma20[i] > 0) else float(c["volume"])
        rvol = float(c["volume"]) / max(v_avg, 1e-12)
        rsi_i = float(rsi_arr[i]) if (i < len(rsi_arr) and not np.isnan(rsi_arr[i])) else 50.0
        bar_delta = float(deltas[i])
        prev_c = candles[i - 1]
        prev_op, prev_cl = float(prev_c["open"]), float(prev_c["close"])
        bear_engulf = (cl < op) and (prev_cl > prev_op) and (cl <= prev_op)
        bull_engulf = (cl > op) and (prev_cl < prev_op) and (cl >= prev_op)
        bars_ago = (n - 1) - i

        # --- 1) TOP REVERSAL: Multi-Bar Wyckoff UTAD / SFP ---
        can_top_sfp = (i - last_top_i >= 4) or (bool(events) and events[-1]["signal"] == "TOP_REVERSAL" and events[-1]["kind"] == "BLOWOFF_TOP" and i - last_top_i <= 2)
        if can_top_sfp:
            prior_highs = [p for p in swing_highs if p["index"] < i - 2]
            matched_top = None
            for ph in reversed(prior_highs[-5:]):
                lvl = float(ph["price"])
                # Check 1-bar SFP OR 2–3 bar breakout trap that closes cleanly back below lvl on bar i
                win_start = max(ph["index"] + 1, i - 2)
                win_hi = max(float(candles[k]["high"]) for k in range(win_start, i + 1))
                win_rvol = max(
                    float(candles[k]["volume"]) / max(float(vol_sma20[k]) if (k < len(vol_sma20) and not np.isnan(vol_sma20[k]) and vol_sma20[k] > 0) else float(candles[k]["volume"]), 1e-12)
                    for k in range(win_start, i + 1)
                )
                win_delta_sum = float(np.sum(deltas[win_start : i + 1]))
                sweep_depth_top = win_hi - lvl
                if sweep_depth_top >= max(0.22 * atr_val, lvl * 0.0012) and cl < lvl and win_rvol >= 1.75:
                    trap_bars = (i - win_start) + 1
                    ask_absorption = (win_delta_sum <= 0.0) or (bar_delta < 0.0)
                    has_rejection = (upper_wick_r >= 0.36) or bear_engulf or (cl < op and (lvl - cl) >= 0.15 * atr_val)
                    if ask_absorption and has_rejection:
                        sc = 60
                        confs: List[str] = []
                        if trap_bars >= 2:
                            sc += 8
                            confs.append(f"{trap_bars}-Bar UTAD Trap")
                        else:
                            confs.append("Top SFP Sweep")
                        if win_delta_sum < 0.0 and bar_delta < 0.0:
                            sc += 8
                            confs.append("Strong Ask Absorption (-Delta)")
                        else:
                            sc += 4
                            confs.append("Ask Absorption (-Delta)")
                        if win_rvol >= 2.35:
                            sc += 7
                            confs.append(f"{win_rvol:.1f}x Climax Vol")
                        elif win_rvol >= 1.95:
                            sc += 3
                            confs.append(f"{win_rvol:.1f}x Sweep Vol")
                        if upper_wick_r >= 0.42 or bear_engulf:
                            sc += 6
                            confs.append("Bearish Engulf" if bear_engulf else f"{int(upper_wick_r * 100)}% Rejection Wick")
                        if rsi_i >= 64.0:
                            sc += 5
                        if bars_ago <= 8 and cvd_div_type == "BEAR_CVD_DIV":
                            sc += 8
                            confs.append("CVD Dist Div")
                        if bars_ago <= 8 and rsi_div_type == "BEARISH_DIV":
                            sc += 6
                            confs.append("RSI Bear Div")
                        matched_top = {
                            "direction": "SHORT",
                            "signal": "TOP_REVERSAL",
                            "kind": "UTAD_SFP",
                            "marker_text": "UTAD" if trap_bars >= 2 else "TOP SFP",
                            "badge": "WHALE UTAD TOP" if trap_bars >= 2 else "WHALE TOP SFP",
                            "score": min(96, sc),
                            "index": i,
                            "time": int(c["time"]),
                            "swept_level": lvl,
                            "wick_extreme": win_hi,
                            "invalidation_px": win_hi + 0.18 * atr_val,
                            "rvol": round(win_rvol, 2),
                            "delta_absorption": bool(ask_absorption),
                            "bars_ago": bars_ago,
                            "confirmations": confs[:4],
                            "summary": " • ".join(confs[:3]),
                        }
                        break

            # --- 2) TOP REVERSAL: Buying Climax / Blow-Off Top ---
            if not matched_top and (i - last_top_i >= 4) and i >= 6:
                prior_6_lo = min(float(candles[k]["low"]) for k in range(i - 6, i))
                rally_atr = (hi - prior_6_lo) / max(atr_val, 1e-12)
                is_stretched_top = (rsi_i >= 67.0) or (bars_ago <= 2 and vwap_z >= 1.65)
                close_pos = (cl - lo) / rng
                if rally_atr >= 1.75 and rvol >= 1.90 and is_stretched_top and (upper_wick_r >= 0.38 or (bear_engulf and close_pos <= 0.35)):
                    sc = 62
                    confs = [f"Blow-Off {rvol:.1f}x Vol"]
                    if upper_wick_r >= 0.42:
                        sc += 8
                        confs.append(f"{int(upper_wick_r * 100)}% Upper Wick")
                    if bar_delta <= 0.0:
                        sc += 10
                        confs.append("Whale Supply Absorption")
                    if rsi_i >= 72.0:
                        sc += 6
                        confs.append(f"RSI {rsi_i:.0f} Exhaustion")
                    if bars_ago <= 8 and cvd_div_type == "BEAR_CVD_DIV":
                        sc += 7
                        confs.append("CVD Dist Div")
                    matched_top = {
                        "direction": "SHORT",
                        "signal": "TOP_REVERSAL",
                        "kind": "BLOWOFF_TOP",
                        "marker_text": "BLOW-OFF",
                        "badge": "BLOW-OFF TOP CLIMAX",
                        "score": min(95, sc),
                        "index": i,
                        "time": int(c["time"]),
                        "swept_level": hi,
                        "wick_extreme": hi,
                        "invalidation_px": hi + 0.22 * atr_val,
                        "rvol": round(rvol, 2),
                        "delta_absorption": bool(bar_delta <= 0.0),
                        "bars_ago": bars_ago,
                        "confirmations": confs[:4],
                        "summary": " • ".join(confs[:3]),
                    }

            if matched_top:
                last_top_i = i
                events.append(matched_top)

        # --- 3) BOTTOM REVERSAL: Multi-Bar Wyckoff Spring / SFP ---
        can_bot_sfp = (i - last_bot_i >= 4) or (bool(events) and events[-1]["signal"] == "BOTTOM_REVERSAL" and events[-1]["kind"] == "CAPITULATION_BOTTOM" and i - last_bot_i <= 2)
        if can_bot_sfp:
            prior_lows = [p for p in swing_lows if p["index"] < i - 2]
            matched_bot = None
            for pl in reversed(prior_lows[-5:]):
                lvl = float(pl["price"])
                win_start = max(pl["index"] + 1, i - 2)
                win_lo = min(float(candles[k]["low"]) for k in range(win_start, i + 1))
                win_rvol = max(
                    float(candles[k]["volume"]) / max(float(vol_sma20[k]) if (k < len(vol_sma20) and not np.isnan(vol_sma20[k]) and vol_sma20[k] > 0) else float(candles[k]["volume"]), 1e-12)
                    for k in range(win_start, i + 1)
                )
                win_delta_sum = float(np.sum(deltas[win_start : i + 1]))
                sweep_depth_bot = lvl - win_lo
                if sweep_depth_bot >= max(0.22 * atr_val, lvl * 0.0012) and cl > lvl and win_rvol >= 1.75:
                    trap_bars = (i - win_start) + 1
                    bid_absorption = (win_delta_sum >= 0.0) or (bar_delta > 0.0)
                    has_reclaim = (lower_wick_r >= 0.36) or bull_engulf or (cl > op and (cl - lvl) >= 0.15 * atr_val)
                    if bid_absorption and has_reclaim:
                        sc = 60
                        confs = []
                        if trap_bars >= 2:
                            sc += 8
                            confs.append(f"{trap_bars}-Bar Wyckoff Spring")
                        else:
                            confs.append("Bottom SFP Sweep")
                        if win_delta_sum > 0.0 and bar_delta > 0.0:
                            sc += 8
                            confs.append("Strong Bid Absorption (+Delta)")
                        else:
                            sc += 4
                            confs.append("Bid Absorption (+Delta)")
                        if win_rvol >= 2.35:
                            sc += 7
                            confs.append(f"{win_rvol:.1f}x Flush Vol")
                        elif win_rvol >= 1.95:
                            sc += 3
                            confs.append(f"{win_rvol:.1f}x Sweep Vol")
                        if lower_wick_r >= 0.42 or bull_engulf:
                            sc += 6
                            confs.append("Bullish Engulf" if bull_engulf else f"{int(lower_wick_r * 100)}% Reclaim Wick")
                        if rsi_i <= 36.0:
                            sc += 5
                        if bars_ago <= 8 and cvd_div_type == "BULL_CVD_DIV":
                            sc += 8
                            confs.append("CVD Accum Div")
                        if bars_ago <= 8 and rsi_div_type == "BULLISH_DIV":
                            sc += 6
                            confs.append("RSI Bull Div")
                        matched_bot = {
                            "direction": "LONG",
                            "signal": "BOTTOM_REVERSAL",
                            "kind": "SPRING_SFP",
                            "marker_text": "SPRING" if trap_bars >= 2 else "BOT SFP",
                            "badge": "WHALE SPRING BOTTOM" if trap_bars >= 2 else "WHALE BOTTOM SFP",
                            "score": min(96, sc),
                            "index": i,
                            "time": int(c["time"]),
                            "swept_level": lvl,
                            "wick_extreme": win_lo,
                            "invalidation_px": max(1e-8, win_lo - 0.18 * atr_val),
                            "rvol": round(win_rvol, 2),
                            "delta_absorption": bool(bid_absorption),
                            "bars_ago": bars_ago,
                            "confirmations": confs[:4],
                            "summary": " • ".join(confs[:3]),
                        }
                        break

            # --- 4) BOTTOM REVERSAL: Selling Climax / Capitulation Flush ---
            if not matched_bot and (i - last_bot_i >= 4) and i >= 6:
                prior_6_hi = max(float(candles[k]["high"]) for k in range(i - 6, i))
                drop_atr = (prior_6_hi - lo) / max(atr_val, 1e-12)
                is_stretched_bot = (rsi_i <= 33.0) or (bars_ago <= 2 and vwap_z <= -1.65)
                close_pos = (cl - lo) / rng
                if drop_atr >= 1.75 and rvol >= 1.90 and is_stretched_bot and (lower_wick_r >= 0.38 or (bull_engulf and close_pos >= 0.65)):
                    sc = 62
                    confs = [f"Capitulation {rvol:.1f}x Vol"]
                    if lower_wick_r >= 0.42:
                        sc += 8
                        confs.append(f"{int(lower_wick_r * 100)}% Lower Wick")
                    if bar_delta >= 0.0:
                        sc += 10
                        confs.append("Whale Bid Absorption")
                    if rsi_i <= 28.0:
                        sc += 6
                        confs.append(f"RSI {rsi_i:.0f} Flush")
                    if bars_ago <= 8 and cvd_div_type == "BULL_CVD_DIV":
                        sc += 7
                        confs.append("CVD Accum Div")
                    matched_bot = {
                        "direction": "LONG",
                        "signal": "BOTTOM_REVERSAL",
                        "kind": "CAPITULATION_BOTTOM",
                        "marker_text": "CAPIT",
                        "badge": "CAPITULATION BOTTOM",
                        "score": min(95, sc),
                        "index": i,
                        "time": int(c["time"]),
                        "swept_level": lo,
                        "wick_extreme": lo,
                        "invalidation_px": max(1e-8, lo - 0.22 * atr_val),
                        "rvol": round(rvol, 2),
                        "delta_absorption": bool(bar_delta >= 0.0),
                        "bars_ago": bars_ago,
                        "confirmations": confs[:4],
                        "summary": " • ".join(confs[:3]),
                    }

            if matched_bot:
                last_bot_i = i
                events.append(matched_bot)

    # v6.0 Post-Signal Price Invalidation: retire any historical TOP/BOTTOM reversal whose invalidation_px was broken by subsequent bars!
    n_c = len(candles)
    valid_events: List[Dict[str, Any]] = []
    for ev in events:
        ev_idx = int(ev.get("index", 0))
        inv_px = float(ev.get("invalidation_px") or 0.0)
        if inv_px > 0 and ev_idx + 1 < n_c:
            if ev["signal"] == "TOP_REVERSAL":
                post_hi = max(float(candles[k]["high"]) for k in range(ev_idx + 1, n_c))
                if post_hi >= inv_px:
                    continue
            elif ev["signal"] == "BOTTOM_REVERSAL":
                post_lo = min(float(candles[k]["low"]) for k in range(ev_idx + 1, n_c))
                if post_lo <= inv_px:
                    continue
        valid_events.append(ev)

    events = valid_events[-6:]
    recent_active = [ev for ev in events if ev["bars_ago"] <= 5 and ev["score"] >= 68]
    active = max(recent_active, key=lambda e: (e["index"], e["score"])) if recent_active else None
    if not active:
        return {**empty, "events": events}

    return {
        "signal": active["signal"],
        "kind": active["kind"],
        "badge": active["badge"],
        "score": int(active["score"]),
        "invalidation_px": float(active["invalidation_px"]),
        "swept_level": float(active["swept_level"]),
        "wick_extreme": float(active["wick_extreme"]),
        "bar_time": int(active["time"]),
        "bars_ago": int(active["bars_ago"]),
        "confirmations": list(active["confirmations"]),
        "summary": str(active["summary"]),
        "events": events,
        "active": active,
    }


def enrich_whale_reversal_with_intel(
    base_rev: Optional[Dict[str, Any]],
    price: float,
    atr: float,
    deriv: Optional[Dict[str, Any]] = None,
    funding_rate_pct: float = 0.0,
    ob_walls: Optional[Dict[str, Any]] = None,
    vwap_z: float = 0.0,
) -> Dict[str, Any]:
    """Enrich structural UTAD/Spring/Climax reversal with institutional derivatives, Spot-vs-Perp, OI washout & Top-50 walls."""
    rev = dict(base_rev or {})
    sig = str(rev.get("signal", "NONE"))
    inv_live = float(rev.get("invalidation_px") or 0.0)
    if (
        sig not in ("TOP_REVERSAL", "BOTTOM_REVERSAL")
        or (sig == "TOP_REVERSAL" and inv_live > 0 and price >= inv_live)
        or (sig == "BOTTOM_REVERSAL" and inv_live > 0 and price <= inv_live)
    ):
        return {
            "signal": "NONE",
            "kind": "NONE",
            "badge": "",
            "score": 0,
            "invalidation_px": None,
            "swept_level": None,
            "confirmations": [],
            "summary": "",
        }

    score = int(rev.get("score", 60))
    confs = list(rev.get("confirmations", []))
    d = deriv or {}
    walls = ob_walls or {}
    sp_reg = str(d.get("spot_perp_regime", "NEUTRAL"))
    oi_wash = str(d.get("oi_washout_regime", "NEUTRAL"))
    oi_15m = float(d.get("oi_delta_15m_pct", 0.0) or 0.0)
    whale_diff = float(d.get("whale_vs_crowd_diff_pct", 0.0) or 0.0)

    if sig == "TOP_REVERSAL":
        if sp_reg == "PERP_FOMO_BULL_TRAP":
            score += 7
            confs.append("Perp FOMO Trap")
        if oi_15m <= -0.7:
            score += 5
            confs.append(f"OI Unwind {oi_15m:.1f}%")
        if funding_rate_pct >= 0.025:
            score += 5
            confs.append(f"Crowded Fund +{funding_rate_pct:.3f}%")
        if whale_diff <= -5.0:
            score += 5
            confs.append("Whales Net Short")
        if vwap_z >= 1.7:
            score += 4
            confs.append(f"+{vwap_z:.1f}σ VWAP")
        for aw in (walls.get("significant_ask_walls") or [])[:3]:
            apx = float(aw.get("price", 0.0) or 0.0)
            if price <= apx <= price + max(0.95 * atr, price * 0.006):
                score += 6
                confs.append("Top-50 Ask Wall Cap")
                break
    else:
        if oi_wash == "OI_FLUSH_WASHOUT":
            score += 8
            confs.append("OI Flush Washout")
        if sp_reg == "SPOT_ACCUMULATION_BULL":
            score += 7
            confs.append("Spot Whale Accum")
        if funding_rate_pct <= -0.020:
            score += 5
            confs.append(f"Short Trap {funding_rate_pct:.3f}%")
        if whale_diff >= 5.0:
            score += 5
            confs.append("Whales Net Long")
        if vwap_z <= -1.7:
            score += 4
            confs.append(f"{vwap_z:.1f}σ VWAP")
        for bw in (walls.get("significant_bid_walls") or [])[:3]:
            bpx = float(bw.get("price", 0.0) or 0.0)
            if price - max(0.95 * atr, price * 0.006) <= bpx <= price:
                score += 6
                confs.append("Top-50 Bid Wall Floor")
                break

    score = min(98, score)
    rev["score"] = score
    rev["confirmations"] = confs[:5]
    rev["summary"] = " • ".join(confs[:4])
    return rev


def detect_bos_choch(
    candles: List[Dict[str, Any]],
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    confirm_bars: int = 2,
) -> Tuple[List[Dict[str, Any]], str]:
    """Detect Break of Structure (BOS) and Change of Character (CHoCH) from candle closes (zero lookahead)."""
    events: List[Dict[str, Any]] = []
    if len(candles) < 10 or (not swing_highs and not swing_lows):
        return events, "RANGE"

    sh_by_confirm: Dict[int, Dict[str, Any]] = {p["index"] + confirm_bars: p for p in swing_highs}
    sl_by_confirm: Dict[int, Dict[str, Any]] = {p["index"] + confirm_bars: p for p in swing_lows}

    active_sh: Optional[Dict[str, Any]] = None
    active_sl: Optional[Dict[str, Any]] = None
    broken_sh_idx = -1
    broken_sl_idx = -1
    trend = "RANGE"

    for i, c in enumerate(candles):
        if i in sh_by_confirm:
            active_sh = sh_by_confirm[i]
        if i in sl_by_confirm:
            active_sl = sl_by_confirm[i]

        cl = float(c["close"])
        if active_sh and active_sh["index"] != broken_sh_idx and cl > float(active_sh["price"]):
            kind = "CHOCH_BULL" if trend == "DOWNTREND" else "BOS_BULL"
            trend = "UPTREND"
            broken_sh_idx = active_sh["index"]
            events.append(
                {
                    "type": kind,
                    "direction": "BULL",
                    "label": "CHoCH ↑" if "CHOCH" in kind else "BOS ↑",
                    "price": float(active_sh["price"]),
                    "from_time": int(active_sh["time"]),
                    "to_time": int(c["time"]),
                    "index": i,
                    "bars_ago": (len(candles) - 1) - i,
                }
            )
        elif active_sl and active_sl["index"] != broken_sl_idx and cl < float(active_sl["price"]):
            kind = "CHOCH_BEAR" if trend == "UPTREND" else "BOS_BEAR"
            trend = "DOWNTREND"
            broken_sl_idx = active_sl["index"]
            events.append(
                {
                    "type": kind,
                    "direction": "BEAR",
                    "label": "CHoCH ↓" if "CHOCH" in kind else "BOS ↓",
                    "price": float(active_sl["price"]),
                    "from_time": int(active_sl["time"]),
                    "to_time": int(c["time"]),
                    "index": i,
                    "bars_ago": (len(candles) - 1) - i,
                }
            )

    return events[-6:], trend


def detect_fvgs(candles: List[Dict[str, Any]], max_zones: int = 6) -> List[Dict[str, Any]]:
    """Detect active (unfilled) 3-candle Fair Value Gaps (FVGs)."""
    n = len(candles)
    if n < 3:
        return []
    active_fvgs: List[Dict[str, Any]] = []
    start = max(2, n - 90)

    for i in range(start, n):
        c0 = candles[i - 2]
        c1 = candles[i - 1]
        c2 = candles[i]
        c0_hi = float(c0["high"])
        c0_lo = float(c0["low"])
        c2_hi = float(c2["high"])
        c2_lo = float(c2["low"])

        # Bullish FVG: candle[i].low > candle[i-2].high (retire >=75% filled; track 50% CE + Inversion FVG on clean body break!)
        if c2_lo > c0_hi:
            orig_bot = c0_hi
            orig_top = c2_lo
            gap_bot = orig_bot
            gap_top = orig_top
            orig_gap = gap_top - gap_bot
            ce_50 = (orig_bot + orig_top) / 2.0
            ce_tested = False
            filled = False
            broken_close_idx = -1
            for j in range(i + 1, n):
                sub_lo = float(candles[j]["low"])
                sub_cl = float(candles[j]["close"])
                if sub_lo <= ce_50:
                    ce_tested = True
                if sub_cl < orig_bot:
                    broken_close_idx = j
                    filled = True
                    break
                if sub_lo <= gap_bot:
                    filled = True
                    break
                if sub_lo < gap_top:
                    gap_top = sub_lo
                    if (gap_top - gap_bot) < 0.25 * orig_gap:
                        filled = True
                        break
            if not filled and (gap_top - gap_bot) >= 0.25 * orig_gap:
                active_fvgs.append(
                    {
                        "type": "BULL_FVG",
                        "direction": "BULL",
                        "is_inversion": False,
                        "bottom": gap_bot,
                        "top": gap_top,
                        "mid": (gap_bot + gap_top) / 2.0,
                        "ce_50": ce_50,
                        "ce_tested": ce_tested,
                        "start_time": int(c1["time"]),
                        "end_time": int(candles[-1]["time"]),
                        "bars_ago": (n - 1) - i,
                        "label": "Bull FVG (CE)" if ce_tested else "Bull FVG",
                    }
                )
            elif broken_close_idx >= 0 and ((n - 1) - broken_close_idx) <= 16:
                # Check if Bearish Inversion FVG (failed Bull FVG) is still respected (no close back above orig_top)
                ifvg_alive = all(float(candles[k]["close"]) <= orig_top for k in range(broken_close_idx + 1, n))
                if ifvg_alive and float(candles[-1]["close"]) <= orig_top:
                    active_fvgs.append(
                        {
                            "type": "BEAR_IFVG",
                            "direction": "BEAR",
                            "is_inversion": True,
                            "bottom": orig_bot,
                            "top": orig_top,
                            "mid": ce_50,
                            "ce_50": ce_50,
                            "ce_tested": True,
                            "start_time": int(candles[broken_close_idx]["time"]),
                            "end_time": int(candles[-1]["time"]),
                            "bars_ago": (n - 1) - broken_close_idx,
                            "label": "Bear IFVG ↓",
                        }
                    )

        # Bearish FVG: candle[i].high < candle[i-2].low (retire >=75% filled; track 50% CE + Bullish IFVG on clean body break!)
        elif c2_hi < c0_lo:
            orig_bot_b = c2_hi
            orig_top_b = c0_lo
            gap_bot = orig_bot_b
            gap_top = orig_top_b
            orig_gap_b = gap_top - gap_bot
            ce_50_b = (orig_bot_b + orig_top_b) / 2.0
            ce_tested_b = False
            filled = False
            broken_close_idx_b = -1
            for j in range(i + 1, n):
                sub_hi = float(candles[j]["high"])
                sub_cl = float(candles[j]["close"])
                if sub_hi >= ce_50_b:
                    ce_tested_b = True
                if sub_cl > orig_top_b:
                    broken_close_idx_b = j
                    filled = True
                    break
                if sub_hi >= gap_top:
                    filled = True
                    break
                if sub_hi > gap_bot:
                    gap_bot = sub_hi
                    if (gap_top - gap_bot) < 0.25 * orig_gap_b:
                        filled = True
                        break
            if not filled and (gap_top - gap_bot) >= 0.25 * orig_gap_b:
                active_fvgs.append(
                    {
                        "type": "BEAR_FVG",
                        "direction": "BEAR",
                        "is_inversion": False,
                        "bottom": gap_bot,
                        "top": gap_top,
                        "mid": (gap_bot + gap_top) / 2.0,
                        "ce_50": ce_50_b,
                        "ce_tested": ce_tested_b,
                        "start_time": int(c1["time"]),
                        "end_time": int(candles[-1]["time"]),
                        "bars_ago": (n - 1) - i,
                        "label": "Bear FVG (CE)" if ce_tested_b else "Bear FVG",
                    }
                )
            elif broken_close_idx_b >= 0 and ((n - 1) - broken_close_idx_b) <= 16:
                ifvg_alive_b = all(float(candles[k]["close"]) >= orig_bot_b for k in range(broken_close_idx_b + 1, n))
                if ifvg_alive_b and float(candles[-1]["close"]) >= orig_bot_b:
                    active_fvgs.append(
                        {
                            "type": "BULL_IFVG",
                            "direction": "BULL",
                            "is_inversion": True,
                            "bottom": orig_bot_b,
                            "top": orig_top_b,
                            "mid": ce_50_b,
                            "ce_50": ce_50_b,
                            "ce_tested": True,
                            "start_time": int(candles[broken_close_idx_b]["time"]),
                            "end_time": int(candles[-1]["time"]),
                            "bars_ago": (n - 1) - broken_close_idx_b,
                            "label": "Bull IFVG ↑",
                        }
                    )

    return active_fvgs[-max_zones:]


def detect_order_blocks(
    candles: List[Dict[str, Any]],
    atr_val: Optional[float] = None,
    bos_events: Optional[List[Dict[str, Any]]] = None,
    max_blocks: int = 5,
) -> List[Dict[str, Any]]:
    """
    Detect institutional Order Blocks (Bullish OB / Bearish OB) and polarity-flipped
    Breaker Blocks anchored to real displacement impulses, FVG creation, and BOS/CHoCH.
    """
    n = len(candles)
    if n < 8:
        return []

    highs = np.array([float(c["high"]) for c in candles], dtype=float)
    lows = np.array([float(c["low"]) for c in candles], dtype=float)
    opens = np.array([float(c["open"]) for c in candles], dtype=float)
    closes = np.array([float(c["close"]) for c in candles], dtype=float)
    vols = np.array([float(c["volume"]) for c in candles], dtype=float)
    last_close = float(closes[-1])

    if atr_val is None or np.isnan(atr_val) or atr_val <= 0:
        atr_arr = compute_atr(highs, lows, closes, 14)
        atr = float(atr_arr[-1]) if not np.isnan(atr_arr[-1]) else max(last_close * 0.005, 1e-9)
    else:
        atr = float(atr_val)

    vol_sma20 = compute_sma(vols, 20)
    bos_bull_idxs = {int(e["index"]) for e in (bos_events or []) if e.get("direction") == "BULL"}
    bos_bear_idxs = {int(e["index"]) for e in (bos_events or []) if e.get("direction") == "BEAR"}

    raw_blocks: List[Dict[str, Any]] = []
    start = max(1, n - 110)

    for i in range(start, n - 2):
        v_base = float(vol_sma20[i]) if not np.isnan(vol_sma20[i]) and vol_sma20[i] > 0 else float(np.mean(vols[max(0, i - 10) : i + 1]))
        v_base = max(v_base, 1e-12)
        k_end = min(n, i + 4)

        # 1) Candidate Bullish OB: bearish / tight-base candle before strong upward displacement
        is_bear_or_base = closes[i] <= opens[i] + 0.08 * atr
        if is_bear_or_base:
            max_cl_after = float(np.max(closes[i + 1 : k_end]))
            disp_up = max_cl_after - float(lows[i])
            broke_ob_high = max_cl_after > float(highs[i]) + 0.08 * atr
            has_fvg = (i + 2 < n and lows[i + 2] > highs[i]) or (i + 3 < n and lows[i + 3] > highs[i + 1])
            has_bos = any(idx in bos_bull_idxs for idx in range(i + 1, min(n, i + 6)))
            imp_rvol = float(np.max(vols[i + 1 : k_end])) / v_base

            if broke_ob_high and disp_up >= 1.10 * atr and (has_fvg or has_bos or imp_rvol >= 1.30):
                bot = float(lows[i])
                raw_top = float(opens[i]) if (float(opens[i]) - bot) >= 0.22 * atr else float(highs[i])
                top = min(max(raw_top, bot + 0.16 * atr), bot + 1.20 * atr)
                mid = (bot + top) / 2.0

                # Walk forward after displacement clears top to track mitigation or Breaker flip
                leave_idx = i + 1
                while leave_idx < n and closes[leave_idx] <= top:
                    leave_idx += 1

                retests = 0
                mitigated_pct = 0.0
                broken_down_idx = -1
                dead = False
                for j in range(leave_idx + 1, n):
                    if broken_down_idx < 0:
                        if closes[j] < bot - 0.08 * atr:
                            broken_down_idx = j
                        elif lows[j] <= top:
                            retests += 1
                            pen = ((top - float(lows[j])) / max(top - bot, 1e-12)) * 100.0
                            mitigated_pct = max(mitigated_pct, min(99.0, max(0.0, pen)))
                    else:
                        # Failed Bull OB became Bearish Breaker; invalidate if later reclaimed above top
                        if closes[j] > top + 0.10 * atr:
                            dead = True
                            break

                if not dead:
                    disp_mult = disp_up / max(atr, 1e-12)
                    recency_bonus = 8.0 if (n - 1 - i) <= 35 else 2.0
                    if broken_down_idx >= 0 and last_close <= top:
                        strength = int(min(94, round(58 + min(15.0, disp_mult * 5.0) + (8 if has_fvg else 0) + recency_bonus)))
                        raw_blocks.append(
                            {
                                "type": "BEAR_BREAKER",
                                "direction": "BEAR",
                                "is_breaker": True,
                                "bottom": bot,
                                "top": top,
                                "mid": mid,
                                "start_time": int(candles[i]["time"]),
                                "end_time": int(candles[-1]["time"]),
                                "index": i,
                                "status": "IN_ZONE" if bot <= last_close <= top else "BREAKER",
                                "mitigated_pct": 100.0,
                                "retests": retests,
                                "has_fvg": bool(has_fvg),
                                "has_bos": bool(has_bos),
                                "rvol": round(imp_rvol, 2),
                                "strength": strength,
                                "distance_pct": round(((mid - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                                "label": "Bear Breaker ↓",
                            }
                        )
                    elif broken_down_idx < 0:
                        in_zone = bot <= last_close <= top
                        is_fresh = retests == 0 and mitigated_pct < 5.0
                        is_exhausted = mitigated_pct >= 72.0 or retests >= 3
                        status = "EXHAUSTED" if is_exhausted else ("IN_ZONE" if in_zone else ("FRESH" if is_fresh else "MITIGATED"))
                        strength = int(
                            min(
                                98,
                                max(
                                    35,
                                    round(
                                        62
                                        + min(16.0, disp_mult * 5.5)
                                        + (9 if has_fvg else 0)
                                        + (7 if has_bos else 0)
                                        + (6 if is_fresh else (-22.0 if is_exhausted else -min(12.0, mitigated_pct * 0.14)))
                                        + recency_bonus
                                    ),
                                ),
                            )
                        )
                        tag_fvg = "+FVG " if has_fvg else ""
                        st_txt = "Spent" if is_exhausted else ("Active" if in_zone else ("Fresh" if is_fresh else f"{mitigated_pct:.0f}% Mit"))
                        raw_blocks.append(
                            {
                                "type": "BULL_OB",
                                "direction": "BULL",
                                "is_breaker": False,
                                "bottom": bot,
                                "top": top,
                                "mid": mid,
                                "start_time": int(candles[i]["time"]),
                                "end_time": int(candles[-1]["time"]),
                                "index": i,
                                "status": status,
                                "mitigated_pct": round(mitigated_pct, 1),
                                "retests": retests,
                                "has_fvg": bool(has_fvg),
                                "has_bos": bool(has_bos),
                                "rvol": round(imp_rvol, 2),
                                "strength": strength,
                                "distance_pct": round(((mid - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                                "label": f"Bull OB {tag_fvg}({st_txt})",
                            }
                        )

        # 2) Candidate Bearish OB: bullish / tight-base candle before strong downward displacement
        is_bull_or_base = closes[i] >= opens[i] - 0.08 * atr
        if is_bull_or_base:
            min_cl_after = float(np.min(closes[i + 1 : k_end]))
            disp_dn = float(highs[i]) - min_cl_after
            broke_ob_low = min_cl_after < float(lows[i]) - 0.08 * atr
            has_fvg_b = (i + 2 < n and highs[i + 2] < lows[i]) or (i + 3 < n and highs[i + 3] < lows[i + 1])
            has_bos_b = any(idx in bos_bear_idxs for idx in range(i + 1, min(n, i + 6)))
            imp_rvol_b = float(np.max(vols[i + 1 : k_end])) / v_base

            if broke_ob_low and disp_dn >= 1.10 * atr and (has_fvg_b or has_bos_b or imp_rvol_b >= 1.30):
                top = float(highs[i])
                raw_bot = float(opens[i]) if (top - float(opens[i])) >= 0.22 * atr else float(lows[i])
                bot = max(min(raw_bot, top - 0.16 * atr), top - 1.20 * atr)
                mid = (bot + top) / 2.0

                leave_idx_b = i + 1
                while leave_idx_b < n and closes[leave_idx_b] >= bot:
                    leave_idx_b += 1

                retests_b = 0
                mitigated_pct_b = 0.0
                broken_up_idx = -1
                dead_b = False
                for j in range(leave_idx_b + 1, n):
                    if broken_up_idx < 0:
                        if closes[j] > top + 0.08 * atr:
                            broken_up_idx = j
                        elif highs[j] >= bot:
                            retests_b += 1
                            pen_b = ((float(highs[j]) - bot) / max(top - bot, 1e-12)) * 100.0
                            mitigated_pct_b = max(mitigated_pct_b, min(99.0, max(0.0, pen_b)))
                    else:
                        if closes[j] < bot - 0.10 * atr:
                            dead_b = True
                            break

                if not dead_b:
                    disp_mult_b = disp_dn / max(atr, 1e-12)
                    recency_bonus_b = 8.0 if (n - 1 - i) <= 35 else 2.0
                    if broken_up_idx >= 0 and last_close >= bot:
                        strength_b = int(min(94, round(58 + min(15.0, disp_mult_b * 5.0) + (8 if has_fvg_b else 0) + recency_bonus_b)))
                        raw_blocks.append(
                            {
                                "type": "BULL_BREAKER",
                                "direction": "BULL",
                                "is_breaker": True,
                                "bottom": bot,
                                "top": top,
                                "mid": mid,
                                "start_time": int(candles[i]["time"]),
                                "end_time": int(candles[-1]["time"]),
                                "index": i,
                                "status": "IN_ZONE" if bot <= last_close <= top else "BREAKER",
                                "mitigated_pct": 100.0,
                                "retests": retests_b,
                                "has_fvg": bool(has_fvg_b),
                                "has_bos": bool(has_bos_b),
                                "rvol": round(imp_rvol_b, 2),
                                "strength": strength_b,
                                "distance_pct": round(((mid - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                                "label": "Bull Breaker ↑",
                            }
                        )
                    elif broken_up_idx < 0:
                        in_zone_b = bot <= last_close <= top
                        is_fresh_b = retests_b == 0 and mitigated_pct_b < 5.0
                        is_exhausted_b = mitigated_pct_b >= 72.0 or retests_b >= 3
                        status_b = "EXHAUSTED" if is_exhausted_b else ("IN_ZONE" if in_zone_b else ("FRESH" if is_fresh_b else "MITIGATED"))
                        strength_b = int(
                            min(
                                98,
                                max(
                                    35,
                                    round(
                                        62
                                        + min(16.0, disp_mult_b * 5.5)
                                        + (9 if has_fvg_b else 0)
                                        + (7 if has_bos_b else 0)
                                        + (6 if is_fresh_b else (-22.0 if is_exhausted_b else -min(12.0, mitigated_pct_b * 0.14)))
                                        + recency_bonus_b
                                    ),
                                ),
                            )
                        )
                        tag_fvg_b = "+FVG " if has_fvg_b else ""
                        st_txt_b = "Spent" if is_exhausted_b else ("Active" if in_zone_b else ("Fresh" if is_fresh_b else f"{mitigated_pct_b:.0f}% Mit"))
                        raw_blocks.append(
                            {
                                "type": "BEAR_OB",
                                "direction": "BEAR",
                                "is_breaker": False,
                                "bottom": bot,
                                "top": top,
                                "mid": mid,
                                "start_time": int(candles[i]["time"]),
                                "end_time": int(candles[-1]["time"]),
                                "index": i,
                                "status": status_b,
                                "mitigated_pct": round(mitigated_pct_b, 1),
                                "retests": retests_b,
                                "has_fvg": bool(has_fvg_b),
                                "has_bos": bool(has_bos_b),
                                "rvol": round(imp_rvol_b, 2),
                                "strength": strength_b,
                                "distance_pct": round(((mid - last_close) / max(last_close, 1e-12)) * 100.0, 2),
                                "label": f"Bear OB {tag_fvg_b}({st_txt_b})",
                            }
                        )

    if not raw_blocks:
        return []

    # Deduplicate overlapping same-direction blocks (keep stronger / newer)
    deduped: List[Dict[str, Any]] = []
    for blk in sorted(raw_blocks, key=lambda b: (b["strength"], b["index"]), reverse=True):
        overlaps = False
        for ex in deduped:
            if ex["direction"] == blk["direction"]:
                ov = min(ex["top"], blk["top"]) - max(ex["bottom"], blk["bottom"])
                min_h = max(min(ex["top"] - ex["bottom"], blk["top"] - blk["bottom"]), 1e-12)
                if ov > 0.35 * min_h or abs(ex["mid"] - blk["mid"]) <= 0.30 * atr:
                    overlaps = True
                    break
        if not overlaps:
            deduped.append(blk)

    # Prioritize blocks relevant to current price (2 nearest Bullish + 2 nearest Bearish + any active in-zone)
    bull_side = sorted(
        [b for b in deduped if b["direction"] == "BULL" and b["bottom"] <= last_close * 1.015],
        key=lambda b: (0 if b["status"] == "IN_ZONE" else 1, abs(b["mid"] - last_close) / max(atr, 1e-12) - b["strength"] * 0.02),
    )
    bear_side = sorted(
        [b for b in deduped if b["direction"] == "BEAR" and b["top"] >= last_close * 0.985],
        key=lambda b: (0 if b["status"] == "IN_ZONE" else 1, abs(b["mid"] - last_close) / max(atr, 1e-12) - b["strength"] * 0.02),
    )
    selected = (bull_side[: max(2, max_blocks // 2)] + bear_side[: max(2, max_blocks // 2)])[:max_blocks]
    selected.sort(key=lambda b: b["mid"], reverse=True)
    return selected


def compute_volume_profile(
    candles: List[Dict[str, Any]],
    num_bins: int = 24,
    lookback_bars: int = 96,
) -> Dict[str, Any]:
    """
    Compute institutional Fixed-Range / Session Volume Profile (VPVR) with Buy/Sell Taker split,
    Point of Control (POC), 70% Value Area (VAH / VAL), High Volume Nodes (HVN), and Low Volume Nodes (LVN).
    """
    empty_vp: Dict[str, Any] = {
        "poc": None,
        "vah": None,
        "val": None,
        "price_position": "NEUTRAL",
        "position_label": "—",
        "poc_distance_pct": 0.0,
        "hvns": [],
        "lvns": [],
        "nearest_lvn": None,
        "start_time": 0,
        "bins": [],
    }
    if len(candles) < 6 or num_bins < 6:
        return empty_vp

    sub = candles[-min(len(candles), lookback_bars) :]
    lows = [float(c["low"]) for c in sub]
    highs = [float(c["high"]) for c in sub]
    range_low = min(lows)
    range_high = max(highs)
    last_close = float(sub[-1]["close"])

    if range_high <= range_low or range_high <= 0:
        return empty_vp

    bin_size = (range_high - range_low) / float(num_bins)
    total_arr = np.zeros(num_bins, dtype=float)
    buy_arr = np.zeros(num_bins, dtype=float)
    sell_arr = np.zeros(num_bins, dtype=float)

    for c in sub:
        hi = float(c["high"])
        lo = float(c["low"])
        op = float(c["open"])
        cl = float(c["close"])
        typ = (hi + lo + cl) / 3.0
        q_vol = float(c.get("quote_volume", 0.0) or 0.0)
        vol_notional = q_vol if q_vol > 0 else max(float(c.get("volume", 0.0) or 0.0) * typ, 0.0)
        if vol_notional <= 0:
            continue

        tb_q = float(c.get("taker_buy_quote", 0.0) or 0.0)
        if q_vol > 0 and tb_q > 0:
            buy_ratio = min(0.95, max(0.05, tb_q / q_vol))
        else:
            close_pos = (cl - lo) / max(hi - lo, 1e-12)
            buy_ratio = min(0.85, max(0.15, 0.25 + 0.50 * close_pos))

        b_start = max(0, min(num_bins - 1, int((lo - range_low) / max(bin_size, 1e-12))))
        b_end = max(0, min(num_bins - 1, int((hi - range_low) / max(bin_size, 1e-12))))
        body_lo = min(op, cl)
        body_hi = max(op, cl)

        if b_start == b_end:
            total_arr[b_start] += vol_notional
            buy_arr[b_start] += vol_notional * buy_ratio
            sell_arr[b_start] += vol_notional * (1.0 - buy_ratio)
        else:
            weights = np.zeros(b_end - b_start + 1, dtype=float)
            for idx_offset, b_idx in enumerate(range(b_start, b_end + 1)):
                b_lo = range_low + b_idx * bin_size
                b_hi = b_lo + bin_size
                ov = max(0.0, min(hi, b_hi) - max(lo, b_lo))
                body_ov = max(0.0, min(body_hi, b_hi) - max(body_lo, b_lo))
                weights[idx_offset] = max(ov, bin_size * 0.05) + 0.65 * body_ov
            w_sum = float(np.sum(weights))
            if w_sum > 0:
                shares = weights / w_sum
                for idx_offset, b_idx in enumerate(range(b_start, b_end + 1)):
                    v_slice = vol_notional * float(shares[idx_offset])
                    total_arr[b_idx] += v_slice
                    buy_arr[b_idx] += v_slice * buy_ratio
                    sell_arr[b_idx] += v_slice * (1.0 - buy_ratio)

    grand_total = float(np.sum(total_arr))
    if grand_total <= 0:
        return empty_vp

    poc_idx = int(np.argmax(total_arr))
    poc_price = range_low + (poc_idx + 0.5) * bin_size

    # Standard 70% Value Area expansion around POC
    target_va = 0.70 * grand_total
    va_acc = float(total_arr[poc_idx])
    lo_i = poc_idx
    hi_i = poc_idx
    while va_acc < target_va and (lo_i > 0 or hi_i < num_bins - 1):
        up_v = float(total_arr[hi_i + 1]) if hi_i + 1 < num_bins else -1.0
        dn_v = float(total_arr[lo_i - 1]) if lo_i - 1 >= 0 else -1.0
        if up_v >= dn_v and hi_i + 1 < num_bins:
            hi_i += 1
            va_acc += up_v
        elif lo_i - 1 >= 0:
            lo_i -= 1
            va_acc += dn_v
        else:
            break

    val_price = range_low + lo_i * bin_size
    vah_price = range_low + (hi_i + 1) * bin_size
    max_bin_vol = max(float(np.max(total_arr)), 1e-12)
    mean_bin_vol = grand_total / float(num_bins)

    hvns: List[float] = []
    lvns: List[float] = []
    bins_out: List[Dict[str, Any]] = []

    for b in range(num_bins):
        b_lo = range_low + b * bin_size
        b_hi = b_lo + bin_size
        b_mid = (b_lo + b_hi) / 2.0
        tv = float(total_arr[b])
        bv = float(buy_arr[b])
        sv = float(sell_arr[b])

        is_local_peak = (
            tv >= 1.32 * mean_bin_vol
            and (b == 0 or tv >= total_arr[b - 1])
            and (b == num_bins - 1 or tv >= total_arr[b + 1])
        )
        is_local_valley = (
            1 <= b <= num_bins - 2
            and 0 < tv <= 0.52 * mean_bin_vol
            and tv <= total_arr[b - 1]
            and tv <= total_arr[b + 1]
        )

        if b == poc_idx:
            node_type = "POC"
        elif is_local_peak:
            node_type = "HVN"
            hvns.append(b_mid)
        elif is_local_valley:
            node_type = "LVN"
            lvns.append(b_mid)
        else:
            node_type = "NORMAL"

        pct_max = round((tv / max_bin_vol) * 100.0, 2)
        buy_share_of_max = round((bv / max_bin_vol) * 100.0, 2)
        sell_share_of_max = round((sv / max_bin_vol) * 100.0, 2)
        bins_out.append(
            {
                "bottom": b_lo,
                "top": b_hi,
                "mid": b_mid,
                "volume_usd": round(tv, 2),
                "pct_of_max": pct_max,
                "buy_pct_of_max": buy_share_of_max,
                "sell_pct_of_max": sell_share_of_max,
                "delta_usd": round(bv - sv, 2),
                "in_value_area": bool(lo_i <= b <= hi_i),
                "is_poc": bool(b == poc_idx),
                "node_type": node_type,
            }
        )

    if last_close > vah_price:
        pos_code = "ABOVE_VAH"
        pos_lbl = "Bullish Imbalance (> VAH)"
    elif last_close < val_price:
        pos_code = "BELOW_VAL"
        pos_lbl = "Discount / Breakdown (< VAL)"
    elif last_close >= poc_price:
        pos_code = "UPPER_VA"
        pos_lbl = "Upper Value Area (POC → VAH)"
    else:
        pos_code = "LOWER_VA"
        pos_lbl = "Lower Value Area (VAL → POC)"

    nearest_lvn = min(lvns, key=lambda x: abs(x - last_close)) if lvns else None

    return {
        "poc": poc_price,
        "vah": vah_price,
        "val": val_price,
        "range_low": range_low,
        "range_high": range_high,
        "price_position": pos_code,
        "position_label": pos_lbl,
        "poc_distance_pct": round(((last_close - poc_price) / max(poc_price, 1e-12)) * 100.0, 2),
        "hvns": hvns[:4],
        "lvns": lvns[:4],
        "nearest_lvn": nearest_lvn,
        "start_time": int(sub[0]["time"]),
        "lookback_bars": len(sub),
        "bins": bins_out,
    }


def analyze_liquidity_map(
    candles: List[Dict[str, Any]],
    current_price: float,
    atr_val: float,
    timeframe: str = "15m",
    funding_rate_pct: float = 0.0,
    oi_delta_1h_pct: float = 0.0,
    short_liq_15m_usd: float = 0.0,
    long_liq_15m_usd: float = 0.0,
) -> Dict[str, Any]:
    """
    Institutional Whale Liquidity & Liquidation Cluster Engine:
    Maps resting UNMITIGATED Buy-Side Liquidity (BSL: Short Stops / Equal Highs + 10x/25x/50x/100x Short Liquidations)
    and resting UNMITIGATED Sell-Side Liquidity (SSL: Long Stops / Equal Lows + 10x/25x/50x/100x Long Liquidations),
    scores heat (0-99), and determines directional Liquidity Draw (Magnet Up vs Magnet Down).
    """
    empty_res: Dict[str, Any] = {
        "timeframe": timeframe,
        "short_liq_pools": [],
        "long_liq_pools": [],
        "nearest_short_liq": None,
        "nearest_long_liq": None,
        "major_short_magnet": None,
        "major_long_magnet": None,
        "liquidity_draw": "BALANCED_LIQ_RANGE",
        "draw_bias_pts": 0,
        "draw_summary": "Balanced two-sided liquidity; await sweep trigger",
    }
    n = len(candles)
    if n < 12 or current_price <= 0:
        return empty_res

    atr = atr_val if (atr_val and not np.isnan(atr_val) and atr_val > 0) else current_price * 0.004
    highs = np.array([float(c["high"]) for c in candles], dtype=float)
    lows = np.array([float(c["low"]) for c in candles], dtype=float)
    closes = np.array([float(c["close"]) for c in candles], dtype=float)
    vols = np.array([float(c["volume"]) for c in candles], dtype=float)

    left = 2 if timeframe in ("3m", "5m") else 3
    sh, sl = detect_pivots(candles, left=left, right=left)
    v_median = float(np.median(vols[-min(n, 60) :])) if n > 0 else 1.0
    v_median = max(v_median, 1e-12)

    # 1. Identify UNMITIGATED Resting Swing Highs (BSL = Short Stop-Losses above price)
    unmitigated_sh: List[Dict[str, Any]] = []
    for p in sh:
        idx = int(p["index"])
        px = float(p["price"])
        if px <= current_price * 1.0002:
            continue
        # Check if any subsequent bar already swept clearly above this swing high
        subsequent_max = float(np.max(highs[idx + 1 :])) if idx + 1 < n else px
        if subsequent_max <= px + 0.04 * atr:
            vol_ratio = float(vols[idx]) / v_median
            unmitigated_sh.append(
                {"price": px, "time": int(p["time"]), "index": idx, "vol_ratio": min(3.0, vol_ratio)}
            )

    # 2. Identify UNMITIGATED Resting Swing Lows (SSL = Long Stop-Losses below price)
    unmitigated_sl: List[Dict[str, Any]] = []
    for p in sl:
        idx = int(p["index"])
        px = float(p["price"])
        if px >= current_price * 0.9998:
            continue
        subsequent_min = float(np.min(lows[idx + 1 :])) if idx + 1 < n else px
        if subsequent_min >= px - 0.04 * atr:
            vol_ratio = float(vols[idx]) / v_median
            unmitigated_sl.append(
                {"price": px, "time": int(p["time"]), "index": idx, "vol_ratio": min(3.0, vol_ratio)}
            )

    cluster_tol = max(0.24 * atr, current_price * 0.0014)
    band_half = max(0.10 * atr, current_price * 0.0005)

    def _cluster_stop_pools(raw_pivots: List[Dict[str, Any]], side_pain: str) -> List[Dict[str, Any]]:
        if not raw_pivots:
            return []
        ordered = sorted(raw_pivots, key=lambda x: x["price"])
        groups: List[List[Dict[str, Any]]] = []
        for item in ordered:
            if not groups:
                groups.append([item])
                continue
            mean_px = sum(g["price"] for g in groups[-1]) / len(groups[-1])
            if abs(item["price"] - mean_px) <= cluster_tol:
                groups[-1].append(item)
            else:
                groups.append([item])

        pools: List[Dict[str, Any]] = []
        for grp in groups:
            touches = len(grp)
            avg_px = sum(g["price"] for g in grp) / touches
            max_px = max(g["price"] for g in grp)
            min_px = min(g["price"] for g in grp)
            avg_vr = sum(g["vol_ratio"] for g in grp) / touches
            recency_idx = max(g["index"] for g in grp)
            recency_bonus = 8.0 if (n - 1 - recency_idx) <= 35 else 3.0
            is_equal = touches >= 2
            base_heat = (76.0 if is_equal else 56.0) + min(14.0, (touches - 1) * 7.5) + min(8.0, avg_vr * 3.2) + recency_bonus
            dist_pct = ((avg_px - current_price) / current_price) * 100.0
            if side_pain == "SHORT_LIQ":
                kind = "EQH_SHORT_STOPS" if is_equal else "BSL_SHORT_STOPS"
                tag = f"EQH×{touches}" if is_equal else "BSL"
                lbl = f"BSL Short Stops ({tag})"
            else:
                kind = "EQL_LONG_STOPS" if is_equal else "SSL_LONG_STOPS"
                tag = f"EQL×{touches}" if is_equal else "SSL"
                lbl = f"SSL Long Stops ({tag})"

            pools.append(
                {
                    "price": avg_px,
                    "band_low": min(min_px, avg_px) - band_half,
                    "band_high": max(max_px, avg_px) + band_half,
                    "kind": kind,
                    "side_pain": side_pain,
                    "leverage_tag": tag,
                    "touches": touches,
                    "heat": int(round(min(98.0, base_heat))),
                    "distance_pct": round(dist_pct, 3),
                    "start_time": int(min(g["time"] for g in grp)),
                    "label": lbl,
                }
            )
        return pools

    short_pools = _cluster_stop_pools(unmitigated_sh, "SHORT_LIQ")
    long_pools = _cluster_stop_pools(unmitigated_sl, "LONG_LIQ")

    # 3. Estimate Leveraged Liquidation Clusters (anchored to high-volume OI accumulation nodes & full-day Session VWAP)
    recent_slice = min(n, 48 if timeframe in ("15m", "1h") else 60)
    sub_closes = closes[-recent_slice:]
    sub_vols = vols[-recent_slice:]
    vwap_arr = compute_session_vwap(candles)
    session_vwap_px = float(vwap_arr[-1]) if len(vwap_arr) and not np.isnan(vwap_arr[-1]) else float(np.mean(sub_closes))
    vol_weights = np.maximum(sub_vols, 1e-9)
    vw_anchor = float(np.sum(sub_closes * vol_weights) / np.sum(vol_weights))
    oi_entry_anchor = 0.55 * vw_anchor + 0.45 * session_vwap_px

    # Also anchor high-leverage scalper entries to the recent 14-bar local high/low impulse origin
    recent_hi_anchor = float(np.max(highs[-min(n, 20) :]))
    recent_lo_anchor = float(np.min(lows[-min(n, 20) :]))

    # Volatility-normalized leverage brackets: never fabricate 100x/50x pools on high-ATR alts capped at 20x–25x!
    atr_liq_pct = (atr_val / max(current_price, 1e-12)) * 100.0 if current_price > 0 else 0.5
    if atr_liq_pct >= 1.25:
        lev_specs = [
            ("25x", 0.0360, 74.0),
            ("20x", 0.0450, 70.0),
            ("10x", 0.0900, 62.0),
        ]
    elif timeframe in ("3m", "5m"):
        lev_specs = [
            ("100x", 0.0085, 68.0),
            ("50x", 0.0175, 74.0),
            ("25x", 0.0360, 66.0),
        ]
    else:
        lev_specs = [
            ("50x", 0.0175, 72.0),
            ("25x", 0.0365, 78.0),
            ("10x", 0.0920, 65.0),
        ]

    # Funding & OI positioning heat modifiers
    short_crowd_boost = (
        (10.0 if funding_rate_pct <= -0.04 else (5.0 if funding_rate_pct < -0.005 else 0.0))
        + (6.0 if oi_delta_1h_pct >= 1.2 else 0.0)
        + (5.0 if short_liq_15m_usd > long_liq_15m_usd and short_liq_15m_usd > 10_000 else 0.0)
    )
    long_crowd_boost = (
        (10.0 if funding_rate_pct >= 0.05 else (5.0 if funding_rate_pct > 0.015 else 0.0))
        + (6.0 if oi_delta_1h_pct >= 1.2 else 0.0)
        + (5.0 if long_liq_15m_usd > short_liq_15m_usd and long_liq_15m_usd > 10_000 else 0.0)
    )

    for lev_lbl, pct_dist, base_h in lev_specs:
        # Short Liquidation cluster above short entry anchor
        anchor_s = max(oi_entry_anchor, current_price * 0.996) if lev_lbl in ("100x", "50x") else oi_entry_anchor
        if recent_hi_anchor > current_price and lev_lbl in ("100x", "50x"):
            anchor_s = 0.6 * anchor_s + 0.4 * recent_hi_anchor
        s_liq_px = anchor_s * (1.0 + pct_dist)
        if s_liq_px > current_price * 1.0012:
            # Check if it overlaps an existing BSL stop pool -> fuse into a Confluence Magnet!
            merged = False
            for sp in short_pools:
                if abs(sp["price"] - s_liq_px) <= max(0.32 * atr, current_price * 0.0020):
                    sp["heat"] = int(min(99, sp["heat"] + 11 + int(short_crowd_boost * 0.5)))
                    sp["leverage_tag"] = f"{sp['leverage_tag']}+{lev_lbl}"
                    sp["label"] = f"Whale Short Liq Magnet ({sp['leverage_tag']})"
                    sp["band_low"] = min(sp["band_low"], s_liq_px - band_half)
                    sp["band_high"] = max(sp["band_high"], s_liq_px + band_half)
                    merged = True
                    break
            if not merged:
                dist_pct = ((s_liq_px - current_price) / current_price) * 100.0
                if dist_pct <= (4.5 if timeframe in ("3m", "5m") else 11.5):
                    short_pools.append(
                        {
                            "price": s_liq_px,
                            "band_low": s_liq_px - band_half * 1.15,
                            "band_high": s_liq_px + band_half * 1.15,
                            "kind": f"SHORT_LIQ_{lev_lbl.upper()}",
                            "side_pain": "SHORT_LIQ",
                            "leverage_tag": f"{lev_lbl} LIQ",
                            "touches": 1,
                            "heat": int(round(min(96.0, base_h + short_crowd_boost))),
                            "distance_pct": round(dist_pct, 3),
                            "start_time": int(candles[-min(n, 25)]["time"]),
                            "label": f"Est. {lev_lbl} Short Liq",
                        }
                    )

        # Long Liquidation cluster below long entry anchor
        anchor_l = min(oi_entry_anchor, current_price * 1.004) if lev_lbl in ("100x", "50x") else oi_entry_anchor
        if recent_lo_anchor < current_price and lev_lbl in ("100x", "50x"):
            anchor_l = 0.6 * anchor_l + 0.4 * recent_lo_anchor
        l_liq_px = anchor_l * (1.0 - pct_dist)
        if 0 < l_liq_px < current_price * 0.9988:
            merged_l = False
            for lp in long_pools:
                if abs(lp["price"] - l_liq_px) <= max(0.32 * atr, current_price * 0.0020):
                    lp["heat"] = int(min(99, lp["heat"] + 11 + int(long_crowd_boost * 0.5)))
                    lp["leverage_tag"] = f"{lp['leverage_tag']}+{lev_lbl}"
                    lp["label"] = f"Whale Long Liq Magnet ({lp['leverage_tag']})"
                    lp["band_low"] = min(lp["band_low"], l_liq_px - band_half)
                    lp["band_high"] = max(lp["band_high"], l_liq_px + band_half)
                    merged_l = True
                    break
            if not merged_l:
                dist_pct_l = ((l_liq_px - current_price) / current_price) * 100.0
                if abs(dist_pct_l) <= (4.5 if timeframe in ("3m", "5m") else 11.5):
                    long_pools.append(
                        {
                            "price": l_liq_px,
                            "band_low": l_liq_px - band_half * 1.15,
                            "band_high": l_liq_px + band_half * 1.15,
                            "kind": f"LONG_LIQ_{lev_lbl.upper()}",
                            "side_pain": "LONG_LIQ",
                            "leverage_tag": f"{lev_lbl} LIQ",
                            "touches": 1,
                            "heat": int(round(min(96.0, base_h + long_crowd_boost))),
                            "distance_pct": round(dist_pct_l, 3),
                            "start_time": int(candles[-min(n, 25)]["time"]),
                            "label": f"Est. {lev_lbl} Long Liq",
                        }
                    )

    short_pools.sort(key=lambda p: p["price"])
    long_pools.sort(key=lambda p: p["price"], reverse=True)

    short_top = short_pools[:4]
    long_top = long_pools[:4]

    nearest_short = short_top[0] if short_top else None
    nearest_long = long_top[0] if long_top else None

    near_horizon_short = [p for p in short_top if (p["price"] - current_price) <= 4.5 * atr] or short_top
    near_horizon_long = [p for p in long_top if (current_price - p["price"]) <= 4.5 * atr] or long_top

    major_short = max(near_horizon_short, key=lambda p: p["heat"]) if near_horizon_short else None
    major_long = max(near_horizon_long, key=lambda p: p["heat"]) if near_horizon_long else None

    # 4. Compute Directional Liquidity Gravity / Magnet Pull (count-normalized so clean breakouts aren't penalized!)
    up_terms = [
        float(p["heat"]) / (1.0 + 0.55 * max(0.25, abs(p["price"] - current_price) / max(atr, 1e-12)))
        for p in short_top[:3]
    ]
    down_terms = [
        float(p["heat"]) / (1.0 + 0.55 * max(0.25, abs(current_price - p["price"]) / max(atr, 1e-12)))
        for p in long_top[:3]
    ]
    up_pull = (0.65 * max(up_terms) + 0.35 * (sum(up_terms) / len(up_terms))) * 2.0 if up_terms else 0.0
    down_pull = (0.65 * max(down_terms) + 0.35 * (sum(down_terms) / len(down_terms))) * 2.0 if down_terms else 0.0

    # Check if one side was just swept in the last 10 bars (classic Whale Sweep -> Opposite Magnet Fuel)
    vol_sma20 = compute_sma(vols, 20)
    recent_sweeps = detect_liquidity_sweeps(candles, sh, sl, vol_sma20, lookback_bars=25)
    fresh_sweep = [s for s in recent_sweeps if (n - 1 - int(s.get("index", 0))) <= 10]
    sweep_tag = ""
    if fresh_sweep:
        ls = fresh_sweep[-1]
        if ls["direction"] == "LONG":
            up_pull += 26.0
            sweep_tag = "SSL Long Stops Swept → "
        else:
            down_pull += 26.0
            sweep_tag = "BSL Short Stops Swept → "

    pull_diff = up_pull - down_pull
    if pull_diff >= 12.0 and major_short:
        liquidity_draw = "SHORT_LIQ_MAGNET_UP"
        draw_bias_pts = int(min(10, max(4, round(pull_diff / 5.5))))
        draw_summary = f"{sweep_tag}Magnet ↑ {major_short['label']} ({major_short['distance_pct']:+.2f}%, Heat {major_short['heat']})"
    elif pull_diff <= -12.0 and major_long:
        liquidity_draw = "LONG_LIQ_MAGNET_DOWN"
        draw_bias_pts = -int(min(10, max(4, round(abs(pull_diff) / 5.5))))
        draw_summary = f"{sweep_tag}Magnet ↓ {major_long['label']} ({major_long['distance_pct']:+.2f}%, Heat {major_long['heat']})"
    else:
        liquidity_draw = "BALANCED_LIQ_RANGE"
        draw_bias_pts = 0
        s_txt = f"+{nearest_short['distance_pct']:.2f}%" if nearest_short else "—"
        l_txt = f"{nearest_long['distance_pct']:.2f}%" if nearest_long else "—"
        draw_summary = f"Two-Sided Pools (Short Liq {s_txt} | Long Liq {l_txt})"

    return {
        "timeframe": timeframe,
        "short_liq_pools": short_top,
        "long_liq_pools": long_top,
        "nearest_short_liq": nearest_short,
        "nearest_long_liq": nearest_long,
        "major_short_magnet": major_short,
        "major_long_magnet": major_long,
        "liquidity_draw": liquidity_draw,
        "draw_bias_pts": draw_bias_pts,
        "draw_summary": draw_summary,
    }


# ---------------------------------------------------------------------------
# 3. Timeframe Package & Silent 4H / 1D Macro Context Scanner
# ---------------------------------------------------------------------------

def analyze_timeframe(
    candles: List[Dict[str, Any]],
    timeframe: str,
    lightweight: bool = False,
) -> Dict[str, Any]:
    """Compute indicators + SMC structural overlays for 15m or 1H execution charts."""
    if not candles:
        return {
            "timeframe": timeframe,
            "candles": [],
            "indicators": {},
            "structure": {},
            "summary": {},
        }

    closes = np.array([float(c["close"]) for c in candles], dtype=float)
    highs = np.array([float(c["high"]) for c in candles], dtype=float)
    lows = np.array([float(c["low"]) for c in candles], dtype=float)
    vols = np.array([float(c["volume"]) for c in candles], dtype=float)

    rsi14 = compute_rsi(closes, 14)
    atr14 = compute_atr(highs, lows, closes, 14)
    vol_sma20 = compute_sma(vols, 20)

    # Run SMC Sweep, BOS/CHoCH, and FVG detectors strictly on CLOSED candles when live bar is still forming
    # so transient 5-second intrabar wicks never fabricate false structural triggers!
    smc_candles = candles[:-1] if (len(candles) >= 12 and not bool(candles[-1].get("is_closed", True))) else candles
    sh, sl = detect_pivots(smc_candles, left=3, right=3)
    atr_now = float(atr14[-1]) if not np.isnan(atr14[-1]) else float(closes[-1]) * 0.005
    sweeps = detect_liquidity_sweeps(smc_candles, sh, sl, vol_sma20[: len(smc_candles)])
    bos_events, structure_trend = detect_bos_choch(smc_candles, sh, sl, confirm_bars=3)
    fvgs = detect_fvgs(smc_candles, max_zones=6)
    # v6.0: Trim/retire FVGs mitigated >=75% by the live forming candle so snapshot & live kline_tick never 30s-flicker!
    if smc_candles is not candles and fvgs:
        live_c = candles[-1]
        l_hi = float(live_c["high"])
        l_lo = float(live_c["low"])
        trimmed_fvgs: List[Dict[str, Any]] = []
        for f in fvgs:
            ft = float(f["top"])
            fb = float(f["bottom"])
            orig = max(float(f.get("orig_size") or (ft - fb)), 1e-12)
            if f["direction"] == "BULL" and l_lo < ft:
                nt = max(fb, min(ft, l_lo))
                if (nt - fb) < 0.25 * orig:
                    continue
                f = {**f, "top": nt, "mid": (fb + nt) / 2.0, "orig_size": orig}
            elif f["direction"] == "BEAR" and l_hi > fb:
                nb = min(ft, max(fb, l_hi))
                if (ft - nb) < 0.25 * orig:
                    continue
                f = {**f, "bottom": nb, "mid": (nb + ft) / 2.0, "orig_size": orig}
            trimmed_fvgs.append(f)
        fvgs = trimmed_fvgs

    if lightweight:
        ma7 = ma25 = ma99 = vwap = np.full(1, np.nan, dtype=float)
        sr_zones = []
        order_blocks = []
        volume_profile = {}
        rsi_div = {"type": "NONE", "label": "None"}
        cvd_div = {"type": "NONE", "label": "None"}
        liquidity_map = {}
    else:
        ma7 = compute_sma(closes, 7)
        ma25 = compute_sma(closes, 25)
        ma99 = compute_sma(closes, 99)
        vwap = compute_session_vwap(candles)
        sr_zones = cluster_sr_zones(smc_candles, timeframe=timeframe, atr_val=atr_now, max_zones=5)
        order_blocks = detect_order_blocks(smc_candles, atr_val=atr_now, bos_events=bos_events, max_blocks=5)
        volume_profile = compute_volume_profile(candles, num_bins=24, lookback_bars=96)
        rsi_div = detect_rsi_divergence(smc_candles, rsi14[: len(smc_candles)], sh, sl)
        cvd_div = detect_cvd_divergence(smc_candles, sh, sl)
        liquidity_map = analyze_liquidity_map(smc_candles, float(closes[-1]), atr_now, timeframe=timeframe)

    last_close = float(closes[-1])
    prev_close = float(closes[-2]) if len(closes) >= 2 else last_close
    bar_change_pct = ((last_close - prev_close) / max(prev_close, 1e-12)) * 100.0
    # Compute RVOL against the PRIOR 20 closed bars so an active spike doesn't inflate its own baseline
    if len(vols) >= 22:
        prior_vol_baseline = float(np.mean(vols[-21:-1]))
    else:
        prior_vol_baseline = float(vol_sma20[-1]) if not np.isnan(vol_sma20[-1]) and vol_sma20[-1] > 0 else float(vols[-1])
    rvol_now = float(vols[-1]) / max(prior_vol_baseline, 1e-12)
    # Also check just-closed bar RVOL & time-paced live RVOL so early seconds of a new candle never collapse to 0.02x
    # AND pair `vol_spike_dir` strictly with the bar that produced the volume spike (fixes polarity inversion!)
    rvol_prev_closed = 0.0
    if len(vols) >= 23:
        prev_baseline = float(np.mean(vols[-22:-2]))
        rvol_prev_closed = float(vols[-2]) / max(prev_baseline, 1e-12)
    is_forming_last = not bool(candles[-1].get("is_closed", True))
    tf_sec = 3600.0 if str(timeframe).lower() == "1h" else (900.0 if str(timeframe).lower() == "15m" else 300.0)
    paced_rvol_now = rvol_now
    if is_forming_last:
        b_open_s = float(candles[-1].get("time") or 0.0)
        if b_open_s > 1e11:
            b_open_s /= 1000.0
        raw_elapsed = (time.time() - b_open_s) if b_open_s > 0 else tf_sec
        if 0.0 <= raw_elapsed <= tf_sec * 1.15:
            elapsed_s = raw_elapsed
        else:
            # Historical/replay bar with is_closed=False: infer elapsed fraction from raw RVOL
            elapsed_s = max(5.0, min(tf_sec * 0.90, rvol_now * tf_sec))
        if 45.0 <= elapsed_s < tf_sec:
            paced_rvol_now = min(8.0, rvol_now / max(0.12, elapsed_s / tf_sec))
        rvol_display = max(
            paced_rvol_now if elapsed_s >= 45.0 else 0.0,
            rvol_now,
            rvol_prev_closed if (elapsed_s < tf_sec * 0.35 or rvol_now < 0.20) else 0.0,
        )
    else:
        rvol_display = rvol_now
    effective_rvol = max(rvol_now, paced_rvol_now if rvol_now >= 0.45 else 0.0, rvol_prev_closed)
    vol_spike_flag = bool(effective_rvol >= 2.5)
    vol_spike_dir = "NONE"
    if vol_spike_flag:
        if rvol_now >= 2.5 or (paced_rvol_now >= 2.5 and rvol_now >= 0.45):
            vol_spike_dir = "BULL" if float(candles[-1]["close"]) >= float(candles[-1]["open"]) else "BEAR"
        elif len(candles) >= 2 and rvol_prev_closed >= 2.5:
            vol_spike_dir = "BULL" if float(candles[-2]["close"]) >= float(candles[-2]["open"]) else "BEAR"
        else:
            vol_spike_dir = "BULL" if bar_change_pct >= 0 else "BEAR"
    atr_pct = (atr_now / max(last_close, 1e-12)) * 100.0

    # Pre-Breakout Volatility Compression / Coil Detector (predicts expansion BEFORE the move!)
    coil_squeeze = False
    bbw_pct = 0.0
    coil_percentile = 50.0
    if len(closes) >= 24:
        sma20 = compute_sma(closes, 20)
        bbw_series: List[float] = []
        start_b = max(20, len(closes) - 60)
        for bi in range(start_b, len(closes) + 1):
            win_c = closes[bi - 20 : bi]
            m_val = float(np.mean(win_c))
            if m_val > 0:
                bbw_series.append((4.0 * float(np.std(win_c)) / m_val) * 100.0)
        if bbw_series:
            bbw_pct = round(bbw_series[-1], 2)
            coil_percentile = round(float(sum(1 for x in bbw_series if x <= bbw_series[-1])) / len(bbw_series) * 100.0, 1)
        recent_6_rng = float(np.max(highs[-7:-1]) - np.min(lows[-7:-1])) if len(highs) >= 8 else 0.0
        prior_24_rng = float(np.max(highs[-25:-7]) - np.min(lows[-25:-7])) if len(highs) >= 25 else recent_6_rng
        rng_comp = (recent_6_rng / max(prior_24_rng * 0.45, 1e-12)) if prior_24_rng > 0 else 1.0
        coil_squeeze = bool(coil_percentile <= 28.0 or rng_comp <= 0.65)

    # Local 20-bar breakout check (checks current close OR just-closed candle breakout)
    local_breakout = "NONE"
    if len(candles) >= 22:
        prior_20_hi = float(np.max(highs[-21:-1]))
        prior_20_lo = float(np.min(lows[-21:-1]))
        if last_close > prior_20_hi:
            local_breakout = "BULL_BREAKOUT"
        elif last_close < prior_20_lo:
            local_breakout = "BEAR_BREAKOUT"
        elif len(candles) >= 23:
            prev_20_hi = float(np.max(highs[-22:-2]))
            prev_20_lo = float(np.min(lows[-22:-2]))
            if float(closes[-2]) > prev_20_hi and rvol_prev_closed >= config.VOL_BREAKOUT_MULT:
                local_breakout = "BULL_BREAKOUT"
            elif float(closes[-2]) < prev_20_lo and rvol_prev_closed >= config.VOL_BREAKOUT_MULT:
                local_breakout = "BEAR_BREAKOUT"

    vwap_bands = (
        {"vwap": None, "sd": 0.0, "upper_1sd": None, "lower_1sd": None, "upper_2sd": None, "lower_2sd": None, "zscore": 0.0, "regime": "IN_BANDS"}
        if lightweight
        else compute_session_vwap_bands(candles)
    )
    n_smc = len(smc_candles)
    adx_chop = compute_adx_and_chop(highs[:n_smc], lows[:n_smc], closes[:n_smc], period=14)
    # Event-Anchored VWAP (AVWAP) from the most recent major structural swing pivot
    anchor_pivs = sorted(sh[-2:] + sl[-2:], key=lambda p: int(p["index"]))
    avwap_val = compute_anchored_vwap(candles, int(anchor_pivs[-1]["index"])) if anchor_pivs else None
    avwap_dist_pct = round(((last_close - avwap_val) / max(avwap_val, 1e-12)) * 100.0, 2) if avwap_val else 0.0
    # Run detect_whale_reversals in BOTH full and lightweight modes (<0.2ms) so MarketRadar promotes UTAD/Spring coins!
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
    )

    return {
        "timeframe": timeframe,
        "candles": candles,
        "indicators": (
            {}
            if lightweight
            else {
                "ma7": _series_points(candles, ma7),
                "ma25": _series_points(candles, ma25),
                "ma99": _series_points(candles, ma99),
                "vwap": _series_points(candles, vwap),
            }
        ),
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
            "bar_change_pct": round(bar_change_pct, 3),
            "trend": structure_trend,
            "adx14": adx_chop["adx14"],
            "chop14": adx_chop["chop14"],
            "vol_regime": adx_chop["vol_regime"],
            "market_regime": adx_chop["vol_regime"],
            "avwap": avwap_val,
            "avwap_dist_pct": avwap_dist_pct,
            "ma7": None if np.isnan(ma7[-1]) else float(ma7[-1]),
            "ma25": None if np.isnan(ma25[-1]) else float(ma25[-1]),
            "ma99": None if np.isnan(ma99[-1]) else float(ma99[-1]),
            "vwap": None if np.isnan(vwap[-1]) else float(vwap[-1]),
            "vwap_upper_2sd": vwap_bands["upper_2sd"],
            "vwap_lower_2sd": vwap_bands["lower_2sd"],
            "vwap_zscore": vwap_bands["zscore"],
            "vwap_band_regime": vwap_bands["regime"],
            "rsi14": 50.0 if np.isnan(rsi14[-1]) else round(float(rsi14[-1]), 2),
            "atr14": atr_now,
            "atr_pct": round(atr_pct, 3),
            "rvol": round(rvol_display, 2),
            "rvol_raw": round(rvol_now, 2),
            "effective_rvol": round(effective_rvol, 2),
            "vol_spike": vol_spike_flag,
            "vol_spike_dir": vol_spike_dir,
            "local_breakout": local_breakout,
            "coil_squeeze": coil_squeeze,
            "bbw_pct": bbw_pct,
            "coil_percentile": coil_percentile,
        },
    }


def analyze_90d_cycle_and_bottoms(
    klines_4h: List[Dict[str, Any]],
    klines_1d: List[Dict[str, Any]],
    current_price: float,
    deriv: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    2–3+ MONTH (90–120 DAY) CYCLE & PROVEN BOTTOM REVERSAL ENGINE:
    Pinpoints exact multi-month lows & highs, 90D Cycle Position %, 90D Volume Profile (POC/VAL/VAH),
    and Proven Accumulation Launchpads ("where coins get to lowest and from where they are going up")
    strictly from completed historical candles (zero lookahead leakage).
    """
    px = float(current_price or 0.0)
    if px <= 0:
        if klines_4h:
            px = float(klines_4h[-1]["close"])
        elif klines_1d:
            px = float(klines_1d[-1]["close"])

    if not klines_4h and not klines_1d:
        return {
            "available": False,
            "history_days": 0.0,
            "bars_4h": 0,
            "bars_1d": 0,
            "low_90d": px,
            "high_90d": px,
            "low_30d": px,
            "high_30d": px,
            "low_7d": px,
            "high_7d": px,
            "cycle_pos_90d_pct": 50.0,
            "cycle_pos_30d_pct": 50.0,
            "gain_from_90d_low_pct": 0.0,
            "drawdown_from_90d_high_pct": 0.0,
            "days_since_90d_low": 0.0,
            "days_since_90d_high": 0.0,
            "poc_90d": px,
            "val_90d": px,
            "vah_90d": px,
            "accumulation_floor": None,
            "distribution_ceiling": None,
            "going_up_from_price": None,
            "going_up_gain_pct": 0.0,
            "cycle_phase": "MID_CYCLE_RANGE",
            "cycle_badge": "⚖️ LIMITED BACK HISTORY",
            "reversal_up_score": 40,
            "reversal_summary": "Awaiting multi-month kline history.",
        }

    k4 = klines_4h[-540:] if klines_4h else []
    k1d = klines_1d[-120:] if klines_1d else []
    history_days = round(max(len(k4) / 6.0, float(len(k1d))), 1)

    def _bar_ms(bar: Dict[str, Any], prefer_close: bool = False) -> int:
        raw_t = bar.get("close_ms" if prefer_close else "open_ms") or bar.get("close_time") or bar.get("time") or 0
        val = int(raw_t)
        return val * 1000 if 0 < val < 100_000_000_000 else val

    now_ms = (
        _bar_ms(k4[-1], prefer_close=True)
        if k4
        else (_bar_ms(k1d[-1], prefer_close=True) if k1d else int(time.time() * 1000))
    )

    # Primary 90-day range from 540 x 4H candles (or 90 x 1D fallback; safe on <18-bar brand-new listings!)
    src_90d = k4 if (len(k4) >= 18 or not k1d) else k1d[-90:]
    if not src_90d:
        return {"available": False, "cycle_phase": "INSUFFICIENT_DATA", "cycle_badge": "NEW LISTING", "reversal_up_score": 50}
    lows_90 = np.array([float(c["low"]) for c in src_90d], dtype=float)
    highs_90 = np.array([float(c["high"]) for c in src_90d], dtype=float)
    closes_90 = np.array([float(c["close"]) for c in src_90d], dtype=float)

    low_idx = int(np.argmin(lows_90))
    high_idx = int(np.argmax(highs_90))
    low_90d = float(lows_90[low_idx])
    high_90d = float(highs_90[high_idx])

    # Include 90-day 1D extremes if 1D covers slightly wider daily wicks (updating timestamps too)
    low_ts = _bar_ms(src_90d[low_idx]) or now_ms
    high_ts = _bar_ms(src_90d[high_idx]) or now_ms
    if k1d:
        k1d_90 = k1d[-90:]
        d_low_bar = min(k1d_90, key=lambda c: float(c["low"]))
        d_high_bar = max(k1d_90, key=lambda c: float(c["high"]))
        if float(d_low_bar["low"]) < low_90d:
            low_90d = float(d_low_bar["low"])
            low_ts = _bar_ms(d_low_bar) or low_ts
        if float(d_high_bar["high"]) > high_90d:
            high_90d = float(d_high_bar["high"])
            high_ts = _bar_ms(d_high_bar) or high_ts

    if px > 0:
        low_90d = min(low_90d, px)
        high_90d = max(high_90d, px)

    days_since_low = round(max(0.0, (now_ms - low_ts) / 86_400_000.0), 1)
    days_since_high = round(max(0.0, (now_ms - high_ts) / 86_400_000.0), 1)

    # 30-day & 7-day sub-cycles
    src_30d = k4[-180:] if len(k4) >= 18 else k1d[-30:]
    src_7d = k4[-42:] if len(k4) >= 6 else k1d[-7:]
    low_30d = min(px, float(min(float(c["low"]) for c in src_30d))) if (src_30d and px > 0) else (float(min(float(c["low"]) for c in src_30d)) if src_30d else low_90d)
    high_30d = max(px, float(max(float(c["high"]) for c in src_30d))) if (src_30d and px > 0) else (float(max(float(c["high"]) for c in src_30d)) if src_30d else high_90d)
    low_7d = float(min(float(c["low"]) for c in src_7d)) if src_7d else low_30d
    high_7d = float(max(float(c["high"]) for c in src_7d)) if src_7d else high_30d

    low_120d = float(min(float(c["low"]) for c in k1d)) if k1d else low_90d
    high_120d = float(max(float(c["high"]) for c in k1d)) if k1d else high_90d

    rng_90 = max(high_90d - low_90d, 1e-12)
    rng_30 = max(high_30d - low_30d, 1e-12)
    cycle_pos_90d = round(max(0.0, min(100.0, (px - low_90d) / rng_90 * 100.0)), 1)
    cycle_pos_30d = round(max(0.0, min(100.0, (px - low_30d) / rng_30 * 100.0)), 1)
    gain_from_low_90d = round((px - low_90d) / max(low_90d, 1e-12) * 100.0, 2)
    dd_from_high_90d = round((px - high_90d) / max(high_90d, 1e-12) * 100.0, 2)

    # 90-Day Macro Volume Profile (POC / VAL / VAH)
    vp_src = k4 if len(k4) >= 24 else k1d
    vp_90d = compute_volume_profile(vp_src, num_bins=24, lookback_bars=540) if len(vp_src) >= 10 else {}
    poc_90d = float(vp_90d.get("poc") or px)
    val_90d = float(vp_90d.get("val") or low_30d)
    vah_90d = float(vp_90d.get("vah") or high_30d)

    # Proven Multi-Month Accumulation Launchpads & Distribution Ceilings (Chronological, Leak-Free)
    accumulation_floor: Optional[Dict[str, Any]] = None
    distribution_ceiling: Optional[Dict[str, Any]] = None

    scan_bars = k4 if len(k4) >= 30 else k1d
    if len(scan_bars) >= 20:
        s_highs = np.array([float(c["high"]) for c in scan_bars], dtype=float)
        s_lows = np.array([float(c["low"]) for c in scan_bars], dtype=float)
        s_closes = np.array([float(c["close"]) for c in scan_bars], dtype=float)
        atr_arr = compute_atr(s_highs, s_lows, s_closes, 14)
        valid_atr = atr_arr[~np.isnan(atr_arr)]
        med_atr = float(np.median(valid_atr)) if len(valid_atr) > 0 else px * 0.015
        band_tol = max(px * 0.024, 1.35 * med_atr)

        piv_lr = 5 if len(scan_bars) >= 60 else 3
        fwd_horizon = 42 if scan_bars is k4 else 10  # ~7-10 days forward bounce window (completed bars only)
        sh_piv, sl_piv = detect_pivots(scan_bars, left=piv_lr, right=piv_lr)

        bounce_events: List[Dict[str, float]] = []
        for p in sl_piv:
            idx = int(p["index"])
            if idx >= len(scan_bars) - piv_lr:
                continue
            lo_p = float(p["price"])
            end_i = min(len(scan_bars), idx + 1 + fwd_horizon)
            if end_i <= idx + 1:
                continue
            max_hi_after = float(np.max(s_highs[idx + 1 : end_i]))
            rally_pct = (max_hi_after - lo_p) / max(lo_p, 1e-12) * 100.0
            pos_in_90 = (lo_p - low_90d) / rng_90 * 100.0
            if rally_pct >= 5.5 and pos_in_90 <= 55.0:
                bounce_events.append({"price": lo_p, "rally_pct": rally_pct, "index": float(idx)})

        # Always include the absolute 90D low if price already bounced >= 3% from it
        if gain_from_low_90d >= 3.0 and not any(abs(b["price"] - low_90d) <= band_tol * 0.6 for b in bounce_events):
            bounce_events.append({"price": low_90d, "rally_pct": gain_from_low_90d, "index": float(low_idx)})

        if bounce_events:
            bounce_events.sort(key=lambda x: x["price"])
            clusters: List[List[Dict[str, float]]] = []
            for ev in bounce_events:
                placed = False
                for cl in clusters:
                    cl_mid = float(np.mean([x["price"] for x in cl]))
                    if abs(ev["price"] - cl_mid) <= band_tol:
                        cl.append(ev)
                        placed = True
                        break
                if not placed:
                    clusters.append([ev])

            scored_floors: List[Dict[str, Any]] = []
            for cl in clusters:
                prices = [x["price"] for x in cl]
                rallies = [x["rally_pct"] for x in cl]
                mid_f = float(np.mean(prices))
                bot_f = float(min(prices)) - 0.15 * med_atr
                top_f = float(max(prices)) + 0.25 * med_atr
                dist_pct = (px - mid_f) / max(mid_f, 1e-12) * 100.0
                # Prefer high-bounce, low-cycle launchpads at or below live price
                proximity_bonus = 18.0 if -3.0 <= dist_pct <= 18.0 else (8.0 if dist_pct > 18.0 else 4.0)
                depth_bonus = max(0.0, (55.0 - ((mid_f - low_90d) / rng_90 * 100.0)) * 0.45)
                strength = len(cl) * 14.0 + min(30.0, float(np.mean(rallies)) * 1.1) + proximity_bonus + depth_bonus
                scored_floors.append(
                    {
                        "bottom": max(1e-12, bot_f),
                        "top": top_f,
                        "mid": mid_f,
                        "bounces": len(cl),
                        "avg_rally_pct": round(float(np.mean(rallies)), 1),
                        "max_rally_pct": round(float(max(rallies)), 1),
                        "distance_pct": round(dist_pct, 2),
                        "strength": round(strength, 1),
                    }
                )
            scored_floors.sort(key=lambda x: x["strength"], reverse=True)
            accumulation_floor = scored_floors[0]

        drop_events: List[Dict[str, float]] = []
        for p in sh_piv:
            idx = int(p["index"])
            if idx >= len(scan_bars) - piv_lr:
                continue
            hi_p = float(p["price"])
            end_i = min(len(scan_bars), idx + 1 + fwd_horizon)
            if end_i <= idx + 1:
                continue
            min_lo_after = float(np.min(s_lows[idx + 1 : end_i]))
            drop_pct = (hi_p - min_lo_after) / max(hi_p, 1e-12) * 100.0
            pos_in_90 = (hi_p - low_90d) / rng_90 * 100.0
            if drop_pct >= 5.5 and pos_in_90 >= 45.0:
                drop_events.append({"price": hi_p, "drop_pct": drop_pct})

        if drop_events:
            drop_events.sort(key=lambda x: x["price"], reverse=True)
            d_clusters: List[List[Dict[str, float]]] = []
            for ev in drop_events:
                placed = False
                for cl in d_clusters:
                    cl_mid = float(np.mean([x["price"] for x in cl]))
                    if abs(ev["price"] - cl_mid) <= band_tol:
                        cl.append(ev)
                        placed = True
                        break
                if not placed:
                    d_clusters.append([ev])
            best_ceil = max(
                d_clusters,
                key=lambda cl: len(cl) * 14.0 + float(np.mean([x["drop_pct"] for x in cl])),
            )
            c_prices = [x["price"] for x in best_ceil]
            c_drops = [x["drop_pct"] for x in best_ceil]
            c_mid = float(np.mean(c_prices))
            distribution_ceiling = {
                "bottom": float(min(c_prices)) - 0.20 * med_atr,
                "top": float(max(c_prices)) + 0.15 * med_atr,
                "mid": c_mid,
                "rejections": len(best_ceil),
                "avg_drop_pct": round(float(np.mean(c_drops)), 1),
                "distance_pct": round((c_mid - px) / max(px, 1e-12) * 100.0, 2),
            }

    # Recent structural turn & 4H trend confirmation
    ma7_4h = px
    ma25_4h = px
    chg_12h_pct = 0.0
    higher_low_turn = False
    recent_swing_low = low_7d
    if len(k4) >= 12:
        c4 = np.array([float(c["close"]) for c in k4], dtype=float)
        l4 = np.array([float(c["low"]) for c in k4], dtype=float)
        m7 = compute_sma(c4, 7)
        m25 = compute_sma(c4, 25)
        if not np.isnan(m7[-1]):
            ma7_4h = float(m7[-1])
        if not np.isnan(m25[-1]):
            ma25_4h = float(m25[-1])
        ref_12h = float(k4[-4].get("open", c4[-4])) if len(k4) >= 4 else float(c4[0])
        chg_12h_pct = (px - ref_12h) / max(ref_12h, 1e-12) * 100.0
        recent_swing_low = float(np.min(l4[-36:])) if len(l4) >= 36 else float(np.min(l4))
        # Higher low in last 3 bars vs prior 12-bar swing low
        if len(l4) >= 15:
            prev_lo = float(np.min(l4[-15:-3]))
            cur_lo = float(np.min(l4[-3:]))
            higher_low_turn = cur_lo > prev_lo and px > cur_lo * 1.012

    dv = deriv or {}
    oi_d24 = float(dv.get("oi_delta_24h_pct", 0.0) or 0.0)
    oi_d1h = float(dv.get("oi_delta_1h_pct", 0.0) or 0.0)
    taker_r = float(dv.get("taker_buy_sell_ratio", 1.0) or 1.0)
    sm_bias = str(dv.get("smart_money_bias", "NEUTRAL"))

    capital_inflow_bull = oi_d24 >= 2.0 or oi_d1h >= 0.8 or taker_r >= 1.05 or sm_bias in ("WHALES_LONG_VS_CROWD", "WHALES_NET_LONG")
    turning_up_now = (px >= ma7_4h and chg_12h_pct >= 0.6) or higher_low_turn or (px > ma25_4h and chg_12h_pct > 0)

    range_90d_pct = (rng_90 / max(low_90d, 1e-12)) * 100.0
    max_floor_dist_pct = min(11.0, max(2.5, range_90d_pct * 0.30))
    near_accum_floor = bool(
        cycle_pos_90d <= 45.0
        and accumulation_floor
        and -2.5 <= float(accumulation_floor["distance_pct"]) <= max_floor_dist_pct
    )

    going_up_from_price: Optional[float] = None
    if turning_up_now or cycle_pos_90d <= 55.0:
        if near_accum_floor and accumulation_floor:
            going_up_from_price = float(min(recent_swing_low, accumulation_floor["mid"]) if recent_swing_low >= accumulation_floor["bottom"] * 0.98 else accumulation_floor["mid"])
        else:
            going_up_from_price = float(recent_swing_low if recent_swing_low <= px else low_7d)
    going_up_gain_pct = round((px - going_up_from_price) / max(going_up_from_price, 1e-12) * 100.0, 2) if going_up_from_price else 0.0

    # v6.0 Classify Multi-Month Cycle Phase: check CYCLE_TOP_EXHAUSTION (>=85%) FIRST so narrow-range 90D highs
    # are NEVER misclassified as REVERSING_UP_FROM_LOW (+22pt 4:1 LONG-bias fix!)
    rev_score = 45
    if cycle_pos_90d >= 85.0:
        cycle_phase = "CYCLE_TOP_EXHAUSTION"
        cycle_badge = "⚠️ 90D CYCLE HIGH SUPPLY"
        rev_score = 22
        rev_summary = f"At {cycle_pos_90d:.0f}% of {history_days:.0f}D range ({dd_from_high_90d:+.1f}% from peak) — avoid late FOMO longs."
    elif (cycle_pos_90d <= 35.0 or near_accum_floor) and turning_up_now:
        cycle_phase = "REVERSING_UP_FROM_LOW"
        cycle_badge = "🟢 REVERSING UP FROM 90D LOW"
        rev_score = 74
        rev_score += 8 if cycle_pos_90d <= 20.0 else 4
        rev_score += min(9, (accumulation_floor["bounces"] * 3) if accumulation_floor else 3)
        rev_score += 7 if capital_inflow_bull else 0
        flr_txt = (
            f"proven {accumulation_floor['bounces']}x floor (avg +{accumulation_floor['avg_rally_pct']:.0f}%)"
            if accumulation_floor
            else "multi-month low"
        )
        rev_summary = f"Turned UP +{going_up_gain_pct:.1f}% from {flr_txt}; {cycle_pos_90d:.0f}% of {history_days:.0f}D range."
    elif cycle_pos_90d <= 16.0:
        cycle_phase = "AT_90D_LOWEST_FLOOR"
        cycle_badge = "💎 AT 90D LOWEST FLOOR"
        rev_score = 66 + (6 if capital_inflow_bull else 0) + (5 if near_accum_floor else 0)
        rev_summary = f"Testing {history_days:.0f}D lowest demand zone ({cycle_pos_90d:.0f}% cycle); await 15m/1H sweep & reclaim."
    elif 16.0 < cycle_pos_90d <= 56.0 and px > ma25_4h and gain_from_low_90d >= 7.0 and (px >= ma7_4h or chg_12h_pct >= 0.0):
        cycle_phase = "MULTI_MONTH_BASE_BREAKOUT"
        cycle_badge = "🚀 BREAKING UP FROM 90D BASE"
        rev_score = 71 + (7 if px >= poc_90d else 2) + (6 if capital_inflow_bull else 0)
        rev_summary = f"Expanding +{gain_from_low_90d:.1f}% off {history_days:.0f}D low & holding above 4H MA25 ({cycle_pos_90d:.0f}% cycle)."
    elif px >= ma25_4h:
        cycle_phase = "MID_CYCLE_UPTREND"
        cycle_badge = "📈 90D MID-CYCLE UPTREND"
        rev_score = 60 + (5 if capital_inflow_bull else 0)
        rev_summary = f"Constructive {history_days:.0f}D structure ({cycle_pos_90d:.0f}% of range, +{gain_from_low_90d:.1f}% above 90D low)."
    elif px < ma25_4h and cycle_pos_90d < 45.0:
        cycle_phase = "MID_CYCLE_DOWNTREND"
        cycle_badge = "📉 BLEEDING TOWARD 90D FLOOR"
        rev_score = 34
        rev_summary = f"Below 4H MA25 at {cycle_pos_90d:.0f}% of {history_days:.0f}D range; wait for floor absorption."
    else:
        cycle_phase = "MID_CYCLE_RANGE"
        cycle_badge = "⚖️ 90D FAIR-VALUE RANGE"
        rev_score = 50
        rev_summary = f"Trading near {history_days:.0f}D fair value ({cycle_pos_90d:.0f}% of 90D range)."

    return {
        "available": True,
        "history_days": history_days,
        "bars_4h": len(k4),
        "bars_1d": len(k1d),
        "low_90d": low_90d,
        "high_90d": high_90d,
        "low_120d": low_120d,
        "high_120d": high_120d,
        "low_30d": low_30d,
        "high_30d": high_30d,
        "low_7d": low_7d,
        "high_7d": high_7d,
        "cycle_pos_90d_pct": cycle_pos_90d,
        "cycle_pos_30d_pct": cycle_pos_30d,
        "gain_from_90d_low_pct": gain_from_low_90d,
        "drawdown_from_90d_high_pct": dd_from_high_90d,
        "days_since_90d_low": days_since_low,
        "days_since_90d_high": days_since_high,
        "poc_90d": poc_90d,
        "val_90d": val_90d,
        "vah_90d": vah_90d,
        "accumulation_floor": accumulation_floor,
        "distribution_ceiling": distribution_ceiling,
        "going_up_from_price": going_up_from_price,
        "going_up_gain_pct": going_up_gain_pct,
        "cycle_phase": cycle_phase,
        "cycle_badge": cycle_badge,
        "reversal_up_score": int(max(5, min(98, rev_score))),
        "reversal_summary": rev_summary,
    }


def classify_price_oi_quadrant(price_chg_1h_pct: float, oi_delta_1h_pct: float) -> Dict[str, Any]:
    """
    Classify futures order-flow into the 4 institutional Price x Open Interest quadrants:
      1) Price UP   + OI UP   -> FRESH_LONGS_BUILDING (True bullish fuel)
      2) Price UP   + OI DOWN -> SHORT_COVERING_BOUNCE (Hollow rally / fade at resistance)
      3) Price DOWN + OI UP   -> FRESH_SHORTS_BUILDING (True bearish pressure / squeeze watch if neg fund)
      4) Price DOWN + OI DOWN -> LONG_LIQUIDATION_FLUSH (Capitulation flush / prime sweep-reclaim)
    """
    p = float(price_chg_1h_pct or 0.0)
    o = float(oi_delta_1h_pct or 0.0)
    if p >= 0.35 and o >= 0.60:
        return {
            "quadrant": "FRESH_LONGS_BUILDING",
            "badge": "🟢 ΔP↑ ΔOI↑ Fresh Longs",
            "long_pts": 8,
            "short_pts": -5,
            "summary": f"1H Price {p:+.2f}% + OI {o:+.2f}% (New leveraged longs driving trend)",
        }
    if p >= 0.35 and o <= -0.60:
        return {
            "quadrant": "SHORT_COVERING_BOUNCE",
            "badge": "🟡 ΔP↑ ΔOI↓ Short Cover",
            "long_pts": -3,
            "short_pts": 4,
            "summary": f"1H Price {p:+.2f}% on falling OI {o:+.2f}% (Short-covering bounce, not fresh buying)",
        }
    if p <= -0.35 and o >= 0.60:
        return {
            "quadrant": "FRESH_SHORTS_BUILDING",
            "badge": "🔴 ΔP↓ ΔOI↑ Fresh Shorts",
            "long_pts": -5,
            "short_pts": 8,
            "summary": f"1H Price {p:+.2f}% + OI {o:+.2f}% (Aggressive new shorts pressing lower)",
        }
    if p <= -0.35 and o <= -0.60:
        return {
            "quadrant": "LONG_LIQUIDATION_FLUSH",
            "badge": "🟠 ΔP↓ ΔOI↓ Long Flush",
            "long_pts": 4,
            "short_pts": -3,
            "summary": f"1H Price {p:+.2f}% + OI {o:+.2f}% (Longs flushing out; watch for sweep bottom)",
        }
    return {
        "quadrant": "BALANCED_FLOW",
        "badge": "⚪ ΔP/ΔOI Balanced",
        "long_pts": 0,
        "short_pts": 0,
        "summary": f"1H Price {p:+.2f}% • OI {o:+.2f}%",
    }


def analyze_pdh_pdl_and_killzones(
    klines_1d: List[Dict[str, Any]],
    klines_15m: List[Dict[str, Any]],
    current_price: float,
    now_ms: Optional[int] = None,
    pdh_override: Optional[float] = None,
    pdl_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extract Previous Day High/Low/EQ (`PDH`, `PDL`, `PDEQ`), Asia Session Range (`00:00-07:00 UTC`),
    active institutional Killzone (`ASIA`, `LONDON_OPEN`, `NY_OPEN`), and closed-bar PDH/PDL/Asia sweeps.
    """
    ref_ms = int(now_ms) if now_ms is not None else int(time.time() * 1000)
    utc_hour = ((ref_ms // 1000) % 86400) / 3600.0
    if 7.0 <= utc_hour < 10.5:
        killzone = "LONDON_OPEN"
        kz_badge = "🇬🇧 London Open Killzone"
    elif 12.5 <= utc_hour < 16.5:
        killzone = "NY_OPEN"
        kz_badge = "🇺🇸 NY Open Killzone"
    elif 0.0 <= utc_hour < 7.0:
        killzone = "ASIA_RANGE"
        kz_badge = "🇯🇵 Asia Range Build"
    elif 19.0 <= utc_hour < 21.5:
        killzone = "NY_CLOSE"
        kz_badge = "🔔 NY Close Fix"
    else:
        killzone = "INTRADAY"
        kz_badge = "🌐 Intraday Session"

    pdh: Optional[float] = pdh_override
    pdl: Optional[float] = pdl_override
    if (pdh is None or pdl is None) and klines_1d and len(klines_1d) >= 2:
        prev_d = klines_1d[-2]
        pdh = float(prev_d["high"])
        pdl = float(prev_d["low"])
    pdeq: Optional[float] = ((pdh + pdl) / 2.0) if (pdh is not None and pdl is not None) else None

    asia_high: Optional[float] = None
    asia_low: Optional[float] = None
    day_start_sec = ((ref_ms // 1000) // 86400) * 86400
    if klines_15m:
        asia_bars = [
            c for c in klines_15m
            if day_start_sec <= int(c.get("time", 0)) < (day_start_sec + 7 * 3600)
            and bool(c.get("is_closed", True))
        ]
        if len(asia_bars) >= 4:
            asia_high = max(float(c["high"]) for c in asia_bars)
            asia_low = min(float(c["low"]) for c in asia_bars)

    closed_15m = [c for c in (klines_15m or []) if bool(c.get("is_closed", True))]
    recent_4 = closed_15m[-4:] if len(closed_15m) >= 4 else closed_15m

    sweep_signal = "NONE"
    sweep_badge = ""
    long_pts = 0
    short_pts = 0

    if pdl and pdh and current_price > 0 and recent_4:
        last_closed_px = float(recent_4[-1]["close"])
        if any(float(c["low"]) < pdl for c in recent_4) and last_closed_px > pdl and current_price > pdl:
            sweep_signal = "PDL_SWEEP_RECLAIM_LONG"
            sweep_badge = "⚡ PDL Swept & Reclaimed ↑"
            long_pts += 6
            short_pts -= 4
        elif any(float(c["high"]) > pdh for c in recent_4) and last_closed_px < pdh and current_price < pdh:
            sweep_signal = "PDH_SWEEP_REJECT_SHORT"
            sweep_badge = "⚡ PDH Swept & Rejected ↓"
            short_pts += 6
            long_pts -= 4
        elif last_closed_px > pdh * 1.003:
            sweep_signal = "ABOVE_PDH_ACCEPTANCE"
            sweep_badge = "📈 Accepted Above PDH"
            long_pts += 3
        elif last_closed_px < pdl * 0.997:
            sweep_signal = "BELOW_PDL_ACCEPTANCE"
            sweep_badge = "📉 Breakdown Below PDL"
            short_pts += 3

    if sweep_signal == "NONE" and asia_high and asia_low and utc_hour >= 7.0 and recent_4:
        last_closed_px = float(recent_4[-1]["close"])
        if any(float(c["low"]) < asia_low for c in recent_4) and last_closed_px > asia_low and current_price > asia_low:
            sweep_signal = "ASIA_LOW_SWEEP_LONG"
            sweep_badge = f"⚡ Asia Low Swept ({kz_badge})"
            long_pts += 5
            short_pts -= 3
        elif any(float(c["high"]) > asia_high for c in recent_4) and last_closed_px < asia_high and current_price < asia_high:
            sweep_signal = "ASIA_HIGH_SWEEP_SHORT"
            sweep_badge = f"⚡ Asia High Swept ({kz_badge})"
            short_pts += 5
            long_pts -= 3

    return {
        "pdh": pdh,
        "pdl": pdl,
        "pdeq": pdeq,
        "asia_high": asia_high,
        "asia_low": asia_low,
        "killzone": killzone,
        "killzone_badge": kz_badge,
        "sweep_signal": sweep_signal,
        "sweep_badge": sweep_badge,
        "long_pts": long_pts,
        "short_pts": short_pts,
    }


def analyze_weekly_levels(
    klines_1d: List[Dict[str, Any]],
    klines_15m: List[Dict[str, Any]],
    current_price: float,
    pwh_override: Optional[float] = None,
    pwl_override: Optional[float] = None,
    weekly_open_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extract Weekly Open (Monday 00:00 UTC) and Previous Week High/Low (`PWH` / `PWL`),
    detecting closed-bar weekly liquidity sweeps and weekly structural headwinds.
    """
    pwh: Optional[float] = pwh_override
    pwl: Optional[float] = pwl_override
    weekly_open: Optional[float] = weekly_open_override

    if (pwh is None or pwl is None) and klines_1d and len(klines_1d) >= 5:
        by_week: Dict[int, List[Dict[str, Any]]] = {}
        for d in klines_1d:
            t_sec = int(d.get("time", 0))
            # Unix 1970-01-01 was Thursday -> +3 days aligns bucket 0 to Monday 00:00 UTC
            wk = (t_sec + 3 * 86400) // (7 * 86400)
            by_week.setdefault(wk, []).append(d)
        sorted_wks = sorted(by_week.keys())
        if sorted_wks:
            cur_wk_bars = by_week[sorted_wks[-1]]
            if weekly_open is None and cur_wk_bars:
                weekly_open = float(cur_wk_bars[0]["open"])
            if len(sorted_wks) >= 2:
                prev_wk_bars = by_week[sorted_wks[-2]]
                pwh = max(float(b["high"]) for b in prev_wk_bars)
                pwl = min(float(b["low"]) for b in prev_wk_bars)

    closed_15m = [c for c in (klines_15m or []) if bool(c.get("is_closed", True))]
    recent_6 = closed_15m[-6:] if len(closed_15m) >= 6 else closed_15m
    weekly_signal = "NONE"
    weekly_badge = ""
    long_pts = 0
    short_pts = 0

    if pwl and pwh and current_price > 0 and recent_6:
        last_closed_w = float(recent_6[-1]["close"])
        if any(float(c["low"]) < pwl for c in recent_6) and last_closed_w > pwl and current_price > pwl:
            weekly_signal = "PWL_SWEEP_RECLAIM_LONG"
            weekly_badge = "🏛️ PWL Weekly Low Swept & Reclaimed ↑"
            long_pts += 7
            short_pts -= 4
        elif any(float(c["high"]) > pwh for c in recent_6) and last_closed_w < pwh and current_price < pwh:
            weekly_signal = "PWH_SWEEP_REJECT_SHORT"
            weekly_badge = "🏛️ PWH Weekly High Swept & Rejected ↓"
            short_pts += 7
            long_pts -= 4
        elif last_closed_w > pwh * 1.004:
            weekly_signal = "ABOVE_PWH_BREAKOUT"
            weekly_badge = "🏛️ Trading Above PWH"
            long_pts += 3
        elif last_closed_w < pwl * 0.996:
            weekly_signal = "BELOW_PWL_BREAKDOWN"
            weekly_badge = "🏛️ Breakdown Below PWL"
            short_pts += 3

    if weekly_open and current_price > 0:
        if current_price >= weekly_open * 1.002:
            long_pts += 2
        elif current_price <= weekly_open * 0.998:
            short_pts += 2

    return {
        "weekly_open": weekly_open,
        "pwh": pwh,
        "pwl": pwl,
        "weekly_signal": weekly_signal,
        "weekly_badge": weekly_badge,
        "long_pts": long_pts,
        "short_pts": short_pts,
    }


def adjust_levels_for_orderbook_walls(
    side: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    atr: float,
    tick_size: float,
    bid_walls: Optional[List[Dict[str, Any]]] = None,
    ask_walls: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Check resting Order Book Bid/Ask Whale Walls against Entry, SL, and TP1:
      - Front-runs opposing Ask/Bid walls sitting just ahead of TP1 so 50% scale fills reliably.
      - Tucks SL 2 ticks behind supportive Bid/Ask walls when within safe ATR stop budget.
    """
    b_walls = [
        w for w in (bid_walls or [])
        if isinstance(w, dict) and float(w.get("price", 0.0) or 0.0) > 0 and float(w.get("usd", 0.0) or 0.0) >= 50_000.0
    ]
    a_walls = [
        w for w in (ask_walls or [])
        if isinstance(w, dict) and float(w.get("price", 0.0) or 0.0) > 0 and float(w.get("usd", 0.0) or 0.0) >= 50_000.0
    ]
    tick = max(float(tick_size or 0.0), entry * 1e-6)
    new_sl = float(sl)
    new_tp1 = float(tp1)
    sl_wall_guarded = False
    tp1_front_ran = False
    wall_note = ""

    if side.upper() == "LONG":
        risk = max(entry - new_sl, tick)
        # 1) Tuck SL 2 ticks below a supportive Bid Wall if it sits near our stop zone
        sup_bids = [
            w for w in b_walls
            if (new_sl - 0.25 * atr) <= float(w["price"]) <= (entry - 0.15 * atr)
        ]
        if sup_bids:
            best_b = max(sup_bids, key=lambda x: float(x.get("usd", 0.0) or 0.0))
            cand_sl = float(best_b["price"]) - 2.0 * tick
            if (entry - cand_sl) <= max(1.85 * atr, entry * 0.015) and (tp2 - entry) >= 2.0 * (entry - cand_sl):
                if cand_sl < new_sl:
                    new_sl = cand_sl
                    sl_wall_guarded = True
                    wall_note = f"🐋 SL tucked below ${float(best_b.get('usd', 0)):,.0f} Bid Wall @ {best_b['price']}"
                elif float(best_b["price"]) > new_sl:
                    sl_wall_guarded = True
                    wall_note = f"🐋 SL guarded behind ${float(best_b.get('usd', 0)):,.0f} Bid Wall @ {best_b['price']}"

        risk = max(entry - new_sl, tick)
        # 2) Front-run heavy Ask Wall sitting between +0.95R and TP1
        blocking_asks = [
            w for w in a_walls
            if (entry + 0.95 * risk) <= float(w["price"]) <= (new_tp1 * 1.001)
        ]
        if blocking_asks:
            heavy_a = max(blocking_asks, key=lambda x: float(x.get("usd", 0.0) or 0.0))
            cand_tp1 = float(heavy_a["price"]) - 2.0 * tick
            if cand_tp1 >= entry + 1.05 * risk and cand_tp1 < new_tp1:
                new_tp1 = cand_tp1
                tp1_front_ran = True
                if not wall_note:
                    wall_note = f"🐋 TP1 front-runs ${float(heavy_a.get('usd', 0)):,.0f} Ask Wall @ {heavy_a['price']}"
    else:
        risk = max(new_sl - entry, tick)
        res_asks = [
            w for w in a_walls
            if (entry + 0.15 * atr) <= float(w["price"]) <= (new_sl + 0.25 * atr)
        ]
        if res_asks:
            best_a = max(res_asks, key=lambda x: float(x.get("usd", 0.0) or 0.0))
            cand_sl = float(best_a["price"]) + 2.0 * tick
            if (cand_sl - entry) <= max(1.85 * atr, entry * 0.015) and (entry - tp2) >= 2.0 * (cand_sl - entry):
                if cand_sl > new_sl:
                    new_sl = cand_sl
                    sl_wall_guarded = True
                    wall_note = f"🐋 SL tucked above ${float(best_a.get('usd', 0)):,.0f} Ask Wall @ {best_a['price']}"
                elif float(best_a["price"]) < new_sl:
                    sl_wall_guarded = True
                    wall_note = f"🐋 SL guarded behind ${float(best_a.get('usd', 0)):,.0f} Ask Wall @ {best_a['price']}"

        risk = max(new_sl - entry, tick)
        blocking_bids = [
            w for w in b_walls
            if (new_tp1 * 0.999) <= float(w["price"]) <= (entry - 0.95 * risk)
        ]
        if blocking_bids:
            heavy_b = max(blocking_bids, key=lambda x: float(x.get("usd", 0.0) or 0.0))
            cand_tp1 = float(heavy_b["price"]) + 2.0 * tick
            if cand_tp1 <= entry - 1.05 * risk and cand_tp1 > new_tp1:
                new_tp1 = cand_tp1
                tp1_front_ran = True
                if not wall_note:
                    wall_note = f"🐋 TP1 front-runs ${float(heavy_b.get('usd', 0)):,.0f} Bid Wall @ {heavy_b['price']}"

    return {
        "sl": new_sl,
        "tp1": new_tp1,
        "sl_wall_guarded": sl_wall_guarded,
        "tp1_front_ran": tp1_front_ran,
        "wall_note": wall_note,
    }


def analyze_silent_macro(
    klines_4h: List[Dict[str, Any]],
    klines_1d: List[Dict[str, Any]],
    current_price: float,
    coin_1h_closes: Optional[List[float]] = None,
    btc_1h_closes: Optional[List[float]] = None,
    deriv: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    SILENT BACKGROUND SCANNER: Extracts compact 4H & 1D bias, MA stretch %, BTC sync,
    90-120D multi-month cycle bottoms/reversals, 90D walk-forward accuracy, and nearest 4H/1D S/R bands.
    Never emits raw 4H/1D candles.
    """
    # 1D Macro Bias (run structural pivots/BOS/SR strictly on CLOSED 1D candles so intrabar wicks never fake macro BOS!)
    bias_1d = "RANGE"
    zones_1d: List[Dict[str, Any]] = []
    klines_1d_closed = (
        klines_1d[:-1]
        if (klines_1d and len(klines_1d) >= 12 and not bool(klines_1d[-1].get("is_closed", True)))
        else klines_1d
    )
    if klines_1d_closed:
        c1d = np.array([float(c["close"]) for c in klines_1d_closed], dtype=float)
        ma7_1d = compute_sma(c1d, 7)
        ma25_1d = compute_sma(c1d, 25)
        sh1d, sl1d = detect_pivots(klines_1d_closed, left=2, right=2)
        _, struct_1d = detect_bos_choch(klines_1d_closed, sh1d, sl1d)
        m25 = float(ma25_1d[-1]) if not np.isnan(ma25_1d[-1]) else float(c1d[-1])
        m7 = float(ma7_1d[-1]) if not np.isnan(ma7_1d[-1]) else float(c1d[-1])
        if current_price > m25 * 1.01 and (m7 >= m25 or struct_1d == "UPTREND"):
            bias_1d = "BULLISH"
        elif current_price < m25 * 0.99 and (m7 <= m25 or struct_1d == "DOWNTREND"):
            bias_1d = "BEARISH"
        zones_1d = cluster_sr_zones(klines_1d_closed, timeframe="1D", max_zones=6)

    # 4H Structure & MA(25)/MA(99) Overextension (strictly CLOSED 4H candles for pivots/BOS/SR!)
    trend_4h = "RANGE"
    stretch_ma25_pct = 0.0
    stretch_ma99_pct = 0.0
    zones_4h: List[Dict[str, Any]] = []
    klines_4h_closed = (
        klines_4h[:-1]
        if (klines_4h and len(klines_4h) >= 12 and not bool(klines_4h[-1].get("is_closed", True)))
        else klines_4h
    )
    if klines_4h_closed:
        c4h = np.array([float(c["close"]) for c in klines_4h_closed], dtype=float)
        ma25_4h = compute_sma(c4h, 25)
        ma99_4h = compute_sma(c4h, 99)
        sh4h, sl4h = detect_pivots(klines_4h_closed, left=2, right=2)
        _, trend_4h = detect_bos_choch(klines_4h_closed, sh4h, sl4h)
        if not np.isnan(ma25_4h[-1]) and ma25_4h[-1] > 0:
            stretch_ma25_pct = ((current_price - float(ma25_4h[-1])) / float(ma25_4h[-1])) * 100.0
        if not np.isnan(ma99_4h[-1]) and ma99_4h[-1] > 0:
            stretch_ma99_pct = ((current_price - float(ma99_4h[-1])) / float(ma99_4h[-1])) * 100.0
        if trend_4h == "RANGE":
            if stretch_ma25_pct > 1.5:
                trend_4h = "UPTREND"
            elif stretch_ma25_pct < -1.5:
                trend_4h = "DOWNTREND"
        zones_4h = cluster_sr_zones(klines_4h_closed, timeframe="4H", max_zones=8)

    # Select ONLY nearest relevant 4H & 1D Ceiling (Resistance) and Floor (Support) + any active band (using live distance_pct!)
    all_macro_zones: List[Dict[str, Any]] = []
    for z_raw in (zones_4h + zones_1d):
        z_copy = dict(z_raw)
        if current_price > 0:
            if z_copy["bottom"] > current_price:
                z_copy["distance_pct"] = round(((float(z_copy["bottom"]) - current_price) / current_price) * 100.0, 2)
            elif z_copy["top"] < current_price:
                z_copy["distance_pct"] = round(((float(z_copy["top"]) - current_price) / current_price) * 100.0, 2)
            else:
                z_copy["distance_pct"] = round(((float(z_copy["mid"]) - current_price) / current_price) * 100.0, 2)
        all_macro_zones.append(z_copy)
    ceilings = [z for z in all_macro_zones if z["bottom"] > current_price]
    floors = [z for z in all_macro_zones if z["top"] < current_price]
    inside = [z for z in all_macro_zones if z["bottom"] <= current_price <= z["top"]]

    ceilings.sort(key=lambda z: z["bottom"] - current_price)
    floors.sort(key=lambda z: current_price - z["top"])

    projected_zones: List[Dict[str, Any]] = []
    if inside:
        projected_zones.extend(inside[:2])
    if ceilings:
        projected_zones.extend(ceilings[:2])
    if floors:
        projected_zones.extend(floors[:2])

    nearest_ceiling = ceilings[0] if ceilings else ({**inside[0], "distance_pct": round(max(0.0, (float(inside[0]["top"]) - current_price) / max(current_price, 1e-12) * 100.0), 2)} if inside else None)
    nearest_floor = floors[0] if floors else ({**inside[0], "distance_pct": round(min(0.0, (float(inside[0]["bottom"]) - current_price) / max(current_price, 1e-12) * 100.0), 2)} if inside else None)

    # BTC Correlation & Idiosyncratic Beta-Adjusted Relative Strength (RS Z-Score vs BTC)
    btc_sync = "BTC ANCHOR"
    btc_corr = 1.0
    rs_vs_btc_pct = 0.0
    rs_zscore = 0.0
    rs_regime = "IN_LINE"
    if coin_1h_closes and btc_1h_closes and len(coin_1h_closes) >= 15 and len(btc_1h_closes) >= 15:
        m = min(len(coin_1h_closes), len(btc_1h_closes), 25)
        ca = np.array(coin_1h_closes[-m:], dtype=float)
        ba = np.array(btc_1h_closes[-m:], dtype=float)
        cret = np.diff(ca) / np.maximum(ca[:-1], 1e-12)
        bret = np.diff(ba) / np.maximum(ba[:-1], 1e-12)
        if np.std(cret) > 1e-9 and np.std(bret) > 1e-9:
            btc_corr = float(np.corrcoef(cret, bret)[0, 1])
            beta = float(np.cov(cret, bret, ddof=0)[0, 1] / max(float(np.var(bret)), 1e-12))
            beta_clamped = max(0.2, min(2.5, beta))
            # 6H beta-adjusted idiosyncratic alpha vs BTC
            k_win = min(6, len(ca) - 1)
            c_6h = (ca[-1] - ca[-1 - k_win]) / max(ca[-1 - k_win], 1e-12) * 100.0
            b_6h = (ba[-1] - ba[-1 - k_win]) / max(ba[-1 - k_win], 1e-12) * 100.0
            rs_vs_btc_pct = round(c_6h - beta_clamped * b_6h, 2)
            resid_std_6h = max(float(np.std(cret - beta_clamped * bret)) * math.sqrt(k_win) * 100.0, 0.35)
            rs_zscore = round(max(-3.5, min(3.5, rs_vs_btc_pct / resid_std_6h)), 2)
            if rs_zscore >= 1.0:
                rs_regime = "ALPHA_LEADER"
            elif rs_zscore <= -1.0:
                rs_regime = "WEAK_LAGGARD"

            coin_move = (ca[-1] - ca[0]) / max(ca[0], 1e-12) * 100.0
            btc_move = (ba[-1] - ba[0]) / max(ba[0], 1e-12) * 100.0
            if abs(coin_move - btc_move) > 5.0 and abs(btc_corr) < 0.45:
                btc_sync = "DECOUPLED ALPHA" if coin_move > btc_move else "IDIOSYNCRATIC DUMP"
            elif btc_corr >= 0.55:
                btc_sync = f"SYNCED ({btc_corr:.2f})"
            elif btc_corr <= -0.35:
                btc_sync = f"INVERSE ({btc_corr:.2f})"
            else:
                btc_sync = f"LOW CORR ({btc_corr:.2f})"

    overextended = (
        abs(stretch_ma25_pct) >= config.OVEREXTENDED_4H_MA25_PCT
        or abs(stretch_ma99_pct) >= config.OVEREXTENDED_4H_MA99_PCT
    )

    cycle_90d = analyze_90d_cycle_and_bottoms(klines_4h, klines_1d, current_price, deriv=deriv)

    # 90-Day (3-Month) Chronological Walk-Forward Backtest on 4H Bars (Zero Lookahead Leakage)
    wf_90d_long: Optional[Dict[str, Any]] = None
    wf_90d_short: Optional[Dict[str, Any]] = None
    if klines_4h and len(klines_4h) >= 60:
        from backend.signal_predictor import walk_forward_backtest

        wf_90d_long = walk_forward_backtest(klines_4h[-540:], side="LONG", horizon_bars=18)
        wf_90d_short = walk_forward_backtest(klines_4h[-540:], side="SHORT", horizon_bars=18)
        cycle_90d["wf_90d_long"] = wf_90d_long
        cycle_90d["wf_90d_short"] = wf_90d_short

    wk_lvls = analyze_weekly_levels(klines_1d, [], current_price)

    return {
        "bias_1d": bias_1d,
        "trend_4h": trend_4h,
        "stretch_4h_ma25_pct": round(stretch_ma25_pct, 2),
        "stretch_4h_ma99_pct": round(stretch_ma99_pct, 2),
        "is_4h_overextended": overextended,
        "btc_sync": btc_sync,
        "btc_corr": round(btc_corr, 2),
        "rs_vs_btc_pct": rs_vs_btc_pct,
        "rs_zscore": rs_zscore,
        "rs_regime": rs_regime,
        "pdh": float(klines_1d[-2]["high"]) if (klines_1d and len(klines_1d) >= 2) else None,
        "pdl": float(klines_1d[-2]["low"]) if (klines_1d and len(klines_1d) >= 2) else None,
        "weekly_open": wk_lvls["weekly_open"],
        "pwh": wk_lvls["pwh"],
        "pwl": wk_lvls["pwl"],
        "in_macro_zone": len(inside) > 0,
        "active_inside_zone": inside[0] if inside else None,
        "nearest_ceiling": nearest_ceiling,
        "nearest_floor": nearest_floor,
        "projected_zones": projected_zones,
        "cycle_90d": cycle_90d,
        "wf_90d_long": wf_90d_long,
        "wf_90d_short": wf_90d_short,
    }


# ---------------------------------------------------------------------------
# 4. Derivatives Trap & Squeeze Guard
# ---------------------------------------------------------------------------

def evaluate_derivatives_traps(
    mark_price: float,
    index_price: float,
    funding_rate_pct: float,
    next_funding_ms: int,
    oi_delta_1h_pct: float = 0.0,
    price_change_1h_pct: float = 0.0,
    stretch_4h_ma25_pct: float = 0.0,
    stretch_4h_ma99_pct: float = 0.0,
    now_ms: Optional[int] = None,
    funding_interval_hours: int = 8,
) -> Dict[str, Any]:
    """Evaluate institutional derivatives trap & squeeze flags deterministically."""
    if now_ms is None:
        now_ms = int(time.time() * 1000)

    basis_pct = ((mark_price - index_price) / index_price * 100.0) if index_price > 0 else 0.0
    mins_to_funding = max(0.0, (next_funding_ms - now_ms) / 60000.0) if next_funding_ms > 0 else 999.0
    fund_8h_eq = equiv_8h_funding(funding_rate_pct, funding_interval_hours)

    flags: List[Dict[str, str]] = []
    codes: List[str] = []

    def _add(code: str, label: str, severity: str, detail: str) -> None:
        if code not in codes:
            codes.append(code)
            flags.append({"code": code, "label": label, "severity": severity, "detail": detail})

    if abs(fund_8h_eq) >= config.EXTREME_FUNDING_PCT:
        _add(
            "EXTREME_FUNDING",
            f"EXTREME FUNDING ({funding_rate_pct:+.3f}% / {int(funding_interval_hours or 8)}h)",
            "danger",
            f"Crowded positioning: 8h-equiv funding ({fund_8h_eq:+.3f}%) exceeds +/-0.10% threshold.",
        )

    if abs(fund_8h_eq) >= config.EXTREME_FUNDING_PCT and oi_delta_1h_pct >= 1.0:
        _add(
            "SQUEEZE_ALERT",
            "SQUEEZE ALERT",
            "danger",
            f"Extreme 8h-equiv funding ({fund_8h_eq:+.3f}%) paired with rising 1H OI ({oi_delta_1h_pct:+.1f}%).",
        )

    if abs(fund_8h_eq) >= 0.08 and 0.0 < mins_to_funding <= config.FUNDING_WHIPSAW_MINUTES:
        _add(
            "FUNDING_WHIPSAW",
            f"FUNDING WHIPSAW ({mins_to_funding:.0f}m)",
            "danger",
            "Settlement < 15m away on elevated funding; beware pre/post-:00 flush.",
        )
    if 0.0 < mins_to_funding <= 18.0 and (
        (int(funding_interval_hours or 8) <= 4 and abs(funding_rate_pct) >= 0.025)
        or (abs(fund_8h_eq) >= 0.055 and "FUNDING_WHIPSAW" not in codes)
    ):
        _add(
            "FUNDING_SETTLEMENT_TRAP",
            f"PAYOUT TRAP ({mins_to_funding:.0f}m • {int(funding_interval_hours or 8)}h)",
            "warning",
            "High-APR funding snapshot imminent; algos hunt stops across the :00 payout minute.",
        )

    if abs(basis_pct) >= config.BASIS_TRAP_PCT:
        _add(
            "BASIS_DIVERGENCE",
            f"BASIS TRAP ({basis_pct:+.2f}%)",
            "warning",
            "Perpetual trading > 1.5% away from Spot Index; mean-reversion snap risk.",
        )

    if price_change_1h_pct <= -1.2 and oi_delta_1h_pct <= -2.5:
        _add(
            "OI_FLUSH",
            f"OI FLUSH ({oi_delta_1h_pct:.1f}%)",
            "info",
            "Price dropping alongside Open Interest contraction (longs capitulating).",
        )

    if fund_8h_eq <= config.SQUEEZE_FUNDING_NEG_PCT and (
        oi_delta_1h_pct >= 1.5 or basis_pct <= -0.4 or price_change_1h_pct >= 1.5
    ):
        _add(
            "SHORT_SQUEEZE_RISK",
            "SHORT SQUEEZE RISK",
            "warning",
            "Heavily negative 8h-equiv funding with firm price/OI; aggressive shorts trapped.",
        )

    if (
        abs(stretch_4h_ma25_pct) >= config.OVEREXTENDED_4H_MA25_PCT
        or abs(stretch_4h_ma99_pct) >= config.OVEREXTENDED_4H_MA99_PCT
    ):
        _add(
            "4H_OVEREXTENDED",
            f"4H OVEREXTENDED ({stretch_4h_ma25_pct:+.1f}% MA25)",
            "warning",
            "Stretched far from 4H MA(25)/MA(99); avoid chasing market breakouts.",
        )

    return {
        "basis_pct": round(basis_pct, 4),
        "funding_8h_equiv_pct": round(fund_8h_eq, 4),
        "funding_interval_hours": int(funding_interval_hours or 8),
        "mins_to_funding": round(mins_to_funding, 1),
        "flags": flags,
        "flag_codes": codes,
    }


# ---------------------------------------------------------------------------
# 5. Position Size & Isolated Margin Risk Calculator
# ---------------------------------------------------------------------------

def recommend_isolated_leverage(
    atr_15m_pct: float,
    funding_rate_pct: float,
    trap_codes: List[str],
    funding_interval_hours: int = 8,
) -> int:
    """Auto-throttle isolated leverage to 2x-3x when volatility or 8h-equiv funding is extreme."""
    fund_8h = equiv_8h_funding(funding_rate_pct, funding_interval_hours)
    if atr_15m_pct > 3.0 or abs(fund_8h) >= config.EXTREME_FUNDING_PCT:
        return 2
    if "FUNDING_WHIPSAW" in trap_codes or "SQUEEZE_ALERT" in trap_codes or "BASIS_DIVERGENCE" in trap_codes:
        return 3
    if atr_15m_pct > 1.8 or abs(fund_8h) >= 0.05:
        return 3
    if atr_15m_pct > 1.1:
        return 4
    return 5


def calculate_position_size(
    account_balance: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    step_size: float = 0.001,
    atr_15m_pct: float = 1.0,
    funding_rate_pct: float = 0.01,
    funding_interval_hours: int = 8,
    trap_codes: Optional[List[str]] = None,
    leverage_override: Optional[int] = None,
    min_qty: float = 0.0,
    min_notional: float = 0.0,
) -> Dict[str, Any]:
    """Deterministic Isolated Margin Position Sizer with exact LONG/SHORT liquidation formula & minNotional validation."""
    trap_codes = trap_codes or []
    if account_balance <= 0 or entry_price <= 0 or stop_loss <= 0 or entry_price == stop_loss:
        return {
            "valid": False,
            "error": "Account balance, entry price, and distinct stop-loss must be > 0.",
        }

    side = "LONG" if entry_price > stop_loss else "SHORT"
    risk_usd = account_balance * (max(risk_pct, 0.05) / 100.0)
    stop_dist = abs(entry_price - stop_loss)
    stop_dist_pct = (stop_dist / entry_price) * 100.0

    rec_lev = recommend_isolated_leverage(
        atr_15m_pct,
        funding_rate_pct,
        trap_codes,
        funding_interval_hours=funding_interval_hours,
    )
    lev = int(leverage_override) if leverage_override and 1 <= leverage_override <= 20 else rec_lev

    raw_qty = risk_usd / stop_dist
    # Cap notional if margin exceeds 95% of equity at chosen leverage
    max_notional = account_balance * 0.95 * lev
    capped_by_margin = False
    if raw_qty * entry_price > max_notional:
        raw_qty = max_notional / entry_price
        capped_by_margin = True

    if step_size > 0:
        steps = math.floor((raw_qty + 1e-12) / step_size)
        qty_coins = max(steps * step_size, 0.0)
    else:
        qty_coins = raw_qty

    notional_usdt = qty_coins * entry_price
    margin_usdt = notional_usdt / max(lev, 1)
    actual_risk_usd = qty_coins * stop_dist
    est_round_trip_fee_usd = notional_usdt * 0.0008  # Blended Maker/Taker round-trip estimate (0.08%)
    total_risk_with_fees_usd = actual_risk_usd + est_round_trip_fee_usd

    # Exact Isolated Liquidation formula: (1/L - MMR - clearance) / (1 - MMR) for LONG, / (1 + MMR) for SHORT
    mmr_pct = 0.80 if lev <= 5 else (1.50 if lev <= 10 else 2.50)
    clearance_pct = 0.35
    if side == "LONG":
        est_liq_dist_pct = max(0.2, ((100.0 / max(lev, 1)) - mmr_pct - clearance_pct) / max(0.2, 1.0 - mmr_pct / 100.0))
        est_liq_price = entry_price * (1.0 - est_liq_dist_pct / 100.0)
    else:
        est_liq_dist_pct = max(0.2, ((100.0 / max(lev, 1)) - mmr_pct - clearance_pct) / (1.0 + mmr_pct / 100.0))
        est_liq_price = entry_price * (1.0 + est_liq_dist_pct / 100.0)

    safety_buffer_pct = round(est_liq_dist_pct - stop_dist_pct, 2)
    liq_safe = safety_buffer_pct >= max(stop_dist_pct * 0.35, 1.5)

    # Funding impact per hour (positive = cost paid, negative = rebate earned)
    interval_h = max(int(funding_interval_hours), 1)
    signed_rate = funding_rate_pct if side == "LONG" else -funding_rate_pct
    hourly_funding_usd = notional_usdt * (signed_rate / 100.0) / float(interval_h)

    below_min_qty = bool(min_qty > 0 and qty_coins < min_qty - 1e-12)
    below_min_notional = bool(min_notional > 0 and notional_usdt < min_notional - 1e-6)
    err_msg: Optional[str] = None
    if qty_coins <= 0:
        err_msg = f"Position size rounded to 0 (below stepSize {step_size}); increase equity or risk %."
    elif below_min_qty:
        err_msg = f"Qty {qty_coins:.6g} below exchange minQty ({min_qty})."
    elif below_min_notional:
        err_msg = f"Notional ${notional_usdt:.2f} below exchange minNotional (${min_notional:.2f})."

    res_sz: Dict[str, Any] = {
        "valid": err_msg is None,
        "below_exchange_min": bool(below_min_qty or below_min_notional),
        "side": side,
        "risk_usd": round(actual_risk_usd, 2),
        "total_risk_with_fees_usd": round(total_risk_with_fees_usd, 2),
        "est_round_trip_fee_usd": round(est_round_trip_fee_usd, 2),
        "target_risk_usd": round(risk_usd, 2),
        "qty_coins": round(qty_coins, 8),
        "notional_usdt": round(notional_usdt, 2),
        "margin_required_usdt": round(margin_usdt, 2),
        "recommended_leverage": rec_lev,
        "applied_leverage": lev,
        "stop_distance_pct": round(stop_dist_pct, 2),
        "est_liq_price": est_liq_price,
        "est_liq_distance_pct": round(est_liq_dist_pct, 2),
        "liq_safety_buffer_pct": safety_buffer_pct,
        "liq_buffer_safe": liq_safe,
        "capped_by_margin": capped_by_margin,
        "hourly_funding_usd": round(hourly_funding_usd, 4),
    }
    if err_msg:
        res_sz["error"] = err_msg
    return res_sz


# ---------------------------------------------------------------------------
# 6. Master Analyst Verdict & Play A (Long) / Play B (Short) Generator
# ---------------------------------------------------------------------------

def generate_master_verdict(
    symbol: str,
    tf_15m: Dict[str, Any],
    tf_1h: Dict[str, Any],
    macro: Dict[str, Any],
    traps: Dict[str, Any],
    deriv: Dict[str, Any],
    funding_rate_pct: float,
    tick_size: float = 0.01,
    squeeze_intel: Optional[Dict[str, Any]] = None,
    ob_walls: Optional[Dict[str, Any]] = None,
    funding_vel_1h_pct: float = 0.0,
    primary_tf: str = "15m",
) -> Dict[str, Any]:
    """
    Deterministic 0-100 Confluence Scoring & Play A / Play B Execution Card Builder.
    v6.0: Supports native `primary_tf="15m"` AND `primary_tf="1h"` so switching to the 1H chart
    computes true 1H-ATR, 1H-OB/FVG/SR levels, 1H walk-forward backtests, and 1H leverage!
    """
    is_1h_mode = str(primary_tf or "15m").lower() == "1h" and bool(tf_1h.get("summary"))
    tf_exec = tf_1h if is_1h_mode else tf_15m
    tf_lbl = "1H" if is_1h_mode else "15m"
    tf_code = "1h" if is_1h_mode else "15m"
    s15 = tf_exec.get("summary", {})
    s1h = tf_1h.get("summary", {})
    st15 = tf_exec.get("structure", {})

    price = float(s15.get("last_close", tf_15m.get("summary", {}).get("last_close", 0.0)) or 0.0)
    atr15 = float(s15.get("atr14", price * (0.011 if is_1h_mode else 0.006)) or price * (0.011 if is_1h_mode else 0.006))
    atr15_pct = float(s15.get("atr_pct", 1.0) or 1.0)
    trap_codes = traps.get("flag_codes", [])
    fund_iv_h = int(deriv.get("funding_interval_hours", traps.get("funding_interval_hours", 8)) or 8)
    fund_8h_v = equiv_8h_funding(funding_rate_pct, fund_iv_h)
    rec_lev = recommend_isolated_leverage(atr15_pct, funding_rate_pct, trap_codes, funding_interval_hours=fund_iv_h)

    # Directional sub-scores (Long vs Short out of 100)
    long_pts = 25
    short_pts = 25
    reasons: List[str] = []

    # 1) Macro 1D / 4H alignment (up to 25 pts)
    if macro["bias_1d"] == "BULLISH":
        long_pts += 14
        reasons.append("1D Macro Bias BULLISH")
    elif macro["bias_1d"] == "BEARISH":
        short_pts += 14
        reasons.append("1D Macro Bias BEARISH")

    if macro["trend_4h"] == "UPTREND":
        long_pts += 11
    elif macro["trend_4h"] == "DOWNTREND":
        short_pts += 11

    # 2) 1H Structure & VWAP (up to 20 pts)
    if s1h.get("trend") == "UPTREND":
        long_pts += 10
    elif s1h.get("trend") == "DOWNTREND":
        short_pts += 10

    vwap15 = s15.get("vwap")
    if vwap15:
        if price >= vwap15:
            long_pts += 8
        else:
            short_pts += 8

    # 3) Execution SMC Triggers: Recency-weighted Sweeps (tracked for deduplication!), BOS/CHoCH, FVGs, RSI Div
    n_bars = len(tf_exec.get("candles", []))
    sweeps = st15.get("sweeps", [])
    sweep_long_scored = 0
    sweep_short_scored = 0
    if sweeps:
        for sw in sweeps[-2:]:
            age = max(0, (n_bars - 1) - int(sw.get("index", n_bars - 1)))
            w = 1.0 if age <= 8 else (0.55 if age <= 16 else 0.25)
            pts = int(round(13 * w))
            if sw["direction"] == "LONG":
                sweep_long_scored = max(sweep_long_scored, pts)
                if age <= 10:
                    reasons.append(f"Fresh {tf_lbl} {sw['label']}")
            else:
                sweep_short_scored = max(sweep_short_scored, pts)
                if age <= 10:
                    reasons.append(f"Fresh {tf_lbl} {sw['label']}")
        long_pts += sweep_long_scored
        short_pts += sweep_short_scored

    bos_list = st15.get("bos_choch", [])
    if bos_list:
        last_bos = bos_list[-1]
        age_b = max(0, (n_bars - 1) - int(last_bos.get("index", n_bars - 1)))
        wb = 1.0 if age_b <= 10 else 0.45
        b_pts = int(round(11 * wb))
        if last_bos["direction"] == "BULL":
            long_pts += b_pts
            if age_b <= 12:
                reasons.append(f"15m {last_bos['label']} confirmed")
        else:
            short_pts += b_pts
            if age_b <= 12:
                reasons.append(f"15m {last_bos['label']} confirmed")

    # MA(7) / MA(25) momentum stack bonus
    ma7_v = s15.get("ma7")
    ma25_v = s15.get("ma25")
    if ma7_v and ma25_v:
        if price > ma7_v >= ma25_v:
            long_pts += 7
        elif price < ma7_v <= ma25_v:
            short_pts += 7

    rsi_div = st15.get("rsi_divergence", {})
    if rsi_div.get("type") == "BULLISH_DIV":
        long_pts += 8
        reasons.append(rsi_div["label"])
    elif rsi_div.get("type") == "BEARISH_DIV":
        short_pts += 8
        reasons.append(rsi_div["label"])

    # 3b) Order Block (OB) & Volume Profile (POC / VAH / VAL) Confluence (exclude EXHAUSTED >=72% mitigated / >=3-tap OBs!)
    obs_15m = [b for b in st15.get("order_blocks", []) if b.get("status") != "EXHAUSTED"]
    bull_obs = [b for b in obs_15m if b.get("direction") == "BULL" and b.get("bottom", 0) <= price * 1.005]
    bear_obs = [b for b in obs_15m if b.get("direction") == "BEAR" and b.get("top", 0) >= price * 0.995]
    for b in bull_obs[:2]:
        if b["bottom"] <= price <= b["top"] + 0.45 * atr15:
            ob_pts = 8 if b.get("status") in ("IN_ZONE", "FRESH") else 5
            long_pts += ob_pts
            reasons.append(f"15m {b['label']} demand hold")
            break
    for b in bear_obs[:2]:
        if b["bottom"] - 0.45 * atr15 <= price <= b["top"]:
            ob_pts = 8 if b.get("status") in ("IN_ZONE", "FRESH") else 5
            short_pts += ob_pts
            reasons.append(f"15m {b['label']} supply rejection")
            break

    vp_15m = st15.get("volume_profile") or {}
    vp_pos = vp_15m.get("price_position")
    if vp_pos in ("ABOVE_VAH", "UPPER_VA"):
        long_pts += 5
    elif vp_pos in ("BELOW_VAL", "LOWER_VA"):
        short_pts += 5

    # 4) Volume & Taker / OI Flow (up to 15 pts)
    taker_ratio = float(deriv.get("taker_buy_sell_ratio", 1.0) or 1.0)
    if taker_ratio >= 1.08:
        long_pts += 7
    elif taker_ratio <= 0.92:
        short_pts += 7

    if s15.get("vol_spike"):
        vs_dir = str(s15.get("vol_spike_dir", "NONE"))
        if vs_dir == "BULL" or (vs_dir == "NONE" and s15.get("bar_change_pct", 0) > 0):
            long_pts += 6
        elif vs_dir == "BEAR" or (vs_dir == "NONE" and s15.get("bar_change_pct", 0) < 0):
            short_pts += 6

    # 4b) Institutional Whale Short / Long Liquidity Map & Magnet Draw (deduplicated against Step-3 sweep points!)
    oi_delta_1h = float(deriv.get("oi_delta_1h_pct", 0.0) or 0.0)
    s_liq_15m = float((squeeze_intel or {}).get("short_liq_15m_usd", deriv.get("short_liq_15m_usd", 0.0)) or 0.0)
    l_liq_15m = float((squeeze_intel or {}).get("long_liq_15m_usd", deriv.get("long_liq_15m_usd", 0.0)) or 0.0)
    candles_15m_raw = tf_15m.get("candles", [])
    candles_1h_raw = tf_1h.get("candles", [])
    candles_exec_raw = tf_exec.get("candles", [])
    smc_15m_raw = candles_15m_raw[:-1] if (len(candles_15m_raw) >= 12 and not bool(candles_15m_raw[-1].get("is_closed", True))) else candles_15m_raw
    smc_1h_raw = candles_1h_raw[:-1] if (len(candles_1h_raw) >= 12 and not bool(candles_1h_raw[-1].get("is_closed", True))) else candles_1h_raw
    liq_15m_only = analyze_liquidity_map(
        smc_15m_raw,
        current_price=price,
        atr_val=float(tf_15m.get("summary", {}).get("atr14", atr15) or atr15),
        timeframe="15m",
        funding_rate_pct=fund_8h_v,
        oi_delta_1h_pct=oi_delta_1h,
        short_liq_15m_usd=s_liq_15m,
        long_liq_15m_usd=l_liq_15m,
    )
    if isinstance(tf_15m.get("structure"), dict) and candles_15m_raw:
        tf_15m["structure"]["liquidity_map"] = liq_15m_only

    atr1h = float(s1h.get("atr14", atr15 * 2.0) or atr15 * 2.0)
    liq_1h = analyze_liquidity_map(
        smc_1h_raw,
        current_price=price,
        atr_val=atr1h,
        timeframe="1h",
        funding_rate_pct=fund_8h_v,
        oi_delta_1h_pct=oi_delta_1h,
        short_liq_15m_usd=s_liq_15m,
        long_liq_15m_usd=l_liq_15m,
    )
    if isinstance(tf_1h.get("structure"), dict) and candles_1h_raw:
        tf_1h["structure"]["liquidity_map"] = liq_1h

    liq_15m = liq_1h if is_1h_mode else liq_15m_only
    draw_pts = int(liq_15m.get("draw_bias_pts", 0))
    if draw_pts > 0:
        eff_draw = max(3, draw_pts // 2) if sweep_long_scored >= 8 else draw_pts
        long_pts += eff_draw
        if not is_1h_mode and liq_1h.get("liquidity_draw") == "SHORT_LIQ_MAGNET_UP":
            long_pts += 3
        reasons.append(liq_15m["draw_summary"])
    elif draw_pts < 0:
        eff_draw = max(3, abs(draw_pts) // 2) if sweep_short_scored >= 8 else abs(draw_pts)
        short_pts += eff_draw
        if not is_1h_mode and liq_1h.get("liquidity_draw") == "LONG_LIQ_MAGNET_DOWN":
            short_pts += 3
        reasons.append(liq_15m["draw_summary"])

    # 5) Derivatives Traps & Overextension Penalties
    if "FUNDING_WHIPSAW" in trap_codes:
        long_pts -= 12
        short_pts -= 12
        reasons.append("Funding Whipsaw (<15m to settlement)")
    if "4H_OVEREXTENDED" in trap_codes:
        if macro["stretch_4h_ma25_pct"] > 0:
            long_pts -= 15
            reasons.append("4H Overextended above MA25 — do not chase longs")
        else:
            short_pts -= 15
            reasons.append("4H Overextended below MA25 — do not chase shorts")
    both_down_struct = (s15.get("trend") == "DOWNTREND" and s1h.get("trend") == "DOWNTREND")
    both_up_struct = (s15.get("trend") == "UPTREND" and s1h.get("trend") == "UPTREND")
    if "SHORT_SQUEEZE_RISK" in trap_codes:
        short_pts -= 12
        if not both_down_struct:
            long_pts += 4
        reasons.append("Negative funding squeeze fuel")

    # 5b) Multi-Phase Squeeze & Exhaustion Lifecycle Alignment (anti-knife-catch gated)
    sq = squeeze_intel or {"phase": "NEUTRAL", "action_side": "WAIT", "stage": "NONE", "score": 0, "badge": "NEUTRAL", "reason": ""}
    sq_phase = str(sq.get("phase", "NEUTRAL"))
    if sq_phase == "FIRING_SHORT_SQUEEZE":
        if not both_down_struct:
            long_pts += 8
        short_pts -= 10
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")
    elif sq_phase == "GETTING_READY_LONG":
        if not both_down_struct:
            long_pts += 6
        short_pts -= 5
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")
    elif sq_phase == "EXHAUSTED_DOWN_LONG_NEXT":
        if not both_down_struct:
            long_pts += 8
        short_pts -= 12
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")
    elif sq_phase == "FIRING_LONG_SQUEEZE":
        if not both_up_struct:
            short_pts += 8
        long_pts -= 10
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")
    elif sq_phase == "GETTING_READY_SHORT":
        if not both_up_struct:
            short_pts += 6
        long_pts -= 5
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")
    elif sq_phase == "EXHAUSTED_UP_SHORT_NEXT":
        if not both_up_struct:
            short_pts += 8
        long_pts -= 12
        reasons.insert(0, f"{sq.get('badge')}: {sq.get('reason')}")

    # 5c) 90-Day (3-Month) Cycle Bottom Reversal & Real-Time Capital Flow Alignment
    cyc90 = macro.get("cycle_90d") or {}
    cyc_phase = str(cyc90.get("cycle_phase", ""))
    oi_d24 = float(deriv.get("oi_delta_24h_pct", 0.0) or 0.0)
    sm_bias = str(deriv.get("smart_money_bias", "NEUTRAL"))

    has_90d_flow_confirm = (
        str(deriv.get("oi_washout_regime", "NEUTRAL")) == "OI_FLUSH_WASHOUT"
        or str(deriv.get("spot_perp_regime", "NEUTRAL")) in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT")
        or str(deriv.get("trapped_oi_regime", "NONE")) == "TRAPPED_SHORTS_UNDERWATER"
        or str(macro.get("rs_regime", "IN_LINE")) == "ALPHA_LEADER"
    )
    if cyc_phase == "REVERSING_UP_FROM_LOW":
        long_pts += 11 if has_90d_flow_confirm else 7
        short_pts -= 8 if has_90d_flow_confirm else 5
        reasons.insert(0, f"{cyc90.get('cycle_badge')}: {cyc90.get('reversal_summary')}")
    elif cyc_phase == "MULTI_MONTH_BASE_BREAKOUT":
        long_pts += 10
        short_pts -= 6
        reasons.append(f"{cyc90.get('cycle_badge')} ({cyc90.get('cycle_pos_90d_pct', 50):.0f}% of 90D range)")
    elif cyc_phase == "AT_90D_LOWEST_FLOOR":
        if s15.get("trend") == "UPTREND" or any(sw.get("direction") == "LONG" for sw in sweeps[-2:]):
            long_pts += 11
            short_pts -= 8
            reasons.insert(0, f"{cyc90.get('cycle_badge')} + 15m bullish reclaim")
        else:
            short_pts -= 6
    elif cyc_phase == "CYCLE_TOP_EXHAUSTION":
        long_pts -= 11
        short_pts += 8
        reasons.append("Near 90D (3-Month) Cycle Peak — fade late FOMO longs")

    # Capital Investment, 4-Quadrant ΔP×ΔOI, Spot-vs-Perp CVD, PDH/PDL Killzones & RS vs BTC
    # v3.1: accumulate all macro/flow overlays into a capped [-14, +14] budget to prevent 98-pt score saturation
    overlay_long = 0
    overlay_short = 0

    if len(candles_15m_raw) >= 5 and float(candles_15m_raw[-5].get("open", candles_15m_raw[-5].get("close", 0.0)) or 0.0) > 0:
        ref_1h_px = float(candles_15m_raw[-5].get("open", candles_15m_raw[-5]["close"]))
        chg_1h_rolling = ((float(candles_15m_raw[-1]["close"]) - ref_1h_px) / ref_1h_px) * 100.0
    else:
        chg_1h_rolling = float(s1h.get("bar_change_pct", 0.0) or 0.0)
    oi_quad = classify_price_oi_quadrant(chg_1h_rolling, oi_delta_1h)
    overlay_long += int(oi_quad["long_pts"])
    overlay_short += int(oi_quad["short_pts"])
    if oi_quad["quadrant"] != "BALANCED_FLOW":
        reasons.append(f"{oi_quad['badge']}: {oi_quad['summary']}")

    sp_regime = str(deriv.get("spot_perp_regime", "NEUTRAL"))
    sp_label = str(deriv.get("spot_perp_label", ""))
    if sp_regime == "SPOT_ACCUMULATION_BULL":
        overlay_long += 5
        overlay_short -= 4
        reasons.insert(0, sp_label)
    elif sp_regime == "PERP_FOMO_BULL_TRAP":
        overlay_short += 5
        overlay_long -= 5
        reasons.insert(0, sp_label)
    elif sp_regime == "SPOT_LED_BREAKOUT":
        overlay_long += 4
        reasons.append(sp_label)
    elif sp_regime == "SPOT_LED_DUMP":
        overlay_short += 4
        reasons.append(sp_label)

    pdh_kz = analyze_pdh_pdl_and_killzones(
        [],
        candles_15m_raw,
        price,
        pdh_override=macro.get("pdh"),
        pdl_override=macro.get("pdl"),
    )
    overlay_long += int(pdh_kz["long_pts"])
    overlay_short += int(pdh_kz["short_pts"])
    if pdh_kz["sweep_badge"]:
        reasons.insert(0, pdh_kz["sweep_badge"])

    wk_kz = analyze_weekly_levels(
        [],
        candles_15m_raw,
        price,
        pwh_override=macro.get("pwh"),
        pwl_override=macro.get("pwl"),
        weekly_open_override=macro.get("weekly_open"),
    )
    overlay_long += int(wk_kz["long_pts"])
    overlay_short += int(wk_kz["short_pts"])
    if wk_kz["weekly_badge"]:
        reasons.insert(0, wk_kz["weekly_badge"])

    # Session VWAP ±2σ Overextension Guard (penalize chasing; do not knife-catch into active trend)
    vwap_z = float(s15.get("vwap_zscore", 0.0) or 0.0)
    vwap_reg = str(s15.get("vwap_band_regime", "IN_BANDS"))
    if vwap_reg == "EXTREME_ABOVE_2SD" and sq_phase != "FIRING_SHORT_SQUEEZE":
        overlay_long -= 5
        if s15.get("trend") != "UPTREND":
            overlay_short += 4
        reasons.append(f"Stretched +{vwap_z:.1f}σ above Session VWAP (+2σ mean-reversion band)")
    elif vwap_reg == "EXTREME_BELOW_2SD" and sq_phase != "FIRING_LONG_SQUEEZE":
        overlay_short -= 5
        if s15.get("trend") != "DOWNTREND":
            overlay_long += 4
        reasons.append(f"Stretched {vwap_z:.1f}σ below Session VWAP (-2σ mean-reversion band)")

    # Funding velocity is already scored in evaluate_squeeze_lifecycle(); emit context badge only (no triple-count)
    if funding_vel_1h_pct <= -0.015:
        reasons.append(f"Rapid Short Crowding (1h ΔFunding {funding_vel_1h_pct:+.3f}%)")
    elif funding_vel_1h_pct >= 0.015:
        reasons.append(f"Rapid Long Crowding (1h ΔFunding {funding_vel_1h_pct:+.3f}%)")

    rs_reg = str(macro.get("rs_regime", "IN_LINE"))
    rs_z = float(macro.get("rs_zscore", 0.0) or 0.0)
    if rs_reg == "ALPHA_LEADER":
        overlay_long += 4
        reasons.append(f"Relative Strength Leader vs BTC ({rs_z:+.2f}σ alpha)")
    elif rs_reg == "WEAK_LAGGARD":
        overlay_short += 4
        reasons.append(f"Relative Weakness Laggard vs BTC ({rs_z:+.2f}σ)")

    if oi_d24 >= 3.0 and (s15.get("trend") == "UPTREND" or cyc_phase in ("REVERSING_UP_FROM_LOW", "MULTI_MONTH_BASE_BREAKOUT")):
        overlay_long += 3
        reasons.append(f"24h Capital Inflow +{oi_d24:.1f}% OI backing buyers")
    elif oi_d24 >= 3.0 and s15.get("trend") == "DOWNTREND":
        overlay_short += 3
    if sm_bias == "WHALES_LONG_VS_CROWD":
        overlay_long += 4
        overlay_short -= 2
        reasons.append(f"Whales Accumulating vs Retail ({deriv.get('whale_long_pct', 50):.0f}% Whale Long)")
    elif sm_bias == "WHALES_SHORT_VS_CROWD":
        overlay_short += 4
        overlay_long -= 2
        reasons.append(f"Whales Hedging Short vs Retail ({deriv.get('crowd_long_pct', 50):.0f}% Crowd Long)")
    elif sm_bias == "WHALES_NET_LONG":
        overlay_long += 2
    elif sm_bias == "WHALES_NET_SHORT":
        overlay_short += 2

    # Whale v3.3: Trapped-OI Pain Price & Post-Flush OI Washout Confirmation (strictly inside [-14, +14] budget!)
    trapped_oi_reg = str(deriv.get("trapped_oi_regime", "NONE"))
    trapped_oi_px = deriv.get("trapped_oi_price")
    trapped_oi_lbl = str(deriv.get("trapped_oi_label", ""))
    oi_washout_reg = str(deriv.get("oi_washout_regime", "NEUTRAL"))
    if trapped_oi_reg == "TRAPPED_SHORTS_UNDERWATER":
        overlay_long += 5
        overlay_short -= 4
        if trapped_oi_lbl:
            reasons.insert(0, trapped_oi_lbl)
    elif trapped_oi_reg == "TRAPPED_LONGS_UNDERWATER":
        overlay_short += 5
        overlay_long -= 4
        if trapped_oi_lbl:
            reasons.insert(0, trapped_oi_lbl)

    if oi_washout_reg == "OI_FLUSH_WASHOUT" and chg_1h_rolling <= -1.0:
        overlay_long += 4
        reasons.append("🐋 Post-Flush OI Washout — Forced Sellers Cleared")

    # v4.9 4-Exchange Global OI & Hyperliquid Whale vs Binance Retail Divergence
    mex_15 = deriv.get("multi_exchange") if isinstance(deriv.get("multi_exchange"), dict) else {}
    overlay_long += int(mex_15.get("long_pts", 0) or 0)
    overlay_short += int(mex_15.get("short_pts", 0) or 0)
    if mex_15.get("badge") and mex_15.get("summary"):
        reasons.insert(0, f"{mex_15['badge']}: {mex_15['summary']}")

    long_pts += max(-14, min(14, overlay_long))
    short_pts += max(-14, min(14, overlay_short))

    # Hard Knife-Catch Gate: block buying dumps while Open Interest is STILL inflating (longs piling in before flush)
    if oi_washout_reg == "OI_STILL_INFLATING" and chg_1h_rolling <= -1.2 and s15.get("trend") == "DOWNTREND":
        long_pts -= 10
        reasons.append("⚠️ OI Still Inflating Into Dump — Wait for Washout")
    elif oi_washout_reg == "OI_STILL_INFLATING" and chg_1h_rolling >= 1.2 and s15.get("trend") == "UPTREND":
        short_pts -= 8

    # Hard RS Headwind Penalty: empirically, shorting ALPHA_LEADER (0W-11L) and longing WEAK_LAGGARD bleed heavily
    if rs_reg == "ALPHA_LEADER":
        short_pts -= 12
    elif rs_reg == "WEAK_LAGGARD":
        long_pts -= 12

    # v3.5 Institutional Whale Top & Bottom Reversal Engine (scored OUTSIDE [-14,+14] overlay cap so confirmed UTAD/Spring/Climax reversals can overcome lagging trend indicators!)
    wr_15 = st15.get("whale_reversals") or {}
    wr_1h = (tf_1h.get("structure") or {}).get("whale_reversals") or {}
    # Prefer 1H reversal if active and fresh, otherwise 15m reversal
    base_wr = wr_1h if (wr_1h.get("signal") in ("TOP_REVERSAL", "BOTTOM_REVERSAL") and int(wr_1h.get("bars_ago", 99)) <= 4) else wr_15
    whale_rev_intel = enrich_whale_reversal_with_intel(
        base_wr,
        price=price,
        atr=atr15,
        deriv=deriv,
        funding_rate_pct=fund_8h_v,
        ob_walls=ob_walls,
        vwap_z=vwap_z,
    )
    wr_sig = whale_rev_intel.get("signal", "NONE")
    wr_score = int(whale_rev_intel.get("score", 0) or 0)
    if wr_sig == "TOP_REVERSAL" and wr_score >= 68:
        raw_boost = 8 if wr_score >= 80 else 6
        boost = max(3, raw_boost - 4) if sweep_short_scored >= 8 else raw_boost
        short_pts += boost
        long_pts -= 8
        reasons.insert(0, f"🐋 {whale_rev_intel.get('badge', 'WHALE TOP REVERSAL')} ({wr_score}): {whale_rev_intel.get('summary', '')}")
    elif wr_sig == "BOTTOM_REVERSAL" and wr_score >= 68:
        raw_boost = 8 if wr_score >= 80 else 6
        boost = max(3, raw_boost - 4) if sweep_long_scored >= 8 else raw_boost
        long_pts += boost
        short_pts -= 8
        reasons.insert(0, f"🐋 {whale_rev_intel.get('badge', 'WHALE BOTTOM REVERSAL')} ({wr_score}): {whale_rev_intel.get('summary', '')}")

    # v4.0 ADX(14) + CHOP(14) Regime Routing:
    # Penalize chasing trend continuations during sideways CHOP; boost confirmed reversals in CHOP and aligned trends in high-ADX!
    vol_reg_15 = str(s15.get("vol_regime", "TRANSITION"))
    adx_15 = float(s15.get("adx14", 20.0) or 20.0)
    chop_15 = float(s15.get("chop14", 50.0) or 50.0)
    if vol_reg_15 == "CHOPPY":
        if wr_sig == "TOP_REVERSAL" and wr_score >= 62:
            short_pts += 4
        elif wr_sig == "BOTTOM_REVERSAL" and wr_score >= 62:
            long_pts += 4
        elif s15.get("local_breakout") != "NONE":
            long_pts -= 5
            short_pts -= 5
            reasons.append(f"⚠️ Sideways Chop Regime (ADX {adx_15:.0f} / CHOP {chop_15:.0f}) — favor sweeps/reversals")
    elif vol_reg_15 == "TRENDING" and adx_15 >= 26.0:
        if s15.get("trend") == "UPTREND" and s1h.get("trend") == "UPTREND":
            long_pts += 4
        elif s15.get("trend") == "DOWNTREND" and s1h.get("trend") == "DOWNTREND":
            short_pts += 4

    # v3.4 Anti-Climax Exhaustion Guard: conf >= 85 lost -11.63R because lagging indicators peak together at local tops/bottoms
    rsi15_now = float(s15.get("rsi14", 50.0) or 50.0)
    ma25_15_v = float(s15.get("ma25") or price)
    if (rsi15_now >= 69.0 or (price - ma25_15_v) > 1.55 * atr15) and sq_phase != "FIRING_SHORT_SQUEEZE":
        long_pts -= 14
        reasons.append(f"⚠️ 15m Climax Extension (RSI {rsi15_now:.0f}) — wait for pullback")
    elif (rsi15_now <= 31.0 or (ma25_15_v - price) > 1.55 * atr15) and sq_phase != "FIRING_LONG_SQUEEZE":
        short_pts -= 14
        reasons.append(f"⚠️ 15m Climax Oversold (RSI {rsi15_now:.0f}) — wait for bounce")

    long_pts = int(max(5, min(92, long_pts)))
    short_pts = int(max(5, min(92, short_pts)))

    # Construct Play A (Long) & Play B (Short) levels from 15m + 4H/1D S/R, FVGs & Whale Liquidity Pools
    zones_15m = st15.get("sr_zones", [])
    fvgs_15m = st15.get("fvgs", [])
    short_liq_pools = liq_15m.get("short_liq_pools", [])
    long_liq_pools = liq_15m.get("long_liq_pools", [])
    nearest_short_liq = liq_15m.get("nearest_short_liq")
    nearest_long_liq = liq_15m.get("nearest_long_liq")

    from decimal import Decimal

    def _round_tick(val: float) -> float:
        if tick_size <= 0 or price <= 0:
            return round(val, 6)
        exp = Decimal(str(tick_size)).normalize().as_tuple().exponent
        prec = max(0, -exp) if isinstance(exp, int) else 6
        steps = round(val / tick_size)
        return round(steps * tick_size, prec)

    # --- Play A (Long Setup) ---
    # v6.0: Strictly filter LONG pullback zones so bottom <= price (never place a passive Limit BUY above live market price!)
    eff_tick = tick_size if tick_size > 0 else max(price * 1e-6, 1e-8)
    bull_fvgs_below = [
        f for f in fvgs_15m
        if f["direction"] == "BULL" and f["bottom"] <= price and abs(price - f["mid"]) <= 1.75 * atr15
    ]
    bull_obs_below = [
        b for b in obs_15m
        if b["direction"] == "BULL" and b["bottom"] <= price and abs(price - b["mid"]) <= 1.80 * atr15
    ]
    sup_15m = [z for z in zones_15m if z["bottom"] <= price and abs(price - z["mid"]) <= 1.75 * atr15]
    macro_floor = macro.get("nearest_floor")
    macro_ceil = macro.get("nearest_ceiling")
    active_inside_z = macro.get("active_inside_zone")

    ma7_15 = float(s15.get("ma7") or price)
    ma25_15 = float(s15.get("ma25") or price)
    vwap_15_val = float(s15.get("vwap") or price)
    bull_trend_pocket_ok = s15.get("trend") == "UPTREND" or s1h.get("trend") == "UPTREND"

    if bull_obs_below and (not bull_fvgs_below or abs(price - bull_obs_below[0]["mid"]) <= abs(price - bull_fvgs_below[-1]["mid"])):
        anchor_a = bull_obs_below[0]
        a_entry_low = anchor_a["bottom"]
        a_entry_high = min(anchor_a["top"], price)
        a_trigger = f"{tf_lbl} pullback into {anchor_a['label']} ({_round_tick(a_entry_low)}–{_round_tick(a_entry_high)}) + hold"
    elif bull_fvgs_below:
        anchor_a = bull_fvgs_below[-1]
        a_entry_low = anchor_a["bottom"]
        a_entry_high = min(anchor_a["top"], price)
        a_trigger = f"{tf_lbl} pullback into Bull FVG ({_round_tick(a_entry_low)}–{_round_tick(a_entry_high)}) + bullish hold"
    elif sup_15m:
        anchor_a = sorted(sup_15m, key=lambda z: abs(price - z["mid"]))[0]
        a_entry_low = anchor_a["bottom"]
        a_entry_high = min(anchor_a["top"], price)
        a_trigger = f"Sweep & {tf_lbl} close above {_round_tick(anchor_a['bottom'])} support shelf"
    elif macro_floor and float(macro_floor["bottom"]) <= price and abs(price - float(macro_floor["mid"])) <= 1.85 * atr15:
        a_entry_low = macro_floor["bottom"]
        a_entry_high = min(macro_floor["top"], price)
        a_trigger = f"Retest of {macro_floor['timeframe']} Floor ({_round_tick(a_entry_high)}) + {tf_lbl} CHoCH ↑"
    elif bull_trend_pocket_ok:
        dyn_sup = min(price - 0.15 * atr15, max(price - 1.15 * atr15, 0.55 * ma7_15 + 0.45 * min(ma25_15, vwap_15_val)))
        a_entry_low = dyn_sup - 0.22 * atr15
        a_entry_high = min(price - eff_tick, dyn_sup + 0.18 * atr15)
        a_trigger = f"{tf_lbl} EMA/VWAP trend-pullback pocket ({_round_tick(a_entry_low)}–{_round_tick(a_entry_high)}) + hold"
    else:
        a_entry_low = price - 0.85 * atr15
        a_entry_high = price - 0.35 * atr15
        a_trigger = f"{tf_lbl} pullback hold above {_round_tick(a_entry_low)} + BOS ↑"

    a_entry_high = max(a_entry_low, min(a_entry_high, price - eff_tick)) if price > eff_tick * 4 else a_entry_high
    a_entry_low = min(a_entry_low, a_entry_high)
    # v6.0 Strict Maker-Side Limit Anchor: passive LONG Limit BUY is NEVER placed above live market price!
    if price > a_entry_high and (a_entry_high - a_entry_low) > eff_tick:
        a_entry_mid = min(price - 0.20 * atr15, 0.50 * a_entry_low + 0.50 * a_entry_high)
        a_entry_mid = max(a_entry_low, min(a_entry_high, a_entry_mid))
    else:
        a_entry_mid = (a_entry_low + min(price - eff_tick, a_entry_high)) / 2.0
    if price > eff_tick * 4:
        a_entry_mid = min(a_entry_mid, price - eff_tick)
    a_atr_ratio = atr15 / max(a_entry_mid, 1e-12)
    a_atr_floor_pct = (
        max(0.0045, min(0.0068, a_atr_ratio * 1.15))
        if a_atr_ratio < 0.0035
        else max(0.0078, min(0.0095, a_atr_ratio * 1.25))
    )
    min_stop_dist = max(1.15 * atr15, a_entry_mid * a_atr_floor_pct)
    max_stop_dist = max(2.05 * atr15, a_entry_mid * 0.0185)
    raw_a_sl = a_entry_low - 0.45 * atr15
    a_sl = min(a_entry_mid - min_stop_dist, max(raw_a_sl, a_entry_mid - max_stop_dist))

    a_sl_protected = False
    a_sl_guard = "Structural 15m ATR Invalidation Guard"
    # v3.9: Wire Whale Bottom Reversal wick invalidation_px directly into Play A stop_loss so SL never sits inside Spring wick!
    if wr_sig == "BOTTOM_REVERSAL" and wr_score >= 62 and whale_rev_intel.get("invalidation_px"):
        wr_inv_a = float(whale_rev_intel["invalidation_px"])
        if 0 < wr_inv_a < a_entry_mid and (a_entry_mid - wr_inv_a) <= max(2.25 * atr15, a_entry_mid * 0.020):
            a_sl = min(a_sl, wr_inv_a)
            a_sl_protected = True
            a_sl_guard = f"Protected below {whale_rev_intel.get('badge', 'Whale Spring')} Wick ({_round_tick(wr_inv_a)})"
    for lp in long_liq_pools:
        lp_low = float(lp["band_low"])
        if lp_low > a_entry_low:
            continue
        if a_sl < lp_low - 0.08 * atr15:
            a_sl_protected = True
            a_sl_guard = f"Protected clear of {lp['leverage_tag']} Long Liq ({_round_tick(lp['price'])})"
            continue
        if (a_sl - 0.35 * atr15) <= lp_low <= a_entry_low:
            cand_sl = lp_low - 0.14 * atr15
            if (a_entry_mid - cand_sl) <= max_stop_dist:
                if not (macro_ceil and macro_ceil["bottom"] > a_entry_mid and (macro_ceil["bottom"] - a_entry_mid) < 2.0 * (a_entry_mid - cand_sl)):
                    a_sl = min(a_sl, cand_sl)
                    a_sl_protected = True
                    a_sl_guard = f"Protected below {lp['leverage_tag']} Long Liq ({_round_tick(lp['price'])})"
    # Verify final a_sl sits below ALL relevant long stop pools between a_sl - 0.12*atr and a_entry_low
    a_liq_collision = any(abs(a_sl - float(lp["price"])) <= 0.12 * atr15 for lp in long_liq_pools)
    if a_liq_collision:
        a_sl_protected = False
        a_sl_guard = "Caution: Deeper Long Liq Pool near SL"

    a_risk = max(a_entry_mid - a_sl, eff_tick)

    res_above = sorted([z for z in zones_15m if z["mid"] > a_entry_mid + 0.9 * a_risk], key=lambda z: z["mid"])
    a_tp1 = res_above[0]["bottom"] if res_above else (a_entry_mid + 1.5 * a_risk)
    if a_tp1 <= a_entry_mid + 1.05 * a_risk:
        a_tp1 = a_entry_mid + 1.45 * a_risk

    has_bull_15m_trigger = s15.get("trend") == "UPTREND" or any(
        sw.get("direction") == "LONG" for sw in sweeps[-2:]
    )
    higher_macro_ceils = sorted(
        [
            z
            for z in macro.get("projected_zones", [])
            if (a_entry_mid + 2.0 * a_risk) < z.get("bottom", 0) <= (a_entry_mid + 5.5 * a_risk)
        ],
        key=lambda z: z["bottom"],
    )

    a_target_magnet_lbl = "2.5R Structural Extension"
    macro_compressed_a = False
    # v6.0: Also check if price/entry is ALREADY inside an active multi-touch 4H/1D resistance wall!
    eff_ceil_a = macro_ceil if (macro_ceil and macro_ceil["bottom"] > a_entry_mid) else None
    if (
        eff_ceil_a is None
        and active_inside_z
        and float(active_inside_z.get("top", 0)) > a_entry_mid
        and (float(active_inside_z["top"]) - a_entry_mid) < 1.95 * a_risk
        and macro["bias_1d"] != "BULLISH"
        and macro["trend_4h"] != "UPTREND"
        and int(active_inside_z.get("touches", 2) or 2) >= 2
    ):
        eff_ceil_a = {**active_inside_z, "bottom": float(active_inside_z["top"])}

    if eff_ceil_a and eff_ceil_a["bottom"] > a_entry_mid:
        if eff_ceil_a["bottom"] >= a_entry_mid + 2.0 * a_risk:
            a_tp2 = eff_ceil_a["bottom"]
            a_target_magnet_lbl = f"{eff_ceil_a['timeframe']} Ceiling ({_round_tick(a_tp2)})"
        elif (
            eff_ceil_a["bottom"] >= a_entry_mid + 1.15 * a_risk
            and higher_macro_ceils
            and has_bull_15m_trigger
            and (macro["bias_1d"] == "BULLISH" or macro["trend_4h"] == "UPTREND" or long_pts >= 64)
        ):
            a_tp1 = eff_ceil_a["bottom"]
            a_tp2 = higher_macro_ceils[0]["bottom"]
            a_target_magnet_lbl = f"{higher_macro_ceils[0]['timeframe']} Liquidity Shelf"
        elif (
            eff_ceil_a["bottom"] >= a_entry_mid + 1.2 * a_risk
            and has_bull_15m_trigger
            and macro["bias_1d"] == "BULLISH"
            and macro["trend_4h"] == "UPTREND"
            and eff_ceil_a.get("touches", 2) <= 1
        ):
            a_tp1 = eff_ceil_a["bottom"]
            a_tp2 = a_entry_mid + 2.45 * a_risk
            a_target_magnet_lbl = "HTF Breakout Short-Liq Extension"
        else:
            a_tp2 = eff_ceil_a["bottom"]
            macro_compressed_a = True
            a_target_magnet_lbl = f"Capped by {eff_ceil_a['timeframe']} Resistance"
        a_tp1 = min(a_tp1, a_entry_mid + 0.58 * max(eff_tick, a_tp2 - a_entry_mid))
    elif len(res_above) >= 2 and res_above[1]["mid"] >= a_entry_mid + 2.0 * a_risk:
        a_tp2 = res_above[1]["mid"]
        a_target_magnet_lbl = "15m Resistance Cluster"
    else:
        a_tp2 = a_entry_mid + 2.5 * a_risk

    # Anchor TP1 & TP2 into overhead Short Liquidity Pools (BSL / 50x-25x Short Liq) when not macro-compressed
    if not macro_compressed_a and short_liq_pools:
        tp1_liqs = [
            p for p in short_liq_pools
            if (a_entry_mid + 1.18 * a_risk) <= p["price"] <= (a_entry_mid + 2.05 * a_risk)
        ]
        if tp1_liqs:
            a_tp1 = tp1_liqs[0]["price"]
        ceil_cap = macro_ceil["bottom"] if (macro_ceil and macro_ceil["bottom"] >= a_entry_mid + 2.05 * a_risk) else (a_entry_mid + 3.8 * a_risk)
        tp2_liqs = [
            p for p in short_liq_pools
            if (a_entry_mid + 2.05 * a_risk) <= p["price"] <= min(ceil_cap, a_entry_mid + 3.8 * a_risk)
        ]
        if tp2_liqs:
            best_mag_a = max(tp2_liqs, key=lambda p: p["heat"])
            a_tp2 = best_mag_a["price"]
            a_target_magnet_lbl = f"{best_mag_a['label']} ({_round_tick(a_tp2)})"

    # Cap TP2 at realistic 3.8R intraday swing horizon & refine SL/TP1 against live Order Book Whale Walls!
    a_tp2 = min(a_tp2, a_entry_mid + 3.8 * a_risk)
    a_tp1 = min(a_tp1, a_entry_mid + 0.58 * max(tick_size, a_tp2 - a_entry_mid))
    if a_tp1 <= a_entry_mid + 1.05 * a_risk and not macro_compressed_a:
        a_tp1 = min(a_tp2 - 0.25 * a_risk, a_entry_mid + 1.35 * a_risk)

    b_walls_15 = (ob_walls or {}).get("significant_bid_walls") or ([deriv["largest_bid_wall"]] if deriv.get("largest_bid_wall") else [])
    a_walls_15 = (ob_walls or {}).get("significant_ask_walls") or ([deriv["largest_ask_wall"]] if deriv.get("largest_ask_wall") else [])
    wall_adj_a = adjust_levels_for_orderbook_walls("LONG", a_entry_mid, a_sl, a_tp1, a_tp2, atr15, tick_size, b_walls_15, a_walls_15)
    a_sl = wall_adj_a["sl"]
    a_tp1 = wall_adj_a["tp1"]
    a_liq_collision = any(abs(a_sl - float(lp["price"])) <= 0.12 * atr15 for lp in long_liq_pools)
    if wall_adj_a["sl_wall_guarded"] and not a_liq_collision:
        a_sl_protected = True
        a_sl_guard = wall_adj_a["wall_note"]
    elif wall_adj_a["tp1_front_ran"] and wall_adj_a["wall_note"]:
        a_sl_guard = f"{a_sl_guard} • {wall_adj_a['wall_note']}"

    # v6.0 Tick-Round FIRST so coarse-tick altcoins validate R:R on exact executable tick prices!
    a_entry_r = _round_tick(a_entry_mid)
    a_sl_r = _round_tick(a_sl)
    if a_sl_r >= a_entry_r:
        a_sl_r = _round_tick(a_entry_r - eff_tick)
    a_tp1_r = _round_tick(a_tp1)
    a_tp2_r = _round_tick(a_tp2)
    a_risk = max(a_entry_r - a_sl_r, eff_tick)
    a_rr = round((a_tp2_r - a_entry_r) / max(a_risk, 1e-12), 2)
    a_valid = a_rr >= config.MIN_RR_RATIO
    a_dist_atr = abs(price - a_entry_r) / max(atr15, 1e-12)
    a_is_dom = long_pts >= short_pts + 6 and long_pts >= 50
    a_exec_label = (
        "ENTER NOW (IN ZONE)"
        if (a_valid and a_dist_atr <= 0.45 and a_is_dom)
        else ("ARMED LIMIT" if (a_valid and long_pts >= short_pts) else ("COUNTER-TREND LIMIT" if a_valid else f"REJECTED (R:R {a_rr:.2f} < 1:2.0)"))
    )
    a_be_px = _round_tick(max(a_entry_r, a_entry_r * 1.0008))

    play_a = {
        "id": "PLAY_A",
        "title": f"Play A — {tf_lbl} Long Setup",
        "timeframe": tf_code,
        "side": "LONG",
        "valid": a_valid,
        "status": a_exec_label,
        "trigger": a_trigger,
        "entry_zone": [_round_tick(a_entry_low), _round_tick(a_entry_high)],
        "entry_price": a_entry_r,
        "entry_ladder": {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": a_entry_r,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": a_entry_r,
        },
        "stop_loss": a_sl_r,
        "tp1": a_tp1_r,
        "tp2": a_tp2_r,
        "rr_ratio": a_rr,
        "max_leverage": rec_lev,
        "invalidation": f"Mark price {tf_lbl} close below {a_sl_r}",
        "liquidity": {
            "short_liq_above": (
                {
                    "price": _round_tick(nearest_short_liq["price"]),
                    "label": nearest_short_liq["label"],
                    "distance_pct": nearest_short_liq["distance_pct"],
                    "heat": nearest_short_liq["heat"],
                }
                if nearest_short_liq
                else None
            ),
            "long_liq_below": (
                {
                    "price": _round_tick(nearest_long_liq["price"]),
                    "label": nearest_long_liq["label"],
                    "distance_pct": nearest_long_liq["distance_pct"],
                    "heat": nearest_long_liq["heat"],
                }
                if nearest_long_liq
                else None
            ),
            "target_magnet": a_target_magnet_lbl,
            "sl_protected": a_sl_protected,
            "sl_guard": a_sl_guard,
            "liquidity_draw": liq_15m["liquidity_draw"],
        },
        "management": {
            "entry_plan": f"Place Maker Limit BUY @ {a_entry_r} ({_round_tick(a_entry_low)}–{_round_tick(a_entry_high)})",
            "be_lock_price": a_be_px,
            "be_trigger_price": a_tp1_r,
            "tp1_plan": f"Take 50% at {a_tp1_r} (Short Liq) & move SL → {a_be_px} (BE)",
            "trail_trigger_price": _round_tick(a_entry_r + 1.45 * a_risk),
            "tp2_plan": f"Trail 50% runner into {a_tp2_r} ({a_target_magnet_lbl})",
            "time_stop_label": "Max 16×1H bars (16h) if flat" if is_1h_mode else "Max 20×15m bars (5h) if flat",
            "early_abort": f"Abort on {tf_lbl} Bear CHoCH or >2.5% OI long flush",
        },
    }

    # --- Play B (Short Setup) ---
    # v6.0: Strictly filter SHORT bounce zones so top >= price (never place a passive Limit SELL below live market price!)
    bear_fvgs_above = [
        f for f in fvgs_15m
        if f["direction"] == "BEAR" and f["top"] >= price and abs(f["mid"] - price) <= 1.75 * atr15
    ]
    bear_obs_above = [
        b for b in obs_15m
        if b["direction"] == "BEAR" and b["top"] >= price and abs(b["mid"] - price) <= 1.80 * atr15
    ]
    res_15m = [z for z in zones_15m if z["top"] >= price and abs(z["mid"] - price) <= 1.75 * atr15]
    bear_trend_pocket_ok = s15.get("trend") == "DOWNTREND" or s1h.get("trend") == "DOWNTREND"

    if bear_obs_above and (not bear_fvgs_above or abs(bear_obs_above[0]["mid"] - price) <= abs(bear_fvgs_above[-1]["mid"] - price)):
        anchor_b = bear_obs_above[0]
        b_entry_low = max(anchor_b["bottom"], price)
        b_entry_high = anchor_b["top"]
        b_trigger = f"{tf_lbl} retest of {anchor_b['label']} ({_round_tick(b_entry_low)}–{_round_tick(b_entry_high)}) + rejection"
    elif bear_fvgs_above:
        anchor_b = bear_fvgs_above[-1]
        b_entry_low = max(anchor_b["bottom"], price)
        b_entry_high = anchor_b["top"]
        b_trigger = f"{tf_lbl} retest of Bear FVG ({_round_tick(b_entry_low)}–{_round_tick(b_entry_high)}) + rejection wick"
    elif res_15m:
        anchor_b = sorted(res_15m, key=lambda z: abs(z["mid"] - price))[0]
        b_entry_low = max(anchor_b["bottom"], price)
        b_entry_high = anchor_b["top"]
        b_trigger = f"Liquidity sweep & {tf_lbl} close back below {_round_tick(anchor_b['top'])}"
    elif macro_ceil and float(macro_ceil["top"]) >= price and abs(float(macro_ceil["mid"]) - price) <= 1.85 * atr15:
        b_entry_low = max(macro_ceil["bottom"], price)
        b_entry_high = macro_ceil["top"]
        b_trigger = f"Rejection at {macro_ceil['timeframe']} Ceiling ({_round_tick(b_entry_low)}) + {tf_lbl} CHoCH ↓"
    elif bear_trend_pocket_ok:
        dyn_res = max(price + 0.15 * atr15, min(price + 1.15 * atr15, 0.55 * ma7_15 + 0.45 * max(ma25_15, vwap_15_val)))
        b_entry_low = max(price + eff_tick, dyn_res - 0.18 * atr15)
        b_entry_high = dyn_res + 0.22 * atr15
        b_trigger = f"{tf_lbl} EMA/VWAP trend-bounce pocket ({_round_tick(b_entry_low)}–{_round_tick(b_entry_high)}) + rejection"
    else:
        b_entry_low = price + 0.30 * atr15
        b_entry_high = price + 0.75 * atr15
        b_trigger = f"{tf_lbl} lower-high rejection below {_round_tick(b_entry_high)} + BOS ↓"

    b_entry_low = min(b_entry_high, max(b_entry_low, price + eff_tick)) if price > 0 else b_entry_low
    b_entry_high = max(b_entry_low, b_entry_high)
    if price < b_entry_low and (b_entry_high - b_entry_low) > eff_tick:
        b_entry_mid = max(price + 0.20 * atr15, 0.50 * b_entry_low + 0.50 * b_entry_high)
        b_entry_mid = max(b_entry_low, min(b_entry_high, b_entry_mid))
    else:
        b_entry_mid = (max(price + eff_tick, b_entry_low) + b_entry_high) / 2.0
    if price > 0:
        b_entry_mid = max(b_entry_mid, price + eff_tick)
    b_atr_ratio = atr15 / max(b_entry_mid, 1e-12)
    b_atr_floor_pct = (
        max(0.0045, min(0.0068, b_atr_ratio * 1.15))
        if b_atr_ratio < 0.0035
        else max(0.0078, min(0.0095, b_atr_ratio * 1.25))
    )
    min_b_stop = max(1.15 * atr15, b_entry_mid * b_atr_floor_pct)
    max_b_stop = max(2.05 * atr15, b_entry_mid * 0.0185)
    raw_b_sl = b_entry_high + 0.45 * atr15
    b_sl = max(b_entry_mid + min_b_stop, min(raw_b_sl, b_entry_mid + max_b_stop))

    b_sl_protected = False
    b_sl_guard = "Structural 15m ATR Invalidation Guard"
    # v3.9: Wire Whale Top Reversal wick invalidation_px directly into Play B stop_loss so SL never sits inside UTAD wick!
    if wr_sig == "TOP_REVERSAL" and wr_score >= 62 and whale_rev_intel.get("invalidation_px"):
        wr_inv_b = float(whale_rev_intel["invalidation_px"])
        if wr_inv_b > b_entry_mid and (wr_inv_b - b_entry_mid) <= max(2.25 * atr15, b_entry_mid * 0.020):
            b_sl = max(b_sl, wr_inv_b)
            b_sl_protected = True
            b_sl_guard = f"Protected above {whale_rev_intel.get('badge', 'Whale UTAD')} Wick ({_round_tick(wr_inv_b)})"
    for sp in short_liq_pools:
        sp_high = float(sp["band_high"])
        if sp_high < b_entry_high:
            continue
        if b_sl > sp_high + 0.08 * atr15:
            b_sl_protected = True
            b_sl_guard = f"Protected clear of {sp['leverage_tag']} Short Liq ({_round_tick(sp['price'])})"
            continue
        if b_entry_high <= sp_high <= (b_sl + 0.35 * atr15):
            cand_b_sl = sp_high + 0.14 * atr15
            if (cand_b_sl - b_entry_mid) <= max_b_stop:
                if not (macro_floor and macro_floor["top"] < b_entry_mid and (b_entry_mid - macro_floor["top"]) < 2.0 * (cand_b_sl - b_entry_mid)):
                    b_sl = max(b_sl, cand_b_sl)
                    b_sl_protected = True
                    b_sl_guard = f"Protected above {sp['leverage_tag']} Short Liq ({_round_tick(sp['price'])})"
    if any(abs(b_sl - float(sp["price"])) <= 0.12 * atr15 for sp in short_liq_pools):
        b_sl_protected = False
        b_sl_guard = "Caution: Deeper Short Liq Pool near SL"

    b_risk = max(b_sl - b_entry_mid, tick_size)

    sup_below = sorted(
        [z for z in zones_15m if z["mid"] < b_entry_mid - 0.9 * b_risk],
        key=lambda z: z["mid"],
        reverse=True,
    )
    b_tp1 = sup_below[0]["top"] if sup_below else (b_entry_mid - 1.5 * b_risk)
    if b_tp1 >= b_entry_mid - 1.05 * b_risk:
        b_tp1 = b_entry_mid - 1.45 * b_risk

    has_bear_15m_trigger = s15.get("trend") == "DOWNTREND" or any(
        sw.get("direction") == "SHORT" for sw in sweeps[-2:]
    )
    lower_macro_floors = sorted(
        [
            z
            for z in macro.get("projected_zones", [])
            if max(0.0, b_entry_mid - 5.5 * b_risk) <= z.get("top", 0) < (b_entry_mid - 2.0 * b_risk)
        ],
        key=lambda z: z["top"],
        reverse=True,
    )

    b_target_magnet_lbl = "2.5R Structural Extension"
    macro_compressed_b = False
    eff_floor_b = macro_floor if (macro_floor and macro_floor["top"] < b_entry_mid) else None
    if (
        eff_floor_b is None
        and active_inside_z
        and 0 < float(active_inside_z.get("bottom", 0)) < b_entry_mid
        and (b_entry_mid - float(active_inside_z["bottom"])) < 1.95 * b_risk
        and macro["bias_1d"] != "BEARISH"
        and macro["trend_4h"] != "DOWNTREND"
        and int(active_inside_z.get("touches", 2) or 2) >= 2
    ):
        eff_floor_b = {**active_inside_z, "top": float(active_inside_z["bottom"])}

    if eff_floor_b and eff_floor_b["top"] < b_entry_mid:
        if eff_floor_b["top"] <= b_entry_mid - 2.0 * b_risk:
            b_tp2 = eff_floor_b["top"]
            b_target_magnet_lbl = f"{eff_floor_b['timeframe']} Floor ({_round_tick(b_tp2)})"
        elif (
            eff_floor_b["top"] <= b_entry_mid - 1.15 * b_risk
            and lower_macro_floors
            and has_bear_15m_trigger
            and (macro["bias_1d"] == "BEARISH" or macro["trend_4h"] == "DOWNTREND" or short_pts >= 64)
        ):
            b_tp1 = eff_floor_b["top"]
            b_tp2 = lower_macro_floors[0]["top"]
            b_target_magnet_lbl = f"{lower_macro_floors[0]['timeframe']} Liquidity Shelf"
        elif (
            eff_floor_b["top"] <= b_entry_mid - 1.2 * b_risk
            and has_bear_15m_trigger
            and macro["bias_1d"] == "BEARISH"
            and macro["trend_4h"] == "DOWNTREND"
            and eff_floor_b.get("touches", 2) <= 1
        ):
            b_tp1 = eff_floor_b["top"]
            b_tp2 = b_entry_mid - 2.45 * b_risk
            b_target_magnet_lbl = "HTF Breakdown Long-Liq Extension"
        else:
            b_tp2 = eff_floor_b["top"]
            macro_compressed_b = True
            b_target_magnet_lbl = f"Capped by {eff_floor_b['timeframe']} Support"
        b_tp1 = max(b_tp1, b_entry_mid - 0.58 * max(eff_tick, b_entry_mid - b_tp2))
    elif len(sup_below) >= 2 and sup_below[1]["mid"] <= b_entry_mid - 2.0 * b_risk:
        b_tp2 = sup_below[1]["mid"]
        b_target_magnet_lbl = "15m Support Cluster"
    else:
        b_tp2 = b_entry_mid - 2.5 * b_risk

    if not macro_compressed_b and long_liq_pools:
        tp1_liqs_b = [
            p for p in long_liq_pools
            if (b_entry_mid - 2.05 * b_risk) <= p["price"] <= (b_entry_mid - 1.18 * b_risk)
        ]
        if tp1_liqs_b:
            b_tp1 = tp1_liqs_b[0]["price"]
        flr_cap = macro_floor["top"] if (macro_floor and macro_floor["top"] <= b_entry_mid - 2.05 * b_risk) else max(tick_size, b_entry_mid - 3.8 * b_risk)
        tp2_liqs_b = [
            p for p in long_liq_pools
            if max(flr_cap, b_entry_mid - 3.8 * b_risk) <= p["price"] <= (b_entry_mid - 2.05 * b_risk)
        ]
        if tp2_liqs_b:
            best_mag_b = max(tp2_liqs_b, key=lambda p: p["heat"])
            b_tp2 = best_mag_b["price"]
            b_target_magnet_lbl = f"{best_mag_b['label']} ({_round_tick(b_tp2)})"

    b_tp2 = max(tick_size, max(b_tp2, b_entry_mid - 3.8 * b_risk))
    b_tp1 = max(b_tp1, b_entry_mid - 0.58 * max(tick_size, b_entry_mid - b_tp2))
    if b_tp1 >= b_entry_mid - 1.05 * b_risk and not macro_compressed_b:
        b_tp1 = max(b_tp2 + 0.25 * b_risk, b_entry_mid - 1.35 * b_risk)

    wall_adj_b = adjust_levels_for_orderbook_walls("SHORT", b_entry_mid, b_sl, b_tp1, b_tp2, atr15, tick_size, b_walls_15, a_walls_15)
    b_sl = wall_adj_b["sl"]
    b_tp1 = wall_adj_b["tp1"]
    b_liq_collision = any(abs(b_sl - float(sp["price"])) <= 0.12 * atr15 for sp in short_liq_pools)
    if wall_adj_b["sl_wall_guarded"] and not b_liq_collision:
        b_sl_protected = True
        b_sl_guard = wall_adj_b["wall_note"]
    elif wall_adj_b["tp1_front_ran"] and wall_adj_b["wall_note"]:
        b_sl_guard = f"{b_sl_guard} • {wall_adj_b['wall_note']}"

    b_entry_r = _round_tick(b_entry_mid)
    b_sl_r = _round_tick(b_sl)
    if b_sl_r <= b_entry_r:
        b_sl_r = _round_tick(b_entry_r + eff_tick)
    b_tp1_r = _round_tick(b_tp1)
    b_tp2_r = _round_tick(b_tp2)
    b_risk = max(b_sl_r - b_entry_r, eff_tick)
    b_rr = round((b_entry_r - b_tp2_r) / max(b_risk, 1e-12), 2)
    b_valid = b_rr >= config.MIN_RR_RATIO
    b_dist_atr = abs(price - b_entry_r) / max(atr15, 1e-12)
    b_is_dom = short_pts >= long_pts + 6 and short_pts >= 50
    b_exec_label = (
        "ENTER NOW (IN ZONE)"
        if (b_valid and b_dist_atr <= 0.45 and b_is_dom)
        else ("ARMED LIMIT" if (b_valid and short_pts >= long_pts) else ("COUNTER-TREND LIMIT" if b_valid else f"REJECTED (R:R {b_rr:.2f} < 1:2.0)"))
    )
    b_be_px = _round_tick(min(b_entry_r, b_entry_r * 0.9992))

    play_b = {
        "id": "PLAY_B",
        "title": f"Play B — {tf_lbl} Short Setup",
        "timeframe": tf_code,
        "side": "SHORT",
        "valid": b_valid,
        "status": b_exec_label,
        "trigger": b_trigger,
        "entry_zone": [_round_tick(b_entry_low), _round_tick(b_entry_high)],
        "entry_price": b_entry_r,
        "entry_ladder": {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": b_entry_r,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": b_entry_r,
        },
        "stop_loss": b_sl_r,
        "tp1": b_tp1_r,
        "tp2": b_tp2_r,
        "rr_ratio": b_rr,
        "max_leverage": rec_lev,
        "invalidation": f"Mark price {tf_lbl} close above {b_sl_r}",
        "liquidity": {
            "short_liq_above": (
                {
                    "price": _round_tick(nearest_short_liq["price"]),
                    "label": nearest_short_liq["label"],
                    "distance_pct": nearest_short_liq["distance_pct"],
                    "heat": nearest_short_liq["heat"],
                }
                if nearest_short_liq
                else None
            ),
            "long_liq_below": (
                {
                    "price": _round_tick(nearest_long_liq["price"]),
                    "label": nearest_long_liq["label"],
                    "distance_pct": nearest_long_liq["distance_pct"],
                    "heat": nearest_long_liq["heat"],
                }
                if nearest_long_liq
                else None
            ),
            "target_magnet": b_target_magnet_lbl,
            "sl_protected": b_sl_protected,
            "sl_guard": b_sl_guard,
            "liquidity_draw": liq_15m["liquidity_draw"],
        },
        "management": {
            "entry_plan": f"Place Maker Limit SELL @ {b_entry_r} ({_round_tick(b_entry_low)}–{_round_tick(b_entry_high)})",
            "be_lock_price": b_be_px,
            "be_trigger_price": b_tp1_r,
            "tp1_plan": f"Take 50% at {b_tp1_r} (Long Liq) & move SL → {b_be_px} (BE)",
            "trail_trigger_price": _round_tick(b_entry_r - 1.45 * b_risk),
            "tp2_plan": f"Trail 50% runner into {b_tp2_r} ({b_target_magnet_lbl})",
            "time_stop_label": "Max 16×1H bars (16h) if flat" if is_1h_mode else "Max 20×15m bars (5h) if flat",
            "early_abort": f"Abort on {tf_lbl} Bull CHoCH or short-squeeze cascade",
        },
    }

    # Walk-Forward Bayesian Prediction Calibration for both plays (v6.0: Execution-TF & Blended-RR Matched)
    from backend.signal_predictor import (
        calibrate_setup_prediction,
        classify_setup_archetype,
        walk_forward_backtest,
    )

    candles_15m = tf_exec.get("candles", [])
    candles_15m_closed = (
        candles_15m[:-1]
        if (len(candles_15m) >= 12 and not bool(candles_15m[-1].get("is_closed", True)))
        else candles_15m
    )
    arch_a = classify_setup_archetype(
        side="LONG",
        structure=st15,
        summary=s15,
        funding_rate_pct=fund_8h_v,
        in_macro_zone=bool(macro.get("in_macro_zone")),
        squeeze_phase=sq_phase,
        cycle_phase=cyc_phase,
    )
    arch_b = classify_setup_archetype(
        side="SHORT",
        structure=st15,
        summary=s15,
        funding_rate_pct=fund_8h_v,
        in_macro_zone=bool(macro.get("in_macro_zone")),
        squeeze_phase=sq_phase,
        cycle_phase=cyc_phase,
    )
    wf_horizon = 16 if is_1h_mode else 20
    wf_long = walk_forward_backtest(candles_15m_closed, side="LONG", archetype=arch_a, horizon_bars=wf_horizon, symbol=symbol)
    wf_short = walk_forward_backtest(candles_15m_closed, side="SHORT", archetype=arch_b, horizon_bars=wf_horizon, symbol=symbol)
    rvol15 = float(s15.get("effective_rvol", s15.get("rvol", 1.0)) or 1.0)

    sq_a_adj = (
        (0.10 if not both_down_struct else 0.0)
        if sq_phase in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG", "EXHAUSTED_DOWN_LONG_NEXT")
        else (-0.18 if sq_phase in ("EXHAUSTED_UP_SHORT_NEXT", "FIRING_LONG_SQUEEZE") else 0.0)
    )
    sq_b_adj = (
        (0.10 if not both_up_struct else 0.0)
        if sq_phase in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT", "EXHAUSTED_UP_SHORT_NEXT")
        else (-0.18 if sq_phase in ("EXHAUSTED_DOWN_LONG_NEXT", "FIRING_SHORT_SQUEEZE") else 0.0)
    )
    cyc_a_adj = (
        (0.11 if has_90d_flow_confirm else 0.06) if cyc_phase == "REVERSING_UP_FROM_LOW"
        else (0.10 if cyc_phase == "MULTI_MONTH_BASE_BREAKOUT" else (-0.16 if cyc_phase == "CYCLE_TOP_EXHAUSTION" else 0.0))
    )
    cyc_b_adj = (
        0.12 if cyc_phase == "CYCLE_TOP_EXHAUSTION"
        else (-0.12 if cyc_phase == "REVERSING_UP_FROM_LOW" else 0.0)
    )
    # v4.7 Predictive Leading-Flow Logits: Trapped-OI Pain Fuel, Spot-vs-Perp Whale Accumulation, Smart-Money Positioning, Coil Squeeze & RS vs BTC
    flow_a_adj = (
        (0.08 if trapped_oi_reg == "TRAPPED_SHORTS_UNDERWATER" else (-0.10 if trapped_oi_reg == "TRAPPED_LONGS_UNDERWATER" else 0.0))
        + (0.07 if sp_regime in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT") else (-0.11 if sp_regime == "PERP_FOMO_BULL_TRAP" else 0.0))
        + (0.05 if sm_bias == "WHALES_LONG_VS_CROWD" else 0.0)
        + (0.06 if rs_reg == "ALPHA_LEADER" else (-0.14 if rs_reg == "WEAK_LAGGARD" else 0.0))
        + (0.06 if (s15.get("coil_squeeze") and s1h.get("trend") != "DOWNTREND") else 0.0)
        + float(mex_15.get("logit_long", 0.0) or 0.0)
    )
    flow_b_adj = (
        (0.08 if trapped_oi_reg == "TRAPPED_LONGS_UNDERWATER" else (-0.10 if trapped_oi_reg == "TRAPPED_SHORTS_UNDERWATER" else 0.0))
        + (0.07 if sp_regime in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP") else (-0.11 if sp_regime == "SPOT_ACCUMULATION_BULL" else 0.0))
        + (0.05 if sm_bias == "WHALES_SHORT_VS_CROWD" else 0.0)
        + (0.06 if rs_reg == "WEAK_LAGGARD" else (-0.14 if rs_reg == "ALPHA_LEADER" else 0.0))
        + (0.06 if (s15.get("coil_squeeze") and s1h.get("trend") != "UPTREND") else 0.0)
        + float(mex_15.get("logit_short", 0.0) or 0.0)
    )
    a_liq_logit = (0.14 if liq_15m["liquidity_draw"] == "SHORT_LIQ_MAGNET_UP" else (-0.10 if liq_15m["liquidity_draw"] == "LONG_LIQ_MAGNET_DOWN" else 0.0)) + (0.06 if a_sl_protected else 0.0) + sq_a_adj + cyc_a_adj + flow_a_adj
    b_liq_logit = (0.14 if liq_15m["liquidity_draw"] == "LONG_LIQ_MAGNET_DOWN" else (-0.10 if liq_15m["liquidity_draw"] == "SHORT_LIQ_MAGNET_UP" else 0.0)) + (0.06 if b_sl_protected else 0.0) + sq_b_adj + cyc_b_adj + flow_b_adj

    obi_15_v = (
        float((ob_walls or {}).get("obi", deriv.get("obi", 0.0)) or 0.0)
        if isinstance(ob_walls, dict) or isinstance(deriv, dict)
        else 0.0
    )
    alpha_ctx_base = {
        "adx14": s15.get("adx14"),
        "chop14": s15.get("chop14"),
        "market_regime": s15.get("market_regime") or s15.get("vol_regime", ""),
        "rs_regime": rs_reg,
        "rs_vs_btc_pct": macro.get("rs_vs_btc_pct", 0.0),
        "rs_zscore": macro.get("rs_zscore", 0.0),
        "trapped_oi_regime": trapped_oi_reg,
        "spot_perp_regime": sp_regime,
        "basis_pct": traps.get("basis_pct", 0.0),
        "cross_ex_regime": str(mex_15.get("regime", "NEUTRAL")),
    }
    a_tp1_rr = round((a_tp1_r - a_entry_r) / max(a_risk, 1e-12), 2)
    b_tp1_rr = round((b_entry_r - b_tp1_r) / max(b_risk, 1e-12), 2)

    play_a["prediction"] = calibrate_setup_prediction(
        confluence_score=long_pts,
        counter_score=short_pts,
        rr_ratio=a_rr,
        entry_distance_atr=a_dist_atr,
        atr_pct=atr15_pct,
        rvol=rvol15,
        wf_stats=wf_long,
        trap_codes=trap_codes,
        side="LONG",
        funding_rate_pct=fund_8h_v,
        liquidity_bonus_logit=a_liq_logit * 0.65,
        symbol=symbol,
        timeframe=tf_code,
        archetype=arch_a,
        liquidity_context=play_a["liquidity"],
        obi=obi_15_v,
        squeeze_intel=sq,
        wf_macro_90d=macro.get("wf_90d_long"),
        alpha_context={**alpha_ctx_base, "archetype": arch_a},
        tp1_rr=a_tp1_rr,
    )
    play_b["prediction"] = calibrate_setup_prediction(
        confluence_score=short_pts,
        counter_score=long_pts,
        rr_ratio=b_rr,
        entry_distance_atr=b_dist_atr,
        atr_pct=atr15_pct,
        rvol=rvol15,
        wf_stats=wf_short,
        trap_codes=trap_codes,
        side="SHORT",
        funding_rate_pct=fund_8h_v,
        liquidity_bonus_logit=b_liq_logit * 0.65,
        symbol=symbol,
        timeframe=tf_code,
        archetype=arch_b,
        liquidity_context=play_b["liquidity"],
        obi=obi_15_v,
        squeeze_intel=sq,
        wf_macro_90d=macro.get("wf_90d_short"),
        alpha_context={**alpha_ctx_base, "archetype": arch_b},
        tp1_rr=b_tp1_rr,
    )

    # 6-Point Institutional Pre-Trade Confidence Checklist for Manual Execution
    def _build_checklist(play_obj: Dict[str, Any], wf_st: Dict[str, Any], wf_90: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        is_long_p = play_obj["side"] == "LONG"
        pred_p = play_obj.get("prediction") or {}
        entry_p = float(play_obj["entry_price"])
        sl_p = float(play_obj["stop_loss"])
        tp1_p = float(play_obj["tp1"])
        tp2_p = float(play_obj["tp2"])
        rr_p = float(play_obj["rr_ratio"])
        dist_pct = ((entry_p - price) / max(price, 1e-12)) * 100.0
        abs_dist_pct = abs(dist_pct)
        stop_pct = (abs(entry_p - sl_p) / max(entry_p, 1e-12)) * 100.0

        # 1) Multi-TF Trend & Structure Alignment (1D / 4H / 1H)
        htf_ok = (
            (s1h.get("trend") == "UPTREND" and (macro["trend_4h"] != "DOWNTREND" or cyc_phase in ("REVERSING_UP_FROM_LOW", "MULTI_MONTH_BASE_BREAKOUT")))
            if is_long_p
            else (s1h.get("trend") == "DOWNTREND" and (macro["trend_4h"] != "UPTREND" or cyc_phase == "CYCLE_TOP_EXHAUSTION"))
        )
        htf_detail = f"1H {s1h.get('trend', 'RANGE')} • 4H {macro['trend_4h']} • 1D {macro['bias_1d']}"

        # 2) Non-Overextended & Volatility Coil / BTC Sync
        stretch25 = float(macro.get("stretch_4h_ma25_pct", 0.0) or 0.0)
        not_chasing = (stretch25 < 6.5) if is_long_p else (stretch25 > -6.5)
        btc_sync_str = str(macro.get("btc_sync", "SYNCED"))
        btc_ok = not_chasing and not (is_long_p and btc_sync_str == "IDIOSYNCRATIC DUMP")
        coil_tag = " • Tight Volatility Coil 🔥" if s15.get("coil_squeeze") else ""
        regime_detail = f"{btc_sync_str} • 4H Stretch {stretch25:+.1f}%{coil_tag}"

        # 3) Structural Anchor (OB / FVG / S-R / Sweep / EMA-VWAP Pocket — Not Mid-Air)
        trig_txt = str(play_obj.get("trigger", ""))
        has_struct_anchor = any(
            k in trig_txt for k in ("OB", "Breaker", "FVG", "shelf", "Floor", "Ceiling", "Sweep", "liquidity", "EMA/VWAP")
        )
        struct_detail = trig_txt[:58] + ("…" if len(trig_txt) > 58 else "")

        # 4) Capital, Funding & Squeeze Safety (8h-normalized so 1h/4h funding rockets are caught!)
        oi_24 = float(deriv.get("oi_delta_24h_pct", 0.0) or 0.0)
        if is_long_p:
            flow_safe = fund_8h_v < 0.075 and "FUNDING_WHIPSAW" not in trap_codes and sq_phase not in ("FIRING_LONG_SQUEEZE", "EXHAUSTED_UP_SHORT_NEXT")
            flow_detail = f"Fund {funding_rate_pct:+.3f}% • 24h OI {oi_24:+.1f}% • Taker {taker_ratio:.2f}"
        else:
            flow_safe = (
                fund_8h_v > -0.055
                and not (oi_24 >= 80.0 and price >= (vwap15 or price))
                and "FUNDING_WHIPSAW" not in trap_codes
                and sq_phase not in ("FIRING_SHORT_SQUEEZE", "EXHAUSTED_DOWN_LONG_NEXT")
            )
            flow_detail = (
                f"DANGER: Neg Funding {funding_rate_pct:+.3f}% / OI {oi_24:+.0f}% Squeeze Fuel!"
                if not flow_safe
                else f"Fund {funding_rate_pct:+.3f}% • 24h OI {oi_24:+.1f}% • Taker {taker_ratio:.2f}"
            )

        # 5) Noise-Safe Stop & R:R >= 1:2.0 (volatility-scaled stop floor so low-ATR Majors aren't penalized)
        min_safe_stop_pct = max(0.38, min(0.62, atr15_pct * 0.90))
        risk_ok = bool(play_obj.get("valid")) and rr_p >= 2.0 and stop_pct >= min_safe_stop_pct
        risk_detail = f"SL {stop_pct:.2f}% away • R:R 1:{rr_p:.2f}" + (" • Pool-Guarded" if play_obj["liquidity"]["sl_protected"] else "")

        # 6) Historical Walk-Forward & Calibrated Win Edge
        from backend.online_learner import get_online_learner

        ml_promoted = get_online_learner().promoted_linear
        wf_pf_v = float(wf_st.get("profit_factor", 1.0) or 1.0)
        wf_n_v = int(wf_st.get("sample_trades", 0) or 0)
        wf90_pf_v = float((wf_90 or {}).get("profit_factor", 1.0) or 1.0)
        win_p = float(pred_p.get("win_prob_pct", 50.0))
        ml_cal_p = pred_p.get("ml_calibration") or {}
        ml_cent = float(ml_cal_p.get("ml_centered_prob_pct", win_p))
        ml_edge_b = float(ml_cal_p.get("ml_edge_vs_base_pct", 0.0))
        edge_ok = (
            win_p >= 62.0
            and (not ml_promoted or (ml_cent >= 50.0 and ml_edge_b > -11.0))
            and not (wf_n_v >= 6 and wf_pf_v < 1.00)
            and not (wf_n_v >= 3 and wf_pf_v < 0.92)
            and not (wf90_pf_v < 0.88 and wf_pf_v < 1.05)
        )
        edge_detail = f"Win Prob {win_p:.1f}% • 15m PF {wf_pf_v:.2f} • 90D PF {wf90_pf_v:.2f}"

        checks = [
            {"id": "htf", "label": "1H / 4H Structure Aligned", "ok": bool(htf_ok), "detail": htf_detail},
            {"id": "regime", "label": "Market Sync & No Overextension", "ok": bool(btc_ok), "detail": regime_detail},
            {"id": "structure", "label": "Anchored at Real OB / FVG / S-R", "ok": bool(has_struct_anchor), "detail": struct_detail},
            {"id": "flow", "label": "Funding & OI Squeeze-Safe", "ok": bool(flow_safe), "detail": flow_detail},
            {"id": "risk", "label": "Noise-Safe Stop & R:R ≥ 1:2.0", "ok": bool(risk_ok), "detail": risk_detail},
            {"id": "edge", "label": "Backtest & AI Edge Confirmed", "ok": bool(edge_ok), "detail": edge_detail},
        ]
        passed_cnt = sum(1 for c in checks if c["ok"])
        side_pts = long_pts if is_long_p else short_pts
        opp_pts = short_pts if is_long_p else long_pts
        opposing_dominates = opp_pts >= side_pts + 6
        is_dom_side = side_pts >= opp_pts + 6 and side_pts >= 50
        hard_blocked = (not flow_safe) or (not risk_ok) or opposing_dominates

        if passed_cnt == 6 and not hard_blocked and is_dom_side:
            tier = "SNIPER_READY"
            badge = "🟢 6/6 SNIPER CONFIDENCE"
        elif passed_cnt >= 5 and not hard_blocked and is_dom_side:
            tier = "HIGH_CONFIDENCE"
            badge = f"🟢 {passed_cnt}/6 HIGH CONFIDENCE"
        elif passed_cnt >= 4 and not hard_blocked:
            tier = "PATIENCE_LIMIT"
            badge = f"🟡 {passed_cnt}/6 LIMIT ORDER ONLY"
        else:
            tier = "WAIT"
            badge = (
                "🔴 COUNTER-TREND — OPPOSING BIAS"
                if opposing_dominates
                else f"🔴 {passed_cnt}/6 WAIT — DO NOT FORCE"
            )

        first_blocker = (
            {"label": "Opposing Confluence Dominates", "detail": f"{opp_pts} vs {side_pts} pts"}
            if opposing_dominates
            else next((c for c in checks if not c["ok"]), None)
        )
        side_verb = "Limit BUY" if is_long_p else "Limit SELL"
        if tier in ("SNIPER_READY", "HIGH_CONFIDENCE"):
            if abs_dist_pct <= 0.30:
                guidance = f"READY NOW: Place {side_verb} @ {entry_p} (in zone), Mark SL @ {sl_p}, TP1 (50%) @ {tp1_p}, TP2 @ {tp2_p}."
            else:
                guidance = f"DO NOT CHASE MARKET: Place resting {side_verb} @ {entry_p} ({abs_dist_pct:.2f}% away) and wait for pullback."
        elif tier == "PATIENCE_LIMIT":
            guidance = f"PATIENCE: Only take via resting {side_verb} @ {entry_p} ({abs_dist_pct:.2f}% away) if price holds; Watch: {first_blocker['label'] if first_blocker else 'flow'}."
        else:
            guidance = f"STAND ASIDE: Skip manual entry right now — Blocker: {first_blocker['label'] + ' (' + first_blocker['detail'] + ')' if first_blocker else 'Low confluence'}."

        return {
            "passed": passed_cnt,
            "total": 6,
            "score_pct": int(round(passed_cnt / 6.0 * 100)),
            "tier": tier,
            "badge": badge,
            "distance_to_entry_pct": round(dist_pct, 2),
            "abs_distance_pct": round(abs_dist_pct, 2),
            "stop_distance_pct": round(stop_pct, 2),
            "coil_squeeze": bool(s15.get("coil_squeeze", False)),
            "guidance": guidance,
            "checks": checks,
        }

    play_a["checklist"] = _build_checklist(play_a, wf_long, macro.get("wf_90d_long"))
    play_b["checklist"] = _build_checklist(play_b, wf_short, macro.get("wf_90d_short"))
    if play_a["status"] == "ENTER NOW (IN ZONE)" and play_a["checklist"]["tier"] == "WAIT":
        play_a["status"] = "ARMED LIMIT" if play_a["valid"] else play_a["status"]
    if play_b["status"] == "ENTER NOW (IN ZONE)" and play_b["checklist"]["tier"] == "WAIT":
        play_b["status"] = "ARMED LIMIT" if play_b["valid"] else play_b["status"]

    # Final Verdict Resolution (v6.0 Unified with Checklist & Never Flips Backward Against Dominant Confluence!)
    dominant_score = max(long_pts, short_pts)
    spread = abs(long_pts - short_pts)

    if "FUNDING_WHIPSAW" in trap_codes:
        verdict = "HIGH-RISK SQUEEZE"
    elif "SQUEEZE_ALERT" in trap_codes and fund_8h_v <= -0.10 and play_a["valid"] and long_pts >= short_pts:
        verdict = "SQUEEZE LONG"
    elif dominant_score < 50 or spread < 6:
        verdict = "WAIT / NO-TRADE"
    elif long_pts >= short_pts:
        if play_a["valid"]:
            if play_a["checklist"]["tier"] == "WAIT":
                verdict = "LONG BIAS" if play_a["checklist"]["passed"] >= 3 else "WAIT / NO-TRADE"
            else:
                verdict = "EXECUTE LONG" if a_dist_atr <= 0.45 else "LONG BIAS"
        else:
            verdict = "WAIT (AT HTF RESISTANCE)" if macro_compressed_a else "WAIT / NO-TRADE"
    else:
        if play_b["valid"]:
            if play_b["checklist"]["tier"] == "WAIT":
                verdict = "SHORT BIAS" if play_b["checklist"]["passed"] >= 3 else "WAIT / NO-TRADE"
            else:
                verdict = "EXECUTE SHORT" if b_dist_atr <= 0.45 else "SHORT BIAS"
        else:
            verdict = "WAIT (AT HTF SUPPORT)" if macro_compressed_b else "WAIT / NO-TRADE"

    maj_short = liq_15m.get("major_short_magnet") or nearest_short_liq
    maj_long = liq_15m.get("major_long_magnet") or nearest_long_liq
    liquidity_overview = {
        "liquidity_draw": liq_15m["liquidity_draw"],
        "draw_summary": liq_15m["draw_summary"],
        "htf_1h_draw": liq_1h["liquidity_draw"],
        "short_liq_magnet": (
            {
                "price": _round_tick(maj_short["price"]),
                "label": maj_short["label"],
                "distance_pct": maj_short["distance_pct"],
                "heat": maj_short["heat"],
            }
            if maj_short
            else None
        ),
        "long_liq_magnet": (
            {
                "price": _round_tick(maj_long["price"]),
                "label": maj_long["label"],
                "distance_pct": maj_long["distance_pct"],
                "heat": maj_long["heat"],
            }
            if maj_long
            else None
        ),
    }

    return {
        "symbol": symbol,
        "timeframe": tf_code,
        "primary_tf": tf_code,
        "confluence_score": dominant_score,
        "long_score": long_pts,
        "short_score": short_pts,
        "verdict": verdict,
        "recommended_max_leverage": rec_lev,
        "rationale": reasons[:5] if reasons else ["Neutral multi-timeframe consolidation; wait for zone sweep"],
        "liquidity_overview": liquidity_overview,
        "squeeze_intel": sq,
        "cycle_90d": cyc90,
        "institutional_intel": {
            "oi_quadrant": oi_quad,
            "spot_perp_regime": sp_regime,
            "spot_perp_label": sp_label,
            "spot_buy_pct_1h": deriv.get("spot_buy_pct_1h"),
            "perp_buy_pct_1h": deriv.get("perp_buy_pct_1h"),
            "smart_money_bias": sm_bias,
            "whale_long_pct": deriv.get("whale_long_pct"),
            "crowd_long_pct": deriv.get("crowd_long_pct"),
            "pdh_pdl": pdh_kz,
            "weekly_levels": wk_kz,
            "vwap_zscore": vwap_z,
            "vwap_band_regime": vwap_reg,
            "funding_vel_1h_pct": round(float(funding_vel_1h_pct or 0.0), 4),
            "rs_vs_btc_pct": macro.get("rs_vs_btc_pct", 0.0),
            "rs_zscore": rs_z,
            "rs_regime": rs_reg,
            "trapped_oi_regime": trapped_oi_reg,
            "trapped_oi_price": _round_tick(float(trapped_oi_px)) if trapped_oi_px else None,
            "trapped_oi_label": trapped_oi_lbl,
            "oi_washout_regime": oi_washout_reg,
            "whale_reversal": whale_rev_intel,
            "adx14": adx_15,
            "chop14": chop_15,
            "vol_regime": vol_reg_15,
            "avwap": _round_tick(float(s15["avwap"])) if s15.get("avwap") else None,
        },
        "play_a": play_a,
        "play_b": play_b,
    }
