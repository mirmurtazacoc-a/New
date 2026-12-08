"""
Market-Wide Next-Long & Next-Short Ignition Radar Engine (backend/mover_radar.py)

Specifically engineered to catch BOTH:
1. Early Stealth Breakouts (`TAG/USDT`-style $1.5M+ vol ignitions with neutral funding)
2. Multi-Wave Momentum Leaders & Bull-Flag Continuations (`IDOL/USDT`-style +15% to +80% 24h
   high-volume runners launching their next 5m/15m breakout leg after a healthy flag pullback).
3. Real-Time Live Ignition Alerts (`mover_alert` WebSocket push -> Toast + Audio + 45m History Tape)
   so you are notified the instant any coin starts going LONG or SHORT, even while viewing another tab.
"""
from __future__ import annotations

import asyncio
from collections import deque
import logging
import math
import time
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.analyzer import compute_atr, compute_rsi
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.online_learner import get_online_learner
from backend.scalp_engine import compute_ema

logger = logging.getLogger("perppulse.movers")


def evaluate_directional_mover(
    st: Dict[str, Any],
    micro: Optional[Dict[str, Any]] = None,
    min_vol_usdt: float = 1_500_000.0,
) -> Dict[str, Any]:
    """
    Score any USDT perpetual for imminent / active LONG breakout, bull-flag continuation, or SHORT breakdown.
    Fuses Tier-1 whole-market telemetry with 5m kline impulse & taker order-flow metrics (`micro`).
    """
    neutral = {
        "direction": "NEUTRAL",
        "stage": "NONE",
        "setup_type": "NONE",
        "badge": "NEUTRAL",
        "score": 0,
        "readiness_pct": 0,
        "reason": "No directional ignition",
        "playbook": "",
    }

    vol24 = float(st.get("quote_volume_24h", 0.0) or 0.0)
    px = float(st.get("last_price", 0.0) or 0.0)
    if px <= 0 or ("quote_volume_24h" in st and vol24 < min_vol_usdt):
        return neutral

    hi24 = float(st.get("high_24h", 0.0) or 0.0)
    lo24 = float(st.get("low_24h", 0.0) or 0.0)
    vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)

    ring_1m = float(st.get("change_1m_pct", 0.0) or 0.0)
    ring_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
    ring_15m = float(st.get("change_15m_pct", 0.0) or 0.0)
    chg24h = float(st.get("change_24h_pct", 0.0) or 0.0)
    vol_pace = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
    fund = float(st.get("funding_rate_pct", 0.0) or 0.0)
    oi_d1h = float(st.get("oi_delta_1h_pct", 0.0) or 0.0)
    s_liq = float(st.get("short_liq_15m_usd", 0.0) or 0.0)
    l_liq = float(st.get("long_liq_15m_usd", 0.0) or 0.0)

    has_range = hi24 > lo24 > 0
    pos24 = ((px - lo24) / (hi24 - lo24) * 100.0) if has_range else 50.0
    off_hi = ((px - hi24) / hi24 * 100.0) if (hi24 > 0) else 0.0
    off_lo = ((px - lo24) / lo24 * 100.0) if (lo24 > 0) else 0.0
    above_vwap = (px >= vwap24) if vwap24 > 0 else (chg24h >= 0)

    mc = micro or {}
    # Fuse ring-buffer velocity with real 5m kline velocity (prevents post-restart cold-start & 1-bar pause blindness!)
    k_5m_cur = float(mc.get("k_chg_5m_cur", 0.0) or 0.0)
    k_5m_impulse = float(mc.get("k_chg_5m_impulse", 0.0) or 0.0)  # Strongest 5m bar in last 2 bars (catches IDOL +2.79%!)
    k_15m = float(mc.get("k_chg_15m", 0.0) or 0.0)

    chg1m = ring_1m
    chg5m_up = max(ring_5m, k_5m_cur, k_5m_impulse if k_5m_cur >= -0.35 else ring_5m)
    chg5m_dn = min(ring_5m, k_5m_cur, k_5m_impulse if k_5m_cur <= 0.35 else ring_5m)
    chg15m = k_15m if abs(k_15m) > abs(ring_15m) else ring_15m

    rvol5 = float(mc.get("rvol_5m", max(vol_pace, float(st.get("rvol_15m", 1.0) or 1.0))) or 1.0)
    taker_buy_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    impulse_buy_pct = float(mc.get("impulse_taker_buy_pct", taker_buy_pct) or taker_buy_pct)
    eff_buy_pct = max(taker_buy_pct, impulse_buy_pct) if chg5m_up > 0.4 else taker_buy_pct
    eff_sell_pct = max(100.0 - taker_buy_pct, 100.0 - float(mc.get("impulse_taker_sell_low_pct", taker_buy_pct))) if chg5m_dn < -0.4 else (100.0 - taker_buy_pct)

    comp_ratio = float(mc.get("compression_ratio", 1.0) or 1.0)
    brk_up_5m = bool(mc.get("breakout_up_12", False))
    brk_dn_5m = bool(mc.get("breakout_down_12", False))
    ema_bull = bool(mc.get("ema_bull_stack", above_vwap and chg15m >= 0))
    ema_bear = bool(mc.get("ema_bear_stack", (not above_vwap) and chg15m <= 0))
    rsi5 = float(mc.get("rsi_5m", st.get("rsi_15m", 50.0)) or 50.0)

    eff_vol_mult = max(vol_pace, rvol5)
    candidates: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. ⚡ IGNITING LONG NOW (Catches BOTH Fresh Gems like TAG & Multi-Wave Leaders like IDOL!)
    # ------------------------------------------------------------------
    # Allow 24h runners up to +85% and bull-flag pullbacks up to -11% off 24h high as long as price holds above VWAP!
    fresh_up_vel = (
        (chg5m_up >= 0.60 and chg15m >= 0.55)
        or (chg1m >= 0.42 and chg5m_up >= 0.45)
        or (chg5m_up >= 1.25 and k_5m_cur >= -0.30)  # Strong 5m breakout candle (+1.25%+, e.g. IDOL +2.79%) holding gains!
        or (brk_up_5m and chg5m_up >= 0.35)
    )
    healthy_long_structure = chg24h < 85.0 and rsi5 < 85.0 and (off_hi >= -11.0 or pos24 >= 55.0)
    buyer_backed = eff_buy_pct >= 51.5 or eff_vol_mult >= 1.40 or s_liq >= 3000.0
    if fresh_up_vel and above_vwap and healthy_long_structure and buyer_backed:
        sc = 65
        sc += min(15, int(chg5m_up * 4.2 + max(0.0, chg1m) * 3.5))
        sc += min(10, int(max(0.0, eff_vol_mult - 1.0) * 4.2))
        sc += 6 if brk_up_5m or pos24 >= 76.0 else (3 if pos24 >= 62.0 else 0)
        sc += 5 if eff_buy_pct >= 54.5 else 0
        sc += 4 if chg24h >= 12.0 and ema_bull else 0  # Momentum leader continuation bonus!
        sc += 4 if fund <= 0.012 else 0
        why = [f"5m {chg5m_up:+.2f}% / 24h {chg24h:+.1f}%"]
        if eff_vol_mult >= 1.30:
            why.append(f"{eff_vol_mult:.1f}x Vol Surge")
        if eff_buy_pct >= 52.0:
            why.append(f"{eff_buy_pct:.0f}% Taker Buyers")
        if brk_up_5m:
            why.append("12-bar Breakout")
        elif chg24h >= 15.0:
            why.append(f"Multi-Wave Runner ({pos24:.0f}% range)")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "IGNITING_NOW",
                "setup_type": "BREAKOUT_IGNITION_LONG",
                "badge": "⚡ IGNITING LONG NOW",
                "score": min(99, sc),
                "readiness_pct": min(98, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Enter LONG on 3m/5m EMA9 hold or flag breakout; buyers & volume expanding upward.",
            }
        )

    # ------------------------------------------------------------------
    # 2. 🔋 COILING / BULL-FLAG FOR LONG (Catches Pre-Breakout Coils & Hot Leader Bull Flags like IDOL!)
    # ------------------------------------------------------------------
    coiling_near_highs = 56.0 <= pos24 <= 96.0 and above_vwap and -1.20 <= chg15m <= 3.20 and chg24h < 78.0
    is_hot_leader_flag = chg24h >= 14.0 and vol24 >= 10_000_000.0 and pos24 >= 65.0 and ema_bull and k_5m_cur >= -0.60
    stealth_accumulation = (
        is_hot_leader_flag
        or (comp_ratio <= 0.80 and (eff_buy_pct >= 51.5 or ema_bull))
        or (eff_buy_pct >= 53.5 and eff_vol_mult >= 1.20 and chg5m_up >= 0.12)
        or (fund <= -0.015 and chg5m_up >= 0.0)
        or (oi_d1h >= 1.0 and chg5m_up >= 0.08 and eff_buy_pct >= 50.8)
    )
    if coiling_near_highs and stealth_accumulation and rsi5 < 78.0:
        sc = 61
        sc += 7 if is_hot_leader_flag else 0
        sc += 7 if comp_ratio <= 0.74 else (4 if comp_ratio <= 0.84 else 0)
        sc += min(9, int(max(0.0, eff_buy_pct - 50.0) * 1.3))
        sc += 5 if pos24 >= 74.0 else 2
        sc += 5 if fund < 0.0 else 0
        sc += min(6, int(max(0.0, eff_vol_mult - 1.0) * 3.2))
        badge_lbl = "🔥 BULL-FLAG → NEXT LONG" if is_hot_leader_flag else "🔋 COILING → NEXT LONG"
        why = [f"24h {chg24h:+.1f}% holding {pos24:.0f}% range > VWAP" if is_hot_leader_flag else f"Holding {pos24:.0f}% of 24h range > VWAP"]
        if comp_ratio <= 0.80:
            why.append(f"Tight Flag ({int(max(5, (1.0 - comp_ratio) * 100))}% coil)")
        if eff_buy_pct >= 51.5:
            why.append(f"{eff_buy_pct:.0f}% Buyers")
        if fund < 0:
            why.append(f"Neg Fund {fund:+.3f}%")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "BULL_FLAG_COIL_LONG" if is_hot_leader_flag else "PRE_BREAKOUT_COIL_LONG",
                "badge": badge_lbl,
                "score": min(95, sc),
                "readiness_pct": min(95, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Accumulate LONG on 5m EMA9/21 bull-flag support before next expansion leg through highs.",
            }
        )

    # ------------------------------------------------------------------
    # 3. 🌱 SWEEP & RECLAIM LONG (Oversold Flush Absorbed by Buyers)
    # ------------------------------------------------------------------
    if (chg24h <= -6.0 or pos24 <= 28.0) and chg5m_up >= 0.55 and chg15m >= 0.35 and (eff_buy_pct >= 52.5 or eff_vol_mult >= 1.45):
        sc = 62 + min(12, int(chg5m_up * 4.5)) + (6 if eff_buy_pct >= 55.0 else 0) + (5 if fund <= -0.01 else 0)
        candidates.append(
            {
                "direction": "LONG",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "SWEEP_RECLAIM_LONG",
                "badge": "🌱 RECLAIM → GOING LONG",
                "score": min(93, sc),
                "readiness_pct": min(92, sc),
                "reason": f"Lows swept ({off_lo:+.1f}% bounce) • 5m {chg5m_up:+.2f}% reclaim • {eff_buy_pct:.0f}% Buyers",
                "playbook": "Buy higher-low reclaim; trapped late shorts fuel mean-reversion back to VWAP.",
            }
        )

    # ------------------------------------------------------------------
    # 3B. 📈 TREND PULLBACK CONTINUATION LONG (Healthy Uptrend Dip Bounce in 28%-68% Range)
    # ------------------------------------------------------------------
    in_healthy_uptrend_dip = (
        2.2 <= chg24h <= 34.0
        and 28.0 <= pos24 <= 68.0
        and -7.5 <= off_hi <= -1.0
        and 36.0 <= rsi5 <= 65.0
    )
    dip_buyers_stepping_in = (
        chg5m_up >= 0.22
        and chg15m >= -0.60
        and (eff_buy_pct >= 51.2 or ema_bull or above_vwap)
        and fund < 0.06
    )
    if in_healthy_uptrend_dip and dip_buyers_stepping_in:
        sc = 63
        sc += min(9, int(chg5m_up * 5.0))
        sc += 6 if above_vwap else 2
        sc += 5 if ema_bull else 0
        sc += 5 if eff_buy_pct >= 53.0 else 0
        sc += 4 if fund <= 0.0 else 0
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "TREND_PULLBACK_LONG",
                "badge": "📈 TREND DIP → NEXT LONG",
                "score": min(93, sc),
                "readiness_pct": min(92, sc),
                "reason": f"24h +{chg24h:.1f}% trend pullback ({off_hi:.1f}% off high) • 5m {chg5m_up:+.2f}% turn • {eff_buy_pct:.0f}% Buyers",
                "playbook": "Enter LONG on EMA21/VWAP pullback hold with stop below pullback swing low; ride trend resumption.",
            }
        )

    # ------------------------------------------------------------------
    # 4. 🩸 DUMPING SHORT NOW (Fresh High-Velocity Breakdown & Multi-Wave Dumpers)
    # ------------------------------------------------------------------
    fresh_dn_vel = (
        (chg5m_dn <= -0.60 and chg15m <= -0.55)
        or (chg1m <= -0.42 and chg5m_dn <= -0.45)
        or (chg5m_dn <= -1.25 and k_5m_cur <= 0.30)
        or (brk_dn_5m and chg5m_dn <= -0.35)
    )
    not_oversold_dn = (chg24h > -60.0 and rsi5 > 18.0 and (off_lo >= 1.0 or pos24 <= 45.0)) or brk_dn_5m
    seller_backed = eff_sell_pct >= 51.5 or eff_vol_mult >= 1.40 or l_liq >= 3000.0
    if fresh_dn_vel and (not above_vwap or off_hi <= -3.0) and not_oversold_dn and seller_backed:
        sc = 65
        sc += min(15, int(abs(chg5m_dn) * 4.2 + abs(min(0.0, chg1m)) * 3.5))
        sc += min(10, int(max(0.0, eff_vol_mult - 1.0) * 4.2))
        sc += 6 if brk_dn_5m or pos24 <= 24.0 else 0
        sc += 5 if eff_sell_pct >= 54.5 else 0
        sc += 5 if fund >= 0.015 else 0
        why = [f"5m {chg5m_dn:+.2f}% / 24h {chg24h:+.1f}%"]
        if eff_vol_mult >= 1.30:
            why.append(f"{eff_vol_mult:.1f}x Dump Vol")
        if eff_sell_pct >= 52.0:
            why.append(f"{eff_sell_pct:.0f}% Taker Sellers")
        if brk_dn_5m or pos24 <= 20.0:
            why.append("Breaking local support")
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "IGNITING_NOW",
                "setup_type": "BREAKDOWN_IGNITION_SHORT",
                "badge": "🩸 DUMPING SHORT NOW",
                "score": min(99, sc),
                "readiness_pct": min(98, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Enter SHORT on 3m/5m EMA9 bounce; ride forced long liquidations into lower SSL.",
            }
        )

    # ------------------------------------------------------------------
    # 5. ⚠️ COILING FOR SHORT (Heavy Distribution / Bear-Flag Shelf About to Crack)
    # ------------------------------------------------------------------
    coiling_near_lows = 4.0 <= pos24 <= 42.0 and (not above_vwap) and -3.0 <= chg15m <= 0.65 and chg24h > -55.0
    is_bear_flag = chg24h <= -10.0 and vol24 >= 8_000_000.0 and pos24 <= 35.0 and ema_bear and k_5m_cur <= 0.50
    stealth_distribution = (
        is_bear_flag
        or (comp_ratio <= 0.80 and (eff_sell_pct >= 51.5 or ema_bear))
        or (eff_sell_pct >= 54.0 and eff_vol_mult >= 1.20 and chg5m_dn <= -0.12)
        or (fund >= 0.018 and chg5m_dn <= -0.05)
    )
    if coiling_near_lows and stealth_distribution and rsi5 > 23.0:
        sc = 61 + (6 if is_bear_flag else 0)
        sc += 7 if comp_ratio <= 0.74 else (4 if comp_ratio <= 0.84 else 0)
        sc += min(9, int(max(0.0, eff_sell_pct - 50.0) * 1.3))
        sc += 5 if pos24 <= 26.0 else 2
        sc += 6 if fund >= 0.015 else 0
        why = [f"24h {chg24h:+.1f}% bear-flag at {pos24:.0f}% range" if is_bear_flag else f"Pinned at {pos24:.0f}% of 24h range < VWAP"]
        if eff_sell_pct >= 51.5:
            why.append(f"{eff_sell_pct:.0f}% Taker Selling")
        if fund >= 0.015:
            why.append(f"Crowded +{fund:.3f}% Fund")
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "PRE_BREAKDOWN_COIL_SHORT",
                "badge": "⚠️ BEAR-FLAG → NEXT SHORT" if is_bear_flag else "⚠️ WEAK COIL → NEXT SHORT",
                "score": min(94, sc),
                "readiness_pct": min(94, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Prepare SHORT near EMA9/VWAP rejection before local support floor gives way.",
            }
        )

    # ------------------------------------------------------------------
    # 6. 🥀 PUMP REJECTION SHORT (Overextended Run Rolling Over)
    # ------------------------------------------------------------------
    if (chg24h >= 9.0 or (off_hi <= -3.2 and pos24 >= 55.0)) and chg5m_dn <= -0.55 and chg15m <= -0.45 and eff_sell_pct >= 52.5:
        sc = 62 + min(12, int(abs(chg5m_dn) * 4.2)) + (6 if eff_sell_pct >= 55.0 else 0) + (6 if fund >= 0.015 else 0)
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "PUMP_ROLLOVER_SHORT",
                "badge": "🥀 ROLLOVER → GOING SHORT",
                "score": min(94, sc),
                "readiness_pct": min(92, sc),
                "reason": f"+{chg24h:.1f}% pump rejecting ({off_hi:.1f}% off high) • 5m {chg5m_dn:+.2f}% • {eff_sell_pct:.0f}% Sellers",
                "playbook": "Short lower-high bounce below 5m EMA9 with tight stop above local rejection wick.",
            }
        )

    # ------------------------------------------------------------------
    # 6B. 📉 DOWNTREND BOUNCE REJECTION SHORT (Healthy Downtrend Lower-High in 32%-72% Range)
    # ------------------------------------------------------------------
    in_healthy_downtrend_bounce = (
        -34.0 <= chg24h <= -2.2
        and 32.0 <= pos24 <= 72.0
        and 1.0 <= off_lo <= 7.5
        and 35.0 <= rsi5 <= 64.0
    )
    bounce_sellers_stepping_in = (
        chg5m_dn <= -0.22
        and chg15m <= 0.60
        and (eff_sell_pct >= 51.2 or ema_bear or not above_vwap)
        and fund > -0.045
    )
    if in_healthy_downtrend_bounce and bounce_sellers_stepping_in:
        sc = 63
        sc += min(9, int(abs(chg5m_dn) * 5.0))
        sc += 6 if not above_vwap else 2
        sc += 5 if ema_bear else 0
        sc += 5 if eff_sell_pct >= 53.0 else 0
        sc += 4 if fund >= 0.012 else 0
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "TREND_PULLBACK_SHORT",
                "badge": "📉 TREND BOUNCE → SHORT",
                "score": min(93, sc),
                "readiness_pct": min(92, sc),
                "reason": f"24h {chg24h:.1f}% downtrend bounce rejecting • 5m {chg5m_dn:+.2f}% • {eff_sell_pct:.0f}% Sellers",
                "playbook": "Enter SHORT on EMA21/VWAP lower-high rejection with stop above bounce wick; ride continuation down.",
            }
        )

    if not candidates:
        return neutral

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[0]


def evaluate_liquid_major_mover(
    st: Dict[str, Any],
    micro: Optional[Dict[str, Any]] = None,
    min_vol_usdt: float = 30_000_000.0,
) -> Dict[str, Any]:
    """
    Dedicated evaluator for High-Liquidity Institutional Coins (>= $30M 24h vol: ENA, SOL, SUI, XRP, ETH, LINK, etc.).
    Tuned for smoother institutional grinds, mid-range whale reversals (closing the -6%..+2.2% dead zone),
    and clean liquid breakouts without competing against thin $2M micro-caps.
    """
    neutral = {
        "direction": "NEUTRAL",
        "stage": "NONE",
        "setup_type": "NONE",
        "badge": "NEUTRAL",
        "score": 0,
        "readiness_pct": 0,
        "reason": "No liquid major signal",
        "playbook": "",
    }
    vol24 = float(st.get("quote_volume_24h", 0.0) or 0.0)
    px = float(st.get("last_price", 0.0) or 0.0)
    if px <= 0 or vol24 < min_vol_usdt:
        return neutral

    hi24 = float(st.get("high_24h", 0.0) or 0.0)
    lo24 = float(st.get("low_24h", 0.0) or 0.0)
    vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)

    ring_1m = float(st.get("change_1m_pct", 0.0) or 0.0)
    ring_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
    ring_15m = float(st.get("change_15m_pct", 0.0) or 0.0)
    chg24h = float(st.get("change_24h_pct", 0.0) or 0.0)
    vol_pace = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
    fund = float(st.get("funding_rate_pct", 0.0) or 0.0)
    oi_d1h = float(st.get("oi_delta_1h_pct", 0.0) or 0.0)

    has_range = hi24 > lo24 > 0
    pos24 = ((px - lo24) / (hi24 - lo24) * 100.0) if has_range else 50.0
    above_vwap = (px >= vwap24) if vwap24 > 0 else (chg24h >= 0)

    mc = micro or {}
    k_5m_cur = float(mc.get("k_chg_5m_cur", 0.0) or 0.0)
    k_5m_imp = float(mc.get("k_chg_5m_impulse", 0.0) or 0.0)
    k_15m = float(mc.get("k_chg_15m", 0.0) or 0.0)

    chg5m_up = max(ring_5m, k_5m_cur, k_5m_imp if k_5m_cur >= -0.25 else ring_5m)
    chg5m_dn = min(ring_5m, k_5m_cur, k_5m_imp if k_5m_cur <= 0.25 else ring_5m)
    chg15m = k_15m if abs(k_15m) > abs(ring_15m) else ring_15m

    rvol5 = float(mc.get("rvol_5m", max(vol_pace, float(st.get("rvol_15m", 1.0) or 1.0))) or 1.0)
    eff_vol = max(vol_pace, rvol5)
    tb_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    imp_tb = float(mc.get("impulse_taker_buy_pct", tb_pct) or tb_pct)
    imp_ts_low = float(mc.get("impulse_taker_sell_low_pct", tb_pct) or tb_pct)
    eff_buy = max(tb_pct, imp_tb) if chg5m_up > 0.20 else tb_pct
    eff_sell = max(100.0 - tb_pct, 100.0 - imp_ts_low) if chg5m_dn < -0.20 else (100.0 - tb_pct)

    comp_ratio = float(mc.get("compression_ratio", 1.0) or 1.0)
    brk_up = bool(mc.get("breakout_up_12", False))
    brk_dn = bool(mc.get("breakout_down_12", False))
    ema_bull = bool(mc.get("ema_bull_stack", above_vwap and chg15m >= 0))
    ema_bear = bool(mc.get("ema_bear_stack", (not above_vwap) and chg15m <= 0))
    rsi5 = float(mc.get("rsi_5m", st.get("rsi_15m", 50.0)) or 50.0)

    candidates: List[Dict[str, Any]] = []

    # 1. ⚡ LIQUID BREAKOUT LONG
    if (
        ((chg5m_up >= 0.42 and chg15m >= 0.45) or (brk_up and chg5m_up >= 0.25))
        and above_vwap
        and rsi5 < 82.0
        and (eff_buy >= 51.5 or eff_vol >= 1.25)
    ):
        sc = 66 + min(14, int(chg5m_up * 5.0 + max(0.0, chg15m) * 2.5)) + min(8, int(max(0.0, eff_vol - 1.0) * 4.0))
        if brk_up:
            sc += 5
        if eff_buy >= 54.0:
            sc += 4
        if oi_d1h >= 0.8:
            sc += 3
        candidates.append(
            {
                "direction": "LONG",
                "stage": "IGNITING_NOW",
                "setup_type": "LIQUID_BREAKOUT_LONG",
                "badge": "⚡ LIQUID BREAKOUT LONG",
                "score": min(98, sc),
                "readiness_pct": min(98, sc),
                "reason": f"5m {chg5m_up:+.2f}% / 15m {chg15m:+.2f}% • {eff_vol:.1f}x Vol • {eff_buy:.0f}% Buyers",
                "playbook": "Enter LONG on 5m EMA9 retest; institutional flow expanding above VWAP.",
            }
        )

    # 2. 🏛️ WHALE GRIND LONG (Smooth institutional trend without meme spike!)
    if (
        (chg15m >= 0.85 or (chg24h >= 1.8 and chg5m_up >= 0.20 and chg15m >= 0.35))
        and above_vwap
        and ema_bull
        and 42.0 <= rsi5 <= 76.0
        and (eff_buy >= 51.2 or eff_vol >= 1.15)
    ):
        sc = 64 + min(12, int(chg15m * 4.0)) + (5 if eff_buy >= 53.5 else 2) + (4 if oi_d1h >= 0.5 else 0) + (3 if fund <= 0.01 else 0)
        candidates.append(
            {
                "direction": "LONG",
                "stage": "TREND_GRIND",
                "setup_type": "WHALE_GRIND_LONG",
                "badge": "🏛️ WHALE GRIND LONG",
                "score": min(95, sc),
                "readiness_pct": min(94, sc),
                "reason": f"Steady 15m {chg15m:+.2f}% • EMA9>21 > VWAP • {eff_buy:.0f}% Buyers",
                "playbook": "Join institutional uptrend on shallow 5m EMA9/21 pullback; trail stop below higher low.",
            }
        )

    # 3. 🐋 MAJOR BOTTOM / MID-RANGE REVERSAL LONG (Closes the -6%..+2.2% dead zone!)
    if (
        pos24 <= 46.0
        and chg5m_up >= 0.32
        and chg15m >= 0.20
        and (eff_buy >= 51.8 or eff_vol >= 1.30)
        and rsi5 <= 66.0
    ):
        sc = 64 + min(11, int(chg5m_up * 6.0)) + (5 if pos24 <= 30.0 else 2) + (5 if eff_buy >= 54.0 else 0) + (4 if fund <= 0.0 else 0)
        candidates.append(
            {
                "direction": "LONG",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "MAJOR_REVERSAL_LONG",
                "badge": "🐋 MAJOR REVERSAL LONG",
                "score": min(95, sc),
                "readiness_pct": min(93, sc),
                "reason": f"Bottom turn ({pos24:.0f}% range) • 5m {chg5m_up:+.2f}% • {eff_buy:.0f}% Buyers",
                "playbook": "Buy confirmed higher-low reclaim with stop below sweep wick; target VWAP & upper range.",
            }
        )

    # 4. 🔋 LIQUID COIL → NEXT LONG
    if (
        54.0 <= pos24 <= 94.0
        and above_vwap
        and comp_ratio <= 0.84
        and (ema_bull or eff_buy >= 51.5)
        and rsi5 < 74.0
    ):
        sc = 62 + (6 if comp_ratio <= 0.72 else 3) + (5 if eff_buy >= 53.0 else 0) + (4 if fund <= 0.0 else 0)
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "LIQUID_COIL_LONG",
                "badge": "🔋 LIQUID COIL → LONG",
                "score": min(92, sc),
                "readiness_pct": min(92, sc),
                "reason": f"Tight coil ({int(max(5, (1.0 - comp_ratio) * 100))}%) > VWAP • {eff_buy:.0f}% Buyers",
                "playbook": "Watch for 5m range expansion above coil high with volume.",
            }
        )

    # 5. 🩸 LIQUID BREAKDOWN SHORT
    if (
        ((chg5m_dn <= -0.42 and chg15m <= -0.45) or (brk_dn and chg5m_dn <= -0.25))
        and (not above_vwap)
        and rsi5 > 18.0
        and (eff_sell >= 51.5 or eff_vol >= 1.25)
    ):
        sc = 66 + min(14, int(abs(chg5m_dn) * 5.0 + abs(min(0.0, chg15m)) * 2.5)) + min(8, int(max(0.0, eff_vol - 1.0) * 4.0))
        if brk_dn:
            sc += 5
        if eff_sell >= 54.0:
            sc += 4
        if fund >= 0.015:
            sc += 3
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "IGNITING_NOW",
                "setup_type": "LIQUID_BREAKDOWN_SHORT",
                "badge": "🩸 LIQUID BREAKDOWN SHORT",
                "score": min(98, sc),
                "readiness_pct": min(98, sc),
                "reason": f"5m {chg5m_dn:+.2f}% / 15m {chg15m:+.2f}% • {eff_vol:.1f}x Vol • {eff_sell:.0f}% Sellers",
                "playbook": "Enter SHORT on 5m EMA9 bounce; institutional supply pressing below VWAP.",
            }
        )

    # 6. 🏛️ WHALE GRIND SHORT
    if (
        (chg15m <= -0.85 or (chg24h <= -1.8 and chg5m_dn <= -0.20 and chg15m <= -0.35))
        and (not above_vwap)
        and ema_bear
        and 24.0 <= rsi5 <= 58.0
        and (eff_sell >= 51.2 or eff_vol >= 1.15)
    ):
        sc = 64 + min(12, int(abs(chg15m) * 4.0)) + (5 if eff_sell >= 53.5 else 2) + (4 if fund >= 0.012 else 0)
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "TREND_GRIND",
                "setup_type": "WHALE_GRIND_SHORT",
                "badge": "🏛️ WHALE GRIND SHORT",
                "score": min(95, sc),
                "readiness_pct": min(94, sc),
                "reason": f"Steady 15m {chg15m:+.2f}% • EMA9<21 < VWAP • {eff_sell:.0f}% Sellers",
                "playbook": "Short lower-high retest of 5m EMA9/21; ride institutional bleed lower.",
            }
        )

    # 7. 🐋 MAJOR TOP / MID-RANGE REVERSAL SHORT
    if (
        pos24 >= 54.0
        and chg5m_dn <= -0.32
        and chg15m <= -0.20
        and (eff_sell >= 51.8 or eff_vol >= 1.30)
        and rsi5 >= 34.0
    ):
        sc = 64 + min(11, int(abs(chg5m_dn) * 6.0)) + (5 if pos24 >= 70.0 else 2) + (5 if eff_sell >= 54.0 else 0) + (4 if fund >= 0.015 else 0)
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "MAJOR_REVERSAL_SHORT",
                "badge": "🐋 MAJOR REVERSAL SHORT",
                "score": min(95, sc),
                "readiness_pct": min(93, sc),
                "reason": f"Top rejection ({pos24:.0f}% range) • 5m {chg5m_dn:+.2f}% • {eff_sell:.0f}% Sellers",
                "playbook": "Short lower-high bounce below rejection wick; target VWAP & lower liquidity pool.",
            }
        )

    # 8. ⚠️ LIQUID COIL → NEXT SHORT
    if (
        6.0 <= pos24 <= 46.0
        and (not above_vwap)
        and comp_ratio <= 0.84
        and (ema_bear or eff_sell >= 51.5)
        and rsi5 > 26.0
    ):
        sc = 62 + (6 if comp_ratio <= 0.72 else 3) + (5 if eff_sell >= 53.0 else 0) + (4 if fund >= 0.015 else 0)
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "LIQUID_COIL_SHORT",
                "badge": "⚠️ LIQUID COIL → SHORT",
                "score": min(92, sc),
                "readiness_pct": min(92, sc),
                "reason": f"Tight weak coil ({int(max(5, (1.0 - comp_ratio) * 100))}%) < VWAP • {eff_sell:.0f}% Sellers",
                "playbook": "Prepare SHORT near EMA9/VWAP rejection before local support gives way.",
            }
        )

    if not candidates:
        return neutral
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[0]


class MarketDirectionalMoverEngine:
    """
    Continuously scans ALL 522 USDT Perpetuals for Next-Long & Next-Short movers (`TAG` + `IDOL` detector),
    enriches top velocity AND top 24h momentum leaders with live 5m Taker Buy/Sell % & kline impulse metrics,
    emits real-time Toast/Audio `mover_alert` notifications when a coin ignites, and keeps a 45m Ignition Log.
    """

    def __init__(
        self,
        client: BinanceFuturesClient,
        radar: MarketRadar,
        on_update: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> None:
        self.client = client
        self.radar = radar
        self.on_update = on_update
        self.learner = get_online_learner()

        self.micro_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._snap_cache: Tuple[float, float, Dict[str, Any]] = (0.0, 0.0, {})
        self._majors_snap_cache: Tuple[float, float, Dict[str, Any]] = (0.0, 0.0, {})
        self._fetch_sem = asyncio.Semaphore(6)
        self.recent_ignitions: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._alert_cooldowns: Dict[Tuple[str, str], float] = {}
        self._alert_cooldown_sec: float = 600.0  # 10m cooldown per (symbol, direction)
        self.last_deep_scan_ms: int = 0
        self._stop_evt = asyncio.Event()
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._stop_evt.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._deep_micro_loop(), name="mover-ignition-loop")

    async def stop(self) -> None:
        self._stop_evt.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _deep_micro_loop(self) -> None:
        await asyncio.sleep(3.0)
        while not self._stop_evt.is_set():
            try:
                await self.refresh_top_candidates_once(max_fetch=18)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Mover micro loop warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass

    async def refresh_top_candidates_once(self, max_fetch: int = 30) -> Dict[str, Any]:
        """Pre-rank all 522 coins (including 24h momentum leaders like IDOLUSDT!) and fetch 5m order-flow klines."""
        now = time.time()
        scored_pre: List[Tuple[float, str]] = []
        for sym, st in list(self.radar.market_state.items()):
            qvol = float(st.get("quote_volume_24h", 0.0) or 0.0)
            px = float(st.get("last_price", 0.0) or 0.0)
            if qvol < 1_500_000.0 or px <= 0:
                continue
            c1 = abs(float(st.get("change_1m_pct", 0.0) or 0.0))
            c5 = abs(float(st.get("change_5m_pct", 0.0) or 0.0))
            c15 = abs(float(st.get("change_15m_pct", 0.0) or 0.0))
            c24 = abs(float(st.get("change_24h_pct", 0.0) or 0.0))
            vp = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos = ((px - lo24) / (hi24 - lo24)) if hi24 > lo24 > 0 else 0.5
            edge_prox = abs(pos - 0.5) * 1.4
            trend_pullback_bonus = 2.4 if (2.5 <= c24 <= 28.0 and 0.28 <= pos <= 0.72 and c5 >= 0.22) else 0.0
            # Include 24h momentum + mid-range trend-pullback turns so steady majors & mid-caps are deep-scanned!
            heat = c1 * 5.0 + c5 * 3.5 + c15 * 1.6 + c24 * 0.32 + max(0.0, vp - 1.0) * 3.5 + edge_prox + trend_pullback_bonus
            scored_pre.append((heat, sym))

        scored_pre.sort(reverse=True)
        stale_targets = [
            sym
            for _, sym in scored_pre[:84]
            if sym not in self.micro_cache or (now - self.micro_cache[sym][0]) >= 18.0
        ][:max_fetch]

        # Reserved 5m micro-scan slice strictly for Top-50 Highest-Volume Liquid Majors (e.g. ENA, SOL, SUI, XRP, ETH)
        # so thin $2M micro-caps can NEVER crowd them out of 5m kline & taker-flow scanning!
        majors_by_vol = sorted(
            [
                (float(st.get("quote_volume_24h", 0.0) or 0.0), sym)
                for sym, st in self.radar.market_state.items()
                if float(st.get("quote_volume_24h", 0.0) or 0.0) >= 20_000_000.0
                and float(st.get("last_price", 0.0) or 0.0) > 0
            ],
            reverse=True,
        )
        stale_set = set(stale_targets)
        stale_majors = [
            sym
            for _, sym in majors_by_vol[:50]
            if sym not in stale_set and (sym not in self.micro_cache or (now - self.micro_cache[sym][0]) >= 22.0)
        ][:12]
        fetch_batch = stale_targets + stale_majors

        if fetch_batch and not self.client.is_weight_high():
            async def _bounded_fetch(s: str) -> None:
                async with self._fetch_sem:
                    await self._fetch_5m_micro(s)

            await asyncio.gather(*(_bounded_fetch(sym) for sym in fetch_batch), return_exceptions=True)

        self.last_deep_scan_ms = int(time.time() * 1000)
        self._snap_cache = (0.0, 0.0, {})  # Invalidate snapshot cache after fresh micro data
        self._majors_snap_cache = (0.0, 0.0, {})
        snap = self.get_session_snapshot()
        majors_snap = self.get_majors_session_snapshot()
        await self._emit_new_ignition_alerts(snap)
        if self.on_update:
            await self.on_update({"type": "movers_update", "data": snap})
            await self.on_update({"type": "majors_update", "data": majors_snap})
        return snap

    async def _fetch_5m_micro(self, symbol: str) -> None:
        klines = await self.client.get_klines(symbol, "5m", limit=42)
        if len(klines) < 18:
            return
        opens = np.array([float(c["open"]) for c in klines], dtype=float)
        closes = np.array([float(c["close"]) for c in klines], dtype=float)
        highs = np.array([float(c["high"]) for c in klines], dtype=float)
        lows = np.array([float(c["low"]) for c in klines], dtype=float)
        qvols = np.array([float(c.get("quote_volume", 0.0) or 0.0) for c in klines], dtype=float)
        tb_qvols = np.array([float(c.get("taker_buy_quote", 0.0) or 0.0) for c in klines], dtype=float)

        e9 = compute_ema(closes, 9)
        e21 = compute_ema(closes, 21)
        atr14 = compute_atr(highs, lows, closes, 14)
        rsi14 = compute_rsi(closes, 14)

        atr_val = float(atr14[-1]) if not np.isnan(atr14[-1]) and atr14[-1] > 0 else float(closes[-1]) * 0.004
        rsi_val = 50.0 if np.isnan(rsi14[-1]) else float(rsi14[-1])

        # Exact kline 5m & 15m returns (strictly 5m single-bar impulse, never conflated with 10m!)
        k_chg_5m_cur = ((closes[-1] - opens[-1]) / max(opens[-1], 1e-12)) * 100.0
        k_chg_5m_prev = ((closes[-2] - opens[-2]) / max(opens[-2], 1e-12)) * 100.0
        k_chg_15m = ((closes[-1] - closes[-4]) / max(closes[-4], 1e-12)) * 100.0
        k_chg_5m_impulse = k_chg_5m_prev if abs(k_chg_5m_prev) > abs(k_chg_5m_cur) else k_chg_5m_cur

        base_q = float(np.mean(qvols[-18:-2])) if len(qvols) >= 18 else max(float(np.mean(qvols)), 1.0)
        # Exclude immature live unclosed 5m candle (<20% avg volume) from single-bar taker dominance to prevent 0%/100% 1-trade spikes
        tot_q3 = float(np.sum(qvols[-3:]))
        tb_pct = (float(np.sum(tb_qvols[-3:])) / tot_q3 * 100.0) if tot_q3 > 0 else 50.0
        valid_tb_idx = [-3, -2] + ([-1] if float(qvols[-1]) >= 0.20 * base_q else [])
        bar_tb_pcts = [
            (float(tb_qvols[k]) / max(float(qvols[k]), 1e-9) * 100.0) if qvols[k] > 0 else 50.0
            for k in valid_tb_idx
        ]
        rvol_5m = max(float(qvols[-1]), float(qvols[-2])) / max(base_q, 1e-9)

        recent_rng = float(np.max(highs[-6:-1]) - np.min(lows[-6:-1]))
        prior_rng = float(np.max(highs[-18:-6]) - np.min(lows[-18:-6])) * 0.55
        comp_ratio = recent_rng / max(prior_rng, 1e-12)

        hi_12 = float(np.max(highs[-14:-1]))
        lo_12 = float(np.min(lows[-14:-1]))
        px_now = float(closes[-1])

        micro_info = {
            "atr_5m": atr_val,
            "rsi_5m": round(rsi_val, 1),
            "ema9": float(e9[-1]),
            "ema21": float(e21[-1]),
            "ema_bull_stack": bool(px_now >= e9[-1] and e9[-1] >= e21[-1] * 0.998),
            "ema_bear_stack": bool(px_now <= e9[-1] and e9[-1] <= e21[-1] * 1.002),
            "k_chg_5m_cur": round(float(k_chg_5m_cur), 3),
            "k_chg_5m_impulse": round(float(k_chg_5m_impulse), 3),
            "k_chg_15m": round(float(k_chg_15m), 3),
            "taker_buy_pct": round(tb_pct, 1),
            "impulse_taker_buy_pct": round(max(bar_tb_pcts), 1),
            "impulse_taker_sell_low_pct": round(min(bar_tb_pcts), 1),
            "rvol_5m": round(rvol_5m, 2),
            "compression_ratio": round(comp_ratio, 3),
            "breakout_up_12": bool(px_now > hi_12),
            "breakout_down_12": bool(px_now < lo_12),
            "hi_12": hi_12,
            "lo_12": lo_12,
        }
        self.micro_cache[symbol] = (time.time(), micro_info)

    async def _emit_new_ignition_alerts(self, snap: Dict[str, Any]) -> None:
        """Record newly igniting coins in the 45-minute history tape & broadcast instant Toast/Audio alerts."""
        now = time.time()
        now_ms = int(now * 1000)

        # Prune history older than 45 minutes & update live return % since alert!
        fresh_hist: List[Dict[str, Any]] = []
        for item in self.recent_ignitions:
            if (now_ms - int(item["triggered_ms"])) > 45 * 60 * 1000:
                continue
            st = self.radar.market_state.get(item["symbol"], {})
            live_px = float(st.get("last_price", item["current_price"]) or item["current_price"])
            alert_px = float(item["alert_price"])
            if live_px > 0 and alert_px > 0:
                item["current_price"] = live_px
                raw_mv = ((live_px - alert_px) / alert_px) * 100.0
                item["move_since_alert_pct"] = round(raw_mv if item["direction"] == "LONG" else -raw_mv, 2)
            fresh_hist.append(item)
        self.recent_ignitions = deque(fresh_hist, maxlen=40)

        for r in snap.get("rows", [])[:20]:
            is_urgent = (r["stage"] == "IGNITING_NOW" and int(r["score"]) >= 72) or (
                r["setup_type"] == "BULL_FLAG_COIL_LONG" and int(r["score"]) >= 76
            )
            if not is_urgent:
                continue
            key = (r["symbol"], r["direction"])
            if (now - self._alert_cooldowns.get(key, 0.0)) < self._alert_cooldown_sec:
                continue
            self._alert_cooldowns[key] = now

            alert_rec = {
                "symbol": r["symbol"],
                "direction": r["direction"],
                "badge": r["badge"],
                "score": r["score"],
                "alert_price": r["last_price"],
                "current_price": r["last_price"],
                "price_precision": r["price_precision"],
                "move_since_alert_pct": 0.0,
                "change_5m_pct": r["change_5m_pct"],
                "change_24h_pct": r["change_24h_pct"],
                "vol_surge_mult": r["vol_surge_mult"],
                "reason": r["reason"],
                "triggered_ms": now_ms,
            }
            self.recent_ignitions.appendleft(alert_rec)
            if self.on_update:
                await self.on_update(
                    {
                        "type": "radar_alert",
                        "data": {
                            "symbol": r["symbol"],
                            "alert_type": "IGNITING_LONG" if r["direction"] == "LONG" else "DUMPING_SHORT",
                            "price": r["last_price"],
                            "change_24h_pct": r["change_24h_pct"],
                            "reason": f"{r['badge']} • {r['reason']}",
                            "timestamp": now_ms,
                        },
                    }
                )

        snap["recent_ignitions"] = list(self.recent_ignitions)[:20]

    def get_session_snapshot(self, min_vol_usdt: float = 1_500_000.0) -> Dict[str, Any]:
        """Build complete Next-Long & Next-Short Ignition Session payload across all 522 USDT Perps."""
        now_s = time.time()
        eff_min_vol = max(500_000.0, float(min_vol_usdt))
        if self._snap_cache[2] and self._snap_cache[1] == eff_min_vol and (now_s - self._snap_cache[0]) < 2.5:
            return self._snap_cache[2]
        now_ms = int(now_s * 1000)

        long_rows: List[Dict[str, Any]] = []
        short_rows: List[Dict[str, Any]] = []

        for sym, st in list(self.radar.market_state.items()):
            cached = self.micro_cache.get(sym)
            micro = cached[1] if (cached and (now_s - cached[0]) < 90.0) else None
            verdict = evaluate_directional_mover(st, micro=micro, min_vol_usdt=eff_min_vol)
            if sym in self.learner.quarantined_symbols:
                verdict = {**verdict, "score": max(0, int(verdict["score"]) - 4)}
            if verdict["direction"] == "NEUTRAL" or verdict["score"] < 62:
                continue

            meta = self.client.symbols_meta.get(sym, {})
            prec = int(meta.get("pricePrecision", 4))
            px = float(st.get("last_price", 0.0) or 0.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (px > 0 and hi24 > lo24 > 0) else 50.0

            atr = float(micro["atr_5m"]) if micro and micro.get("atr_5m") else max(px * 0.006, (hi24 - lo24) * 0.05 if hi24 > lo24 else px * 0.006)
            is_long = verdict["direction"] == "LONG"
            risk = max(1.08 * atr, px * 0.0035)
            if is_long:
                entry = round(px - (0.08 * atr if verdict["stage"] == "IGNITING_NOW" else 0.15 * atr), prec)
                sl = round(entry - risk, prec)
                tp1 = round(entry + 1.45 * risk, prec)
                tp2 = round(entry + 2.35 * risk, prec)
            else:
                entry = round(px + (0.08 * atr if verdict["stage"] == "IGNITING_NOW" else 0.15 * atr), prec)
                sl = round(entry + risk, prec)
                tp1 = round(max(px * 0.05, entry - 1.45 * risk), prec)
                tp2 = round(max(px * 0.05, entry - 2.35 * risk), prec)

            ml_eval = self.learner.score_setup(
                symbol=sym,
                side=verdict["direction"],
                timeframe="5m",
                heuristic_prob=min(0.84, 0.42 + verdict["score"] * 0.0042),
                heuristic_expected_r=round(0.25 + (verdict["score"] - 60) * 0.022, 2),
                archetype=str(verdict.get("setup_type", "BREAKOUT_IGNITION_LONG" if is_long else "BREAKDOWN_IGNITION_SHORT")),
                confluence_score=float(verdict["score"]),
                rr_ratio=2.35,
            )

            mc = micro or {}
            disp_5m = float(mc.get("k_chg_5m_impulse", st.get("change_5m_pct", 0.0)) or 0.0)
            if abs(float(st.get("change_5m_pct", 0.0) or 0.0)) > abs(disp_5m):
                disp_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
            disp_15m = float(mc.get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
            disp_tb = float(mc.get("impulse_taker_buy_pct", mc.get("taker_buy_pct", 50.0)) if is_long else mc.get("taker_buy_pct", 50.0))

            dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
            oi_usdt_row = round(float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0), 0)
            oi_d24_row = round(float(dv_cached.get("oi_delta_24h_pct", 0.0) or 0.0), 2)

            row = {
                "symbol": sym,
                "direction": verdict["direction"],
                "stage": verdict["stage"],
                "setup_type": verdict["setup_type"],
                "badge": verdict["badge"],
                "score": verdict["score"],
                "win_prob_pct": ml_eval["calibrated_win_prob_pct"],
                "expected_r": ml_eval["calibrated_expected_r"],
                "reason": verdict["reason"],
                "playbook": verdict["playbook"],
                "last_price": px,
                "price_precision": prec,
                "min_notional": float(meta.get("minNotional", 5.0) or 5.0),
                "entry_price": entry,
                "stop_loss": sl,
                "tp1": tp1,
                "tp2": tp2,
                "rr_ratio": 2.35,
                "change_1m_pct": round(float(st.get("change_1m_pct", 0.0) or 0.0), 2),
                "change_5m_pct": round(disp_5m, 2),
                "change_15m_pct": round(disp_15m, 2),
                "change_24h_pct": round(float(st.get("change_24h_pct", 0.0) or 0.0), 2),
                "pos_24h_pct": max(0.0, min(100.0, pos24)),
                "quote_volume_24h": round(float(st.get("quote_volume_24h", 0.0) or 0.0), 0),
                "open_interest_usdt": oi_usdt_row,
                "oi_delta_24h_pct": oi_d24_row,
                "vol_surge_mult": round(max(float(st.get("vol_pace_5m_mult", 1.0) or 1.0), float(mc.get("rvol_5m", 1.0))), 2),
                "taker_buy_pct": round(disp_tb, 1),
                "funding_rate_pct": round(float(st.get("funding_rate_pct", 0.0) or 0.0), 4),
                "oi_delta_1h_pct": round(float(st.get("oi_delta_1h_pct", 0.0) or 0.0), 2),
            }
            if is_long:
                long_rows.append(row)
            else:
                short_rows.append(row)

        stage_pri = {"IGNITING_NOW": 3, "GETTING_READY": 2, "REVERSAL_IGNITION": 1}
        sort_fn = lambda r: (stage_pri.get(r["stage"], 0), r["score"], r["vol_surge_mult"])
        long_rows.sort(key=sort_fn, reverse=True)
        short_rows.sort(key=sort_fn, reverse=True)

        all_combined = sorted(long_rows + short_rows, key=lambda r: (r["score"], r["vol_surge_mult"]), reverse=True)
        res = {
            "timestamp_ms": now_ms,
            "last_deep_scan_ms": self.last_deep_scan_ms,
            "min_volume_usdt": eff_min_vol,
            "summary": {
                "tracked_perps": len(self.radar.market_state),
                "total_movers": len(all_combined),
                "going_long_count": len(long_rows),
                "going_short_count": len(short_rows),
                "igniting_now_count": sum(1 for r in all_combined if r["stage"] == "IGNITING_NOW"),
                "coiling_ready_count": sum(1 for r in all_combined if r["stage"] == "GETTING_READY"),
            },
            "recent_ignitions": list(self.recent_ignitions)[:20],
            "going_long": long_rows[:36],
            "going_short": short_rows[:36],
            "rows": all_combined[:72],
        }
        self._snap_cache = (now_s, eff_min_vol, res)
        return res

    def get_majors_session_snapshot(self, min_vol_usdt: float = 30_000_000.0) -> Dict[str, Any]:
        """Dedicated High-Liquidity Institutional Majors tab snapshot (ENA, SOL, SUI, XRP, ETH, etc.) — zero micro-cap noise."""
        now_s = time.time()
        eff_min_vol = max(10_000_000.0, float(min_vol_usdt))
        if self._majors_snap_cache[2] and self._majors_snap_cache[1] == eff_min_vol and (now_s - self._majors_snap_cache[0]) < 2.5:
            return self._majors_snap_cache[2]
        now_ms = int(now_s * 1000)

        long_rows: List[Dict[str, Any]] = []
        short_rows: List[Dict[str, Any]] = []
        tracked_majors = 0

        for sym, st in list(self.radar.market_state.items()):
            qvol = float(st.get("quote_volume_24h", 0.0) or 0.0)
            px = float(st.get("last_price", 0.0) or 0.0)
            if px <= 0 or qvol < eff_min_vol:
                continue
            tracked_majors += 1
            cached = self.micro_cache.get(sym)
            micro = cached[1] if (cached and (now_s - cached[0]) < 120.0) else None
            verdict = evaluate_liquid_major_mover(st, micro=micro, min_vol_usdt=eff_min_vol)
            if sym in self.learner.quarantined_symbols:
                verdict = {**verdict, "score": max(0, int(verdict["score"]) - 4)}
            if verdict["direction"] == "NEUTRAL" or verdict["score"] < 62:
                continue

            meta = self.client.symbols_meta.get(sym, {})
            prec = int(meta.get("pricePrecision", 4))
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (hi24 > lo24 > 0) else 50.0
            atr = float(micro["atr_5m"]) if micro and micro.get("atr_5m") else max(px * 0.005, (hi24 - lo24) * 0.05 if hi24 > lo24 else px * 0.005)
            is_long = verdict["direction"] == "LONG"
            risk = max(1.12 * atr, px * 0.0045)
            if is_long:
                entry = round(px - 0.12 * atr, prec)
                sl = round(entry - risk, prec)
                tp1 = round(entry + 1.45 * risk, prec)
                tp2 = round(entry + 2.35 * risk, prec)
            else:
                entry = round(px + 0.12 * atr, prec)
                sl = round(entry + risk, prec)
                tp1 = round(max(px * 0.05, entry - 1.45 * risk), prec)
                tp2 = round(max(px * 0.05, entry - 2.35 * risk), prec)

            mc = micro or {}
            disp_5m = float(mc.get("k_chg_5m_impulse", st.get("change_5m_pct", 0.0)) or 0.0)
            if abs(float(st.get("change_5m_pct", 0.0) or 0.0)) > abs(disp_5m):
                disp_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
            disp_15m = float(mc.get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
            disp_tb = float(mc.get("impulse_taker_buy_pct", mc.get("taker_buy_pct", 50.0)) if is_long else mc.get("taker_buy_pct", 50.0))

            dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
            oi_usdt_row = round(float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0), 0)

            row = {
                "symbol": sym,
                "direction": verdict["direction"],
                "stage": verdict["stage"],
                "setup_type": verdict["setup_type"],
                "badge": verdict["badge"],
                "score": verdict["score"],
                "reason": verdict["reason"],
                "playbook": verdict["playbook"],
                "last_price": px,
                "price_precision": prec,
                "entry_price": entry,
                "stop_loss": sl,
                "tp1": tp1,
                "tp2": tp2,
                "rr_ratio": 2.35,
                "change_5m_pct": round(disp_5m, 2),
                "change_15m_pct": round(disp_15m, 2),
                "change_24h_pct": round(float(st.get("change_24h_pct", 0.0) or 0.0), 2),
                "pos_24h_pct": max(0.0, min(100.0, pos24)),
                "quote_volume_24h": round(qvol, 0),
                "open_interest_usdt": oi_usdt_row,
                "vol_surge_mult": round(max(float(st.get("vol_pace_5m_mult", 1.0) or 1.0), float(mc.get("rvol_5m", 1.0))), 2),
                "taker_buy_pct": round(disp_tb, 1),
                "funding_rate_pct": round(float(st.get("funding_rate_pct", 0.0) or 0.0), 4),
                "oi_delta_1h_pct": round(float(st.get("oi_delta_1h_pct", 0.0) or 0.0), 2),
            }
            if is_long:
                long_rows.append(row)
            else:
                short_rows.append(row)

        stage_pri = {"IGNITING_NOW": 4, "TREND_GRIND": 3, "REVERSAL_IGNITION": 2, "GETTING_READY": 1}
        sort_fn = lambda r: (stage_pri.get(r["stage"], 0), r["score"], r["quote_volume_24h"])
        long_rows.sort(key=sort_fn, reverse=True)
        short_rows.sort(key=sort_fn, reverse=True)
        all_combined = sorted(long_rows + short_rows, key=lambda r: (r["score"], r["quote_volume_24h"]), reverse=True)

        res = {
            "timestamp_ms": now_ms,
            "last_deep_scan_ms": self.last_deep_scan_ms,
            "min_volume_usdt": eff_min_vol,
            "summary": {
                "tracked_majors": tracked_majors,
                "total_movers": len(all_combined),
                "going_long_count": len(long_rows),
                "going_short_count": len(short_rows),
                "igniting_now_count": sum(1 for r in all_combined if r["stage"] == "IGNITING_NOW"),
                "grind_count": sum(1 for r in all_combined if r["stage"] == "TREND_GRIND"),
                "reversal_count": sum(1 for r in all_combined if r["stage"] == "REVERSAL_IGNITION"),
            },
            "going_long": long_rows[:36],
            "going_short": short_rows[:36],
            "rows": all_combined[:72],
        }
        self._majors_snap_cache = (now_s, eff_min_vol, res)
        return res
