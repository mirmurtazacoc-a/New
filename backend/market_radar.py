"""
ADD-ON MODULE 2: Auto-Discovery Market Radar & Squeeze Detector (backend/market_radar.py)

Tier 1: Whole-Market WebSocket Radar (!ticker@arr, !markPrice@arr@1s, !forceOrder@arr)
        via wss://fstream.binance.com/market/stream?streams=... (Zero REST weight).
Tier 2: Dynamic 30-coin Active Deep-Scan Roster with dynamic @kline_15m subscriptions
        and staggered 4H/1D S/R + OI seeding.
"""
from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import time
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Set, Tuple

import aiohttp

from backend import config
from backend.analyzer import analyze_silent_macro, analyze_timeframe
from backend.binance_client import (
    BinanceFuturesClient,
    connect_binance_stream,
    parse_ws_kline,
)

logger = logging.getLogger("perppulse.radar")


class LiquidationWindow:
    """Rolling 5-minute and 15-minute USD liquidation accumulator per symbol."""

    def __init__(self) -> None:
        # Each entry: (timestamp_sec, side_str, notional_usd)
        # Note: Binance forceOrder side S == "BUY" => Short Liquidation (forced buy-to-cover)
        #       Binance forceOrder side S == "SELL" => Long Liquidation (forced sell)
        self.events: Deque[Tuple[float, str, float]] = deque()

    def add(self, side: str, usd_notional: float, ts_sec: Optional[float] = None) -> None:
        now = ts_sec if ts_sec is not None else time.time()
        if usd_notional > 0 and side in ("BUY", "SELL"):
            self.events.append((now, side, float(usd_notional)))
        self.prune(now)

    def prune(self, now_sec: Optional[float] = None) -> None:
        now = now_sec if now_sec is not None else time.time()
        cutoff_15m = now - 900.0
        while self.events and self.events[0][0] < cutoff_15m:
            self.events.popleft()

    def totals(self, now_sec: Optional[float] = None) -> Dict[str, float]:
        now = now_sec if now_sec is not None else time.time()
        self.prune(now)
        cutoff_5m = now - 300.0
        short_5m = 0.0
        long_5m = 0.0
        short_15m = 0.0
        long_15m = 0.0
        for ts, side, usd in self.events:
            if side == "BUY":  # Short liquidated
                short_15m += usd
                if ts >= cutoff_5m:
                    short_5m += usd
            elif side == "SELL":  # Long liquidated
                long_15m += usd
                if ts >= cutoff_5m:
                    long_5m += usd
        return {
            "short_liq_5m_usd": round(short_5m, 2),
            "long_liq_5m_usd": round(long_5m, 2),
            "short_liq_15m_usd": round(short_15m, 2),
            "long_liq_15m_usd": round(long_15m, 2),
        }


def evaluate_squeeze_lifecycle(
    state: Dict[str, Any],
    min_volume_usdt: float = config.DEFAULT_MIN_VOL_USDT,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Institutional 6-State Squeeze & Exhaustion Lifecycle Classifier across all USDT Perpetuals.
    Classifies every coin into:
      1. FIRING_SHORT_SQUEEZE     -> action_side="LONG",  stage="FIRING"        (Shorts actively force-covering UP)
      2. GETTING_READY_LONG       -> action_side="LONG",  stage="GETTING_READY" (Trapped negative-funding shorts coiling UP)
      3. EXHAUSTED_DOWN_LONG_NEXT -> action_side="LONG",  stage="EXHAUSTED"     (Dump capitulated / sellers exhausted -> reversal LONG)
      4. FIRING_LONG_SQUEEZE      -> action_side="SHORT", stage="FIRING"        (Longs actively force-liquidating DOWN)
      5. GETTING_READY_SHORT      -> action_side="SHORT", stage="GETTING_READY" (Crowded positive-funding longs stalling -> prepare SHORT)
      6. EXHAUSTED_UP_SHORT_NEXT  -> action_side="SHORT", stage="EXHAUSTED"     (Pump / squeeze blown-off & rolling over -> reversal SHORT)
      7. NEUTRAL                  -> action_side="WAIT",  stage="NONE"
    """
    neutral = {
        "phase": "NEUTRAL",
        "action_side": "WAIT",
        "stage": "NONE",
        "squeeze_type": "NONE",
        "score": 0,
        "badge": "NEUTRAL",
        "reason": "Balanced positioning",
    }

    vol_24h = float(state.get("quote_volume_24h", 0.0) or 0.0)
    # v4.5: Respect explicit low/zero min_volume_usdt on Squeezes page (with $120K dead-tape guard) while preserving $5M floor for $20M+ roster
    liq_floor_vol = (
        max(120_000.0, float(min_volume_usdt))
        if float(min_volume_usdt) < 5_000_000.0
        else max(5_000_000.0, float(min_volume_usdt) * 0.25)
    )
    if "quote_volume_24h" in state and vol_24h < liq_floor_vol:
        return neutral

    last_px = float(state.get("last_price", 0.0) or 0.0)
    high_24h = float(state.get("high_24h", 0.0) or 0.0)
    low_24h = float(state.get("low_24h", 0.0) or 0.0)
    vwap_24h = float(state.get("vwap_24h", 0.0) or 0.0)

    chg_24h = float(state.get("change_24h_pct", 0.0) or 0.0)
    chg_15m = float(state.get("change_15m_pct", 0.0) or 0.0)
    chg_5m = float(state.get("change_5m_pct", 0.0) or 0.0)
    raw_funding_pct = float(state.get("funding_rate_pct", 0.0) or 0.0)
    fund_iv_hrs = max(1, int(state.get("funding_interval_hours", 8) or 8))
    funding_pct = round(raw_funding_pct * (8.0 / float(fund_iv_hrs)), 5)
    basis_pct = float(state.get("basis_pct", 0.0) or 0.0)
    oi_delta_1h = float(state.get("oi_delta_1h_pct", 0.0) or 0.0)
    rvol_15m = float(state.get("rvol_15m", 1.0) or 1.0)
    rsi_15m = float(state.get("rsi_15m", 50.0) or 50.0)
    stretch_4h = float(state.get("stretch_4h_ma25_pct", 0.0) or 0.0)

    short_liq_15m = float(state.get("short_liq_15m_usd", 0.0) or 0.0)
    long_liq_15m = float(state.get("long_liq_15m_usd", 0.0) or 0.0)
    short_liq_5m = float(state.get("short_liq_5m_usd", 0.0) or 0.0)
    long_liq_5m = float(state.get("long_liq_5m_usd", 0.0) or 0.0)

    # 24h range geometry (when high_24h & low_24h are populated from !ticker@arr)
    has_range = last_px > 0 and high_24h > low_24h > 0
    pos_24h_pct = ((last_px - low_24h) / (high_24h - low_24h) * 100.0) if has_range else (75.0 if chg_24h > 5 else (25.0 if chg_24h < -5 else 50.0))
    off_high_pct = ((last_px - high_24h) / high_24h * 100.0) if (last_px > 0 and high_24h > 0) else 0.0
    off_low_pct = ((last_px - low_24h) / low_24h * 100.0) if (last_px > 0 and low_24h > 0) else 0.0
    above_vwap = (last_px >= vwap_24h) if (last_px > 0 and vwap_24h > 0) else (chg_24h >= 0)

    # Volume-normalized 15m liquidation significance threshold:
    # Scales from $3,000 on $20M-vol altcoins up to $85,000 on multi-billion mega-caps
    eff_vol = vol_24h if vol_24h > 0 else 40_000_000.0
    sig_liq_usd = max(3_000.0, min(85_000.0, eff_vol * 0.00012))
    heavy_liq_usd = sig_liq_usd * 2.2

    candidates: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # A. EXHAUSTED PUMP / SHORT SQUEEZE TOP -> GOING SHORT
    # ------------------------------------------------------------------
    # Triggered when a coin pumped hard (+11% 24h or +7.5% 4H MA25 stretch or RSI >= 76) AND shows exhaustion:
    #   - Pulled back >= 3.2% from 24h high while 15m/5m momentum turns negative, OR
    #   - Funding flipped positive (>= +0.02%) after huge pump while 15m turns red (late retail FOMO longing top), OR
    #   - Bearish 15m sweep / high RVOL rejection candle at top
    if chg_24h >= 11.0 or stretch_4h >= 7.5 or rsi_15m >= 76.0:
        rolling_over = (chg_15m <= -0.55) or (chg_5m <= -0.45) or (off_high_pct <= -3.5 and chg_15m <= -0.15)
        fomo_top = funding_pct >= 0.020 and (chg_15m <= -0.20 or off_high_pct <= -2.5)
        longs_trapped_top = long_liq_15m >= sig_liq_usd * 0.6 and chg_15m < 0
        if rolling_over or fomo_top or longs_trapped_top:
            sc = 60
            sc += min(16, int(max(0.0, chg_24h - 10.0) * 0.8))
            sc += min(10, int(abs(min(0.0, off_high_pct)) * 1.6))
            sc += 8 if funding_pct >= 0.02 else 0
            sc += 7 if chg_15m <= -1.2 else 0
            sc += 5 if rsi_15m >= 74 else 0
            why_parts = [f"+{chg_24h:.1f}% 24h run stalling"]
            if off_high_pct <= -2.0:
                why_parts.append(f"{off_high_pct:.1f}% off 24h high")
            if chg_15m < 0:
                why_parts.append(f"15m {chg_15m:+.2f}% rollover")
            if funding_pct >= 0.02:
                why_parts.append(f"crowded +{funding_pct:.3f}% funding")
            candidates.append(
                {
                    "phase": "EXHAUSTED_UP_SHORT_NEXT",
                    "action_side": "SHORT",
                    "stage": "EXHAUSTED",
                    "squeeze_type": "EXHAUSTION_REVERSAL",
                    "score": min(97, sc),
                    "badge": "🥀 EXHAUSTED TOP → SHORT",
                    "reason": " • ".join(why_parts[:3]),
                }
            )

    # ------------------------------------------------------------------
    # B. EXHAUSTED DUMP / CAPITULATION BOTTOM -> GOING LONG
    # ------------------------------------------------------------------
    if chg_24h <= -10.0 or stretch_4h <= -7.5 or rsi_15m <= 25.0:
        bouncing = (chg_15m >= 0.50) or (chg_5m >= 0.40) or (off_low_pct >= 3.0 and chg_15m >= 0.15)
        shorts_trapped_bot = funding_pct <= -0.025 and (chg_15m >= 0.10 or off_low_pct >= 2.0)
        flush_absorbed = long_liq_15m >= sig_liq_usd and chg_15m > 0.25
        if bouncing or shorts_trapped_bot or flush_absorbed:
            sc = 60
            sc += min(16, int(max(0.0, abs(chg_24h) - 9.0) * 0.8))
            sc += min(10, int(max(0.0, off_low_pct) * 1.5))
            sc += 10 if funding_pct <= -0.04 else (5 if funding_pct < -0.015 else 0)
            sc += 6 if chg_15m >= 1.0 else 0
            why_parts = [f"{chg_24h:.1f}% dump seller exhaustion"]
            if off_low_pct >= 1.8:
                why_parts.append(f"+{off_low_pct:.1f}% bounce off 24h low")
            if funding_pct <= -0.015:
                why_parts.append(f"late shorts {funding_pct:+.3f}% fund")
            elif chg_15m > 0:
                why_parts.append(f"15m {chg_15m:+.2f}% reclaim")
            candidates.append(
                {
                    "phase": "EXHAUSTED_DOWN_LONG_NEXT",
                    "action_side": "LONG",
                    "stage": "EXHAUSTED",
                    "squeeze_type": "EXHAUSTION_REVERSAL",
                    "score": min(97, sc),
                    "badge": "🌱 DUMP EXHAUSTED → LONG",
                    "reason": " • ".join(why_parts[:3]),
                }
            )

    # ------------------------------------------------------------------
    # C. FIRING SHORT SQUEEZE (Active Forced Short Covering -> GOING LONG)
    # ------------------------------------------------------------------
    has_short_fuel = (
        funding_pct <= -0.015
        or basis_pct <= -0.18
        or short_liq_15m >= sig_liq_usd
        or (funding_pct < 0.0 and oi_delta_1h >= 1.5)
    )
    has_up_impulse = (
        chg_15m >= 0.85
        or chg_5m >= 0.55
        or (chg_24h >= 7.5 and chg_15m >= -0.25 and pos_24h_pct >= 68.0)
        or (short_liq_15m >= heavy_liq_usd and chg_15m >= 0.20)
    )
    not_blown_off = off_high_pct > -4.2 and rsi_15m < 83.0
    if has_short_fuel and has_up_impulse and not_blown_off:
        sc = 64
        if funding_pct <= -0.10:
            sc += 16
        elif funding_pct <= -0.04:
            sc += 11
        elif funding_pct < -0.01:
            sc += 6
        if short_liq_15m >= heavy_liq_usd:
            sc += 12
        elif short_liq_15m >= sig_liq_usd:
            sc += 7
        if chg_15m >= 1.8 or chg_5m >= 1.0:
            sc += 8
        if rvol_15m >= 2.0:
            sc += 5
        why_s = []
        if funding_pct < -0.005:
            why_s.append(f"Fund {funding_pct:+.3f}%")
        if short_liq_15m > 0:
            why_s.append(f"S-Liq ${short_liq_15m:,.0f}")
        why_s.append(f"15m {chg_15m:+.2f}% / 24h {chg_24h:+.1f}%")
        candidates.append(
            {
                "phase": "FIRING_SHORT_SQUEEZE",
                "action_side": "LONG",
                "stage": "FIRING",
                "squeeze_type": "SHORT_SQUEEZE",
                "score": min(99, sc),
                "badge": "🚀 SHORT SQZ FIRING → LONG",
                "reason": " • ".join(why_s[:3]),
            }
        )

    # ------------------------------------------------------------------
    # D. GETTING READY FOR SHORT SQUEEZE (Coiling Underwater Shorts -> Prepare LONG)
    # ------------------------------------------------------------------
    f_vel_1h = float(state.get("funding_vel_1h_pct", 0.0) or 0.0)
    f_trend = str(state.get("funding_trend", "STABLE"))
    coiling_short_fuel = (
        funding_pct <= -0.022
        or basis_pct <= -0.25
        or (funding_pct <= -0.012 and oi_delta_1h >= 1.2)
        or (f_trend == "RAPID_SHORT_CROWDING" and funding_pct <= -0.008)
    )
    holding_floor = chg_15m >= -0.35 and off_high_pct > -8.0 and (above_vwap or off_low_pct >= 1.5 or chg_15m >= 0.05)
    if coiling_short_fuel and holding_floor and not any(c["phase"] == "FIRING_SHORT_SQUEEZE" for c in candidates):
        sc = 58
        sc += min(18, int(abs(funding_pct) * 140.0))
        sc += 7 if f_trend == "RAPID_SHORT_CROWDING" else 0
        sc += 6 if basis_pct <= -0.25 else 0
        sc += 6 if oi_delta_1h >= 1.0 else 0
        sc += 5 if above_vwap else 0
        vel_note = f", Δ1h {f_vel_1h:+.3f}%" if abs(f_vel_1h) >= 0.01 else ""
        candidates.append(
            {
                "phase": "GETTING_READY_LONG",
                "action_side": "LONG",
                "stage": "GETTING_READY",
                "squeeze_type": "SHORT_SQUEEZE",
                "score": min(95, sc),
                "badge": "⏳ SQZ COILING → READY LONG",
                "reason": f"Shorts crowding ({funding_pct:+.3f}% fund{vel_note}, basis {basis_pct:+.2f}%) holding firm ({chg_15m:+.2f}% 15m)",
            }
        )

    # ------------------------------------------------------------------
    # E. FIRING LONG SQUEEZE / FLUSH (Active Forced Long Liquidations -> GOING SHORT)
    # ------------------------------------------------------------------
    has_long_fuel = (
        funding_pct >= 0.018
        or basis_pct >= 0.20
        or long_liq_15m >= sig_liq_usd
        or (oi_delta_1h <= -1.8 and chg_15m <= -0.8)
    )
    has_down_impulse = (
        chg_15m <= -0.85
        or chg_5m <= -0.55
        or (chg_24h <= -7.5 and chg_15m <= 0.20 and pos_24h_pct <= 32.0)
        or (long_liq_15m >= heavy_liq_usd and chg_15m <= -0.20)
    )
    not_capitulated = off_low_pct < 4.0 and rsi_15m > 21.0
    if has_long_fuel and has_down_impulse and not_capitulated:
        sc = 64
        if funding_pct >= 0.06:
            sc += 14
        elif funding_pct >= 0.02:
            sc += 9
        if long_liq_15m >= heavy_liq_usd:
            sc += 13
        elif long_liq_15m >= sig_liq_usd:
            sc += 8
        if chg_15m <= -1.8 or chg_5m <= -1.0:
            sc += 8
        why_l = []
        if long_liq_15m > 0:
            why_l.append(f"L-Liq ${long_liq_15m:,.0f}")
        if funding_pct >= 0.015:
            why_l.append(f"Fund +{funding_pct:.3f}%")
        why_l.append(f"15m {chg_15m:+.2f}% / 24h {chg_24h:+.1f}%")
        candidates.append(
            {
                "phase": "FIRING_LONG_SQUEEZE",
                "action_side": "SHORT",
                "stage": "FIRING",
                "squeeze_type": "LONG_SQUEEZE",
                "score": min(99, sc),
                "badge": "🩸 LONG FLUSH → SHORT",
                "reason": " • ".join(why_l[:3]),
            }
        )

    # ------------------------------------------------------------------
    # F. GETTING READY FOR LONG SQUEEZE (Crowded Leveraged Longs Stalling -> Prepare SHORT)
    # ------------------------------------------------------------------
    crowded_long_fuel = (
        funding_pct >= 0.022
        or basis_pct >= 0.28
        or (funding_pct >= 0.014 and oi_delta_1h >= 1.8)
        or (f_trend == "RAPID_LONG_CROWDING" and funding_pct >= 0.012)
    )
    stalling_top = chg_15m <= 0.20 and (not above_vwap or off_high_pct <= -1.8 or chg_15m <= -0.15)
    if crowded_long_fuel and stalling_top and not any(c["phase"] in ("FIRING_LONG_SQUEEZE", "EXHAUSTED_UP_SHORT_NEXT") for c in candidates):
        sc = 58
        sc += min(18, int(max(0.0, funding_pct) * 180.0))
        sc += 7 if f_trend == "RAPID_LONG_CROWDING" else 0
        sc += 6 if basis_pct >= 0.25 else 0
        sc += 6 if oi_delta_1h >= 1.5 else 0
        sc += 5 if not above_vwap else 0
        candidates.append(
            {
                "phase": "GETTING_READY_SHORT",
                "action_side": "SHORT",
                "stage": "GETTING_READY",
                "squeeze_type": "LONG_SQUEEZE",
                "score": min(93, sc),
                "badge": "⏳ CROWDED LONGS → READY SHORT",
                "reason": f"Longs paying +{funding_pct:.3f}% fund (basis {basis_pct:+.2f}%) & stalling ({chg_15m:+.2f}% 15m)",
            }
        )

    if not candidates:
        return neutral

    # Highest conviction squeeze/exhaustion state wins (FIRING & EXHAUSTED naturally outscore weak coiling)
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[0]


def classify_radar_anomalies(
    state: Dict[str, Any],
    min_volume_usdt: float = config.DEFAULT_MIN_VOL_USDT,
    now_ms: Optional[int] = None,
) -> List[str]:
    """Deterministic classification of institutional market anomalies + multi-phase squeeze states."""
    if now_ms is None:
        now_ms = int(time.time() * 1000)

    tags: List[str] = []
    chg_24h = float(state.get("change_24h_pct", 0.0) or 0.0)
    chg_15m = float(state.get("change_15m_pct", 0.0) or 0.0)
    vol_24h = float(state.get("quote_volume_24h", 0.0) or 0.0)
    funding_pct = float(state.get("funding_rate_pct", 0.0) or 0.0)
    basis_pct = float(state.get("basis_pct", 0.0) or 0.0)
    next_funding_ms = int(state.get("next_funding_ms", 0) or 0)
    mins_to_funding = max(0.0, (next_funding_ms - now_ms) / 60000.0) if next_funding_ms > 0 else 999.0

    short_liq_15m = float(state.get("short_liq_15m_usd", 0.0) or 0.0)
    long_liq_15m = float(state.get("long_liq_15m_usd", 0.0) or 0.0)
    short_liq_5m = float(state.get("short_liq_5m_usd", 0.0) or 0.0)
    long_liq_5m = float(state.get("long_liq_5m_usd", 0.0) or 0.0)

    rvol_15m = float(state.get("rvol_15m", 0.0) or 0.0)
    local_breakout = str(state.get("local_breakout_15m", "NONE") or "NONE")
    in_macro_zone = bool(state.get("in_macro_zone", False))
    has_15m_sweep = bool(state.get("has_15m_sweep", False))
    has_15m_bos_fvg = bool(state.get("has_15m_bos_fvg", False))

    sq_intel = evaluate_squeeze_lifecycle(state, min_volume_usdt=min_volume_usdt, now_ms=now_ms)
    phase = sq_intel["phase"]

    # 1. SHORT_SQUEEZE (Classic mega-cap threshold OR Multi-Phase FIRING_SHORT_SQUEEZE)
    if (
        (
            (chg_24h >= config.SHORT_SQUEEZE_24H_PCT or chg_15m >= config.SHORT_SQUEEZE_15M_PCT)
            and (funding_pct <= config.SQUEEZE_FUNDING_NEG_PCT or basis_pct <= config.SQUEEZE_NEG_BASIS_PCT)
            and short_liq_15m >= config.SHORT_SQUEEZE_LIQ_15M_USD
        )
        or phase == "FIRING_SHORT_SQUEEZE"
    ):
        tags.append("SHORT_SQUEEZE")

    # 2. LONG_SQUEEZE (Classic threshold OR Multi-Phase FIRING_LONG_SQUEEZE)
    if (
        (
            (chg_24h <= config.LONG_SQUEEZE_24H_PCT or chg_15m <= config.LONG_SQUEEZE_15M_PCT)
            and (funding_pct >= config.SQUEEZE_FUNDING_POS_PCT or long_liq_15m >= config.LONG_SQUEEZE_LIQ_15M_USD)
        )
        or phase == "FIRING_LONG_SQUEEZE"
    ):
        tags.append("LONG_SQUEEZE")

    # Multi-phase coiling & exhaustion tags
    if phase == "GETTING_READY_LONG":
        tags.append("READY_LONG")
    elif phase == "GETTING_READY_SHORT":
        tags.append("READY_SHORT")
    elif phase == "EXHAUSTED_UP_SHORT_NEXT":
        tags.append("EXHAUSTED_TOP")
    elif phase == "EXHAUSTED_DOWN_LONG_NEXT":
        tags.append("EXHAUSTED_BOTTOM")

    # 3. LIQ_CASCADE (Absolute $250K OR >= 0.08% of 24h volume in 5m on liquid perps)
    dyn_cascade_5m = max(25_000.0, min(config.LIQ_CASCADE_5M_USD, vol_24h * 0.0008)) if vol_24h >= 10_000_000 else config.LIQ_CASCADE_5M_USD
    if short_liq_5m >= dyn_cascade_5m or long_liq_5m >= dyn_cascade_5m:
        tags.append("LIQ_CASCADE")

    # 4. VOL_BREAKOUT
    if (
        vol_24h >= min_volume_usdt
        and rvol_15m >= config.VOL_BREAKOUT_MULT
        and local_breakout in ("BULL_BREAKOUT", "BEAR_BREAKOUT")
    ):
        tags.append("VOL_BREAKOUT")

    # 5. BASIS_TRAP & FUNDING_WHIPSAW
    if abs(basis_pct) >= config.BASIS_TRAP_PCT:
        tags.append("BASIS_TRAP")
    if abs(funding_pct) >= config.EXTREME_FUNDING_PCT and 0.0 < mins_to_funding <= config.FUNDING_WHIPSAW_MINUTES:
        tags.append("FUNDING_WHIPSAW")

    # 6. 4H/1D ZONE SWEEP (15m execution confirmation inside macro shelf)
    if in_macro_zone and (has_15m_sweep or has_15m_bos_fvg):
        tags.append("SWEEP_CONFIRMED")

    return tags


class MarketRadar:
    """Two-Tier Binance USD-M Whole-Market Discovery & Squeeze Engine."""

    def __init__(
        self,
        client: BinanceFuturesClient,
        on_alert: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> None:
        self.client = client
        self.on_alert = on_alert

        # Whitelist of valid active USDT PERPETUAL symbols
        self.valid_symbols: Set[str] = set()
        self.market_state: Dict[str, Dict[str, Any]] = {}
        self.liq_windows: Dict[str, LiquidationWindow] = {}
        self.price_ring_15m: Dict[str, Deque[Tuple[float, float, float]]] = {}
        self.funding_ring_3h: Dict[str, Deque[Tuple[float, float]]] = {}

        # Tier 2 Deep-Scan Pool (max 30 coins)
        self.pinned_symbols: List[str] = list(config.DEFAULT_PINNED_WATCHLIST)
        self.min_volume_usdt: float = config.DEFAULT_MIN_VOL_USDT
        self.active_roster: Dict[str, str] = {}  # symbol -> source_tag
        self.subscribed_15m: Set[str] = set()
        self.kline_15m_buffers: Dict[str, List[Dict[str, Any]]] = {}

        # Diagnostics & stream telemetry
        self.frame_counts: Dict[str, int] = {
            "ticker": 0,
            "markPrice": 0,
            "forceOrder": 0,
            "kline_15m": 0,
        }
        self.tier1_connected_url: str = ""
        self.tier2_connected_url: str = ""

        # Per-coin alert cooldowns: (symbol, alert_type) -> last_ts
        self._alert_cooldowns: Dict[Tuple[str, str], float] = {}
        self._alert_cooldown_sec: float = 180.0
        self._last_15m_eval_ts: Dict[str, float] = {}
        # v5.0 Sub-Second / 1s Tick Envelope Ring: symbol -> deque of (ts_ms, last_px, mark_px)
        self.tick_rings: Dict[str, Deque[Tuple[int, float, float]]] = {}

        self._load_watchlist_file()

        self._stop_evt = asyncio.Event()
        self._tier2_ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._sub_req_id: int = 100
        self._tasks: List[asyncio.Task] = []

    # ------------------------------------------------------------------
    # Watchlist Persistence
    # ------------------------------------------------------------------
    def _load_watchlist_file(self) -> None:
        try:
            if config.WATCHLIST_PATH.exists():
                raw = json.loads(config.WATCHLIST_PATH.read_text(encoding="utf-8"))
                pinned = [str(s).upper() for s in raw.get("pinned", []) if s]
                if pinned:
                    self.pinned_symbols = list(dict.fromkeys(pinned))
                if "min_volume_usdt" in raw:
                    saved_vol = float(raw["min_volume_usdt"])
                    # Migrate legacy $20M default down to $5M whole-market mid-cap floor
                    if not raw.get("schema_v2") and saved_vol == 20_000_000.0:
                        self.min_volume_usdt = config.DEFAULT_MIN_VOL_USDT
                        self.save_watchlist_file()
                    else:
                        self.min_volume_usdt = saved_vol
        except Exception as exc:
            logger.warning("Could not read watchlist.json: %s", exc)

    def save_watchlist_file(self) -> None:
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "pinned": self.pinned_symbols,
                "min_volume_usdt": self.min_volume_usdt,
                "schema_v2": True,
            }
            config.WATCHLIST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not save watchlist.json: %s", exc)

    def set_pinned(self, symbol: str, pinned: Optional[bool] = None) -> bool:
        sym = symbol.upper()
        currently_pinned = sym in self.pinned_symbols
        target = (not currently_pinned) if pinned is None else bool(pinned)
        if target and not currently_pinned:
            self.pinned_symbols.append(sym)
        elif not target and currently_pinned:
            self.pinned_symbols = [s for s in self.pinned_symbols if s != sym]
        self.save_watchlist_file()
        self.rebuild_active_roster()
        return sym in self.pinned_symbols

    def set_min_volume(self, min_vol_usdt: float) -> float:
        self.min_volume_usdt = max(1_000_000.0, float(min_vol_usdt))
        self.save_watchlist_file()
        self.rebuild_active_roster()
        return self.min_volume_usdt

    # ------------------------------------------------------------------
    # Whitelist & Tier 1 Stream Frame Ingestion (Unit-Testable)
    # ------------------------------------------------------------------
    def set_valid_symbols(self, symbols: Set[str]) -> None:
        self.valid_symbols = {s.upper() for s in symbols if "_" not in s and s.endswith("USDT")}

    def _is_allowed(self, symbol: str, raw_item: Optional[Dict[str, Any]] = None) -> bool:
        if not symbol or "_" in symbol or not symbol.endswith("USDT"):
            return False
        if raw_item is not None and raw_item.get("st") == 2:
            # Explicit COIN-M / non-trading contract marker in merged streams
            return False
        if self.valid_symbols and symbol not in self.valid_symbols:
            return False
        return True

    def _ensure_state(self, symbol: str) -> Dict[str, Any]:
        st = self.market_state.get(symbol)
        if st is None:
            st = {
                "symbol": symbol,
                "last_price": 0.0,
                "open_24h": 0.0,
                "high_24h": 0.0,
                "low_24h": 0.0,
                "vwap_24h": 0.0,
                "change_24h_pct": 0.0,
                "quote_volume_24h": 0.0,
                "mark_price": 0.0,
                "index_price": 0.0,
                "basis_pct": 0.0,
                "funding_rate_pct": 0.0,
                "funding_interval_hours": self.client.get_symbol_funding_interval(symbol),
                "next_funding_ms": 0,
                "short_liq_5m_usd": 0.0,
                "long_liq_5m_usd": 0.0,
                "short_liq_15m_usd": 0.0,
                "long_liq_15m_usd": 0.0,
                "change_1m_pct": 0.0,
                "change_5m_pct": 0.0,
                "change_15m_pct": 0.0,
                "vol_pace_5m_mult": 1.0,
                "rvol_15m": 1.0,
                "rsi_15m": 50.0,
                "stretch_4h_ma25_pct": 0.0,
                "local_breakout_15m": "NONE",
                "bias_1d": "—",
                "trend_4h": "—",
                "in_macro_zone": False,
                "has_15m_sweep": False,
                "has_15m_bos_fvg": False,
                "oi_delta_1h_pct": 0.0,
                "squeeze_intel": {
                    "phase": "NEUTRAL",
                    "action_side": "WAIT",
                    "stage": "NONE",
                    "squeeze_type": "NONE",
                    "score": 0,
                    "badge": "NEUTRAL",
                    "reason": "Balanced positioning",
                },
                "anomalies": [],
                "updated_ts": time.time(),
            }
            self.market_state[symbol] = st
        return st

    def ingest_ticker_array(self, items: Any, now_ms: Optional[int] = None) -> int:
        """Process !ticker@arr payload across all 522 USDT perpetuals (extracts 24h High/Low/VWAP + rolling 5m/15m velocity)."""
        rows = items if isinstance(items, list) else [items]
        accepted = 0
        now_s = (now_ms / 1000.0) if now_ms else time.time()
        for it in rows:
            if not isinstance(it, dict):
                continue
            sym = str(it.get("s", "")).upper()
            if not self._is_allowed(sym, it):
                continue
            st = self._ensure_state(sym)
            px = float(it.get("c", st["last_price"]) or 0.0)
            st["last_price"] = px
            st["change_24h_pct"] = float(it.get("P", st["change_24h_pct"]) or 0.0)
            st["quote_volume_24h"] = float(it.get("q", st["quote_volume_24h"]) or 0.0)
            if "o" in it:
                st["open_24h"] = float(it.get("o") or st["open_24h"])
            if "h" in it:
                st["high_24h"] = float(it.get("h") or st["high_24h"])
            if "l" in it:
                st["low_24h"] = float(it.get("l") or st["low_24h"])
            if "w" in it:
                st["vwap_24h"] = float(it.get("w") or st["vwap_24h"])

            # Maintain lightweight 15s-sampled ring buffer so ALL 522 coins have live 1m/5m/15m % velocity + 5m volume-burst pace
            if px > 0:
                qvol_now = float(st["quote_volume_24h"] or 0.0)
                ring = self.price_ring_15m.get(sym)
                if ring is None:
                    ring = deque(maxlen=68)
                    self.price_ring_15m[sym] = ring
                if not ring or (now_s - ring[-1][0]) >= 15.0:
                    ring.append((now_s, px, qvol_now))
                while ring and (now_s - ring[0][0]) > 960.0:
                    ring.popleft()
                if len(ring) >= 2:
                    t1, p1, _ = next(((ts, p, v) for ts, p, v in reversed(ring) if (now_s - ts) >= 45.0), (0.0, 0.0, 0.0))
                    if p1 > 0 and (now_s - t1) >= 40.0:
                        st["change_1m_pct"] = round(((px - p1) / p1) * 100.0, 3)
                    t5, p5, v5 = next(((ts, p, v) for ts, p, v in reversed(ring) if (now_s - ts) >= 270.0), (0.0, 0.0, 0.0))
                    dt5 = now_s - t5 if t5 > 0 else 0.0
                    if p5 > 0 and dt5 >= 180.0:
                        st["change_5m_pct"] = round(((px - p5) / p5) * 100.0, 3)
                    # Rolling 24h volume delta + step-wise 24h-ago roll-off immunity (prevents a 24h-old spike exit from blinding a live 5m surge!)
                    if qvol_now > 0 and v5 > 0 and dt5 >= 60.0:
                        expected_slice = qvol_now * (dt5 / 86400.0)
                        if expected_slice > 0:
                            win_pts = [(ts, v) for ts, _, v in ring if ts >= t5 and v > 0]
                            if len(win_pts) >= 3:
                                est_actual_slice = 0.0
                                for idx_w in range(1, len(win_pts)):
                                    dt_w = max(0.0, win_pts[idx_w][0] - win_pts[idx_w - 1][0])
                                    exp_w = win_pts[idx_w][1] * (dt_w / 86400.0)
                                    dv_w = win_pts[idx_w][1] - win_pts[idx_w - 1][1]
                                    # Clamp single-step negative roll-off anomalies to 0 instead of erasing later real volume steps
                                    est_actual_slice += max(0.0, dv_w + exp_w)
                            else:
                                est_actual_slice = max(0.0, (qvol_now - v5) + expected_slice)
                            pace = est_actual_slice / expected_slice
                            st["vol_pace_5m_mult"] = round(float(min(12.0, max(1.0, pace))), 2)
                    # Rolling 15m return once ring has >= 8m of history (no :00/:15/:30/:45 reset cliff)
                    t15, p15, _ = ring[0]
                    if p15 > 0 and (now_s - t15) >= 480.0:
                        st["change_15m_pct"] = round(((px - p15) / p15) * 100.0, 3)

            st["updated_ts"] = now_s
            ts_rec_ms = int(now_ms if now_ms is not None else now_s * 1000)
            if px > 0:
                self._record_tick_sample(sym, px, float(st.get("mark_price") or px), ts_rec_ms)
            self._refresh_symbol_liq_and_tags(sym, now_sec=now_s, now_ms=now_ms)
            accepted += 1
        if accepted:
            self.frame_counts["ticker"] += 1
        return accepted

    def ingest_mark_price_array(self, items: Any, now_ms: Optional[int] = None) -> int:
        """Process !markPrice@arr@1s payload."""
        rows = items if isinstance(items, list) else [items]
        accepted = 0
        for it in rows:
            if not isinstance(it, dict):
                continue
            sym = str(it.get("s", "")).upper()
            if not self._is_allowed(sym, it):
                continue
            st = self._ensure_state(sym)
            mark = float(it.get("p", st["mark_price"]) or 0.0)
            index = float(it.get("i", st["index_price"]) or 0.0)
            funding_raw = float(it.get("r", 0.0) or 0.0)
            st["mark_price"] = mark
            st["index_price"] = index
            st["basis_pct"] = round(((mark - index) / index * 100.0) if index > 0 else 0.0, 4)
            f_pct_now = round(funding_raw * 100.0, 4)
            st["funding_rate_pct"] = f_pct_now
            st["next_funding_ms"] = int(it.get("T", st["next_funding_ms"]) or 0)
            st["funding_interval_hours"] = self.client.get_symbol_funding_interval(sym)
            if st["last_price"] <= 0 and mark > 0:
                st["last_price"] = mark
            now_s = (float(now_ms) / 1000.0) if now_ms is not None else time.time()

            # Track 1H & 3H Funding Rate Velocity (detects rapid short/long crowding BEFORE extremes!)
            fring = self.funding_ring_3h.get(sym)
            if fring is None:
                fring = deque(maxlen=190)
                self.funding_ring_3h[sym] = fring
            if not fring or (now_s - fring[-1][0]) >= 60.0:
                fring.append((now_s, f_pct_now))
            while fring and (now_s - fring[0][0]) > 11_100.0:
                fring.popleft()
            if len(fring) >= 2:
                t1h, f1h = next(((ts, fv) for ts, fv in reversed(fring) if (now_s - ts) >= 3000.0), fring[0])
                vel_1h = round(f_pct_now - f1h, 4) if (now_s - t1h) >= 600.0 else 0.0
                vel_3h = round(f_pct_now - fring[0][1], 4) if (now_s - fring[0][0]) >= 3600.0 else vel_1h
                st["funding_vel_1h_pct"] = vel_1h
                st["funding_vel_3h_pct"] = vel_3h
                if vel_1h <= -0.015 or vel_3h <= -0.025:
                    st["funding_trend"] = "RAPID_SHORT_CROWDING"
                elif vel_1h >= 0.015 or vel_3h >= 0.025:
                    st["funding_trend"] = "RAPID_LONG_CROWDING"
                else:
                    st["funding_trend"] = "STABLE"

            st["updated_ts"] = now_s
            ts_mk_ms = int(now_ms if now_ms is not None else now_s * 1000)
            if mark > 0:
                self._record_tick_sample(sym, float(st.get("last_price") or mark), mark, ts_mk_ms)
            # Throttle tag/squeeze recomputation on 1s markPrice ticks to 2.5s in live mode (always immediate in unit tests)
            if now_ms is not None or (now_s - float(st.get("_last_tag_ts", 0.0))) >= 2.5:
                self._refresh_symbol_liq_and_tags(sym, now_sec=now_s, now_ms=now_ms)
            accepted += 1
        if accepted:
            self.frame_counts["markPrice"] += 1
        return accepted

    def ingest_force_order(
        self,
        payload: Any,
        ts_sec: Optional[float] = None,
        now_ms: Optional[int] = None,
    ) -> int:
        """
        Process !forceOrder@arr payload (handles single event object or array).
        S == "BUY"  => Short Liquidation (forced buy-to-cover)
        S == "SELL" => Long Liquidation (forced sell)
        """
        events = payload if isinstance(payload, list) else [payload]
        accepted = 0
        for ev in events:
            if not isinstance(ev, dict):
                continue
            order = ev.get("o", ev)
            if not isinstance(order, dict):
                continue
            sym = str(order.get("s", "")).upper()
            if order.get("st") == 2 or not self._is_allowed(sym, ev):
                continue
            side = str(order.get("S", "")).upper()
            qty = float(order.get("l") or order.get("z") or order.get("q") or 0.0)
            avg_px = float(order.get("ap", 0.0) or order.get("p", 0.0) or 0.0)
            usd_val = qty * avg_px
            if usd_val <= 0 or side not in ("BUY", "SELL"):
                continue

            ev_ts = ts_sec if ts_sec is not None else (float(ev.get("E", 0) or 0) / 1000.0 or time.time())
            win = self.liq_windows.get(sym)
            if win is None:
                win = LiquidationWindow()
                self.liq_windows[sym] = win
            win.add(side, usd_val, ts_sec=ev_ts)

            self._ensure_state(sym)
            self._refresh_symbol_liq_and_tags(sym, now_sec=ev_ts, now_ms=now_ms)
            accepted += 1
        if accepted:
            self.frame_counts["forceOrder"] += 1
        return accepted

    def _record_tick_sample(self, symbol: str, last_px: float, mark_px: float, ts_ms: int) -> None:
        ring = self.tick_rings.get(symbol)
        if ring is None:
            ring = deque(maxlen=90)
            self.tick_rings[symbol] = ring
        eff_last = last_px if last_px > 0 else mark_px
        eff_mark = mark_px if mark_px > 0 else eff_last
        if eff_last <= 0:
            return
        if ring and ring[-1][0] == ts_ms and ring[-1][1] == eff_last and ring[-1][2] == eff_mark:
            return
        ring.append((ts_ms, eff_last, eff_mark))
        cutoff = ts_ms - 120_000
        while ring and ring[0][0] < cutoff:
            ring.popleft()

    def get_price_envelope_since(
        self,
        symbol: str,
        since_ms: int,
        fallback_px: float,
        fallback_mark: Optional[float] = None,
        exclusive: bool = False,
        until_ms: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Return causal `[low, high]` last-price and mark-price envelopes strictly since `since_ms`
        (and never from future-skewed candle `open_ms > until_ms`) using 1s WS tick rings + 15m klines.
        """
        mk = float(fallback_mark) if (fallback_mark is not None and fallback_mark > 0) else fallback_px
        hi_last = fallback_px
        lo_last = fallback_px
        hi_mark = mk
        lo_mark = mk
        has_mark_ticks = False
        max_ms = int(until_ms) if (until_ms is not None and until_ms > 0) else None

        ring = self.tick_rings.get(symbol)
        if ring and since_ms > 0:
            for t_ms, l_p, m_p in ring:
                ok = (t_ms > since_ms) if exclusive else (t_ms >= since_ms)
                if max_ms is not None and t_ms > max_ms:
                    ok = False
                if ok and l_p > 0:
                    hi_last = max(hi_last, l_p)
                    lo_last = min(lo_last, l_p)
                    if m_p > 0:
                        hi_mark = max(hi_mark, m_p)
                        lo_mark = min(lo_mark, m_p)
                        has_mark_ticks = True

        kbuf_15 = self.kline_15m_buffers.get(symbol)
        if kbuf_15 and since_ms > 0:
            for b in kbuf_15:
                b_open = int(
                    b.get("local_open_ms")
                    or b.get("open_ms")
                    or b.get("open_time")
                    or (int(b.get("time", 0) or 0) * 1000)
                )
                in_win = (b_open > since_ms) if exclusive else (b_open >= since_ms)
                if max_ms is not None and b_open > max_ms:
                    in_win = False
                if in_win:
                    b_hi = float(b.get("high", fallback_px) or fallback_px)
                    b_lo = float(b.get("low", fallback_px) or fallback_px)
                    hi_last = max(hi_last, b_hi)
                    lo_last = min(lo_last, b_lo)
                    # Only backfill mark_high/mark_low from closed Last-Price klines if 1s Mark-Price tick_rings had no ticks
                    if not has_mark_ticks and b.get("is_closed"):
                        hi_mark = max(hi_mark, b_hi)
                        lo_mark = min(lo_mark, b_lo)

        return {
            "high": hi_last,
            "low": lo_last,
            "mark_high": hi_mark,
            "mark_low": lo_mark,
        }

    def _refresh_symbol_liq_and_tags(
        self,
        symbol: str,
        now_sec: Optional[float] = None,
        now_ms: Optional[int] = None,
    ) -> List[str]:
        st = self._ensure_state(symbol)
        st["_last_tag_ts"] = now_sec if now_sec is not None else time.time()
        win = self.liq_windows.get(symbol)
        if win:
            totals = win.totals(now_sec=now_sec)
            st.update(totals)
        st["squeeze_intel"] = evaluate_squeeze_lifecycle(st, min_volume_usdt=self.min_volume_usdt, now_ms=now_ms)
        prev_tags = set(st.get("anomalies", []))
        new_tags = classify_radar_anomalies(st, min_volume_usdt=self.min_volume_usdt, now_ms=now_ms)
        st["anomalies"] = new_tags

        # Trigger immediate high-priority alert callback if newly firing
        if self.on_alert:
            for important in ("SHORT_SQUEEZE", "LONG_SQUEEZE", "SWEEP_CONFIRMED"):
                if important in new_tags and important not in prev_tags:
                    self._maybe_schedule_alert(symbol, important, st)
        return new_tags

    def _maybe_schedule_alert(self, symbol: str, alert_type: str, st: Dict[str, Any]) -> None:
        now = time.time()
        key = (symbol, alert_type)
        last = self._alert_cooldowns.get(key, 0.0)
        if (now - last) < self._alert_cooldown_sec:
            return
        self._alert_cooldowns[key] = now
        if self.on_alert:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self.on_alert(
                        {
                            "symbol": symbol,
                            "alert_type": alert_type,
                            "price": st.get("last_price", 0.0),
                            "change_24h_pct": st.get("change_24h_pct", 0.0),
                            "funding_rate_pct": st.get("funding_rate_pct", 0.0),
                            "short_liq_15m_usd": st.get("short_liq_15m_usd", 0.0),
                            "long_liq_15m_usd": st.get("long_liq_15m_usd", 0.0),
                            "timestamp": int(now * 1000),
                        }
                    )
                )
            except RuntimeError:
                pass

    # ------------------------------------------------------------------
    # Tier 2: Dynamic 30-Coin Active Deep-Scan Roster Assembly
    # ------------------------------------------------------------------
    def rebuild_active_roster(self) -> Dict[str, str]:
        """
        Assemble the Stratified Active Deep-Scan Roster (up to 60 symbols across all 522 perps):
          1. User's Pinned Watchlist (PINNED)
          2. Live Squeeze / Coiling / Liquidation Cascade symbols (AUTO-SQUEEZE)
          3. Top Institutional Volume Majors & Large-Caps (AUTO-VOLUME)
          4. Healthy Non-Overextended Trend & Coil Leaders (AUTO-TREND)
          5. Active Mid-Cap Momentum ($5M-$35M vol) (AUTO-MIDCAP)
          6. Top Tradeable 24h Gainers & Losers (AUTO-GAINER / AUTO-LOSER)
        """
        roster: Dict[str, str] = {}
        cap = config.ACTIVE_ROSTER_MAX

        def _try_add(sym: str, source: str) -> None:
            if len(roster) >= cap:
                return
            if sym in roster:
                return
            if self.valid_symbols and sym not in self.valid_symbols:
                return
            roster[sym] = source

        # 1. Pinned symbols first
        for sym in self.pinned_symbols:
            _try_add(sym.upper(), "PINNED")

        all_states = list(self.market_state.values())

        # 2. Live Squeeze, Coiling Squeeze, Exhaustion Reversal, or Liquidation Burst symbols
        squeeze_candidates = [
            s
            for s in all_states
            if (
                any(t in s.get("anomalies", []) for t in ("SHORT_SQUEEZE", "LONG_SQUEEZE", "LIQ_CASCADE"))
                or int(s.get("squeeze_intel", {}).get("score", 0)) >= 66
            )
            and float(s.get("quote_volume_24h", 0.0) or 0.0) >= max(4_000_000.0, self.min_volume_usdt * 0.5)
        ]
        squeeze_candidates.sort(
            key=lambda s: (
                1 if any(t in s.get("anomalies", []) for t in ("SHORT_SQUEEZE", "LONG_SQUEEZE", "LIQ_CASCADE")) else 0,
                int(s.get("squeeze_intel", {}).get("score", 0)),
                float(s.get("short_liq_15m_usd", 0.0)) + float(s.get("long_liq_15m_usd", 0.0)),
            ),
            reverse=True,
        )
        for s in squeeze_candidates[:12]:
            _try_add(s["symbol"], "AUTO-SQUEEZE")

        liquid = [
            s for s in all_states if float(s.get("quote_volume_24h", 0.0) or 0.0) >= self.min_volume_usdt
        ]

        # 3. Top 12 Institutional Volume Leaders FIRST (ensures BNB, XRP, SUI, LINK, AVAX, DOGE, etc. are never starved!)
        vol_leaders = sorted(
            [s for s in liquid if s["symbol"] not in roster],
            key=lambda s: float(s.get("quote_volume_24h", 0.0)),
            reverse=True,
        )[:12]
        for s in vol_leaders:
            _try_add(s["symbol"], "AUTO-VOLUME")

        # 4. Top 14 Steady Trend & Pullback Leaders (2.5% <= |24h chg| <= 20%, clean trend without parabolic blow-off)
        trend_leaders = sorted(
            [
                s
                for s in liquid
                if s["symbol"] not in roster
                and 2.5 <= abs(float(s.get("change_24h_pct", 0.0))) <= 20.0
            ],
            key=lambda s: (
                float(s.get("vol_pace_5m_mult", 1.0) or 1.0) * 2.5
                + abs(float(s.get("change_15m_pct", 0.0) or 0.0)) * 2.0
                + min(6.0, float(s.get("quote_volume_24h", 0.0) or 0.0) / 25_000_000.0)
            ),
            reverse=True,
        )[:14]
        for s in trend_leaders:
            _try_add(s["symbol"], "AUTO-TREND")

        # 5. Top 8 Active Mid-Cap Momentum Coins ($5M - $40M 24h volume with live 5m/15m activity)
        midcaps = sorted(
            [
                s
                for s in liquid
                if s["symbol"] not in roster
                and float(s.get("quote_volume_24h", 0.0) or 0.0) <= 45_000_000.0
                and abs(float(s.get("change_24h_pct", 0.0) or 0.0)) <= 32.0
            ],
            key=lambda s: (
                abs(float(s.get("change_5m_pct", 0.0) or 0.0)) * 3.0
                + abs(float(s.get("change_15m_pct", 0.0) or 0.0)) * 1.8
                + float(s.get("vol_pace_5m_mult", 1.0) or 1.0) * 2.0
            ),
            reverse=True,
        )[:8]
        for s in midcaps:
            _try_add(s["symbol"], "AUTO-MIDCAP")

        # 6. Top 8 Tradeable 24h Gainers & Top 8 Tradeable 24h Losers (preferring non-blown-off <45% movers first)
        gainers = sorted(
            [s for s in liquid if float(s.get("change_24h_pct", 0.0)) > 0 and s["symbol"] not in roster],
            key=lambda s: (
                1 if float(s.get("change_24h_pct", 0.0)) <= 45.0 else 0,
                float(s.get("change_24h_pct", 0.0)),
            ),
            reverse=True,
        )[:8]
        for s in gainers:
            _try_add(s["symbol"], "AUTO-GAINER")

        losers = sorted(
            [s for s in liquid if float(s.get("change_24h_pct", 0.0)) < 0 and s["symbol"] not in roster],
            key=lambda s: (
                1 if float(s.get("change_24h_pct", 0.0)) >= -40.0 else 0,
                abs(float(s.get("change_24h_pct", 0.0))),
            ),
            reverse=True,
        )[:8]
        for s in losers:
            _try_add(s["symbol"], "AUTO-LOSER")

        self.active_roster = roster
        return roster

    # ------------------------------------------------------------------
    # Tier 1 & Tier 2 Background Loops
    # ------------------------------------------------------------------
    async def start(self) -> None:
        self._stop_evt.clear()
        meta = await self.client.get_exchange_info()
        await self.client.get_funding_info()
        self.set_valid_symbols(set(meta.keys()))

        # Ensure pinned symbols have state entries immediately
        for sym in self.pinned_symbols:
            if sym in self.valid_symbols:
                self._ensure_state(sym)
        self.rebuild_active_roster()

        self._tasks = [
            asyncio.create_task(self._tier1_ws_loop(), name="radar-tier1-ws"),
            asyncio.create_task(self._tier2_ws_loop(), name="radar-tier2-ws"),
            asyncio.create_task(self._roster_and_deep_scan_loop(), name="radar-deep-scan"),
        ]

    async def stop(self) -> None:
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

    async def _tier1_ws_loop(self) -> None:
        streams = "!ticker@arr/!markPrice@arr@1s/!forceOrder@arr"
        backoff = 1.0
        first_roster_built = False
        while not self._stop_evt.is_set():
            try:
                session = await self.client.ensure_session()
                ws, url = await connect_binance_stream(session, streams)
                self.tier1_connected_url = url
                logger.info("Tier 1 Whole-Market Radar connected -> %s", url)
                backoff = 1.0
                try:
                    async for msg in ws:
                        if self._stop_evt.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            payload = json.loads(msg.data)
                            stream_name = str(payload.get("stream", ""))
                            data = payload.get("data", payload)
                            if "ticker" in stream_name:
                                self.ingest_ticker_array(data)
                                if not first_roster_built and len(self.market_state) >= 20:
                                    first_roster_built = True
                                    self.rebuild_active_roster()
                                    await self._sync_tier2_subscriptions()
                            elif "markPrice" in stream_name:
                                self.ingest_mark_price_array(data)
                            elif "forceOrder" in stream_name:
                                self.ingest_force_order(data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.warning("Tier 1 Radar WS dropped (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.8, 15.0)

    async def _tier2_ws_loop(self) -> None:
        """Secondary /market/stream connection managing dynamic <symbol>@kline_15m subscriptions."""
        backoff = 1.5
        while not self._stop_evt.is_set():
            try:
                if not self.active_roster:
                    await asyncio.sleep(1.0)
                    continue
                initial_syms = list(self.active_roster.keys())[: config.ACTIVE_ROSTER_MAX]
                streams_q = "/".join(f"{s.lower()}@kline_15m" for s in initial_syms)
                session = await self.client.ensure_session()
                ws, url = await connect_binance_stream(session, streams_q)
                self._tier2_ws = ws
                self.tier2_connected_url = url
                self.subscribed_15m = set(initial_syms)
                # Immediately sync in case Tier 1 expanded active_roster during handshake
                await self._sync_tier2_subscriptions()
                logger.info(
                    "Tier 2 Deep-Scan @kline_15m connected (%d subscribed coins) -> %s",
                    len(self.subscribed_15m),
                    url,
                )
                backoff = 1.5
                try:
                    async for msg in ws:
                        if self._stop_evt.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            payload = json.loads(msg.data)
                            data = payload.get("data", payload)
                            if isinstance(data, dict) and data.get("e") == "kline":
                                self._ingest_tier2_kline(data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    self._tier2_ws = None
                    self.subscribed_15m.clear()
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.warning("Tier 2 WS dropped (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.8, 15.0)

    async def _sync_tier2_subscriptions(self) -> None:
        ws = self._tier2_ws
        if ws is None or ws.closed:
            return
        desired = set(list(self.active_roster.keys())[: config.ACTIVE_ROSTER_MAX])
        to_unsub = sorted(self.subscribed_15m - desired)
        to_sub = sorted(desired - self.subscribed_15m)

        try:
            if to_unsub:
                self._sub_req_id += 1
                await ws.send_json(
                    {
                        "method": "UNSUBSCRIBE",
                        "params": [f"{s.lower()}@kline_15m" for s in to_unsub],
                        "id": self._sub_req_id,
                    }
                )
                self.subscribed_15m -= set(to_unsub)
            if to_sub:
                self._sub_req_id += 1
                await ws.send_json(
                    {
                        "method": "SUBSCRIBE",
                        "params": [f"{s.lower()}@kline_15m" for s in to_sub],
                        "id": self._sub_req_id,
                    }
                )
                self.subscribed_15m |= set(to_sub)
        except Exception as exc:
            logger.debug("Tier 2 dynamic subscribe/unsubscribe failed: %s", exc)

    def _ingest_tier2_kline(self, data: Dict[str, Any]) -> None:
        sym = str(data.get("s", "")).upper()
        if not sym or not self._is_allowed(sym):
            return
        candle = parse_ws_kline(data.get("k", {}), event_ms=int(data.get("E") or 0))
        buf = self.kline_15m_buffers.setdefault(sym, [])
        c_time = int(candle["time"])
        if buf:
            last_t = int(buf[-1]["time"])
            if c_time < last_t:
                return
            if c_time == last_t:
                buf[-1] = candle
            else:
                # Guard against multi-hour missing-candle gaps if a rotated-out symbol re-subscribes later
                if (c_time - last_t) > 1800:
                    buf.clear()
                buf.append(candle)
                if len(buf) > 180:
                    del buf[:-180]
        else:
            buf.append(candle)

        self.frame_counts["kline_15m"] += 1
        now_s = time.time()
        if candle.get("is_closed") or (now_s - self._last_15m_eval_ts.get(sym, 0.0)) >= 12.0:
            self._last_15m_eval_ts[sym] = now_s
            self._evaluate_15m_buffer(sym)
        else:
            st = self._ensure_state(sym)
            op = float(candle["open"])
            cl = float(candle["close"])
            bar_chg = round(((cl - op) / max(op, 1e-12)) * 100.0, 3)
            st["candle_15m_change_pct"] = bar_chg
            if not self.price_ring_15m.get(sym):
                st["change_15m_pct"] = bar_chg

    def _evaluate_15m_buffer(self, symbol: str) -> None:
        buf = self.kline_15m_buffers.get(symbol, [])
        if len(buf) < 5:
            return
        st = self._ensure_state(symbol)
        c_now = buf[-1]
        op = float(c_now["open"])
        cl = float(c_now["close"])
        bar_chg = round(((cl - op) / max(op, 1e-12)) * 100.0, 3)
        st["candle_15m_change_pct"] = bar_chg
        if not self.price_ring_15m.get(symbol):
            st["change_15m_pct"] = bar_chg

        if len(buf) >= 22:
            tf = analyze_timeframe(buf, "15m", lightweight=True)
            summary = tf.get("summary", {})
            struct = tf.get("structure", {})
            st["rvol_15m"] = float(summary.get("effective_rvol", summary.get("rvol", 1.0)) or 1.0)
            st["rsi_15m"] = float(summary.get("rsi14", 50.0) or 50.0)
            st["local_breakout_15m"] = str(summary.get("local_breakout", "NONE"))
            sweeps = struct.get("sweeps", [])
            bos = struct.get("bos_choch", [])
            fvgs = struct.get("fvgs", [])
            wh_rev = struct.get("whale_reversals") or {}
            has_wh_rev = wh_rev.get("signal") in ("TOP_REVERSAL", "BOTTOM_REVERSAL") and int(wh_rev.get("bars_ago", 99)) <= 3
            recent_cutoff = int(buf[-3]["time"])
            st["has_15m_whale_reversal"] = bool(has_wh_rev)
            st["whale_reversal_15m"] = wh_rev.get("signal", "NONE") if has_wh_rev else "NONE"
            st["has_15m_sweep"] = bool(has_wh_rev or any(int(s["time"]) >= recent_cutoff for s in sweeps))
            st["has_15m_bos_fvg"] = bool(
                any(int(b["to_time"]) >= recent_cutoff for b in bos) and len(fvgs) > 0
            )
        self._refresh_symbol_liq_and_tags(symbol)

    async def _roster_and_deep_scan_loop(self) -> None:
        """Every 60s rebuilds the 30-coin roster and seeds 15m/4h/1d S/R + OI staggered safely."""
        await asyncio.sleep(3.0)
        while not self._stop_evt.is_set():
            try:
                await self.client.get_exchange_info()
                self.set_valid_symbols(set(self.client.symbols_meta.keys()))
                self.rebuild_active_roster()
                await self._sync_tier2_subscriptions()

                # Staggered seeding for active roster symbols
                roster_syms = list(self.active_roster.keys())
                for sym in roster_syms:
                    if self._stop_evt.is_set() or self.client.is_weight_high():
                        break
                    await self._seed_deep_scan_symbol(sym)
                    await asyncio.sleep(0.35)  # Gentle pacing well below IP weight limits
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Deep-scan cycle warning: %s", exc)

            # Wait up to ROSTER_REFRESH_SEC
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=config.ROSTER_REFRESH_SEC)
            except asyncio.TimeoutError:
                pass

    async def _seed_deep_scan_symbol(self, symbol: str) -> None:
        try:
            if len(self.kline_15m_buffers.get(symbol, [])) < 25:
                k15 = await self.client.get_klines(symbol, "15m", limit=80)
                if k15:
                    self.kline_15m_buffers[symbol] = k15
                    self._evaluate_15m_buffer(symbol)

            k4h, k1d = await self.client.get_macro_klines_cached(symbol)
            st = self._ensure_state(symbol)
            px = float(st.get("last_price") or (k4h[-1]["close"] if k4h else 0.0))
            if px > 0 and (k4h or k1d):
                macro = analyze_silent_macro(k4h, k1d, px)
                st["bias_1d"] = macro["bias_1d"]
                st["trend_4h"] = macro["trend_4h"]
                st["stretch_4h_ma25_pct"] = float(macro.get("stretch_4h_ma25_pct", 0.0) or 0.0)
                # Also consider within 0.35% of nearest 4H/1D zone as actionable zone test
                near_zone = bool(macro["in_macro_zone"])
                for z in (macro.get("nearest_floor"), macro.get("nearest_ceiling")):
                    if z and abs(float(z["distance_pct"])) <= 0.45:
                        near_zone = True
                st["in_macro_zone"] = near_zone

            deriv = await self.client.get_derivatives_positioning(symbol)
            st["oi_delta_5m_pct"] = round(float(deriv.get("oi_delta_5m_pct", 0.0) or 0.0), 2)
            st["oi_delta_1h_pct"] = round(float(deriv.get("oi_delta_1h_pct", 0.0) or 0.0), 2)
            self._refresh_symbol_liq_and_tags(symbol)
        except Exception as exc:
            logger.debug("Seed skipped for %s: %s", symbol, exc)

    # ------------------------------------------------------------------
    # UI Serialization for Bottom Scanner Drawer
    # ------------------------------------------------------------------
    def compute_market_breadth(self) -> Dict[str, Any]:
        """
        Compute live Whole-Market Breadth & Regime across the Top 100 liquid USDT Perpetuals:
          - % Above 24h VWAP
          - % 24h Advancers & 15m Impulse Advancers
          - Median Funding Rate & Total 15m Forced Liquidations ($)
          - Classifies Day Type: BULL_TREND_DAY, BEAR_TREND_DAY, CHOP_RANGE_DAY, LIQUIDATION_CASCADE_DAY, BALANCED_ROTATION
        """
        liquid_pool = sorted(
            [s for s in self.market_state.values() if float(s.get("last_price", 0.0) or 0.0) > 0],
            key=lambda s: float(s.get("quote_volume_24h", 0.0) or 0.0),
            reverse=True,
        )[:100]
        n = len(liquid_pool)
        if n < 5:
            return {
                "sample_coins": n,
                "above_vwap_pct": 50.0,
                "advancers_24h_pct": 50.0,
                "advancers_15m_pct": 50.0,
                "median_funding_pct": 0.0,
                "total_liq_15m_usd": 0.0,
                "regime": "WARMING_UP",
                "badge": "🌐 BREADTH WARMING UP",
                "guidance": "Syncing whole-market 522-coin breadth...",
            }

        above_vwap = sum(
            1
            for s in liquid_pool
            if float(s.get("vwap_24h", 0.0) or 0.0) > 0 and float(s["last_price"]) >= float(s["vwap_24h"])
        )
        vwap_denom = max(1, sum(1 for s in liquid_pool if float(s.get("vwap_24h", 0.0) or 0.0) > 0))
        above_vwap_pct = round((above_vwap / vwap_denom) * 100.0, 1) if vwap_denom >= 5 else round(
            (sum(1 for s in liquid_pool if float(s.get("change_24h_pct", 0.0) or 0.0) > 0) / n) * 100.0, 1
        )
        adv_24h_pct = round((sum(1 for s in liquid_pool if float(s.get("change_24h_pct", 0.0) or 0.0) > 0) / n) * 100.0, 1)
        adv_15m_pct = round((sum(1 for s in liquid_pool if float(s.get("change_15m_pct", 0.0) or 0.0) > 0) / n) * 100.0, 1)
        funds = sorted(float(s.get("funding_rate_pct", 0.0) or 0.0) for s in liquid_pool)
        med_fund = round(funds[len(funds) // 2], 4)
        now_s_b = time.time()
        tot_s_liq = 0.0
        tot_l_liq = 0.0
        for sym_b, s_b in self.market_state.items():
            win_b = self.liq_windows.get(sym_b)
            if win_b is not None:
                lt = win_b.totals(now_s_b)
                s_b["short_liq_15m_usd"] = round(lt["short_liq_15m_usd"], 2)
                s_b["long_liq_15m_usd"] = round(lt["long_liq_15m_usd"], 2)
                tot_s_liq += lt["short_liq_15m_usd"]
                tot_l_liq += lt["long_liq_15m_usd"]
            else:
                tot_s_liq += float(s_b.get("short_liq_15m_usd", 0.0) or 0.0)
                tot_l_liq += float(s_b.get("long_liq_15m_usd", 0.0) or 0.0)
        tot_liq_15m = round(tot_s_liq + tot_l_liq, 0)
        avg_abs_24h = sum(abs(float(s.get("change_24h_pct", 0.0) or 0.0)) for s in liquid_pool) / n

        if tot_liq_15m >= 3_500_000.0:
            dom_liq = "Long Flush" if tot_l_liq >= tot_s_liq else "Short Squeeze"
            regime = "LIQUIDATION_CASCADE_DAY"
            badge = f"⚡ CASCADE DAY ({dom_liq} ${tot_liq_15m / 1e6:.1f}M/15m)"
            guidance = f"High forced liquidations (${tot_liq_15m / 1e6:.1f}M/15m): Trade post-sweep reclaims with reduced leverage; never chase mid-candle."
        elif above_vwap_pct >= 66.0 and adv_24h_pct >= 64.0:
            regime = "BULL_TREND_DAY"
            badge = f"🟢 BULL TREND DAY ({above_vwap_pct:.0f}% > VWAP)"
            guidance = f"Broad Risk-On Trend ({adv_24h_pct:.0f}% green): Favor LONG trend pullbacks (E1/E2) & Alpha Leaders; only short confirmed exhausted blow-offs."
        elif above_vwap_pct <= 34.0 and adv_24h_pct <= 36.0:
            regime = "BEAR_TREND_DAY"
            badge = f"🔴 BEAR TREND DAY ({100 - above_vwap_pct:.0f}% < VWAP)"
            guidance = f"Broad Risk-Off Trend ({100 - adv_24h_pct:.0f}% red): Favor SHORT lower-high bounces & Weak Laggards; only long deep 90D/PDL/PWL sweeps."
        elif 40.0 <= above_vwap_pct <= 60.0 and avg_abs_24h <= 4.2:
            regime = "CHOP_RANGE_DAY"
            badge = f"⚖️ CHOP / RANGE DAY ({above_vwap_pct:.0f}% > VWAP)"
            guidance = "Rotational Chop Day: Skip mid-range breakouts! Trade strictly PDH/PDL/PWH/PWL liquidity sweeps & resting E1/E2 limits."
        else:
            regime = "BALANCED_ROTATION"
            badge = f"🧭 TWO-WAY ROTATION ({above_vwap_pct:.0f}% > VWAP)"
            guidance = "Two-sided sector rotation: Focus on idiosyncratic Relative Strength leaders (Long) & Weakest Laggards (Short)."

        return {
            "sample_coins": n,
            "above_vwap_pct": above_vwap_pct,
            "advancers_24h_pct": adv_24h_pct,
            "advancers_15m_pct": adv_15m_pct,
            "median_funding_pct": med_fund,
            "total_liq_15m_usd": tot_liq_15m,
            "short_liq_15m_usd": round(tot_s_liq, 0),
            "long_liq_15m_usd": round(tot_l_liq, 0),
            "regime": regime,
            "badge": badge,
            "guidance": guidance,
        }

    def get_drawer_snapshot(self) -> Dict[str, Any]:
        """Return structured rows for the Frontend Scanner Drawer tabs across ALL 522 USDT perpetuals."""
        now_sec = time.time()
        now_ms = int(now_sec * 1000)
        rows: List[Dict[str, Any]] = []

        # Include all active roster coins + top gainers/losers + ALL high-conviction squeeze/coiling/exhaustion perps market-wide!
        included: Dict[str, str] = dict(self.active_roster)
        all_states = list(self.market_state.values())
        liquid = [
            s for s in all_states if float(s.get("quote_volume_24h", 0.0) or 0.0) >= self.min_volume_usdt
        ]
        for s in sorted(liquid, key=lambda x: float(x.get("change_24h_pct", 0.0)), reverse=True)[:12]:
            included.setdefault(s["symbol"], "AUTO-GAINER")
        for s in sorted(liquid, key=lambda x: float(x.get("change_24h_pct", 0.0)))[:12]:
            included.setdefault(s["symbol"], "AUTO-LOSER")

        # Scan the ENTIRE 522-coin market for Firing Squeezes, Getting-Ready Coils, and Exhausted Reversals
        market_squeezes = [
            s
            for s in all_states
            if s.get("squeeze_intel", {}).get("phase", "NEUTRAL") != "NEUTRAL"
            and float(s.get("quote_volume_24h", 0.0) or 0.0) >= max(5_000_000.0, self.min_volume_usdt * 0.25)
        ]
        market_squeezes.sort(key=lambda s: int(s.get("squeeze_intel", {}).get("score", 0)), reverse=True)
        for s in market_squeezes[:45]:
            stg = s["squeeze_intel"]["stage"]
            src = "AUTO-SQUEEZE" if stg == "FIRING" else ("SQZ-READY" if stg == "GETTING_READY" else "EXHAUSTED")
            included.setdefault(s["symbol"], src)

        for sym, source in included.items():
            st = self._ensure_state(sym)
            self._refresh_symbol_liq_and_tags(sym, now_sec=now_sec, now_ms=now_ms)
            meta = self.client.symbols_meta.get(sym, {})
            sq = st.get("squeeze_intel") or evaluate_squeeze_lifecycle(st, self.min_volume_usdt, now_ms)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            px_now = float(st.get("last_price", 0.0) or 0.0)
            pos_24h = round(((px_now - lo24) / (hi24 - lo24) * 100.0), 1) if (px_now > 0 and hi24 > lo24 > 0) else 50.0
            rows.append(
                {
                    "symbol": sym,
                    "pinned": sym in self.pinned_symbols,
                    "in_active_roster": sym in self.active_roster,
                    "source_tag": "PINNED" if sym in self.pinned_symbols else source,
                    "last_price": st["last_price"],
                    "price_precision": meta.get("pricePrecision", 4),
                    "change_24h_pct": round(float(st["change_24h_pct"]), 2),
                    "change_15m_pct": round(float(st["change_15m_pct"]), 2),
                    "change_5m_pct": round(float(st.get("change_5m_pct", 0.0)), 2),
                    "pos_24h_pct": pos_24h,
                    "quote_volume_24h": round(float(st["quote_volume_24h"]), 0),
                    "basis_pct": round(float(st["basis_pct"]), 3),
                    "funding_rate_pct": round(float(st["funding_rate_pct"]), 4),
                    "funding_interval_hours": int(st["funding_interval_hours"]),
                    "next_funding_ms": int(st["next_funding_ms"]),
                    "short_liq_15m_usd": float(st["short_liq_15m_usd"]),
                    "long_liq_15m_usd": float(st["long_liq_15m_usd"]),
                    "short_liq_5m_usd": float(st["short_liq_5m_usd"]),
                    "long_liq_5m_usd": float(st["long_liq_5m_usd"]),
                    "rvol_15m": round(float(st["rvol_15m"]), 2),
                    "rsi_15m": round(float(st.get("rsi_15m", 50.0)), 1),
                    "bias_1d": st["bias_1d"],
                    "trend_4h": st["trend_4h"],
                    "in_macro_zone": bool(st["in_macro_zone"]),
                    "oi_delta_1h_pct": float(st["oi_delta_1h_pct"]),
                    "squeeze_intel": sq,
                    "anomalies": list(st["anomalies"]),
                }
            )

        # Sort: Pinned -> Highest Squeeze Score -> Active Sweeps -> Abs 24h % move
        def _sort_key(r: Dict[str, Any]) -> Tuple[int, int, int, float]:
            sq_sc = int(r.get("squeeze_intel", {}).get("score", 0))
            has_hi_alert = int(
                any(
                    a in r["anomalies"]
                    for a in ("SHORT_SQUEEZE", "LONG_SQUEEZE", "LIQ_CASCADE", "SWEEP_CONFIRMED")
                )
            )
            return (int(r["pinned"]), 1 if sq_sc >= 62 else 0, max(sq_sc, has_hi_alert * 60), abs(float(r["change_24h_pct"])))

        rows.sort(key=_sort_key, reverse=True)

        squeeze_board = {
            "going_long_count": sum(1 for r in rows if r["squeeze_intel"]["action_side"] == "LONG"),
            "going_short_count": sum(1 for r in rows if r["squeeze_intel"]["action_side"] == "SHORT"),
            "getting_ready_count": sum(1 for r in rows if r["squeeze_intel"]["stage"] == "GETTING_READY"),
            "firing_count": sum(1 for r in rows if r["squeeze_intel"]["stage"] == "FIRING"),
            "exhausted_count": sum(1 for r in rows if r["squeeze_intel"]["stage"] == "EXHAUSTED"),
        }

        return {
            "min_volume_usdt": self.min_volume_usdt,
            "pinned_symbols": self.pinned_symbols,
            "active_roster_count": len(self.active_roster),
            "subscribed_15m_count": len(self.subscribed_15m),
            "tracked_market_symbols": len(self.market_state),
            "whitelisted_usdt_perps": len(self.valid_symbols),
            "frame_counts": dict(self.frame_counts),
            "tier1_url": self.tier1_connected_url,
            "tier2_url": self.tier2_connected_url,
            "market_breadth": self.compute_market_breadth(),
            "squeeze_board": squeeze_board,
            "rows": rows,
        }

    def get_squeeze_page_snapshot(self, min_vol_override: Optional[float] = None) -> Dict[str, Any]:
        """
        Full-Market Squeeze, Coiling & Exhaustion Command Center Snapshot across ALL 522 USDT Perpetuals.
        Separates every active opportunity into Going LONG vs Going SHORT and Firing / Getting Ready / Exhausted.
        """
        now_sec = time.time()
        now_ms = int(now_sec * 1000)
        eff_min_vol = float(min_vol_override) if min_vol_override is not None else 0.0

        playbooks = {
            "FIRING_SHORT_SQUEEZE": "GOING LONG • Buy 3m/5m EMA retest or local high break; ride forced short covering",
            "GETTING_READY_LONG": "READY LONG • Shorts trapped underwater; accumulate near VWAP / SSL before breakout",
            "EXHAUSTED_DOWN_LONG_NEXT": "REVERSAL LONG • Dump capitulated & late shorts crowded; buy higher-low reclaim",
            "FIRING_LONG_SQUEEZE": "GOING SHORT • Sell 3m/5m bounce; ride forced long liquidations into lower SSL",
            "GETTING_READY_SHORT": "READY SHORT • Crowded longs paying funding & stalling; short breakdown below VWAP",
            "EXHAUSTED_UP_SHORT_NEXT": "REVERSAL SHORT • Pump blown-off & rolling over; fade lower-high into trapped longs",
        }

        all_rows: List[Dict[str, Any]] = []
        for sym, st in list(self.market_state.items()):
            vol24 = float(st.get("quote_volume_24h", 0.0) or 0.0)
            if eff_min_vol > 0.0 and 0.0 < vol24 < eff_min_vol:
                continue
            win_sq = self.liq_windows.get(sym)
            if win_sq is not None:
                lt_sq = win_sq.totals(now_sec)
                st["short_liq_15m_usd"] = round(lt_sq["short_liq_15m_usd"], 2)
                st["long_liq_15m_usd"] = round(lt_sq["long_liq_15m_usd"], 2)
            sq = evaluate_squeeze_lifecycle(st, min_volume_usdt=eff_min_vol, now_ms=now_ms)
            if eff_min_vol <= 0.0:
                st["squeeze_intel"] = sq
            if sq["phase"] == "NEUTRAL":
                continue

            meta = self.client.symbols_meta.get(sym, {})
            px = float(st.get("last_price", 0.0) or 0.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)
            pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (px > 0 and hi24 > lo24 > 0) else 50.0
            off_hi = round(((px - hi24) / hi24 * 100.0), 2) if (px > 0 and hi24 > 0) else 0.0
            off_lo = round(((px - lo24) / lo24 * 100.0), 2) if (px > 0 and lo24 > 0) else 0.0

            all_rows.append(
                {
                    "symbol": sym,
                    "pinned": sym in self.pinned_symbols,
                    "last_price": px,
                    "price_precision": meta.get("pricePrecision", 4),
                    "high_24h": hi24,
                    "low_24h": lo24,
                    "vwap_24h": vwap24,
                    "pos_24h_pct": max(0.0, min(100.0, pos24)),
                    "off_high_24h_pct": off_hi,
                    "off_low_24h_pct": off_lo,
                    "change_5m_pct": round(float(st.get("change_5m_pct", 0.0)), 2),
                    "change_15m_pct": round(float(st.get("change_15m_pct", 0.0)), 2),
                    "change_24h_pct": round(float(st.get("change_24h_pct", 0.0)), 2),
                    "quote_volume_24h": round(vol24, 0),
                    "funding_rate_pct": round(float(st.get("funding_rate_pct", 0.0)), 4),
                    "funding_interval_hours": int(st.get("funding_interval_hours", 8)),
                    "basis_pct": round(float(st.get("basis_pct", 0.0)), 3),
                    "short_liq_15m_usd": round(float(st.get("short_liq_15m_usd", 0.0)), 2),
                    "long_liq_15m_usd": round(float(st.get("long_liq_15m_usd", 0.0)), 2),
                    "oi_delta_1h_pct": round(float(st.get("oi_delta_1h_pct", 0.0)), 2),
                    "bias_1d": st.get("bias_1d", "—"),
                    "trend_4h": st.get("trend_4h", "—"),
                    "squeeze_intel": sq,
                    "playbook": playbooks.get(sq["phase"], "Monitor liquidity sweep confirmation"),
                }
            )

        stage_priority = {"FIRING": 3, "EXHAUSTED": 2, "GETTING_READY": 2, "NONE": 0}
        all_rows.sort(
            key=lambda r: (
                int(r["squeeze_intel"]["score"]),
                stage_priority.get(r["squeeze_intel"]["stage"], 0),
                abs(float(r["funding_rate_pct"])),
            ),
            reverse=True,
        )

        going_long = [r for r in all_rows if r["squeeze_intel"]["action_side"] == "LONG"]
        going_short = [r for r in all_rows if r["squeeze_intel"]["action_side"] == "SHORT"]

        return {
            "timestamp_ms": now_ms,
            "min_volume_usdt": eff_min_vol,
            "summary": {
                "tracked_perps": len(self.market_state),
                "whitelisted_perps": len(self.valid_symbols),
                "total_setups": len(all_rows),
                "going_long_count": len(going_long),
                "going_short_count": len(going_short),
                "firing_count": sum(1 for r in all_rows if r["squeeze_intel"]["stage"] == "FIRING"),
                "getting_ready_count": sum(1 for r in all_rows if r["squeeze_intel"]["stage"] == "GETTING_READY"),
                "exhausted_count": sum(1 for r in all_rows if r["squeeze_intel"]["stage"] == "EXHAUSTED"),
            },
            "going_long": going_long[:40],
            "going_short": going_short[:40],
            "rows": all_rows[:80],
        }
