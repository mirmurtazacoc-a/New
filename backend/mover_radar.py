"""
Market-Wide Next-Long & Next-Short Ignition Radar Engine (backend/mover_radar.py)

Specifically engineered to catch `TAG/USDT`-style stealth accumulations, volume-burst breakouts,
and high-velocity breakdowns across ALL 522 Binance USDT Perpetuals — even when funding is neutral
and before mega-cap scanners notice them.

Combines:
1. Sub-second Tier-1 522-coin Velocity & 5m Volume-Pace Burst Detection (`1m%`, `5m%`, `15m%`,
   `vol_pace_mult`, `pos_24h_pct`, `vwap_24h`, `funding_rate_pct`, `short/long_liq`).
2. Deep 5m Microstructure & Taker Order-Flow Verification (`taker_buy_pct`, `EMA 9/21` coil,
   `12-bar compression ratio`, `RVOL`, `ATR` stop-protected Entry / SL / TP1 / TP2 levels)
   across the top emerging candidates every 8 seconds.
3. Clean Dual-Session Output:
   - `going_long`:  `IGNITING_LONG` (breaking out NOW), `COILING_LONG` (stealth pre-pump buildup),
                    `RECLAIM_LONG` (liquidity sweep V-bounce)
   - `going_short`: `DUMPING_SHORT` (breaking down NOW), `COILING_SHORT` (heavy supply ceiling),
                    `ROLLOVER_SHORT` (blown-off pump rejecting down)
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.analyzer import compute_atr, compute_rsi, compute_sma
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
    Score any USDT perpetual for imminent / active LONG breakout or SHORT breakdown.
    Works seamlessly with Tier-1 whole-market telemetry AND enriches precision when 5m `micro`
    kline order-flow metrics (`taker_buy_pct`, `rvol_5m`, `compression_ratio`, `atr_5m`) are present.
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
    if px <= 0 or (0.0 < vol24 < min_vol_usdt):
        return neutral

    hi24 = float(st.get("high_24h", 0.0) or 0.0)
    lo24 = float(st.get("low_24h", 0.0) or 0.0)
    vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)

    chg1m = float(st.get("change_1m_pct", 0.0) or 0.0)
    chg5m = float(st.get("change_5m_pct", 0.0) or 0.0)
    chg15m = float(st.get("change_15m_pct", 0.0) or 0.0)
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
    rvol5 = float(mc.get("rvol_5m", max(vol_pace, float(st.get("rvol_15m", 1.0) or 1.0))) or 1.0)
    taker_buy_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    comp_ratio = float(mc.get("compression_ratio", 1.0) or 1.0)  # < 0.72 means tight coil before expansion!
    brk_up_5m = bool(mc.get("breakout_up_12", False))
    brk_dn_5m = bool(mc.get("breakout_down_12", False))
    ema_bull = bool(mc.get("ema_bull_stack", above_vwap and chg15m >= 0))
    ema_bear = bool(mc.get("ema_bear_stack", (not above_vwap) and chg15m <= 0))
    rsi5 = float(mc.get("rsi_5m", st.get("rsi_15m", 50.0)) or 50.0)

    eff_vol_mult = max(vol_pace, rvol5)
    candidates: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. ⚡ IGNITING LONG NOW (`TAG/USDT` Fresh Volume + Velocity Breakout)
    # ------------------------------------------------------------------
    fresh_up_vel = (chg5m >= 0.65 and chg15m >= 0.75) or (chg1m >= 0.45 and chg5m >= 0.50) or (brk_up_5m and chg5m >= 0.35)
    not_overblown_up = chg24h < 28.0 and rsi5 < 82.0 and off_hi >= -3.5
    buyer_backed = taker_buy_pct >= 51.5 or eff_vol_mult >= 1.55 or s_liq >= 3000.0
    if fresh_up_vel and above_vwap and not_overblown_up and buyer_backed:
        sc = 64
        sc += min(14, int(chg5m * 4.5 + max(0.0, chg1m) * 4.0))
        sc += min(10, int(max(0.0, eff_vol_mult - 1.0) * 4.5))
        sc += 6 if brk_up_5m or pos24 >= 78.0 else 0
        sc += 5 if taker_buy_pct >= 55.0 else 0
        sc += 4 if fund <= 0.01 else 0
        sc += 4 if oi_d1h >= 0.8 else 0
        why = [f"5m {chg5m:+.2f}% / 15m {chg15m:+.2f}%"]
        if eff_vol_mult >= 1.35:
            why.append(f"{eff_vol_mult:.1f}x Vol Surge")
        if taker_buy_pct >= 52.5:
            why.append(f"{taker_buy_pct:.0f}% Taker Buyers")
        if brk_up_5m or off_hi >= -1.2:
            why.append("Breaking local highs")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "IGNITING_NOW",
                "setup_type": "BREAKOUT_IGNITION_LONG",
                "badge": "⚡ IGNITING LONG NOW",
                "score": min(99, sc),
                "readiness_pct": min(98, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Enter LONG on shallow 3m/5m EMA9 bid or breakout retest; momentum & buyers accelerating.",
            }
        )

    # ------------------------------------------------------------------
    # 2. 🔋 COILING FOR LONG (Stealth Pre-Breakout Accumulation — Catch BEFORE Pump!)
    # ------------------------------------------------------------------
    coiling_near_highs = 58.0 <= pos24 <= 92.0 and above_vwap and -0.45 <= chg15m <= 1.35 and chg24h < 18.0
    stealth_accumulation = (
        (comp_ratio <= 0.78 and (taker_buy_pct >= 52.0 or ema_bull))
        or (taker_buy_pct >= 54.0 and eff_vol_mult >= 1.25 and chg5m >= 0.15)
        or (fund <= -0.015 and chg5m >= 0.05)
        or (oi_d1h >= 1.2 and chg5m >= 0.10 and taker_buy_pct >= 51.0)
    )
    if coiling_near_highs and stealth_accumulation and rsi5 < 74.0:
        sc = 60
        sc += 8 if comp_ratio <= 0.72 else (4 if comp_ratio <= 0.82 else 0)
        sc += min(10, int(max(0.0, taker_buy_pct - 50.0) * 1.4))
        sc += 6 if pos24 >= 72.0 else 3
        sc += 6 if oi_d1h >= 1.0 else 0
        sc += 6 if fund < 0.0 else 0
        sc += min(6, int(max(0.0, eff_vol_mult - 1.0) * 3.5))
        why = [f"Holding {pos24:.0f}% of 24h range above VWAP"]
        if comp_ratio <= 0.78:
            why.append(f"Tight Coil ({int((1.0 - comp_ratio) * 100)}% squeeze)")
        if taker_buy_pct >= 52.0:
            why.append(f"{taker_buy_pct:.0f}% Stealth Taker Buying")
        if fund < 0:
            why.append(f"Neg Fund {fund:+.3f}%")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "PRE_BREAKOUT_COIL_LONG",
                "badge": "🔋 COILING → NEXT LONG",
                "score": min(94, sc),
                "readiness_pct": min(94, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Accumulate LONG inside tight coil above VWAP before 24h high breakout triggers.",
            }
        )

    # ------------------------------------------------------------------
    # 3. 🌱 SWEEP & RECLAIM LONG (Oversold Flush Absorbed by Buyers)
    # ------------------------------------------------------------------
    if (chg24h <= -6.5 or pos24 <= 26.0) and chg5m >= 0.55 and chg15m >= 0.40 and (taker_buy_pct >= 53.0 or eff_vol_mult >= 1.5):
        sc = 61 + min(12, int(chg5m * 4.5)) + (6 if taker_buy_pct >= 55.0 else 0) + (5 if fund <= -0.01 else 0)
        candidates.append(
            {
                "direction": "LONG",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "SWEEP_RECLAIM_LONG",
                "badge": "🌱 RECLAIM → GOING LONG",
                "score": min(93, sc),
                "readiness_pct": min(92, sc),
                "reason": f"Lows swept ({off_lo:+.1f}% bounce) • 5m {chg5m:+.2f}% reclaim • {taker_buy_pct:.0f}% Buyers",
                "playbook": "Buy higher-low reclaim; trapped late shorts fuel mean-reversion back to VWAP.",
            }
        )

    # ------------------------------------------------------------------
    # 4. 🩸 DUMPING SHORT NOW (Fresh High-Velocity Breakdown)
    # ------------------------------------------------------------------
    fresh_dn_vel = (chg5m <= -0.65 and chg15m <= -0.75) or (chg1m <= -0.45 and chg5m <= -0.50) or (brk_dn_5m and chg5m <= -0.35)
    not_oversold_dn = chg24h > -26.0 and rsi5 > 20.0 and off_lo >= 1.2 or brk_dn_5m
    seller_backed = taker_buy_pct <= 48.5 or eff_vol_mult >= 1.55 or l_liq >= 3000.0
    if fresh_dn_vel and (not above_vwap or off_hi <= -3.0) and not_oversold_dn and seller_backed:
        sell_pct = 100.0 - taker_buy_pct
        sc = 64
        sc += min(14, int(abs(chg5m) * 4.5 + abs(min(0.0, chg1m)) * 4.0))
        sc += min(10, int(max(0.0, eff_vol_mult - 1.0) * 4.5))
        sc += 6 if brk_dn_5m or pos24 <= 22.0 else 0
        sc += 5 if sell_pct >= 55.0 else 0
        sc += 5 if fund >= 0.015 else 0
        why = [f"5m {chg5m:+.2f}% / 15m {chg15m:+.2f}%"]
        if eff_vol_mult >= 1.35:
            why.append(f"{eff_vol_mult:.1f}x Dump Vol")
        if sell_pct >= 52.5:
            why.append(f"{sell_pct:.0f}% Taker Sellers")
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
    # 5. ⚠️ COILING FOR SHORT (Heavy Distribution / Weak Shelf About to Crack)
    # ------------------------------------------------------------------
    coiling_near_lows = 8.0 <= pos24 <= 40.0 and (not above_vwap) and -1.35 <= chg15m <= 0.35 and chg24h > -18.0
    stealth_distribution = (
        (comp_ratio <= 0.78 and (taker_buy_pct <= 48.0 or ema_bear))
        or (taker_buy_pct <= 45.5 and eff_vol_mult >= 1.25 and chg5m <= -0.15)
        or (fund >= 0.018 and chg5m <= -0.05)
    )
    if coiling_near_lows and stealth_distribution and rsi5 > 26.0:
        sell_pct = 100.0 - taker_buy_pct
        sc = 60
        sc += 8 if comp_ratio <= 0.72 else (4 if comp_ratio <= 0.82 else 0)
        sc += min(10, int(max(0.0, sell_pct - 50.0) * 1.4))
        sc += 6 if pos24 <= 26.0 else 3
        sc += 6 if fund >= 0.015 else 0
        why = [f"Pinned at {pos24:.0f}% of 24h range below VWAP"]
        if comp_ratio <= 0.78:
            why.append("Weak shelf coiling")
        if sell_pct >= 52.0:
            why.append(f"{sell_pct:.0f}% Taker Selling")
        if fund >= 0.015:
            why.append(f"Crowded +{fund:.3f}% Fund")
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "PRE_BREAKDOWN_COIL_SHORT",
                "badge": "⚠️ WEAK COIL → NEXT SHORT",
                "score": min(94, sc),
                "readiness_pct": min(94, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Prepare SHORT near EMA9/VWAP rejection before local support floor gives way.",
            }
        )

    # ------------------------------------------------------------------
    # 6. 🥀 PUMP REJECTION SHORT (Overextended Run Rolling Over)
    # ------------------------------------------------------------------
    if (chg24h >= 9.0 or off_hi <= -3.2 and pos24 >= 55.0) and chg5m <= -0.50 and chg15m <= -0.45 and taker_buy_pct <= 47.5:
        sell_pct = 100.0 - taker_buy_pct
        sc = 61 + min(12, int(abs(chg5m) * 4.2)) + (6 if sell_pct >= 55.0 else 0) + (6 if fund >= 0.015 else 0)
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "REVERSAL_IGNITION",
                "setup_type": "PUMP_ROLLOVER_SHORT",
                "badge": "🥀 ROLLOVER → GOING SHORT",
                "score": min(94, sc),
                "readiness_pct": min(92, sc),
                "reason": f"+{chg24h:.1f}% pump rejecting ({off_hi:.1f}% off high) • 5m {chg5m:+.2f}% • {sell_pct:.0f}% Sellers",
                "playbook": "Short lower-high bounce below 5m EMA9 with tight stop above local rejection wick.",
            }
        )

    if not candidates:
        return neutral

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[0]


class MarketDirectionalMoverEngine:
    """
    Continuously scans ALL 522 USDT Perpetuals for Next-Long & Next-Short movers (`TAG/USDT` detector),
    enriches top candidates with live 5m Taker Buy/Sell %, Compression, and ATR Trade Plans,
    and streams updates to both the Workspace Tab, `/movers` Standalone Session, and Signal Predictor.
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
        await asyncio.sleep(3.5)
        while not self._stop_evt.is_set():
            try:
                await self.refresh_top_candidates_once(max_fetch=24)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Mover micro loop warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass

    async def refresh_top_candidates_once(self, max_fetch: int = 24) -> Dict[str, Any]:
        """Pre-rank all 522 coins with zero REST weight, then fetch 5m order-flow klines for top emerging movers."""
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
            vp = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos = ((px - lo24) / (hi24 - lo24)) if hi24 > lo24 > 0 else 0.5
            edge_prox = abs(pos - 0.5) * 2.0  # Near 24h highs or lows!
            heat = c1 * 5.0 + c5 * 3.2 + c15 * 1.6 + max(0.0, vp - 1.0) * 3.5 + edge_prox * 2.5
            scored_pre.append((heat, sym))

        scored_pre.sort(reverse=True)
        stale_targets = [
            sym
            for _, sym in scored_pre[:48]
            if sym not in self.micro_cache or (now - self.micro_cache[sym][0]) >= 22.0
        ][:max_fetch]

        if stale_targets and not self.client.is_weight_high():
            await asyncio.gather(*(self._fetch_5m_micro(sym) for sym in stale_targets), return_exceptions=True)

        self.last_deep_scan_ms = int(time.time() * 1000)
        snap = self.get_session_snapshot()
        if self.on_update:
            await self.on_update({"type": "movers_update", "data": snap})
        return snap

    async def _fetch_5m_micro(self, symbol: str) -> None:
        klines = await self.client.get_klines(symbol, "5m", limit=42)
        if len(klines) < 18:
            return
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

        # Last 3 bars Taker Buy Dominance %
        tot_q3 = float(np.sum(qvols[-3:]))
        tb_pct = (float(np.sum(tb_qvols[-3:])) / tot_q3 * 100.0) if tot_q3 > 0 else 50.0

        # Effective 5m RVOL (current or just-closed 5m candle vs prior 15 bars)
        base_q = float(np.mean(qvols[-18:-2])) if len(qvols) >= 18 else max(float(np.mean(qvols)), 1.0)
        rvol_5m = max(float(qvols[-1]), float(qvols[-2])) / max(base_q, 1e-9)

        # Volatility compression ratio: recent 5-bar high-low span vs prior 15-bar average 5-bar span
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
            "ema_bull_stack": bool(px_now >= e9[-1] >= e21[-1]),
            "ema_bear_stack": bool(px_now <= e9[-1] <= e21[-1]),
            "taker_buy_pct": round(tb_pct, 1),
            "rvol_5m": round(rvol_5m, 2),
            "compression_ratio": round(comp_ratio, 3),
            "breakout_up_12": bool(px_now > hi_12),
            "breakout_down_12": bool(px_now < lo_12),
            "hi_12": hi_12,
            "lo_12": lo_12,
        }
        self.micro_cache[symbol] = (time.time(), micro_info)

    def get_session_snapshot(self, min_vol_usdt: float = 1_500_000.0) -> Dict[str, Any]:
        """Build complete Next-Long & Next-Short Ignition Session payload across all 522 USDT Perps."""
        now_s = time.time()
        now_ms = int(now_s * 1000)
        eff_min_vol = max(500_000.0, float(min_vol_usdt))

        long_rows: List[Dict[str, Any]] = []
        short_rows: List[Dict[str, Any]] = []

        for sym, st in list(self.radar.market_state.items()):
            if sym in self.learner.quarantined_symbols:
                continue
            cached = self.micro_cache.get(sym)
            micro = cached[1] if (cached and (now_s - cached[0]) < 90.0) else None
            verdict = evaluate_directional_mover(st, micro=micro, min_vol_usdt=eff_min_vol)
            if verdict["direction"] == "NEUTRAL" or verdict["score"] < 62:
                continue

            meta = self.client.symbols_meta.get(sym, {})
            prec = int(meta.get("pricePrecision", 4))
            px = float(st.get("last_price", 0.0) or 0.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (px > 0 and hi24 > lo24 > 0) else 50.0

            # Compute actionable Entry, Protected SL, TP1, and TP2 levels
            atr = float(micro["atr_5m"]) if micro and micro.get("atr_5m") else max(px * 0.006, (hi24 - lo24) * 0.06 if hi24 > lo24 else px * 0.006)
            is_long = verdict["direction"] == "LONG"
            risk = max(1.08 * atr, px * 0.0035)
            if is_long:
                entry = round(px - (0.08 * atr if verdict["stage"] == "IGNITING_NOW" else 0.15 * atr), prec)
                sl = round(entry - risk, prec)
                tp1 = round(entry + 1.40 * risk, prec)
                tp2 = round(entry + 2.35 * risk, prec)
            else:
                entry = round(px + (0.08 * atr if verdict["stage"] == "IGNITING_NOW" else 0.15 * atr), prec)
                sl = round(entry + risk, prec)
                tp1 = round(max(px * 0.05, entry - 1.40 * risk), prec)
                tp2 = round(max(px * 0.05, entry - 2.35 * risk), prec)

            ml_eval = self.learner.score_setup(
                symbol=sym,
                side=verdict["direction"],
                timeframe="5m",
                heuristic_prob=min(0.84, 0.42 + verdict["score"] * 0.0042),
                heuristic_expected_r=round(0.25 + (verdict["score"] - 60) * 0.022, 2),
                archetype="🚀 SHORT SQUEEZE FIRING" if is_long else "🩸 LONG FLUSH SQUEEZE",
                confluence_score=float(verdict["score"]),
                rr_ratio=2.35,
            )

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
                "change_5m_pct": round(float(st.get("change_5m_pct", 0.0) or 0.0), 2),
                "change_15m_pct": round(float(st.get("change_15m_pct", 0.0) or 0.0), 2),
                "change_24h_pct": round(float(st.get("change_24h_pct", 0.0) or 0.0), 2),
                "pos_24h_pct": max(0.0, min(100.0, pos24)),
                "quote_volume_24h": round(float(st.get("quote_volume_24h", 0.0) or 0.0), 0),
                "vol_surge_mult": round(max(float(st.get("vol_pace_5m_mult", 1.0) or 1.0), float((micro or {}).get("rvol_5m", 1.0))), 2),
                "taker_buy_pct": float((micro or {}).get("taker_buy_pct", 50.0)),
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
        return {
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
            "going_long": long_rows[:36],
            "going_short": short_rows[:36],
            "rows": all_combined[:72],
        }
