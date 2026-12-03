"""
Institutional Predicted Trades Engine & Live Signal Lifecycle Tracker (backend/signal_predictor.py)

Combines:
1. Chronological Walk-Forward Historical Backtesting (strictly zero lookahead leakage)
2. Beta-Binomial Empirical Shrinkage + Multi-Factor Confluence Probability Calibration
3. Market-Wide Auto-Scanner across Active Roster symbols (15m Intraday & 5m Scalp)
4. Real-Time Tick-by-Tick Lifecycle State Machine:
   ENTER_NOW / ARMED -> IN_TRADE -> TP1_LOCKED (SL->BE) -> TP2_WON / TP1_BE_WIN / STOPPED / INVALIDATED
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend import config
from backend.analyzer import (
    analyze_silent_macro,
    analyze_timeframe,
    compute_atr,
    compute_rsi,
    compute_session_vwap,
    compute_sma,
    evaluate_derivatives_traps,
    generate_master_verdict,
)
from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar, evaluate_squeeze_lifecycle
from backend.online_learner import get_online_learner
from backend.scalp_engine import (
    analyze_scalp_timeframe,
    analyze_silent_scalp_guardrails,
    compute_cvd_from_klines,
    compute_ema,
    evaluate_orderbook_and_spread,
    generate_scalp_verdict,
)

logger = logging.getLogger("perppulse.predictor")

PREDICTIONS_FILE = config.DATA_DIR / "predicted_trades.json"


# ---------------------------------------------------------------------------
# 1. Leak-Free Chronological Walk-Forward Setup Backtester
# ---------------------------------------------------------------------------

def walk_forward_backtest(
    candles: List[Dict[str, Any]],
    side: str,
    archetype: str = "AUTO",
    horizon_bars: int = 20,
) -> Dict[str, Any]:
    """
    Chronologically backtest the directional setup over historical closed candles.
    Strictly uses candles[:t+1] for signal detection and candles[t+1:t+1+horizon_bars]
    for outcome evaluation (conservative SL-first rule if both hit on same bar).
    """
    n = len(candles)
    if n < 50:
        return {
            "sample_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 54.0,
            "avg_r": 0.25,
            "profit_factor": 1.35,
            "posterior_win_prob": 0.54,
        }

    closes = np.array([float(c["close"]) for c in candles], dtype=float)
    highs = np.array([float(c["high"]) for c in candles], dtype=float)
    lows = np.array([float(c["low"]) for c in candles], dtype=float)
    opens = np.array([float(c["open"]) for c in candles], dtype=float)
    vols = np.array([float(c["volume"]) for c in candles], dtype=float)

    fast_ma = compute_ema(closes, 9)
    slow_ma = compute_ema(closes, 21)
    atr_arr = compute_atr(highs, lows, closes, 14)
    rsi_arr = compute_rsi(closes, 14)
    vol_sma = compute_sma(vols, 20)

    is_long = side.upper() == "LONG"
    outcomes_r: List[float] = []
    cooldown_until = 0

    # Stop horizon_bars before the end so every historical sample has a complete forward window
    for t in range(30, n - max(8, horizon_bars)):
        if t < cooldown_until:
            continue
        atr = float(atr_arr[t]) if not np.isnan(atr_arr[t]) and atr_arr[t] > 0 else closes[t] * 0.005
        v_avg = float(vol_sma[t - 1]) if not np.isnan(vol_sma[t - 1]) and vol_sma[t - 1] > 0 else vols[t]
        rvol = vols[t] / max(v_avg, 1e-12)
        rng = max(highs[t] - lows[t], 1e-12)

        prior_low_12 = float(np.min(lows[t - 12 : t]))
        prior_high_12 = float(np.max(highs[t - 12 : t]))
        triggered = False

        if is_long:
            # 1) Liquidity sweep of 12-bar low + bullish reclaim, OR
            # 2) Trend EMA(9>21) pullback into EMA9/EMA21 value pocket + bullish close, OR
            # 3) High-volume 12-bar breakout
            lower_wick = min(opens[t], closes[t]) - lows[t]
            sweep_ok = lows[t] < prior_low_12 and closes[t] > prior_low_12 and (rvol >= 1.15 or lower_wick / rng >= 0.35)
            pullback_ok = (
                fast_ma[t] > slow_ma[t]
                and lows[t] <= fast_ma[t] * 1.003
                and closes[t] > opens[t]
                and closes[t] >= fast_ma[t] * 0.997
                and (np.isnan(rsi_arr[t]) or 34 <= rsi_arr[t] <= 78)
            )
            breakout_ok = closes[t] > prior_high_12 and rvol >= 1.65
            triggered = bool(sweep_ok or pullback_ok or breakout_ok)
        else:
            upper_wick = highs[t] - max(opens[t], closes[t])
            sweep_ok = highs[t] > prior_high_12 and closes[t] < prior_high_12 and (rvol >= 1.15 or upper_wick / rng >= 0.35)
            pullback_ok = (
                fast_ma[t] < slow_ma[t]
                and highs[t] >= fast_ma[t] * 0.997
                and closes[t] < opens[t]
                and closes[t] <= fast_ma[t] * 1.003
                and (np.isnan(rsi_arr[t]) or 22 <= rsi_arr[t] <= 66)
            )
            breakout_ok = closes[t] < prior_low_12 and rvol >= 1.65
            triggered = bool(sweep_ok or pullback_ok or breakout_ok)

        if not triggered:
            continue

        entry = float(closes[t])
        risk = max(1.05 * atr, entry * 0.002)
        if is_long:
            sl = entry - risk
            tp1 = entry + 1.45 * risk
            tp2 = entry + 2.35 * risk
        else:
            sl = entry + risk
            tp1 = entry - 1.45 * risk
            tp2 = entry - 2.35 * risk

        tp1_hit = False
        trade_r = 0.0
        resolved = False

        for k in range(t + 1, min(n, t + 1 + horizon_bars)):
            hi_k = float(highs[k])
            lo_k = float(lows[k])
            if is_long:
                if not tp1_hit:
                    # Worst-case: check SL first on ambiguous bars
                    if lo_k <= sl:
                        trade_r = -1.0
                        resolved = True
                        cooldown_until = k + 2
                        break
                    if hi_k >= tp1:
                        tp1_hit = True
                        if hi_k >= tp2:
                            trade_r = 0.5 * 1.45 + 0.5 * 2.35
                            resolved = True
                            cooldown_until = k + 2
                            break
                else:
                    if lo_k <= entry:  # Breakeven stop on runner
                        trade_r = 0.5 * 1.45
                        resolved = True
                        cooldown_until = k + 1
                        break
                    if hi_k >= tp2:
                        trade_r = 0.5 * 1.45 + 0.5 * 2.35
                        resolved = True
                        cooldown_until = k + 2
                        break
            else:
                if not tp1_hit:
                    if hi_k >= sl:
                        trade_r = -1.0
                        resolved = True
                        cooldown_until = k + 2
                        break
                    if lo_k <= tp1:
                        tp1_hit = True
                        if lo_k <= tp2:
                            trade_r = 0.5 * 1.45 + 0.5 * 2.35
                            resolved = True
                            cooldown_until = k + 2
                            break
                else:
                    if hi_k >= entry:
                        trade_r = 0.5 * 1.45
                        resolved = True
                        cooldown_until = k + 1
                        break
                    if lo_k <= tp2:
                        trade_r = 0.5 * 1.45 + 0.5 * 2.35
                        resolved = True
                        cooldown_until = k + 2
                        break

        if not resolved:
            end_px = float(closes[min(n - 1, t + horizon_bars)])
            raw_r = ((end_px - entry) / risk) if is_long else ((entry - end_px) / risk)
            trade_r = (0.5 * 1.45 + 0.5 * max(0.0, raw_r)) if tp1_hit else max(-1.0, min(1.8, raw_r))
            cooldown_until = t + 6

        # Deduct realistic Binance USD-M round-trip fee drag (0.075% maker/taker blend) in R-multiples
        fee_r = min(0.45, (entry * 0.00075) / max(risk, 1e-12))
        outcomes_r.append(trade_r - fee_r)

    total = len(outcomes_r)
    if total == 0:
        return {
            "sample_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 50.0,
            "avg_r": 0.0,
            "profit_factor": 1.0,
            "posterior_win_prob": 0.50,
        }

    wins = sum(1 for r in outcomes_r if r > 0.15)
    losses = sum(1 for r in outcomes_r if r <= -0.15)
    gross_win = sum(r for r in outcomes_r if r > 0)
    gross_loss = abs(sum(r for r in outcomes_r if r < 0))
    pf = gross_win / max(gross_loss, 0.4)
    avg_r = sum(outcomes_r) / float(total)

    # Neutral Beta-Binomial Bayesian posterior shrinkage (prior alpha=3.0, beta=3.0 => responsive 50% prior)
    posterior_p = (3.0 + wins) / (6.0 + total)
    raw_wr = (wins / float(total)) * 100.0

    return {
        "sample_trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(raw_wr, 1),
        "avg_r": round(avg_r, 2),
        "profit_factor": round(pf, 2),
        "posterior_win_prob": round(posterior_p, 4),
    }


# ---------------------------------------------------------------------------
# 2. Multi-Factor Bayesian Confidence & Grade Calibration
# ---------------------------------------------------------------------------

def calibrate_setup_prediction(
    confluence_score: int,
    counter_score: int,
    rr_ratio: float,
    entry_distance_atr: float,
    atr_pct: float,
    rvol: float,
    wf_stats: Dict[str, Any],
    trap_codes: List[str],
    side: str,
    funding_rate_pct: float = 0.0,
    liquidity_bonus_logit: float = 0.0,
    symbol: str = "",
    timeframe: str = "15m",
    archetype: str = "AUTO",
    liquidity_context: Optional[Dict[str, Any]] = None,
    obi: Optional[float] = None,
    squeeze_intel: Optional[Dict[str, Any]] = None,
    use_online_ml: bool = True,
    wf_macro_90d: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fuse structural/order-flow confluence + Whale Short/Long Liquidity Magnet alignment
    with walk-forward Bayesian posterior AND the online self-learning calibration engine
    into a calibrated Win Probability %, Expected R, and Grade.
    """
    edge_spread = max(-30, min(55, confluence_score - counter_score))
    base_logit = -0.18 + 0.024 * (confluence_score - 50) + 0.014 * edge_spread
    base_logit += max(-0.25, min(0.28, float(liquidity_bonus_logit)))

    # Volume & timeframe-aware R:R bonuses (5m passes after-fee net_rr; 15m passes structural R:R)
    if rvol >= 1.4:
        base_logit += 0.16
    rr_bonus_thr = 1.85 if timeframe == "5m" else 2.30
    rr_pen_thr = 1.45 if timeframe == "5m" else 1.80
    if rr_ratio >= rr_bonus_thr:
        base_logit += 0.12
    elif rr_ratio < rr_pen_thr:
        base_logit -= 0.35

    # Entry proximity: reward setups within 1.1 ATR of live price (fillable without stale drift)
    if entry_distance_atr <= 0.45:
        base_logit += 0.18
    elif entry_distance_atr > 2.2:
        base_logit -= 0.25

    # Volatility sweet spot
    if atr_pct < 0.15 or atr_pct > 5.0:
        base_logit -= 0.22

    # Funding squeeze tailwind vs whipsaw trap
    if side == "LONG" and funding_rate_pct <= -0.05:
        base_logit += 0.20
    elif side == "SHORT" and funding_rate_pct >= 0.06:
        base_logit += 0.16

    if "FUNDING_WHIPSAW" in trap_codes or "BASIS_DIVERGENCE" in trap_codes:
        base_logit -= 0.35

    structural_prob = 1.0 / (1.0 + math.exp(-base_logit))
    wf_prob_intra = float(wf_stats.get("posterior_win_prob", 0.54))
    wf_n = int(wf_stats.get("sample_trades", 0) or 0)
    wf_pf = float(wf_stats.get("profit_factor", 1.25) or 1.25)

    wf_90d_n = int((wf_macro_90d or {}).get("sample_trades", 0) or 0)
    wf_90d_prob = float((wf_macro_90d or {}).get("posterior_win_prob", wf_prob_intra))
    wf_90d_pf = float((wf_macro_90d or {}).get("profit_factor", 1.25) or 1.25)
    if wf_macro_90d and wf_90d_n >= 4:
        w_90d = 0.60 if wf_n < 3 else 0.40
        wf_prob = (1.0 - w_90d) * wf_prob_intra + w_90d * wf_90d_prob
    else:
        wf_prob = wf_prob_intra

    # Blend 58% live structural/order-flow model + 42% multi-horizon (intraday + 90D 3-month) walk-forward posterior
    blended_prob = max(0.32, min(0.89, 0.58 * structural_prob + 0.42 * wf_prob))

    # Anti-Bleed Guard: block genuinely negative historical expectancy without starving normal 54-60% WR setups
    if timeframe == "5m":
        negative_wf_edge = (wf_n >= 10 and (wf_pf < 0.98 or wf_prob_intra < 0.515)) or (wf_n >= 6 and wf_pf < 0.88)
    else:
        negative_wf_edge = (wf_n >= 6 and wf_pf < 0.94) or (wf_90d_n >= 12 and wf_90d_pf < 0.90 and wf_pf < 1.02)
    if negative_wf_edge:
        blended_prob = min(blended_prob, 0.58)

    heuristic_win_prob_pct = round(blended_prob * 100.0, 1)

    # Expected R capped at realistic 3.5R ceiling, accounting for 50% TP1 scale (~57% of TP2)
    capped_rr = min(rr_ratio, 3.5)
    effective_win_r = 0.5 * min(1.45, capped_rr * 0.57) + 0.5 * capped_rr
    heuristic_expected_r = round(blended_prob * effective_win_r - (1.0 - blended_prob) * 1.0, 2)

    win_prob_pct = heuristic_win_prob_pct
    expected_r = heuristic_expected_r
    ml_cal: Optional[Dict[str, Any]] = None

    if use_online_ml and symbol:
        ml_cal = get_online_learner().score_setup(
            symbol=symbol,
            side=side,
            timeframe=timeframe,
            heuristic_prob=blended_prob,
            heuristic_expected_r=heuristic_expected_r,
            archetype=archetype,
            confluence_score=float(confluence_score),
            counter_score=float(counter_score),
            rr_ratio=rr_ratio,
            entry_distance_atr=entry_distance_atr,
            wf_stats=wf_stats,
            liquidity_context=liquidity_context,
            funding_rate_pct=funding_rate_pct,
            obi=obi,
            squeeze_intel=squeeze_intel,
        )
        cal_p = float(ml_cal["calibrated_win_prob"])
        if negative_wf_edge:
            cal_p = min(cal_p, 0.575)
        win_prob_pct = round(cal_p * 100.0, 1)
        # Recompute Expected R consistently with calibrated win probability & Ridge estimate
        prob_based_r = cal_p * effective_win_r - (1.0 - cal_p) * 1.0
        expected_r = round(0.65 * prob_based_r + 0.35 * float(ml_cal["calibrated_expected_r"]), 2)

    severe_trap = "FUNDING_WHIPSAW" in trap_codes or negative_wf_edge or bool(ml_cal and ml_cal.get("quarantined"))
    min_aplus_prob = 69.5 if timeframe == "5m" else 70.5
    min_aplus_rr = 1.72 if timeframe == "5m" else 2.05
    min_aplus_er = 0.52 if timeframe == "5m" else 0.62
    min_a_prob = 63.0 if timeframe == "5m" else 62.5
    min_a_rr = 1.55 if timeframe == "5m" else 1.95
    min_a_er = 0.34 if timeframe == "5m" else 0.36
    min_b_rr = 1.40 if timeframe == "5m" else 1.65
    if win_prob_pct >= min_aplus_prob and rr_ratio >= min_aplus_rr and expected_r >= min_aplus_er and not severe_trap:
        grade = "A+"
    elif win_prob_pct >= min_a_prob and rr_ratio >= min_a_rr and expected_r >= min_a_er and not severe_trap:
        grade = "A"
    elif win_prob_pct >= 55.5 and rr_ratio >= min_b_rr and expected_r >= 0.15:
        grade = "B"
    else:
        grade = "C"

    execution_mode = "ENTER_NOW" if entry_distance_atr <= 0.45 else "ARMED_LIMIT"
    return {
        "win_prob_pct": win_prob_pct,
        "heuristic_win_prob_pct": heuristic_win_prob_pct,
        "heuristic_expected_r": heuristic_expected_r,
        "expected_r": expected_r,
        "grade": grade,
        "execution_mode": execution_mode,
        "walk_forward": wf_stats,
        "walk_forward_90d": wf_macro_90d,
        "ml_calibration": ml_cal,
    }


def classify_setup_archetype(
    side: str,
    structure: Dict[str, Any],
    summary: Dict[str, Any],
    funding_rate_pct: float,
    in_macro_zone: bool,
    squeeze_phase: str = "NEUTRAL",
    cycle_phase: str = "",
) -> str:
    if side == "LONG":
        if squeeze_phase == "FIRING_SHORT_SQUEEZE":
            return "🚀 SHORT SQUEEZE FIRING"
        if cycle_phase == "REVERSING_UP_FROM_LOW":
            return "💎 90D BOTTOM REVERSAL LONG"
        if squeeze_phase == "GETTING_READY_LONG":
            return "⏳ COILING SHORT SQUEEZE"
        if squeeze_phase == "EXHAUSTED_DOWN_LONG_NEXT":
            return "🌱 CAPITULATION REVERSAL LONG"
        if cycle_phase == "MULTI_MONTH_BASE_BREAKOUT":
            return "🚀 90D BASE BREAKOUT LONG"
    else:
        if squeeze_phase == "FIRING_LONG_SQUEEZE":
            return "🩸 LONG FLUSH SQUEEZE"
        if squeeze_phase == "GETTING_READY_SHORT":
            return "⏳ CROWDED LONGS COILING"
        if squeeze_phase == "EXHAUSTED_UP_SHORT_NEXT":
            return "🥀 EXHAUSTED TOP REVERSAL SHORT"
    sweeps = structure.get("sweeps", [])
    fvgs = structure.get("fvgs", [])
    bos = structure.get("bos_choch", [])
    atr_ref = float(summary.get("atr14") or 0.0)
    last_px = float(summary.get("last_close") or 0.0)
    dir_tag = "BULL" if side == "LONG" else "BEAR"

    if side == "LONG" and funding_rate_pct <= -0.05 and float(summary.get("bar_change_pct", 0.0)) > 0:
        return "SHORT SQUEEZE CONTINUATION"
    if side == "SHORT" and funding_rate_pct >= 0.06 and float(summary.get("bar_change_pct", 0.0)) < 0:
        return "LONG SQUEEZE FLUSH"
    if sweeps and sweeps[-1].get("direction") == side and int(sweeps[-1].get("bars_ago", 99)) <= 6:
        return "4H/1D ZONE LIQ SWEEP" if in_macro_zone else "LIQUIDITY SWEEP REVERSAL"
    if str(summary.get("local_breakout", "NONE")).startswith(dir_tag):
        return "VOLUME RANGE BREAKOUT"
    if bool(summary.get("coil_squeeze")) and any(e.get("direction") == dir_tag and int(e.get("bars_ago", 99)) <= 8 for e in bos):
        return "VOLATILITY COIL BREAKOUT"
    if fvgs and any(
        f.get("direction") == dir_tag
        and (int(f.get("bars_ago", 99)) <= 12 or (atr_ref > 0 and last_px > 0 and abs(float(f.get("mid", 0.0)) - last_px) <= 1.0 * atr_ref))
        for f in fvgs
    ):
        return "TREND FVG RETEST"
    if bos and any(e.get("direction") == dir_tag and int(e.get("bars_ago", 99)) <= 10 for e in bos):
        return "BOS STRUCTURE CONTINUATION"
    return "MULTI-TF CONFLUENCE PULLBACK"


# ---------------------------------------------------------------------------
# 3. Market-Wide Signal Predictor & Live Tick-by-Tick Outcome Tracker
# ---------------------------------------------------------------------------

class MarketSignalPredictor:
    """
    Continuously scans Active Roster coins across 15m (Swing/Intraday) and 5m (Scalp),
    promotes A+ / A predicted trades, and tracks Entry -> TP1 (SL->BE) -> TP2 / SL live.
    """

    def __init__(
        self,
        client: BinanceFuturesClient,
        radar: MarketRadar,
        on_signal_event: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        persist: bool = True,
    ) -> None:
        self.client = client
        self.radar = radar
        self.on_signal_event = on_signal_event
        self.persist = persist
        self.learner = get_online_learner()
        self.mover_engine: Optional[Any] = None

        # Active & historical predicted signals keyed by signal_id
        self.signals: Dict[str, Dict[str, Any]] = {}
        self.last_scan_ms: int = 0
        self.scan_count: int = 0

        self._stop_evt = asyncio.Event()
        self._tasks: List[asyncio.Task] = []
        if self.persist:
            self._load_persisted()

    @staticmethod
    def _is_adverse_chased_fill(sig: Dict[str, Any]) -> bool:
        """Detect pre-fix chased fills worse than resting limit `entry_price`."""
        fp = sig.get("fill_price")
        ep = sig.get("entry_price")
        if fp is None or not ep:
            return False
        fill_v = float(fp)
        entry_v = float(ep)
        if entry_v <= 0:
            return False
        side_s = str(sig.get("side", "LONG")).upper()
        return (side_s == "LONG" and fill_v > entry_v * 1.0005) or (side_s == "SHORT" and fill_v < entry_v * 0.9995)

    def _load_persisted(self) -> None:
        try:
            if PREDICTIONS_FILE.exists():
                raw = json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))
                unfilled_seen = 0
                for sig in raw.get("signals", []):
                    if not isinstance(sig, dict) or not sig.get("id"):
                        continue
                    if self._is_adverse_chased_fill(sig):
                        continue
                    lc = sig.get("lifecycle")
                    if lc in ("MISSED_RUN", "EXPIRED", "INVALIDATED"):
                        unfilled_seen += 1
                        if unfilled_seen > 6:
                            continue
                    self.signals[sig["id"]] = sig
        except Exception as exc:
            logger.debug("Could not load predicted_trades.json: %s", exc)

    def _save_persisted(self) -> None:
        if not self.persist:
            return
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            # Keep active + up to 160 real filled resolved trades; cap unfilled MISSED_RUN/EXPIRED to 6 so they never evict real outcomes!
            all_sigs = sorted(self.signals.values(), key=lambda s: int(s.get("created_ms", 0)), reverse=True)
            active = [s for s in all_sigs if s.get("lifecycle") in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED")]
            filled_resolved = [s for s in all_sigs if s.get("lifecycle") in ("TP2_WON", "TP1_BE_WIN", "STOPPED")][:160]
            unfilled_other = [
                s for s in all_sigs
                if s not in active and s.get("lifecycle") not in ("TP2_WON", "TP1_BE_WIN", "STOPPED")
            ][:6]
            keep = active + filled_resolved + unfilled_other
            self.signals = {s["id"]: s for s in keep}
            PREDICTIONS_FILE.write_text(json.dumps({"signals": keep}, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Could not save predicted_trades.json: %s", exc)

    async def start(self) -> None:
        self._stop_evt.clear()
        self._tasks = [
            asyncio.create_task(self._scan_loop(), name="predictor-scan-loop"),
            asyncio.create_task(self._live_tracker_loop(), name="predictor-tracker-loop"),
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

    async def _scan_loop(self) -> None:
        # Initial quick scan 4s after startup once Tier 1 populates
        await asyncio.sleep(4.0)
        while not self._stop_evt.is_set():
            try:
                await self.scan_market_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Signal predictor scan warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=22.0)
            except asyncio.TimeoutError:
                pass

    async def _live_tracker_loop(self) -> None:
        while not self._stop_evt.is_set():
            await asyncio.sleep(2.0)
            if self._stop_evt.is_set():
                break
            changed = self.update_live_lifecycles()
            if changed and self.on_signal_event:
                await self.on_signal_event({"type": "predictions_update", "data": self.get_dashboard_payload()})

    async def scan_market_once(self, max_symbols: int = 56) -> Dict[str, Any]:
        """Evaluate Stratified Roster + Movers + Squeezes across 15m and 5m to discover A+ / A Predicted Trades."""
        if len(self.radar.market_state) >= 15:
            self.radar.rebuild_active_roster()
        roster_syms = list(self.radar.active_roster.keys())
        if not roster_syms:
            roster_syms = list(config.DEFAULT_PINNED_WATCHLIST)

        # Prioritize Next-Long/Next-Short Ignition Movers + Squeeze leaders + Stratified 60-Coin Roster
        mover_syms: List[str] = []
        if self.mover_engine is not None:
            try:
                mv_snap = self.mover_engine.get_session_snapshot(min_vol_usdt=1_500_000.0)
                mover_syms = [r["symbol"] for r in mv_snap.get("rows", [])[:16]]
            except Exception:
                mover_syms = []

        market_sqz = sorted(
            [
                st["symbol"]
                for st in self.radar.market_state.values()
                if st.get("squeeze_intel", {}).get("phase", "NEUTRAL") != "NEUTRAL"
                and float(st.get("quote_volume_24h", 0.0) or 0.0) >= max(4_000_000.0, self.radar.min_volume_usdt * 0.5)
            ],
            key=lambda sym_k: int(self.radar.market_state[sym_k].get("squeeze_intel", {}).get("score", 0)),
            reverse=True,
        )[:12]
        merged_syms = list(dict.fromkeys(mover_syms + market_sqz + roster_syms))
        candidates = merged_syms[:max_symbols]
        btc_1h_klines = await self._get_cached_klines("BTCUSDT", "1h", limit=35, ttl_sec=90.0)
        btc_1h_closes = [float(c["close"]) for c in btc_1h_klines]
        btc_regime = "NEUTRAL"
        if len(btc_1h_closes) >= 21:
            b_arr = np.array(btc_1h_closes, dtype=float)
            b_m7 = float(np.mean(b_arr[-7:]))
            b_m20 = float(np.mean(b_arr[-20:]))
            b_chg3h = (b_arr[-1] - b_arr[-4]) / max(b_arr[-4], 1e-12) * 100.0
            if b_arr[-1] > b_m7 >= b_m20 and b_chg3h >= 1.35:
                btc_regime = "STRONG_UPTREND"
            elif b_arr[-1] < b_m7 <= b_m20 and b_chg3h <= -1.35:
                btc_regime = "STRONG_DOWNTREND"
            elif b_arr[-1] > b_m7 >= b_m20 and b_chg3h >= 0.45:
                btc_regime = "UPTREND"
            elif b_arr[-1] < b_m7 <= b_m20 and b_chg3h <= -0.45:
                btc_regime = "DOWNTREND"

        mover_set = set(mover_syms[:16] + market_sqz[:10])
        for idx_c, sym in enumerate(candidates):
            if self._stop_evt.is_set() or self.client.is_weight_high():
                break
            try:
                await self._evaluate_symbol(
                    sym,
                    btc_1h_closes,
                    btc_regime=btc_regime,
                    priority_5m=(idx_c < 28 or sym in mover_set),
                )
            except Exception as exc:
                logger.debug("Predictor skip %s: %s", sym, exc)
            await asyncio.sleep(0.12)

        self.update_live_lifecycles()
        self.last_scan_ms = int(time.time() * 1000)
        self.scan_count += 1
        self._save_persisted()

        payload = self.get_dashboard_payload()
        if self.on_signal_event:
            await self.on_signal_event({"type": "predictions_update", "data": payload})
        return payload

    async def _get_cached_klines(self, symbol: str, interval: str, limit: int, ttl_sec: float) -> List[Dict[str, Any]]:
        cache_dict = getattr(self, "_kline_ttl_cache", None)
        if cache_dict is None:
            cache_dict = {}
            self._kline_ttl_cache = cache_dict
        key = (symbol, interval, limit)
        now_s = time.time()
        hit = cache_dict.get(key)
        if hit and (now_s - hit[0]) < ttl_sec and hit[1]:
            return hit[1]
        kl = await self.client.get_klines(symbol, interval, limit=limit)
        if kl:
            cache_dict[key] = (now_s, kl)
        return kl

    def _is_on_loss_cooldown(self, symbol: str, cooldown_ms: int = 3_600_000) -> bool:
        """Prevent revenge-trading choppy coins for 60 minutes after a STOPPED outcome."""
        now_ms = int(time.time() * 1000)
        for s in self.signals.values():
            if s.get("symbol") == symbol and s.get("lifecycle") == "STOPPED":
                res_ms = int(s.get("resolved_ms") or s.get("updated_ms") or 0)
                if res_ms > 0 and 0 <= (now_ms - res_ms) < cooldown_ms:
                    return True
        return False

    async def _evaluate_symbol(
        self,
        symbol: str,
        btc_1h_closes: List[float],
        btc_regime: str = "NEUTRAL",
        priority_5m: bool = True,
    ) -> None:
        if self._is_on_loss_cooldown(symbol):
            return
        meta = self.client.symbols_meta.get(symbol, {})
        tick_size = float(meta.get("tickSize", 0.01) or 0.01)
        price_prec = int(meta.get("pricePrecision", 4))

        # Reuse Tier-2 WS 15m buffer if deep enough, otherwise fetch & cache 180 bars of 15m for walk-forward precision
        k15 = self.radar.kline_15m_buffers.get(symbol, [])
        if len(k15) < 110:
            k15 = await self._get_cached_klines(symbol, "15m", limit=180, ttl_sec=65.0)
            if k15:
                self.radar.kline_15m_buffers[symbol] = k15

        k1h = await self._get_cached_klines(symbol, "1h", limit=110, ttl_sec=120.0)
        k4h, k1d = await self.client.get_macro_klines_cached(symbol)
        if len(k15) < 40 or len(k1h) < 30:
            return

        radar_st = self.radar.market_state.get(symbol, {})
        live_px = float(radar_st.get("last_price") or k15[-1]["close"])
        mark_px = float(radar_st.get("mark_price") or live_px)
        index_px = float(radar_st.get("index_price") or live_px)
        funding_pct = float(radar_st.get("funding_rate_pct", 0.0) or 0.0)
        next_fund_ms = int(radar_st.get("next_funding_ms", 0) or 0)
        deriv = await self.client.get_derivatives_positioning(symbol)

        def _compute_15m_eval() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            tf15_loc = analyze_timeframe(k15, "15m")
            tf1h_loc = analyze_timeframe(k1h, "1h")
            macro_loc = analyze_silent_macro(
                k4h,
                k1d,
                live_px,
                coin_1h_closes=[float(c["close"]) for c in k1h],
                btc_1h_closes=btc_1h_closes if symbol != "BTCUSDT" else None,
                deriv=deriv,
            )
            traps_loc = evaluate_derivatives_traps(
                mark_price=mark_px,
                index_price=index_px,
                funding_rate_pct=funding_pct,
                next_funding_ms=next_fund_ms,
                oi_delta_1h_pct=float(deriv.get("oi_delta_1h_pct", 0.0)),
                price_change_1h_pct=float(tf1h_loc.get("summary", {}).get("bar_change_pct", 0.0)),
                stretch_4h_ma25_pct=float(macro_loc["stretch_4h_ma25_pct"]),
                stretch_4h_ma99_pct=float(macro_loc["stretch_4h_ma99_pct"]),
            )
            s15_sum_loc = tf15_loc.get("summary", {})
            sq_intel_loc = evaluate_squeeze_lifecycle(
                {
                    **radar_st,
                    "last_price": live_px,
                    "change_15m_pct": float(s15_sum_loc.get("bar_change_pct", radar_st.get("change_15m_pct", 0.0))),
                    "rvol_15m": float(s15_sum_loc.get("effective_rvol", s15_sum_loc.get("rvol", 1.0)) or 1.0),
                    "rsi_15m": float(s15_sum_loc.get("rsi14", 50.0) or 50.0),
                    "stretch_4h_ma25_pct": float(macro_loc["stretch_4h_ma25_pct"]),
                    "funding_rate_pct": funding_pct,
                    "basis_pct": float(traps_loc["basis_pct"]),
                    "oi_delta_1h_pct": float(deriv.get("oi_delta_1h_pct", 0.0)),
                },
                min_volume_usdt=self.radar.min_volume_usdt,
            )
            verdict15_loc = generate_master_verdict(
                symbol=symbol,
                tf_15m=tf15_loc,
                tf_1h=tf1h_loc,
                macro=macro_loc,
                traps=traps_loc,
                deriv=deriv,
                funding_rate_pct=funding_pct,
                tick_size=tick_size,
                squeeze_intel=sq_intel_loc,
            )
            return tf15_loc, macro_loc, traps_loc, sq_intel_loc, verdict15_loc

        tf15, macro, traps, sq_intel, verdict15 = await asyncio.to_thread(_compute_15m_eval)
        if symbol in self.radar.market_state:
            self.radar.market_state[symbol]["squeeze_intel"] = sq_intel

        # Fetch real Top-10 Order Book snapshot for live OBI & spread guard on both 15m and 5m predictions
        ob_live = evaluate_orderbook_and_spread(live_px, live_px * 1.0001, [], [])
        if not self.client.is_weight_high():
            try:
                ob_raw = await self.client.get_orderbook_snapshot(symbol, limit=10)
                if ob_raw and (ob_raw.get("bids") or ob_raw.get("asks")):
                    ob_live = evaluate_orderbook_and_spread(
                        best_bid=float(ob_raw.get("best_bid", 0.0)),
                        best_ask=float(ob_raw.get("best_ask", 0.0)),
                        bids=ob_raw.get("bids", []),
                        asks=ob_raw.get("asks", []),
                    )
            except Exception:
                pass

        self._maybe_register_signal_from_verdict(
            symbol=symbol,
            timeframe="15m",
            tab_target="swing",
            live_price=live_px,
            price_precision=price_prec,
            verdict_pkg=verdict15,
            tf_pkg=tf15,
            funding_pct=funding_pct,
            in_macro_zone=bool(macro.get("in_macro_zone")),
            ob_metrics=ob_live,
            deriv=deriv,
            macro=macro,
            btc_regime=btc_regime,
        )

        # Evaluate 5m Tactical Scalp on priority movers/majors OR coins showing clear 15m directional conviction
        has_15m_edge = abs(int(verdict15.get("long_score", 50)) - int(verdict15.get("short_score", 50))) >= 10
        has_open_5m = self._has_open_signal(symbol, "5m") is not None
        if (priority_5m or has_15m_edge or has_open_5m) and not self.client.is_weight_high():
            k5m = await self._get_cached_klines(symbol, "5m", limit=180, ttl_sec=45.0)
            if len(k5m) >= 55:
                def _compute_5m_eval() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
                    tf5_loc = analyze_scalp_timeframe(k5m, "5m")
                    _, cvd_meta_loc = compute_cvd_from_klines(k5m)
                    guard_loc = analyze_silent_scalp_guardrails(k15, k1h, k4h, live_px)
                    verdict5_loc = generate_scalp_verdict(
                        symbol=symbol,
                        tf_3m=tf5_loc,
                        tf_5m=tf5_loc,
                        cvd_meta=cvd_meta_loc,
                        guardrails=guard_loc,
                        ob_metrics=ob_live,
                        tick_size=tick_size,
                        funding_rate_pct=funding_pct,
                    )
                    return tf5_loc, guard_loc, verdict5_loc

                tf5, guard, verdict5 = await asyncio.to_thread(_compute_5m_eval)
                self._maybe_register_scalp_signal(
                    symbol=symbol,
                    live_price=live_px,
                    price_precision=price_prec,
                    k5m=k5m,
                    tf5=tf5,
                    verdict5=verdict5,
                    funding_pct=funding_pct,
                    trap_codes=traps.get("flag_codes", []),
                    in_htf_zone=bool(guard.get("in_htf_zone")),
                    ob_metrics=ob_live,
                    deriv=deriv,
                    macro=macro,
                    btc_regime=btc_regime,
                )

    @staticmethod
    def _filter_directional_rationale(side: str, raw_notes: List[str], archetype: str) -> List[str]:
        """Keep only confluence bullets aligned with the predicted trade direction."""
        filtered: List[str] = []
        for n in raw_notes:
            low = n.lower()
            if side == "LONG" and any(w in low for w in ("bearish", "sweep high", "bos ↓", "choch ↓", "ask-heavy")):
                continue
            if side == "SHORT" and any(w in low for w in ("bullish", "sweep low", "bos ↑", "choch ↑", "bid-heavy", "negative funding")):
                continue
            filtered.append(n)
        if not filtered:
            filtered.append(f"{archetype.title()} aligned with multi-timeframe flow")
        return filtered[:3]

    def _has_open_signal(self, symbol: str, timeframe: str) -> Optional[Dict[str, Any]]:
        for s in self.signals.values():
            if (
                s["symbol"] == symbol
                and s["timeframe"] == timeframe
                and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED")
            ):
                return s
        return None

    def _maybe_register_signal_from_verdict(
        self,
        symbol: str,
        timeframe: str,
        tab_target: str,
        live_price: float,
        price_precision: int,
        verdict_pkg: Dict[str, Any],
        tf_pkg: Dict[str, Any],
        funding_pct: float,
        in_macro_zone: bool,
        ob_metrics: Optional[Dict[str, Any]] = None,
        deriv: Optional[Dict[str, Any]] = None,
        macro: Optional[Dict[str, Any]] = None,
        btc_regime: str = "NEUTRAL",
    ) -> None:
        existing = self._has_open_signal(symbol, timeframe)
        if existing and existing["lifecycle"] in ("IN_TRADE", "TP1_LOCKED"):
            # Never overwrite fill/levels on an active trade, but backfill Whale Liquidity & Management if missing
            if not existing.get("liquidity_context"):
                play_cur = verdict_pkg["play_a"] if existing.get("side") == "LONG" else verdict_pkg["play_b"]
                p_liq = play_cur.get("liquidity") or {}
                l_ov = verdict_pkg.get("liquidity_overview") or {}
                ob_m = ob_metrics or {}
                existing["liquidity_context"] = {
                    "short_liq_above": p_liq.get("short_liq_above") or l_ov.get("short_liq_magnet"),
                    "long_liq_below": p_liq.get("long_liq_below") or l_ov.get("long_liq_magnet"),
                    "target_magnet": p_liq.get("target_magnet", "Opposing Liquidity Pool"),
                    "sl_protected": bool(p_liq.get("sl_protected", False)),
                    "sl_guard": p_liq.get("sl_guard", "Structural ATR Guard"),
                    "liquidity_draw": p_liq.get("liquidity_draw", l_ov.get("liquidity_draw", "BALANCED_LIQ_RANGE")),
                    "draw_summary": l_ov.get("draw_summary", ""),
                    "funding_rate_pct": round(funding_pct, 4),
                    "obi": round(float(ob_m.get("obi", 0.0) or 0.0), 3),
                    "obi_state": str(ob_m.get("obi_state", "BALANCED")),
                }
                existing["management"] = play_cur.get("management") or {}
            return

        long_sc = int(verdict_pkg.get("long_score", 0))
        short_sc = int(verdict_pkg.get("short_score", 0))
        # Anti-Chop Filter: reject indecisive coins where LONG and SHORT confluence are nearly tied!
        if abs(long_sc - short_sc) < 12:
            return
        play = verdict_pkg["play_a"] if long_sc >= short_sc else verdict_pkg["play_b"]
        if not play.get("valid"):
            return

        pred = play.get("prediction", {})
        grade = pred.get("grade", "C")
        win_prob = float(pred.get("win_prob_pct", 50.0))
        if grade not in ("A+", "A", "B") or win_prob < 57.5:
            return

        # Keep up to 10 diverse high-conviction 15m Swing/Intraday setups across Majors, Mid-Caps, Coils & Reversals
        tf_cap = 10 if timeframe == "15m" else 10
        open_tf_sigs = [
            s for s in self.signals.values()
            if s.get("timeframe") == timeframe and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED")
        ]

        entry_px = float(play["entry_price"])
        ez = list(play.get("entry_zone", [entry_px, entry_px]))
        sl_px = float(play["stop_loss"])
        tp1_px = float(play["tp1"])
        tp2_px = float(play["tp2"])
        side = play["side"]

        summary = tf_pkg.get("summary", {})
        struct_15 = tf_pkg.get("structure", {})
        atr = float(summary.get("atr14", abs(entry_px - sl_px)) or abs(entry_px - sl_px))
        dv_15 = deriv or {}
        oi_d24_15 = float(dv_15.get("oi_delta_24h_pct", 0.0) or 0.0)
        btc_sync_15 = str((macro or {}).get("btc_sync", "SYNCED"))

        # Predictable-First Gate A: Hard Trap Vetoes (Negative-Funding Squeezes, Strong BTC Impulse, Heavy Wall)
        sq_obj = verdict_pkg.get("squeeze_intel") or {}
        sq_phase_15 = str(sq_obj.get("phase", "NEUTRAL"))
        ob_m = ob_metrics or {}
        obi_15 = float(ob_m.get("obi", 0.0) or 0.0)
        play_liq = play.get("liquidity") or {}
        liq_ov = verdict_pkg.get("liquidity_overview") or {}
        liq_draw_15 = str(play_liq.get("liquidity_draw", liq_ov.get("liquidity_draw", "BALANCED_LIQ_RANGE")))
        sl_prot_15 = bool(play_liq.get("sl_protected", False))

        if side == "LONG":
            if funding_pct >= 0.075:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_DOWNTREND" and btc_sync_15 != "DECOUPLED ALPHA":
                return
            if sq_phase_15 in ("FIRING_LONG_SQUEEZE", "EXHAUSTED_UP_SHORT_NEXT") or obi_15 <= -0.28:
                return
            if liq_draw_15 == "LONG_LIQ_MAGNET_DOWN" and not sl_prot_15 and sq_phase_15 not in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG"):
                return
        else:
            # Never short negative-funding short-squeeze rockets or >85% 24h OI explosions!
            if funding_pct <= -0.055 or oi_d24_15 >= 85.0:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_UPTREND" and btc_sync_15 != "IDIOSYNCRATIC DUMP":
                return
            if sq_phase_15 in ("FIRING_SHORT_SQUEEZE", "EXHAUSTED_DOWN_LONG_NEXT") or obi_15 >= 0.28:
                return
            if liq_draw_15 == "SHORT_LIQ_MAGNET_UP" and not sl_prot_15 and sq_phase_15 not in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
                return

        # Predictable-First Gate B: Keep TRUE Structural Entry & Volatility-Scaled Stop
        dist_atr = abs(live_price - entry_px) / max(atr, 1e-12)
        if dist_atr > 1.80:
            return
        min_stop_15_pct = max(0.0038, min(0.0064, (atr / max(entry_px, 1e-12)) * 0.90))
        if abs(entry_px - sl_px) / max(entry_px, 1e-12) < min_stop_15_pct:
            return

        # Hygiene Gate 1: Never register a signal whose TP1 or SL has ALREADY been crossed by live_price!
        if side == "LONG" and (live_price <= sl_px or live_price >= tp1_px):
            return
        if side == "SHORT" and (live_price >= sl_px or live_price <= tp1_px):
            return

        in_zone_now = (ez[0] - 0.20 * atr) <= live_price <= (ez[1] + 0.20 * atr)
        lifecycle = "ENTER_NOW" if (in_zone_now or dist_atr <= 0.35) else "ARMED"

        cyc_90d = (macro or {}).get("cycle_90d") or verdict_pkg.get("cycle_90d") or {}
        archetype = classify_setup_archetype(
            side=side,
            structure=struct_15,
            summary=summary,
            funding_rate_pct=funding_pct,
            in_macro_zone=in_macro_zone,
            squeeze_phase=sq_phase_15,
            cycle_phase=str(cyc_90d.get("cycle_phase", "")),
        )

        # Predictable-First Gate C: Require closed-candle BOS/CHoCH or Sweep before catching 90D/Capitulation bottoms,
        # and stop chasing extended FIRING squeezes far from entry!
        has_bull_confirm = any(x.get("direction") in ("LONG", "BULL") for x in (struct_15.get("sweeps", [])[-2:] + struct_15.get("bos_choch", [])[-2:]))
        if archetype in ("💎 90D BOTTOM REVERSAL LONG", "🌱 CAPITULATION REVERSAL LONG"):
            if not has_bull_confirm or summary.get("trend") == "DOWNTREND":
                return
        if archetype in ("🚀 SHORT SQUEEZE FIRING", "🩸 LONG FLUSH SQUEEZE") and dist_atr > 0.65:
            return

        liquidity_context = {
            "short_liq_above": play_liq.get("short_liq_above") or liq_ov.get("short_liq_magnet"),
            "long_liq_below": play_liq.get("long_liq_below") or liq_ov.get("long_liq_magnet"),
            "target_magnet": play_liq.get("target_magnet", "Opposing Liquidity Pool"),
            "sl_protected": bool(play_liq.get("sl_protected", False)),
            "sl_guard": play_liq.get("sl_guard", "Structural ATR Guard"),
            "liquidity_draw": liq_draw_15,
            "draw_summary": liq_ov.get("draw_summary", ""),
            "funding_rate_pct": round(funding_pct, 4),
            "obi": round(obi_15, 3),
            "obi_state": str(ob_m.get("obi_state", "BALANCED")),
            "squeeze_intel": sq_obj,
        }
        dv_15 = deriv or {}
        st_15 = self.radar.market_state.get(symbol, {})
        wf_90d_15 = pred.get("walk_forward_90d") or ((macro or {}).get("wf_90d_long" if side == "LONG" else "wf_90d_short"))
        capital_context = {
            "open_interest_usdt": round(float(dv_15.get("open_interest_usdt", 0.0) or 0.0), 0),
            "oi_delta_1h_pct": round(float(dv_15.get("oi_delta_1h_pct", 0.0) or 0.0), 2),
            "oi_delta_24h_pct": round(float(dv_15.get("oi_delta_24h_pct", 0.0) or 0.0), 2),
            "quote_volume_24h": round(float(st_15.get("quote_volume_24h", 0.0) or 0.0), 0),
            "cycle_pos_90d_pct": cyc_90d.get("cycle_pos_90d_pct"),
            "cycle_badge": cyc_90d.get("cycle_badge", ""),
            "cycle_phase": cyc_90d.get("cycle_phase", ""),
            "going_up_from_price": cyc_90d.get("going_up_from_price"),
            "low_90d": cyc_90d.get("low_90d"),
            "high_90d": cyc_90d.get("high_90d"),
            "wf_90d_win_rate_pct": (wf_90d_15 or {}).get("win_rate_pct"),
            "wf_90d_samples": (wf_90d_15 or {}).get("sample_trades"),
        }

        eff_rr = round(abs(tp2_px - entry_px) / max(abs(entry_px - sl_px), 1e-9), 2)
        sel_conf = float(long_sc if side == "LONG" else short_sc)
        sel_counter = float(short_sc if side == "LONG" else long_sc)
        # Single clean Online Self-Learning Calibration using true heuristic baseline (no double-counting!)
        ml_cal = self.learner.score_setup(
            symbol=symbol,
            side=side,
            timeframe=timeframe,
            heuristic_prob=float(pred.get("heuristic_win_prob_pct", win_prob)) / 100.0,
            heuristic_expected_r=float(pred.get("heuristic_expected_r", pred.get("expected_r", 0.45))),
            archetype=archetype,
            confluence_score=sel_conf,
            counter_score=sel_counter,
            rr_ratio=eff_rr,
            entry_distance_atr=dist_atr,
            wf_stats=pred.get("walk_forward", {}),
            liquidity_context=liquidity_context,
            funding_rate_pct=funding_pct,
            obi=obi_15,
            squeeze_intel=sq_obj,
        )
        if ml_cal.get("quarantined"):
            return
        # Hard ML Veto: if trained online model sees < 48% raw win prob (e.g. shorting squeeze fuel), veto immediately!
        if self.learner.promoted_linear and float(ml_cal.get("ml_raw_prob_pct", 55.0)) < 48.0:
            return
        win_prob = float(ml_cal["calibrated_win_prob_pct"])
        exp_r = float(ml_cal["calibrated_expected_r"])
        wf_st = pred.get("walk_forward", {})
        wf_n_15 = int(wf_st.get("sample_trades", 0) or 0)
        wf_pf_15 = float(wf_st.get("profit_factor", 1.2) or 1.2)
        wf_90_n = int((wf_90d_15 or {}).get("sample_trades", 0) or 0)
        wf_90_pf = float((wf_90d_15 or {}).get("profit_factor", 1.2) or 1.2)
        neg_wf = (wf_n_15 >= 6 and wf_pf_15 < 0.95) or (wf_90_n >= 12 and wf_90_pf < 0.92 and wf_pf_15 < 1.05)
        if neg_wf:
            return
        play_chk = play.get("checklist") or {}
        if int(play_chk.get("passed", 5)) < 4 or play_chk.get("tier") == "WAIT":
            return
        if win_prob >= 70.5 and eff_rr >= 2.05 and exp_r >= 0.62:
            grade = "A+"
        elif win_prob >= 62.5 and eff_rr >= 1.95 and exp_r >= 0.36:
            grade = "A"
        else:
            return

        if not existing and len(open_tf_sigs) >= tf_cap:
            armed_only = [s for s in open_tf_sigs if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_only:
                return
            weakest = min(armed_only, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if win_prob <= float(weakest.get("win_prob_pct", 0.0)) + 1.5:
                return
            self.signals.pop(weakest["id"], None)

        now_ms = int(time.time() * 1000)
        sig_id = existing["id"] if existing else f"{symbol}_{timeframe}_{side}_{now_ms // 1000}"
        dist_entry_pct = round(((entry_px - live_price) / max(live_price, 1e-12)) * 100.0, 2)

        record = {
            "id": sig_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "tab_target": tab_target,
            "side": side,
            "archetype": archetype,
            "grade": grade,
            "win_prob_pct": win_prob,
            "heuristic_win_prob_pct": float(pred.get("heuristic_win_prob_pct", win_prob)),
            "expected_r": exp_r,
            "ml_calibration": ml_cal,
            "confluence_score": int(sel_conf),
            "counter_score": int(sel_counter),
            "entry_distance_atr": round(dist_atr, 3),
            "distance_to_entry_pct": dist_entry_pct,
            "checklist": play_chk,
            "walk_forward": pred.get("walk_forward", {}),
            "walk_forward_90d": wf_90d_15,
            "capital_context": capital_context,
            "entry_zone": ez,
            "entry_price": entry_px,
            "stop_loss": sl_px,
            "active_stop_loss": sl_px,
            "tp1": tp1_px,
            "tp2": tp2_px,
            "rr_ratio": eff_rr,
            "max_leverage": int(play.get("max_leverage", 3)),
            "trigger": play.get("trigger", ""),
            "rationale": self._filter_directional_rationale(side, list(verdict_pkg.get("rationale", [])), archetype),
            "liquidity_context": liquidity_context,
            "management": play.get("management") or {},
            "price_precision": price_precision,
            "created_ms": existing["created_ms"] if existing else now_ms,
            "updated_ms": now_ms,
            "expires_ms": existing["expires_ms"] if (existing and existing.get("expires_ms")) else (now_ms + (90 * 60 * 1000 if timeframe == "15m" else 35 * 60 * 1000)),
            "lifecycle": lifecycle,
            "live_price": live_price,
            "fill_price": None,
            "filled_ms": None,
            "resolved_ms": None,
            "unrealized_r": 0.0,
            "realized_r": None,
        }
        # Immediately fill if live_price is already inside the entry zone
        self._step_single_signal(record, live_price, now_ms)
        self.signals[sig_id] = record

    def _maybe_register_scalp_signal(
        self,
        symbol: str,
        live_price: float,
        price_precision: int,
        k5m: List[Dict[str, Any]],
        tf5: Dict[str, Any],
        verdict5: Dict[str, Any],
        funding_pct: float,
        trap_codes: List[str],
        in_htf_zone: bool,
        ob_metrics: Optional[Dict[str, Any]] = None,
        deriv: Optional[Dict[str, Any]] = None,
        macro: Optional[Dict[str, Any]] = None,
        btc_regime: str = "NEUTRAL",
    ) -> None:
        existing = self._has_open_signal(symbol, "5m")
        if existing and existing["lifecycle"] in ("IN_TRADE", "TP1_LOCKED"):
            if not existing.get("liquidity_context"):
                play_cur = verdict5["play_a"] if existing.get("side") == "LONG" else verdict5["play_b"]
                p_liq = play_cur.get("liquidity") or {}
                l_ov = verdict5.get("liquidity_overview") or {}
                ob_m = ob_metrics or {}
                existing["liquidity_context"] = {
                    "short_liq_above": p_liq.get("short_liq_above") or l_ov.get("short_liq_magnet"),
                    "long_liq_below": p_liq.get("long_liq_below") or l_ov.get("long_liq_magnet"),
                    "target_magnet": p_liq.get("target_magnet", "Micro Liquidity Pool"),
                    "sl_protected": bool(p_liq.get("sl_protected", False)),
                    "sl_guard": p_liq.get("sl_guard", "Micro ATR Guard"),
                    "liquidity_draw": p_liq.get("liquidity_draw", l_ov.get("liquidity_draw", "BALANCED_LIQ_RANGE")),
                    "draw_summary": l_ov.get("draw_summary", ""),
                    "funding_rate_pct": round(funding_pct, 4),
                    "obi": round(float(ob_m.get("obi", 0.0) or 0.0), 3),
                    "obi_state": str(ob_m.get("obi_state", "BALANCED")),
                }
                existing["management"] = play_cur.get("management") or {}
            return

        long_sc = int(verdict5.get("long_score", 0))
        short_sc = int(verdict5.get("short_score", 0))
        # Anti-Chop Filter on 5m: require clear directional dominance (>=10pt spread & >=56 score)
        if abs(long_sc - short_sc) < 10 or max(long_sc, short_sc) < 56:
            return
        play = verdict5["play_a"] if long_sc >= short_sc else verdict5["play_b"]
        if not play.get("valid"):
            return

        side = play["side"]
        sl_5m = float(play["stop_loss"])
        tp1_5m = float(play["tp1"])
        # Hygiene Gate 1: Never register an already-crossed 5m scalp signal (eliminates instant MISSED_RUN / INVALIDATED spam)
        if side == "LONG" and (live_price <= sl_5m or live_price >= tp1_5m):
            return
        if side == "SHORT" and (live_price >= sl_5m or live_price <= tp1_5m):
            return

        wf = walk_forward_backtest(k5m, side=side, horizon_bars=16)
        wf_samples = int(wf.get("sample_trades", 0) or 0)
        wf_post = float(wf.get("posterior_win_prob", 0.54))
        wf_pf_5m = float(wf.get("profit_factor", 1.15) or 1.15)
        # Balanced WF Gate: block negative historical edge (<0.98 PF or <51.5% posterior) without requiring 70% WR!
        if (wf_samples >= 10 and (wf_post < 0.515 or wf_pf_5m < 0.98)) or (6 <= wf_samples < 10 and wf_post < 0.495):
            return

        s5 = tf5.get("summary", {})
        st5_struct = tf5.get("structure", {})
        atr = float(s5.get("atr14", live_price * 0.003) or live_price * 0.003)
        entry_px = float(play["entry_price"])
        dist_atr = abs(live_price - entry_px) / max(atr, 1e-12)

        play_liq = play.get("liquidity") or {}
        liq_ov = verdict5.get("liquidity_overview") or {}
        ob_m = ob_metrics or {}
        obi_val = float(ob_m.get("obi", 0.0) or 0.0)
        liq_draw = play_liq.get("liquidity_draw", liq_ov.get("liquidity_draw", "BALANCED_LIQ_RANGE"))
        sl_prot_5m = bool(play_liq.get("sl_protected", False))

        sq_st = (self.radar.market_state.get(symbol, {}).get("squeeze_intel") or {})
        sq_phase_5m = str(sq_st.get("phase", "NEUTRAL"))
        dv_5m_pre = deriv or {}
        oi_d24_5m = float(dv_5m_pre.get("oi_delta_24h_pct", 0.0) or 0.0)
        btc_sync_5m = str((macro or {}).get("btc_sync", "SYNCED"))

        # Predictable-First 5m Safety Gates: Block tiny <0.30% stops, negative-funding short squeezes & heavy opposing walls
        min_5m_stop = max(0.0028, min(0.0042, (atr / max(entry_px, 1e-12)) * 0.85))
        if abs(entry_px - sl_5m) / max(entry_px, 1e-12) < min_5m_stop or dist_atr > 1.45:
            return
        if side == "LONG":
            if funding_pct >= 0.075:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_DOWNTREND" and btc_sync_5m != "DECOUPLED ALPHA":
                return
            if sq_phase_5m in ("EXHAUSTED_UP_SHORT_NEXT", "FIRING_LONG_SQUEEZE") or obi_val <= -0.25:
                return
            if liq_draw == "LONG_LIQ_MAGNET_DOWN" and not sl_prot_5m and sq_phase_5m not in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG"):
                return
        else:
            if funding_pct <= -0.055 or oi_d24_5m >= 85.0:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_UPTREND" and btc_sync_5m != "IDIOSYNCRATIC DUMP":
                return
            if sq_phase_5m in ("EXHAUSTED_DOWN_LONG_NEXT", "FIRING_SHORT_SQUEEZE") or obi_val >= 0.25:
                return
            if liq_draw == "SHORT_LIQ_MAGNET_UP" and not sl_prot_5m and sq_phase_5m not in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
                return

        # Hygiene Gate 3: Require closed-candle Sweep or BOS/CHoCH before fading EXHAUSTED tops/bottoms
        has_bear_struct = any(x.get("direction") in ("SHORT", "BEAR") for x in (st5_struct.get("sweeps", [])[-2:] + st5_struct.get("bos_choch", [])[-2:]))
        has_bull_struct = any(x.get("direction") in ("LONG", "BULL") for x in (st5_struct.get("sweeps", [])[-2:] + st5_struct.get("bos_choch", [])[-2:]))
        if side == "SHORT" and sq_phase_5m == "EXHAUSTED_UP_SHORT_NEXT" and not has_bear_struct:
            return
        if side == "LONG" and sq_phase_5m == "EXHAUSTED_DOWN_LONG_NEXT" and not has_bull_struct:
            return

        liq_logit = 0.0
        if side == "LONG":
            if liq_draw == "SHORT_LIQ_MAGNET_UP":
                liq_logit += 0.14
            elif liq_draw == "LONG_LIQ_MAGNET_DOWN":
                liq_logit -= 0.08
            if obi_val >= 0.15:
                liq_logit += 0.10
            elif obi_val <= -0.10:
                liq_logit -= 0.08
            if btc_regime == "DOWNTREND" and btc_sync_5m != "DECOUPLED ALPHA":
                liq_logit -= 0.08
        else:
            if liq_draw == "LONG_LIQ_MAGNET_DOWN":
                liq_logit += 0.14
            elif liq_draw == "SHORT_LIQ_MAGNET_UP":
                liq_logit -= 0.08
            if obi_val <= -0.15:
                liq_logit += 0.10
            elif obi_val >= 0.10:
                liq_logit -= 0.08
            if btc_regime == "UPTREND" and btc_sync_5m != "IDIOSYNCRATIC DUMP":
                liq_logit -= 0.08

        if side == "LONG" and sq_phase_5m in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG"):
            liq_logit += 0.14
        elif side == "SHORT" and sq_phase_5m in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
            liq_logit += 0.14

        archetype_5m = classify_setup_archetype(side, st5_struct, s5, funding_pct, in_htf_zone, squeeze_phase=sq_phase_5m)
        if archetype_5m == "TREND FVG RETEST" and float(wf.get("posterior_win_prob", 0.54)) < 0.55:
            return

        liquidity_context = {
            "short_liq_above": play_liq.get("short_liq_above") or liq_ov.get("short_liq_magnet"),
            "long_liq_below": play_liq.get("long_liq_below") or liq_ov.get("long_liq_magnet"),
            "target_magnet": play_liq.get("target_magnet", "Micro Liquidity Pool"),
            "sl_protected": bool(play_liq.get("sl_protected", False)),
            "sl_guard": play_liq.get("sl_guard", "Micro ATR Guard"),
            "liquidity_draw": liq_draw,
            "draw_summary": liq_ov.get("draw_summary", ""),
            "funding_rate_pct": round(funding_pct, 4),
            "obi": round(obi_val, 3),
            "obi_state": str(ob_m.get("obi_state", "BALANCED")),
            "squeeze_intel": sq_st,
        }

        cyc_5m = (macro or {}).get("cycle_90d") or {}
        wf_90d_5m = (macro or {}).get("wf_90d_long" if side == "LONG" else "wf_90d_short")
        dv_5m = deriv or {}
        st_5m = self.radar.market_state.get(symbol, {})
        capital_context_5m = {
            "open_interest_usdt": round(float(dv_5m.get("open_interest_usdt", 0.0) or 0.0), 0),
            "oi_delta_1h_pct": round(float(dv_5m.get("oi_delta_1h_pct", 0.0) or 0.0), 2),
            "oi_delta_24h_pct": round(float(dv_5m.get("oi_delta_24h_pct", 0.0) or 0.0), 2),
            "quote_volume_24h": round(float(st_5m.get("quote_volume_24h", 0.0) or 0.0), 0),
            "cycle_pos_90d_pct": cyc_5m.get("cycle_pos_90d_pct"),
            "cycle_badge": cyc_5m.get("cycle_badge", ""),
            "cycle_phase": cyc_5m.get("cycle_phase", ""),
            "going_up_from_price": cyc_5m.get("going_up_from_price"),
            "low_90d": cyc_5m.get("low_90d"),
            "high_90d": cyc_5m.get("high_90d"),
            "wf_90d_win_rate_pct": (wf_90d_5m or {}).get("win_rate_pct"),
            "wf_90d_samples": (wf_90d_5m or {}).get("sample_trades"),
        }

        sel_5m_conf = long_sc if side == "LONG" else short_sc
        sel_5m_counter = short_sc if side == "LONG" else long_sc
        pred = calibrate_setup_prediction(
            confluence_score=sel_5m_conf,
            counter_score=sel_5m_counter,
            rr_ratio=float(play.get("net_rr", play.get("gross_rr", 1.8))),
            entry_distance_atr=dist_atr,
            atr_pct=float(s5.get("atr_pct", 0.5)),
            rvol=float(s5.get("rvol", 1.0)),
            wf_stats=wf,
            trap_codes=trap_codes,
            side=side,
            funding_rate_pct=funding_pct,
            liquidity_bonus_logit=liq_logit,
            symbol=symbol,
            timeframe="5m",
            archetype=archetype_5m,
            liquidity_context=liquidity_context,
            obi=obi_val,
            squeeze_intel=sq_st,
            wf_macro_90d=wf_90d_5m,
        )
        if pred["grade"] not in ("A+", "A"):
            return
        # Hard ML Veto on 5m: never emit when trained ML sees < 48% raw win probability!
        ml_5m = pred.get("ml_calibration") or {}
        if self.learner.promoted_linear and float(ml_5m.get("ml_raw_prob_pct", 55.0)) < 48.0:
            return
        if archetype_5m in ("🚀 SHORT SQUEEZE FIRING", "🩸 LONG FLUSH SQUEEZE") and dist_atr > 0.55:
            return

        # Dedicated 5m Sniper Quota (up to 10 diverse 5m setups; evict weakest ONLY after new candidate proves higher win_prob!)
        open_5m = [
            s for s in self.signals.values()
            if s.get("timeframe") == "5m" and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED")
        ]
        if not existing and len(open_5m) >= 10:
            armed_5m = [s for s in open_5m if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_5m:
                return
            weakest_5m = min(armed_5m, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if float(pred["win_prob_pct"]) <= float(weakest_5m.get("win_prob_pct", 0.0)) + 1.5:
                return
            self.signals.pop(weakest_5m["id"], None)

        now_ms = int(time.time() * 1000)
        sig_id = existing["id"] if existing else f"{symbol}_5m_{side}_{now_ms // 1000}"
        band_half = 0.15 * atr
        ez = [round(entry_px - band_half, price_precision + 1), round(entry_px + band_half, price_precision + 1)]
        lifecycle = "ENTER_NOW" if dist_atr <= 0.35 else "ARMED"
        dist_entry_5m_pct = round(((entry_px - live_price) / max(live_price, 1e-12)) * 100.0, 2)
        stop_5m_pct = round((abs(entry_px - sl_5m) / max(entry_px, 1e-12)) * 100.0, 2)
        chk_5m = {
            "passed": 6 if pred["grade"] == "A+" else 5,
            "total": 6,
            "badge": "🟢 6/6 SNIPER CONFIDENCE" if pred["grade"] == "A+" else "🟢 5/6 HIGH CONFIDENCE",
            "distance_to_entry_pct": dist_entry_5m_pct,
            "abs_distance_pct": abs(dist_entry_5m_pct),
            "stop_distance_pct": stop_5m_pct,
            "guidance": (
                f"READY NOW: Place Limit {'BUY' if side == 'LONG' else 'SELL'} @ {round(entry_px, price_precision)}, SL @ {round(sl_5m, price_precision)}, TP1 (50%) @ {round(float(play['tp1']), price_precision)}."
                if abs(dist_entry_5m_pct) <= 0.25
                else f"PLACE RESTING LIMIT {'BUY' if side == 'LONG' else 'SELL'} @ {round(entry_px, price_precision)} ({abs(dist_entry_5m_pct):.2f}% away) — do not market chase."
            ),
        }

        record = {
            "id": sig_id,
            "symbol": symbol,
            "timeframe": "5m",
            "tab_target": "scalp",
            "side": side,
            "archetype": archetype_5m,
            "grade": pred["grade"],
            "win_prob_pct": pred["win_prob_pct"],
            "heuristic_win_prob_pct": pred.get("heuristic_win_prob_pct", pred["win_prob_pct"]),
            "expected_r": pred["expected_r"],
            "ml_calibration": pred.get("ml_calibration"),
            "confluence_score": int(sel_5m_conf),
            "counter_score": int(sel_5m_counter),
            "entry_distance_atr": round(dist_atr, 3),
            "distance_to_entry_pct": dist_entry_5m_pct,
            "checklist": chk_5m,
            "walk_forward": wf,
            "walk_forward_90d": wf_90d_5m,
            "capital_context": capital_context_5m,
            "entry_zone": ez,
            "entry_price": entry_px,
            "stop_loss": float(play["stop_loss"]),
            "active_stop_loss": float(play["stop_loss"]),
            "tp1": float(play["tp1"]),
            "tp2": float(play["tp2"]),
            "rr_ratio": float(play.get("net_rr", 1.8)),
            "max_leverage": 4,
            "trigger": play.get("trigger", ""),
            "rationale": self._filter_directional_rationale(side, list(verdict5.get("rationale", [])), archetype_5m),
            "liquidity_context": liquidity_context,
            "management": play.get("management") or {},
            "price_precision": price_precision,
            "created_ms": existing["created_ms"] if existing else now_ms,
            "updated_ms": now_ms,
            "expires_ms": existing["expires_ms"] if (existing and existing.get("expires_ms")) else (now_ms + 35 * 60 * 1000),
            "lifecycle": lifecycle,
            "live_price": live_price,
            "fill_price": None,
            "filled_ms": None,
            "resolved_ms": None,
            "unrealized_r": 0.0,
            "realized_r": None,
        }
        self._step_single_signal(record, live_price, now_ms)
        self.signals[sig_id] = record

    def update_live_lifecycles(self, now_ms: Optional[int] = None) -> bool:
        """Advance all open signals against live whole-market WebSocket prices."""
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        transitioned = False
        for sig in list(self.signals.values()):
            lc_before = sig["lifecycle"]
            if lc_before not in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED"):
                continue
            st = self.radar.market_state.get(sig["symbol"])
            if not st:
                continue
            px = float(st.get("last_price") or st.get("mark_price") or 0.0)
            if px <= 0:
                continue
            self._step_single_signal(sig, px, now)
            if sig["lifecycle"] != lc_before:
                transitioned = True

        if transitioned:
            self._save_persisted()
        return transitioned

    def _step_single_signal(self, sig: Dict[str, Any], live_px: float, now_ms: int) -> None:
        sig["live_price"] = live_px
        sig["updated_ms"] = now_ms
        side = sig["side"]
        entry = float(sig["entry_price"])
        ez = sig.get("entry_zone", [entry, entry])
        sl = float(sig["stop_loss"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["tp2"])
        risk = max(abs(entry - sl), 1e-12)
        lc = sig["lifecycle"]

        # Stage 1: Waiting for fill (ENTER_NOW / ARMED)
        if lc in ("ENTER_NOW", "ARMED"):
            # Invalidate if price broke SL or already ran to TP1 without touching entry zone
            if side == "LONG":
                if live_px <= sl:
                    sig["lifecycle"] = "INVALIDATED"
                    sig["resolved_ms"] = now_ms
                    return
                if live_px >= tp1 and sig.get("fill_price") is None:
                    sig["lifecycle"] = "MISSED_RUN"
                    sig["resolved_ms"] = now_ms
                    return
                # True Resting Limit BUY: fills ONLY at or below `entry_price` (never chases above entry!)
                if sl < live_px <= entry * 1.0002:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["fill_price"] = min(live_px, entry)
                    sig["filled_ms"] = now_ms
            else:
                if live_px >= sl:
                    sig["lifecycle"] = "INVALIDATED"
                    sig["resolved_ms"] = now_ms
                    return
                if live_px <= tp1 and sig.get("fill_price") is None:
                    sig["lifecycle"] = "MISSED_RUN"
                    sig["resolved_ms"] = now_ms
                    return
                # True Resting Limit SELL: fills ONLY at or above `entry_price` (never chases below entry!)
                if entry * 0.9998 <= live_px < sl:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["fill_price"] = max(live_px, entry)
                    sig["filled_ms"] = now_ms

            if sig["lifecycle"] in ("ENTER_NOW", "ARMED") and now_ms > int(sig.get("expires_ms", now_ms + 1)):
                sig["lifecycle"] = "EXPIRED"
                sig["resolved_ms"] = now_ms
            return

        # Stage 2: Filled & Active (IN_TRADE or TP1_LOCKED)
        fill = float(sig.get("fill_price") or entry)
        eff_risk = max(abs(fill - sl), 1e-12)
        tp1_r = abs(tp1 - fill) / eff_risk
        tp2_r = abs(tp2 - fill) / eff_risk
        fee_r = round(min(0.45, (fill * 0.00075) / eff_risk), 3)

        if side == "LONG":
            cur_r = (live_px - fill) / eff_risk
            sig["unrealized_r"] = round(cur_r, 2)
            if lc == "IN_TRADE":
                if live_px <= sl:
                    sig["lifecycle"] = "STOPPED"
                    sig["realized_r"] = -1.0
                    sig["realized_r_net"] = round(-1.0 - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px >= tp2:
                    gross_r = round(0.5 * tp1_r + 0.5 * tp2_r, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px >= tp1:
                    sig["lifecycle"] = "TP1_LOCKED"
                    sig["active_stop_loss"] = fill  # Move runner SL to Breakeven!
            elif lc == "TP1_LOCKED":
                if live_px >= tp2:
                    gross_r = round(0.5 * tp1_r + 0.5 * tp2_r, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px <= fill:
                    gross_r = round(0.5 * tp1_r, 2)
                    sig["lifecycle"] = "TP1_BE_WIN"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
        else:
            cur_r = (fill - live_px) / eff_risk
            sig["unrealized_r"] = round(cur_r, 2)
            if lc == "IN_TRADE":
                if live_px >= sl:
                    sig["lifecycle"] = "STOPPED"
                    sig["realized_r"] = -1.0
                    sig["realized_r_net"] = round(-1.0 - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px <= tp2:
                    gross_r = round(0.5 * tp1_r + 0.5 * tp2_r, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px <= tp1:
                    sig["lifecycle"] = "TP1_LOCKED"
                    sig["active_stop_loss"] = fill
            elif lc == "TP1_LOCKED":
                if live_px <= tp2:
                    gross_r = round(0.5 * tp1_r + 0.5 * tp2_r, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif live_px >= fill:
                    gross_r = round(0.5 * tp1_r, 2)
                    sig["lifecycle"] = "TP1_BE_WIN"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms

        # Active trade time-stop so flat filled setups don't lock slots forever (6h for 15m, 2h for 5m)
        if sig["lifecycle"] == "IN_TRADE" and sig.get("filled_ms"):
            max_hold_ms = (6 * 3600 * 1000) if sig.get("timeframe") == "15m" else (2 * 3600 * 1000)
            if (now_ms - int(sig["filled_ms"])) >= max_hold_ms:
                cur_r_val = float(sig.get("unrealized_r", 0.0))
                sig["lifecycle"] = "TP1_BE_WIN" if cur_r_val > 0.2 else "STOPPED"
                sig["realized_r"] = round(max(-1.0, min(1.5, cur_r_val)), 2)
                sig["realized_r_net"] = round(sig["realized_r"] - fee_r, 2)
                sig["fee_r"] = fee_r
                sig["resolved_ms"] = now_ms

        # Continuous Self-Learning Hook: immediately ingest any newly resolved trade & recalibrate model!
        if sig["lifecycle"] in ("TP2_WON", "TP1_BE_WIN", "STOPPED") and lc not in ("TP2_WON", "TP1_BE_WIN", "STOPPED"):
            try:
                self.learner.record_predicted_trade(sig, auto_retrain=True)
            except Exception as exc:
                logger.debug("Learner record_predicted_trade warning: %s", exc)

    def get_dashboard_payload(self) -> Dict[str, Any]:
        all_sigs = list(self.signals.values())
        open_states = ("ENTER_NOW", "IN_TRADE", "TP1_LOCKED", "ARMED")
        active = [s for s in all_sigs if s["lifecycle"] in open_states]
        resolved_trades = [
            s for s in all_sigs if s["lifecycle"] in ("TP2_WON", "TP1_BE_WIN", "STOPPED")
        ]

        # Rank active: A+ > A > B, IN_TRADE/ENTER_NOW first, then win_prob_pct desc
        grade_rank = {"A+": 3, "A": 2, "B": 1, "C": 0}
        lc_rank = {"IN_TRADE": 4, "TP1_LOCKED": 4, "ENTER_NOW": 3, "ARMED": 2}
        active.sort(
            key=lambda s: (
                grade_rank.get(s.get("grade", "C"), 0),
                lc_rank.get(s.get("lifecycle", ""), 0),
                float(s.get("win_prob_pct", 0.0)),
            ),
            reverse=True,
        )
        resolved_trades.sort(key=lambda s: int(s.get("resolved_ms") or s.get("updated_ms") or 0), reverse=True)

        wins = sum(1 for s in resolved_trades if float(s.get("realized_r") or 0.0) > 0)
        total_res = len(resolved_trades)
        win_rate = round((wins / total_res) * 100.0, 1) if total_res > 0 else None
        cum_r = round(sum(float(s.get("realized_r") or 0.0) for s in resolved_trades), 2)
        unreal_r = round(
            sum(float(s.get("unrealized_r") or 0.0) for s in active if s["lifecycle"] in ("IN_TRADE", "TP1_LOCKED")),
            2,
        )

        return {
            "last_scan_ms": self.last_scan_ms,
            "scan_count": self.scan_count,
            "stats": {
                "active_signals": len(active),
                "a_plus_count": sum(1 for s in active if s.get("grade") == "A+"),
                "in_trade_count": sum(1 for s in active if s["lifecycle"] in ("IN_TRADE", "TP1_LOCKED")),
                "resolved_count": total_res,
                "verified_win_rate_pct": win_rate,
                "cumulative_realized_r": cum_r,
                "open_unrealized_r": unreal_r,
            },
            "ml_model": self.learner.get_status_payload(),
            "active_signals": active,
            "resolved_signals": resolved_trades[:30],
        }
