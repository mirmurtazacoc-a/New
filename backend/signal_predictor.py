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
    analyze_pdh_pdl_and_killzones,
    analyze_silent_macro,
    analyze_timeframe,
    classify_price_oi_quadrant,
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
MANUAL_TRADER_FILE = config.DATA_DIR / "manual_trader_state.json"


# ---------------------------------------------------------------------------
# 1. Leak-Free Chronological Walk-Forward Setup Backtester
# ---------------------------------------------------------------------------

def _classify_wf_family(archetype: str) -> str:
    """Map setup archetype label into one of 4 structural walk-forward backtest families."""
    arch_u = str(archetype or "AUTO").strip().upper()
    if arch_u in ("", "AUTO", "ANY"):
        return "AUTO"
    if any(k in arch_u for k in ("SWEEP", "SPRING", "UTAD", "REVERSAL", "CAPITULATION", "BLOW-OFF", "BLOWOFF", "EXHAUSTED")):
        return "SWEEP_REVERSAL"
    if any(k in arch_u for k in ("COIL", "SQUEEZE", "BREAKOUT", "BOS")):
        return "COIL_BREAKOUT"
    if any(k in arch_u for k in ("FVG", "PULLBACK", "ORDER BLOCK", "CONFLUENCE", "RETEST")):
        return "FVG_PULLBACK"
    return "AUTO"


def walk_forward_backtest(
    candles: List[Dict[str, Any]],
    side: str,
    archetype: str = "AUTO",
    horizon_bars: int = 20,
    symbol: str = "",
) -> Dict[str, Any]:
    """
    Chronologically backtest the directional setup over historical closed candles,
    strictly matching the setup's structural archetype (`FVG_PULLBACK`, `SWEEP_REVERSAL`,
    `COIL_BREAKOUT`, or `AUTO` composite).
    Strictly uses candles[:t+1] for signal detection and forward candles for resting-limit
    fill + outcome evaluation (conservative SL-first rule if both hit on same bar).
    """
    if candles and not bool(candles[-1].get("is_closed", True)):
        candles = candles[:-1]
    n = len(candles)
    req_family = _classify_wf_family(archetype)
    sym_u = str(symbol or "").upper()
    _majors = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"}
    min_stop_pct = 0.0045 if sym_u in _majors else (0.0055 if sym_u else 0.0020)
    if n < 50:
        return {
            "sample_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 50.0,
            "avg_r": 0.0,
            "profit_factor": 1.0,
            "posterior_win_prob": 0.50,
            "matched_family": req_family,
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

    def _run_family_sim(fam: str) -> List[float]:
        sim_outcomes_r: List[float] = []
        cooldown_until = 0
        for t in range(30, n - max(8, horizon_bars)):
            if t < cooldown_until:
                continue
            atr = float(atr_arr[t]) if not np.isnan(atr_arr[t]) and atr_arr[t] > 0 else closes[t] * 0.005
            v_avg = float(vol_sma[t - 1]) if not np.isnan(vol_sma[t - 1]) and vol_sma[t - 1] > 0 else vols[t]
            rvol = vols[t] / max(v_avg, 1e-12)
            rng = max(highs[t] - lows[t], 1e-12)

            prior_low_12 = float(np.min(lows[t - 12 : t]))
            prior_high_12 = float(np.max(highs[t - 12 : t]))
            prior_low_10 = float(np.min(lows[t - 10 : t]))
            prior_high_10 = float(np.max(highs[t - 10 : t]))
            prior_low_8 = float(np.min(lows[t - 8 : t]))
            prior_high_8 = float(np.max(highs[t - 8 : t]))

            triggered = False
            use_resting_limit = False
            entry = float(closes[t])
            risk = max(1.05 * atr, entry * min_stop_pct)

            if fam == "SWEEP_REVERSAL":
                if is_long:
                    lower_wick = min(opens[t], closes[t]) - lows[t]
                    sweep_hit = lows[t] < prior_low_10 and closes[t] > prior_low_10 and (rvol >= 1.05 or lower_wick / rng >= 0.30)
                    os_spring = (not np.isnan(rsi_arr[t]) and rsi_arr[t] <= 35.0) and closes[t] > opens[t] and lower_wick / rng >= 0.28
                    triggered = bool(sweep_hit or os_spring)
                    if triggered:
                        wick_risk = entry - (float(lows[t]) - 0.18 * atr)
                        risk = max(0.85 * atr, entry * min_stop_pct, min(1.85 * atr, wick_risk))
                else:
                    upper_wick = highs[t] - max(opens[t], closes[t])
                    sweep_hit = highs[t] > prior_high_10 and closes[t] < prior_high_10 and (rvol >= 1.05 or upper_wick / rng >= 0.30)
                    ob_utad = (not np.isnan(rsi_arr[t]) and rsi_arr[t] >= 65.0) and closes[t] < opens[t] and upper_wick / rng >= 0.28
                    triggered = bool(sweep_hit or ob_utad)
                    if triggered:
                        wick_risk = (float(highs[t]) + 0.18 * atr) - entry
                        risk = max(0.85 * atr, entry * min_stop_pct, min(1.85 * atr, wick_risk))

            elif fam == "COIL_BREAKOUT":
                recent_rng_5 = float(np.mean(highs[t - 5 : t] - lows[t - 5 : t]))
                coiled = recent_rng_5 <= 1.08 * atr
                clv_t = (closes[t] - lows[t]) / rng
                if is_long:
                    triggered = bool(closes[t] > prior_high_8 and clv_t >= 0.56 and (rvol >= 1.35 or (coiled and rvol >= 1.08)))
                else:
                    triggered = bool(closes[t] < prior_low_8 and clv_t <= 0.44 and (rvol >= 1.35 or (coiled and rvol >= 1.08)))

            elif fam == "FVG_PULLBACK":
                if is_long:
                    has_bull_fvg = (
                        lows[t] > highs[t - 2]
                        and (closes[t - 1] - opens[t - 1]) > 0.35 * atr
                        and fast_ma[t] >= slow_ma[t] * 0.998
                    )
                    in_ema_pocket = (
                        fast_ma[t] > slow_ma[t]
                        and lows[t] <= fast_ma[t] * 1.005
                        and closes[t] > opens[t]
                        and closes[t] >= slow_ma[t] * 0.996
                        and (np.isnan(rsi_arr[t]) or 34 <= rsi_arr[t] <= 70)
                    )
                    if has_bull_fvg:
                        triggered = True
                        use_resting_limit = True
                        fvg_anchor = 0.35 * float(highs[t - 2]) + 0.65 * float(lows[t])
                        entry = min(float(closes[t]), max(float(closes[t]) - 1.15 * atr, fvg_anchor))
                        raw_sl = float(highs[t - 2]) - 0.35 * atr
                        risk = max(0.90 * atr, entry * min_stop_pct, min(1.75 * atr, entry - raw_sl))
                    elif in_ema_pocket:
                        triggered = True
                        use_resting_limit = abs(closes[t] - fast_ma[t]) > 0.12 * atr
                        entry = min(float(closes[t]), max(float(closes[t]) - 0.35 * atr, float(fast_ma[t])))
                        risk = max(1.00 * atr, entry * min_stop_pct)
                else:
                    has_bear_fvg = (
                        highs[t] < lows[t - 2]
                        and (opens[t - 1] - closes[t - 1]) > 0.35 * atr
                        and fast_ma[t] <= slow_ma[t] * 1.002
                    )
                    in_ema_pocket = (
                        fast_ma[t] < slow_ma[t]
                        and highs[t] >= fast_ma[t] * 0.995
                        and closes[t] < opens[t]
                        and closes[t] <= slow_ma[t] * 1.004
                        and (np.isnan(rsi_arr[t]) or 30 <= rsi_arr[t] <= 66)
                    )
                    if has_bear_fvg:
                        triggered = True
                        use_resting_limit = True
                        fvg_anchor = 0.65 * float(highs[t]) + 0.35 * float(lows[t - 2])
                        entry = max(float(closes[t]), min(float(closes[t]) + 1.15 * atr, fvg_anchor))
                        raw_sl = float(lows[t - 2]) + 0.35 * atr
                        risk = max(0.90 * atr, entry * min_stop_pct, min(1.75 * atr, raw_sl - entry))
                    elif in_ema_pocket:
                        triggered = True
                        use_resting_limit = abs(closes[t] - fast_ma[t]) > 0.12 * atr
                        entry = max(float(closes[t]), min(float(closes[t]) + 0.35 * atr, float(fast_ma[t])))
                        risk = max(1.00 * atr, entry * min_stop_pct)

            else:
                if is_long:
                    lower_wick = min(opens[t], closes[t]) - lows[t]
                    sweep_ok = lows[t] < prior_low_12 and closes[t] > prior_low_12 and (rvol >= 1.15 or lower_wick / rng >= 0.35)
                    pullback_ok = (
                        fast_ma[t] > slow_ma[t]
                        and lows[t] <= fast_ma[t] * 1.003
                        and closes[t] > opens[t]
                        and closes[t] >= fast_ma[t] * 0.997
                        and (np.isnan(rsi_arr[t]) or 34 <= rsi_arr[t] <= 68)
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
                        and (np.isnan(rsi_arr[t]) or 32 <= rsi_arr[t] <= 66)
                    )
                    breakout_ok = closes[t] < prior_low_12 and rvol >= 1.65
                    triggered = bool(sweep_ok or pullback_ok or breakout_ok)

            if not triggered:
                continue

            if is_long:
                sl = entry - risk
                tp1 = entry + 1.45 * risk
                tp2 = entry + 2.35 * risk
            else:
                sl = entry + risk
                tp1 = entry - 1.45 * risk
                tp2 = entry - 2.35 * risk

            eval_start = t + 1
            same_bar_stopped = False
            if use_resting_limit and abs(entry - float(closes[t])) > 1e-12:
                filled_bar: Optional[int] = None
                for m in range(t + 1, min(n, t + 5)):
                    hi_m = float(highs[m])
                    lo_m = float(lows[m])
                    if is_long:
                        if lo_m <= entry:
                            filled_bar = m
                            if lo_m <= sl:
                                same_bar_stopped = True
                            break
                        if hi_m >= tp1:
                            # Price ran to TP1 without touching resting limit (MISSED_RUN)
                            cooldown_until = m + 1
                            break
                    else:
                        if hi_m >= entry:
                            filled_bar = m
                            if hi_m >= sl:
                                same_bar_stopped = True
                            break
                        if lo_m <= tp1:
                            cooldown_until = m + 1
                            break
                if filled_bar is None:
                    continue
                eval_start = filled_bar + 1

            tp1_hit = False
            trade_r = 0.0
            resolved = False
            if same_bar_stopped:
                trade_r = -1.0
                resolved = True
                cooldown_until = eval_start + 1

            if not resolved:
                for k in range(eval_start, min(n, eval_start + horizon_bars)):
                    hi_k = float(highs[k])
                    lo_k = float(lows[k])
                    if is_long:
                        if not tp1_hit:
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
                end_px = float(closes[min(n - 1, eval_start + horizon_bars - 1)])
                raw_r = ((end_px - entry) / risk) if is_long else ((entry - end_px) / risk)
                trade_r = (0.5 * 1.45 + 0.5 * max(0.0, raw_r)) if tp1_hit else max(-1.0, min(1.8, raw_r))
                cooldown_until = min(n, eval_start + horizon_bars)

            fee_rate = 0.00075 if use_resting_limit else 0.0009
            fee_r = min(0.45, (entry * fee_rate) / max(risk, 1e-12))
            sim_outcomes_r.append(trade_r - fee_r)
        return sim_outcomes_r

    outcomes_r = _run_family_sim(req_family)
    matched_label = req_family
    if req_family != "AUTO" and len(outcomes_r) < 2:
        # v6.0: Never substitute unrelated trend-pullback AUTO trades into SWEEP_REVERSAL or COIL_BREAKOUT!
        # Let sparse reversal/coil histories shrink naturally toward the neutral 0.50 Beta(3, 3) prior.
        matched_label = f"{req_family}_SPARSE"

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
            "matched_family": matched_label,
        }

    wins = sum(1 for r in outcomes_r if r > 0.0)
    losses = sum(1 for r in outcomes_r if r <= 0.0)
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
        "matched_family": matched_label,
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
    alpha_context: Optional[Dict[str, Any]] = None,
    tp1_rr: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Fuse structural/order-flow confluence + Whale Short/Long Liquidity Magnet alignment
    with walk-forward Bayesian posterior AND the online self-learning calibration engine
    into a calibrated Win Probability %, Expected R, and Grade.
    """
    is_scalp_tf = timeframe in ("3m", "5m")
    edge_spread = max(-30, min(55, confluence_score - counter_score))
    base_logit = -0.22 + 0.024 * (confluence_score - 50) + 0.014 * edge_spread
    if confluence_score < 58 or edge_spread < 12:
        base_logit -= 0.16
    base_logit += max(-0.25, min(0.16, float(liquidity_bonus_logit)))

    # Volume & timeframe-aware R:R bonuses (3m/5m pass after-fee net_rr; 15m/1h pass structural R:R)
    if rvol >= 1.4:
        base_logit += 0.16
    rr_bonus_thr = 1.85 if is_scalp_tf else 2.30
    rr_pen_thr = 1.45 if is_scalp_tf else 1.80
    if rr_ratio >= rr_bonus_thr:
        base_logit += 0.12
    elif rr_ratio < rr_pen_thr:
        base_logit -= 0.35

    # Entry proximity (v5.2): reward resting limit pullbacks (0.30..1.20 ATR); do NOT inflate <0.30 ATR chase fills!
    if 0.30 <= entry_distance_atr <= 1.20:
        base_logit += 0.14
    elif entry_distance_atr > 2.1:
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
    wf_prob_intra = float(wf_stats.get("posterior_win_prob", 0.52))
    wf_n = int(wf_stats.get("sample_trades", 0) or 0)
    wf_pf = float(wf_stats.get("profit_factor", 1.20) or 1.20)

    wf_90d_n = int((wf_macro_90d or {}).get("sample_trades", 0) or 0)
    wf_90d_prob = float((wf_macro_90d or {}).get("posterior_win_prob", wf_prob_intra))
    wf_90d_pf = float((wf_macro_90d or {}).get("profit_factor", 1.20) or 1.20)
    fam_cal = _classify_wf_family(archetype)
    if wf_macro_90d and wf_90d_n >= 4 and fam_cal != "SWEEP_REVERSAL":
        # v6.0: Cap 4H 90D trend backtest influence (<=22%) and zero it on SWEEP_REVERSAL so 3-day trend sims never override 15m/1H reversals
        w_90d = 0.22 if wf_n < 3 else 0.15
        wf_prob = (1.0 - w_90d) * wf_prob_intra + w_90d * wf_90d_prob
    else:
        wf_prob = wf_prob_intra

    # Blend 58% live structural/order-flow model + 42% multi-horizon (intraday + 90D) walk-forward posterior
    blended_prob = max(0.32, min(0.89, 0.58 * structural_prob + 0.42 * wf_prob))

    # Anti-Bleed Guard: block negative walk-forward expectancy without starving 54-60% WR leaders
    if is_scalp_tf:
        negative_wf_edge = (wf_n >= 9 and (wf_pf < 1.03 or wf_prob_intra < 0.515)) or (wf_n >= 5 and wf_pf < 0.94)
    else:
        negative_wf_edge = (
            (wf_n >= 6 and wf_pf < 1.00)
            or (wf_n >= 3 and wf_pf < 0.92)
            or (wf_90d_n >= 10 and wf_90d_pf < 0.91 and wf_pf < 1.05 and fam_cal != "SWEEP_REVERSAL")
        )
    if negative_wf_edge:
        blended_prob = min(blended_prob, 0.58)

    heuristic_win_prob_pct = round(blended_prob * 100.0, 1)

    # Expected R capped at realistic 3.5R ceiling, accounting for exact 50% TP1 + 50% TP2 runner split
    capped_rr = min(rr_ratio, 3.5)
    eff_tp1_r = (
        min(capped_rr, max(0.85, float(tp1_rr)))
        if (tp1_rr is not None and float(tp1_rr) > 0)
        else min(1.45, capped_rr * 0.57)
    )
    effective_win_r = 0.5 * eff_tp1_r + 0.5 * capped_rr
    heuristic_expected_r = round(blended_prob * effective_win_r - (1.0 - blended_prob) * 1.0, 2)

    win_prob_pct = heuristic_win_prob_pct
    expected_r = heuristic_expected_r
    ml_cal: Optional[Dict[str, Any]] = None

    if use_online_ml and symbol:
        ml_cal = get_online_learner().score_setup(
            symbol=symbol,
            side=side,
            timeframe="5m" if is_scalp_tf else ("15m" if timeframe in ("15m", "1h") else timeframe),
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
            alpha_context=alpha_context,
        )
        cal_p = float(ml_cal["calibrated_win_prob"])
        if negative_wf_edge:
            cal_p = min(cal_p, 0.575)
        win_prob_pct = round(cal_p * 100.0, 1)
        # Recompute Expected R consistently with calibrated win probability & Ridge estimate
        prob_based_r = cal_p * effective_win_r - (1.0 - cal_p) * 1.0
        expected_r = round(0.65 * prob_based_r + 0.35 * float(ml_cal["calibrated_expected_r"]), 2)

    severe_trap = "FUNDING_WHIPSAW" in trap_codes or negative_wf_edge or bool(ml_cal and ml_cal.get("quarantined"))
    min_aplus_prob = 69.5 if is_scalp_tf else 70.5
    min_aplus_rr = 1.72 if is_scalp_tf else 2.05
    min_aplus_er = 0.52 if is_scalp_tf else 0.62
    min_a_prob = 63.0 if is_scalp_tf else 62.5
    min_a_rr = 1.55 if is_scalp_tf else 1.95
    min_a_er = 0.34 if is_scalp_tf else 0.36
    min_b_rr = 1.40 if is_scalp_tf else 1.65
    chop_aplus_ok = True
    if isinstance(alpha_context, dict) and alpha_context.get("chop14") is not None:
        chop_aplus_ok = float(alpha_context.get("chop14")) <= 61.0
    wf_aplus_ok = (wf_n >= 4 and wf_pf >= 1.15 and wf_prob >= 0.54)
    if (
        win_prob_pct >= min_aplus_prob
        and rr_ratio >= min_aplus_rr
        and expected_r >= min_aplus_er
        and not severe_trap
        and wf_aplus_ok
        and chop_aplus_ok
    ):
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
    sweeps = structure.get("sweeps", [])
    fvgs = structure.get("fvgs", [])
    bos = structure.get("bos_choch", [])
    atr_ref = float(summary.get("atr14") or 0.0)
    last_px = float(summary.get("last_close") or 0.0)
    dir_tag = "BULL" if side == "LONG" else "BEAR"

    wr = structure.get("whale_reversals") if isinstance(structure.get("whale_reversals"), dict) else {}
    wr_sig = str(wr.get("signal", "NONE"))
    wr_kind = str(wr.get("kind", "NONE"))
    wr_sc = int(wr.get("score", 0) or 0)
    wr_bars = int(wr.get("bars_ago", 99) if wr.get("bars_ago") is not None else 99)
    has_recent_dir_bos = any(
        e.get("direction") in (dir_tag, side) and int(e.get("bars_ago", 99)) <= 5
        for e in bos
    )
    if side == "LONG" and wr_sig == "BOTTOM_REVERSAL" and wr_sc >= 82 and wr_bars <= 3 and has_recent_dir_bos:
        return "🐋 CAPITULATION ABSORPTION LONG" if wr_kind == "CAPITULATION_BOTTOM" else "🐋 WHALE BOTTOM SPRING"
    if side == "SHORT" and wr_sig == "TOP_REVERSAL" and wr_sc >= 82 and wr_bars <= 3 and has_recent_dir_bos:
        return "🐋 BLOW-OFF TOP SHORT" if wr_kind == "BLOWOFF_TOP" else "🐋 WHALE TOP REVERSAL (UTAD)"

    # 1) Immediate Squeeze / Capitulation / Coiling Catalysts
    if side == "LONG":
        if squeeze_phase == "FIRING_SHORT_SQUEEZE":
            return "🚀 SHORT SQUEEZE FIRING"
        if squeeze_phase == "GETTING_READY_LONG":
            return "⏳ COILING SHORT SQUEEZE"
        if squeeze_phase == "EXHAUSTED_DOWN_LONG_NEXT":
            return "🌱 CAPITULATION REVERSAL LONG"
    else:
        if squeeze_phase == "FIRING_LONG_SQUEEZE":
            return "🩸 LONG FLUSH SQUEEZE"
        if squeeze_phase == "GETTING_READY_SHORT":
            return "⏳ CROWDED LONGS COILING"
        if squeeze_phase == "EXHAUSTED_UP_SHORT_NEXT":
            return "🥀 EXHAUSTED TOP REVERSAL SHORT"

    # 2) Golden-Era Concrete Intraday Execution Archetypes (Sweeps, Coils, Trend FVG Retests — +28.25R / 62.7% WR in v3.2!)
    # Ranked ABOVE broad 90D cycle labels so `REVERSING_UP_FROM_LOW` never hijacks sharp 15m Sweep / FVG setups!
    if side == "LONG" and funding_rate_pct <= -0.05 and float(summary.get("bar_change_pct", 0.0)) > 0:
        return "SHORT SQUEEZE CONTINUATION"
    if side == "SHORT" and funding_rate_pct >= 0.06 and float(summary.get("bar_change_pct", 0.0)) < 0:
        return "LONG SQUEEZE FLUSH"
    if sweeps and sweeps[-1].get("direction") == side and int(sweeps[-1].get("bars_ago", 99)) <= 6:
        return "4H/1D ZONE LIQ SWEEP" if in_macro_zone else "LIQUIDITY SWEEP REVERSAL"
    if bool(summary.get("coil_squeeze")) and any(e.get("direction") == dir_tag and int(e.get("bars_ago", 99)) <= 8 for e in bos):
        return "VOLATILITY COIL BREAKOUT"
    if fvgs and any(
        f.get("direction") == dir_tag
        and (int(f.get("bars_ago", 99)) <= 12 or (atr_ref > 0 and last_px > 0 and abs(float(f.get("mid", 0.0)) - last_px) <= 1.0 * atr_ref))
        for f in fvgs
    ):
        return "TREND FVG RETEST"
    if str(summary.get("local_breakout", "NONE")).startswith(dir_tag):
        return "VOLUME RANGE BREAKOUT"

    # 3) Macro 90D Cycle Base & Continuation Fallbacks
    if side == "LONG":
        if cycle_phase == "MULTI_MONTH_BASE_BREAKOUT":
            return "🚀 90D BASE BREAKOUT LONG"
        if cycle_phase == "REVERSING_UP_FROM_LOW":
            return "💎 90D BOTTOM REVERSAL LONG"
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
        self.multi_ex: Optional[Any] = None

        # Active & historical predicted signals keyed by signal_id
        self.signals: Dict[str, Dict[str, Any]] = {}
        self.last_scan_ms: int = 0
        self.scan_count: int = 0
        self._pending_manual_alerts: List[Dict[str, Any]] = []
        self.manual_state: Dict[str, Any] = {
            "equity_usd": 1000.0,
            "risk_pct": 1.0,
            "max_heat_pct": 4.0,
            "discord_webhook_url": config.DISCORD_WEBHOOK_URL,
            "telegram_bot_token": config.TELEGRAM_BOT_TOKEN,
            "telegram_chat_id": config.TELEGRAM_CHAT_ID,
            "tracked_signals": {},
            "recent_alerts": [],
        }

        self._stop_evt = asyncio.Event()
        self._tasks: List[asyncio.Task] = []
        if self.persist:
            self._load_persisted()
            self._load_manual_state()

    @staticmethod
    def _is_adverse_chased_fill(sig: Dict[str, Any]) -> bool:
        """Detect pre-fix chased fills worse than resting limit `entry_price` (allowing valid E1 ladder fills)."""
        fp = sig.get("fill_price")
        ep = sig.get("entry_price")
        if fp is None or not ep:
            return False
        fill_v = float(fp)
        entry_v = float(ep)
        if entry_v <= 0:
            return False
        ladder = sig.get("entry_ladder") if isinstance(sig.get("entry_ladder"), dict) else {}
        e1_v = float(ladder.get("e1_price") or entry_v)
        side_s = str(sig.get("side", "LONG")).upper()
        allowed_long_max = max(entry_v, e1_v) * 1.0005
        allowed_short_min = min(entry_v, e1_v) * 0.9995
        return (side_s == "LONG" and fill_v > allowed_long_max) or (side_s == "SHORT" and fill_v < allowed_short_min)

    def _load_persisted(self) -> None:
        try:
            if PREDICTIONS_FILE.exists():
                raw = json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))
                raw_sigs = [
                    s for s in raw.get("signals", [])
                    if isinstance(s, dict) and s.get("id")
                ]
                ordered_asc = sorted(raw_sigs, key=lambda s: int(s.get("created_ms", 0) or 0))
                last_res_by_key: Dict[Tuple[str, str, str], int] = {}
                cleaned_sigs: List[Dict[str, Any]] = []
                purged = False
                for sig in ordered_asc:
                    if self._is_adverse_chased_fill(sig):
                        purged = True
                        continue
                    lc = str(sig.get("lifecycle", ""))
                    if lc in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT"):
                        c_ms = int(sig.get("created_ms", 0) or 0)
                        res_ms = int(sig.get("resolved_ms", 0) or 0)
                        # v6.5 Hygiene: Purge sub-15s clock-skew phantom fills and duplicate rapid re-entries
                        if c_ms > 0 and res_ms > 0 and 0 <= (res_ms - c_ms) < 15_000:
                            purged = True
                            continue
                        tf_s = str(sig.get("timeframe", "15m"))
                        key_s = (str(sig.get("symbol", "")), str(sig.get("side", "LONG")).upper(), tf_s)
                        cd_ms = (15 * 60 * 1000) if tf_s in ("3m", "5m") else (30 * 60 * 1000)
                        prev_res = last_res_by_key.get(key_s, 0)
                        if prev_res > 0 and c_ms > 0 and 0 <= (c_ms - prev_res) < cd_ms:
                            purged = True
                            continue
                        if res_ms > 0:
                            last_res_by_key[key_s] = max(prev_res, res_ms)
                    cleaned_sigs.append(sig)

                unfilled_seen = 0
                for sig in sorted(cleaned_sigs, key=lambda s: int(s.get("created_ms", 0) or 0), reverse=True):
                    lc = sig.get("lifecycle")
                    if lc in ("MISSED_RUN", "EXPIRED", "INVALIDATED"):
                        unfilled_seen += 1
                        if unfilled_seen > 6:
                            continue
                    self.signals[sig["id"]] = sig
                if purged and self.persist:
                    self._save_persisted()
        except Exception as exc:
            logger.debug("Could not load predicted_trades.json: %s", exc)

    def _save_persisted(self) -> None:
        if not self.persist:
            return
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            # Keep active + up to 160 real filled resolved trades; cap unfilled MISSED_RUN/EXPIRED to 6 so they never evict real outcomes!
            all_sigs = sorted(self.signals.values(), key=lambda s: int(s.get("created_ms", 0)), reverse=True)
            active = [s for s in all_sigs if s.get("lifecycle") in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")]
            filled_resolved = [s for s in all_sigs if s.get("lifecycle") in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT")][:160]
            unfilled_other = [
                s for s in all_sigs
                if s not in active and s.get("lifecycle") not in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT")
            ][:6]
            keep = active + filled_resolved + unfilled_other
            self.signals = {s["id"]: s for s in keep}
            PREDICTIONS_FILE.write_text(json.dumps({"signals": keep}, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Could not save predicted_trades.json: %s", exc)

    def _load_manual_state(self) -> None:
        try:
            if MANUAL_TRADER_FILE.exists():
                raw = json.loads(MANUAL_TRADER_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self.manual_state["equity_usd"] = max(10.0, float(raw.get("equity_usd", 1000.0) or 1000.0))
                    self.manual_state["risk_pct"] = max(0.1, min(10.0, float(raw.get("risk_pct", 1.0) or 1.0)))
                    self.manual_state["max_heat_pct"] = max(1.0, min(20.0, float(raw.get("max_heat_pct", 4.0) or 4.0)))
                    if raw.get("discord_webhook_url"):
                        self.manual_state["discord_webhook_url"] = str(raw["discord_webhook_url"]).strip()
                    if raw.get("telegram_bot_token"):
                        self.manual_state["telegram_bot_token"] = str(raw["telegram_bot_token"]).strip()
                    if raw.get("telegram_chat_id"):
                        self.manual_state["telegram_chat_id"] = str(raw["telegram_chat_id"]).strip()
                    if isinstance(raw.get("tracked_signals"), dict):
                        self.manual_state["tracked_signals"] = raw["tracked_signals"]
                    if isinstance(raw.get("recent_alerts"), list):
                        self.manual_state["recent_alerts"] = raw["recent_alerts"][:20]
        except Exception as exc:
            logger.debug("Could not load manual_trader_state.json: %s", exc)

    def _save_manual_state(self) -> None:
        if not self.persist:
            return
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            MANUAL_TRADER_FILE.write_text(json.dumps(self.manual_state, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Could not save manual_trader_state.json: %s", exc)

    def update_manual_settings(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if "equity_usd" in body and body["equity_usd"] is not None:
            self.manual_state["equity_usd"] = max(10.0, float(body["equity_usd"]))
        if "risk_pct" in body and body["risk_pct"] is not None:
            self.manual_state["risk_pct"] = max(0.1, min(10.0, float(body["risk_pct"])))
        if "max_heat_pct" in body and body["max_heat_pct"] is not None:
            self.manual_state["max_heat_pct"] = max(1.0, min(20.0, float(body["max_heat_pct"])))
        if "discord_webhook_url" in body:
            self.manual_state["discord_webhook_url"] = str(body.get("discord_webhook_url") or "").strip()
        if "telegram_bot_token" in body:
            self.manual_state["telegram_bot_token"] = str(body.get("telegram_bot_token") or "").strip()
        if "telegram_chat_id" in body:
            self.manual_state["telegram_chat_id"] = str(body.get("telegram_chat_id") or "").strip()
        self._save_manual_state()
        return self.get_dashboard_payload()

    def set_signal_tracked(self, signal_id: str, tracked: Optional[bool] = None) -> Dict[str, Any]:
        tracked_map = self.manual_state.setdefault("tracked_signals", {})
        is_cur = signal_id in tracked_map
        target = (not is_cur) if tracked is None else bool(tracked)
        sig = self.signals.get(signal_id)
        if target:
            state_key = f"{sig.get('lifecycle', 'ARMED')}|{sig.get('e1_touched', False)}|{sig.get('ratchet_stage', '')}" if sig else "ARMED"
            tracked_map[signal_id] = {
                "tracked_ms": int(time.time() * 1000),
                "symbol": sig.get("symbol", "") if sig else "",
                "side": sig.get("side", "") if sig else "",
                "timeframe": sig.get("timeframe", "") if sig else "",
                "last_state_key": state_key,
            }
        else:
            tracked_map.pop(signal_id, None)
        self._save_manual_state()
        return self.get_dashboard_payload()

    def _queue_tracked_alert_if_changed(self, sig: Dict[str, Any]) -> None:
        sid = sig.get("id", "")
        tracked_map = self.manual_state.get("tracked_signals") or {}
        if sid not in tracked_map:
            return
        t_rec = tracked_map[sid]
        cur_key = f"{sig.get('lifecycle', '')}|{bool(sig.get('e1_touched', False))}|{sig.get('ratchet_stage', '')}"
        if t_rec.get("last_state_key") == cur_key:
            return
        prev_key = str(t_rec.get("last_state_key", ""))
        t_rec["last_state_key"] = cur_key

        p = int(sig.get("price_precision", 4))
        sym = sig.get("symbol", "")
        side = sig.get("side", "LONG")
        lc = sig.get("lifecycle", "")
        fill_px = round(float(sig.get("fill_price") or sig.get("entry_price") or 0.0), p)
        sl_px = round(float(sig.get("active_stop_loss") or sig.get("stop_loss") or 0.0), p)
        tp1_px = round(float(sig.get("tp1") or 0.0), p)
        tp2_px = round(float(sig.get("tp2") or 0.0), p)

        title = ""
        message = ""
        severity = "info"
        if sig.get("ratchet_stage") == "LOCKED_TP1" and "LOCKED_TP1" not in prev_key:
            title = f"🔒 RATCHET SL TO TP1 — {sym} ({side})"
            message = f"{sym} passed +2.05R! Move your remaining 50% runner Stop-Loss to TP1 ({tp1_px}) to lock +1.4R+."
            severity = "clear"
        elif lc == "TP2_RUNNER" and not prev_key.startswith("TP2_RUNNER"):
            tp3_px = round(float(sig.get("tp3") or tp2_px), p)
            title = f"🚀 TP2 HIT (75% BANKED) — {sym} SQUEEZE RUNNER ACTIVE"
            message = f"Bank 25% @ {tp2_px}, lock runner SL @ {sl_px}, and trail final 25% toward TP3 ({tp3_px})!"
            severity = "clear"
        elif lc == "TP1_LOCKED" and not prev_key.startswith("TP1_LOCKED"):
            title = f"💰 TP1 HIT — {sym} ({side})"
            message = f"Take 50% profit @ {tp1_px} & move your Binance Stop-Loss → Breakeven ({fill_px}) NOW!"
            severity = "clear"
        elif lc == "IN_TRADE" and not prev_key.startswith("IN_TRADE"):
            title = f"✅ LIMIT FILLED — {sym} {side}"
            message = f"Filled @ {fill_px}. Confirm Mark SL @ {sl_px}, TP1 (50%) @ {tp1_px}, TP2 @ {tp2_px}."
            severity = "info"
        elif sig.get("e1_touched") and "|True|" not in prev_key and lc in ("ARMED", "ENTER_NOW"):
            e1_v = (sig.get("entry_ladder") or {}).get("e1_price", fill_px)
            title = f"⚡ E1 (40%) TOUCHED — {sym} {side}"
            message = f"40% Zone-Edge limit ({e1_v}) filled! Keep 60% Core limit @ {round(float(sig['entry_price']), p)} & SL @ {sl_px}."
            severity = "info"
        elif lc == "TP2_WON":
            title = f"🏆 TP2 FULL TARGET HIT — {sym} ({sig.get('realized_r', 2.0):+.2f}R)"
            message = f"{sym} {side} reached full TP2 ({tp2_px})! Cancel any leftover orders."
            severity = "clear"
        elif lc == "TP1_BE_WIN":
            title = f"✅ RUNNER CLOSED IN PROFIT — {sym} ({sig.get('realized_r', 0.7):+.2f}R)"
            message = f"{sym} {side} closed runner at protected stop ({sl_px}) with net profit banked."
            severity = "clear"
        elif lc == "STOPPED":
            r_net = float(sig.get("realized_r_net") if sig.get("realized_r_net") is not None else sig.get("realized_r", -1.0))
            title = f"🛑 STOP-LOSS HIT — {sym} ({r_net:+.2f}R)"
            message = f"{sym} {side} hit invalidation Mark SL ({sl_px}). 60m anti-revenge cooldown active."
            severity = "danger"
        elif lc == "TIME_EXIT":
            r_net = float(sig.get("realized_r_net") if sig.get("realized_r_net") is not None else sig.get("realized_r", 0.0))
            title = f"⏱️ TIME-STOP EXIT — {sym} ({r_net:+.2f}R)"
            message = f"{sym} {side} reached max hold window; close remaining position at market."
            severity = "clear" if r_net > 0 else "info"
        elif lc == "THESIS_ABORT":
            r_net = float(sig.get("realized_r_net") if sig.get("realized_r_net") is not None else sig.get("realized_r", -0.35))
            title = f"🛡️ EARLY THESIS ABORT — {sym} ({r_net:+.2f}R)"
            message = sig.get("abort_reason") or f"{sym} {side} live structure/OI thesis broke — exit early to save ~0.6R before SL!"
            severity = "danger"
        elif lc == "INVALIDATED":
            title = f"⚠️ CANCEL LIMIT ORDER NOW — {sym}"
            message = sig.get("cancel_reason") or f"{sym} {side} invalidated before fill — cancel your resting limit on Binance!"
            severity = "danger"

        if title:
            alert_obj = {
                "id": f"MA_{sid}_{int(time.time() * 1000)}",
                "signal_id": sid,
                "symbol": sym,
                "side": side,
                "timeframe": sig.get("timeframe", "15m"),
                "title": title,
                "message": message,
                "severity": severity,
                "timestamp_ms": int(time.time() * 1000),
            }
            recent = self.manual_state.setdefault("recent_alerts", [])
            recent.insert(0, alert_obj)
            del recent[20:]
            self._pending_manual_alerts.append(alert_obj)
            self._save_manual_state()

    async def dispatch_pending_manual_alerts(self) -> None:
        if not self._pending_manual_alerts:
            return
        batch = list(self._pending_manual_alerts)
        self._pending_manual_alerts.clear()
        for al in batch:
            if self.on_signal_event:
                try:
                    await self.on_signal_event({"type": "manual_trade_alert", "data": al})
                except Exception:
                    pass
            await self._send_external_webhook_alert(al)

    async def _send_external_webhook_alert(self, alert_obj: Dict[str, Any]) -> None:
        discord_url = str(self.manual_state.get("discord_webhook_url") or "").strip()
        tg_token = str(self.manual_state.get("telegram_bot_token") or "").strip()
        tg_chat = str(self.manual_state.get("telegram_chat_id") or "").strip()
        if not discord_url and not (tg_token and tg_chat):
            return
        text_msg = f"**{alert_obj['title']}**\n{alert_obj['message']}"
        try:
            session = await self.client.ensure_session()
            if discord_url.startswith("https://"):
                async with session.post(discord_url, json={"content": text_msg}, timeout=4) as _:
                    pass
            if tg_token and tg_chat:
                tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
                plain_msg = f"{alert_obj['title']}\n{alert_obj['message']}"
                async with session.post(tg_url, json={"chat_id": tg_chat, "text": plain_msg}, timeout=4) as _:
                    pass
        except Exception as exc:
            logger.debug("External webhook alert skipped: %s", exc)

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
            now_ms = int(time.time() * 1000)
            last_tick_ms = int(getattr(self, "_last_tracker_tick_ms", 0) or 0)
            self._last_tracker_tick_ms = now_ms
            if last_tick_ms > 0 and (now_ms - last_tick_ms) > 12 * 60 * 1000:
                self._wake_defer_until_ms = now_ms + 15_000
            if int(getattr(self, "_wake_defer_until_ms", 0) or 0) > now_ms and self.last_scan_ms < (now_ms - 30_000):
                continue
            changed = self.update_live_lifecycles(now_ms=now_ms)
            if self._pending_manual_alerts:
                await self.dispatch_pending_manual_alerts()
            if changed and self.on_signal_event:
                await self.on_signal_event({"type": "predictions_update", "data": self.get_dashboard_payload()})

    async def scan_market_once(self, max_symbols: int = 56) -> Dict[str, Any]:
        """Evaluate Stratified Roster + Movers + Squeezes across 15m and 5m to discover A+ / A Predicted Trades."""
        if len(self.radar.market_state) >= 15:
            self.radar.rebuild_active_roster()
        roster_syms = list(self.radar.active_roster.keys())
        if not roster_syms:
            roster_syms = list(config.DEFAULT_PINNED_WATCHLIST)

        # v4.6 Golden-Era Universe Priority for Predicted Setups:
        # Next Long/Short (`mover_radar`) still scans 100% of all 535+ coins (`min_vol=0`), while `Predicted Setups`
        # evaluates Institutional Majors + Stratified Liquid Roster + Liquid Movers/Squeezes/Pre-Pumps FIRST so
        # obscure $300K micro-caps (`FOGO`/`DOOD`) never crowd out BTC, ETH, SOL, DOGE, LINK, AVAX, SUI, ENA, XRP!
        pinned_leaders = [
            sym_p
            for sym_p in config.DEFAULT_PINNED_WATCHLIST
            if not self.radar.market_state or sym_p in self.radar.market_state
        ]
        pre_pump_syms: List[str] = []
        mover_syms: List[str] = []
        if self.mover_engine is not None:
            try:
                mv_snap = self.mover_engine.get_session_snapshot(min_vol_usdt=1_500_000.0, read_only=True)
                mv_rows = mv_snap.get("rows", [])
                pre_pump_syms = [
                    r["symbol"]
                    for r in mv_rows
                    if r.get("is_pre_pump") and float(r.get("quote_volume_24h", 0.0) or 0.0) >= 1_200_000.0
                ][:10]
                mover_syms = [
                    r["symbol"]
                    for r in mv_rows
                    if float(r.get("quote_volume_24h", 0.0) or 0.0) >= 2_500_000.0
                ][:16]
            except Exception:
                mover_syms = []

        market_sqz = sorted(
            [
                st["symbol"]
                for st in self.radar.market_state.values()
                if st.get("squeeze_intel", {}).get("phase", "NEUTRAL") != "NEUTRAL"
                and float(st.get("quote_volume_24h", 0.0) or 0.0) >= 3_000_000.0
            ],
            key=lambda sym_k: int(self.radar.market_state[sym_k].get("squeeze_intel", {}).get("score", 0)),
            reverse=True,
        )[:10]

        # Rotating Discovery Slice across tradable (>= $1.2M 24h vol) coins so emerging mid-caps are still discovered
        tradable_universe = sorted(
            sym_u
            for sym_u, st_u in self.radar.market_state.items()
            if float(st_u.get("last_price", 0.0) or 0.0) > 0
            and float(st_u.get("quote_volume_24h", 0.0) or 0.0) >= 1_200_000.0
        )
        open_sig_syms = [
            s["symbol"]
            for s in self.signals.values()
            if s.get("lifecycle") in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")
            and s.get("symbol")
        ]
        priority_core = list(
            dict.fromkeys(open_sig_syms + pinned_leaders + roster_syms[:28] + pre_pump_syms + mover_syms + market_sqz + roster_syms[28:])
        )
        rot_slice: List[str] = []
        if tradable_universe:
            cur_u = int(getattr(self, "_universe_scan_cursor", 0) or 0) % len(tradable_universe)
            core_set = set(priority_core)
            checked_u = 0
            while checked_u < len(tradable_universe) and len(rot_slice) < 6:
                cand_u = tradable_universe[cur_u]
                cur_u = (cur_u + 1) % len(tradable_universe)
                checked_u += 1
                if cand_u not in core_set:
                    rot_slice.append(cand_u)
            self._universe_scan_cursor = cur_u

        core_budget = max(36, max_symbols - len(rot_slice))
        candidates = (priority_core[:core_budget] + rot_slice)[:max_symbols]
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

        mover_set = set(pinned_leaders + pre_pump_syms + mover_syms[:16] + market_sqz[:10])
        for idx_c, sym in enumerate(candidates):
            if self._stop_evt.is_set() or self.client.is_weight_high():
                break
            try:
                await self._evaluate_symbol(
                    sym,
                    btc_1h_closes,
                    btc_regime=btc_regime,
                    priority_5m=(idx_c < 38 or sym in mover_set),
                )
            except Exception as exc:
                logger.debug("Predictor skip %s: %s", sym, exc)
            await asyncio.sleep(0.12)

        self.update_live_lifecycles()
        if self._pending_manual_alerts:
            await self.dispatch_pending_manual_alerts()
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

        # Reuse Tier-2 WS 15m buffer ONLY if deep (>=110 bars), fresh (<=20m old), and gap-free across recent bars!
        k15 = self.radar.kline_15m_buffers.get(symbol, [])
        now_k15_s = int(time.time())
        k15_stale_or_gapped = (
            len(k15) < 110
            or (now_k15_s - int(k15[-1].get("time", 0) or 0)) > 20 * 60
            or any(
                (int(k15[idx]["time"]) - int(k15[idx - 1]["time"])) > 1800
                for idx in range(max(1, len(k15) - 32), len(k15))
            )
        )
        if k15_stale_or_gapped:
            fresh_k15 = await self._get_cached_klines(symbol, "15m", limit=180, ttl_sec=65.0)
            if fresh_k15:
                k15 = fresh_k15
                self.radar.kline_15m_buffers[symbol] = list(fresh_k15)

        k1h = await self._get_cached_klines(symbol, "1h", limit=110, ttl_sec=120.0)
        k4h, k1d = await self.client.get_macro_klines_cached(symbol)
        if len(k15) < 40 or len(k1h) < 30:
            return

        radar_st = self.radar.market_state.get(symbol, {})
        live_px = float(radar_st.get("last_price") or k15[-1]["close"])
        mark_px = float(radar_st.get("mark_price") or live_px)
        index_px = float(radar_st.get("index_price") or live_px)
        funding_pct = float(radar_st.get("funding_rate_pct", 0.0) or 0.0)
        funding_vel_1h = float(radar_st.get("funding_vel_1h_pct", 0.0) or 0.0)
        fund_int_hrs = int(radar_st.get("funding_interval_hours", self.client.get_symbol_funding_interval(symbol)) or 8)
        next_fund_ms = int(radar_st.get("next_funding_ms", 0) or 0)
        deriv = await self.client.get_derivatives_positioning(symbol)
        if self.multi_ex is not None:
            deriv = {
                **deriv,
                "multi_exchange": self.multi_ex.get_symbol_consensus(
                    symbol,
                    {
                        **radar_st,
                        "open_interest_usdt": float(deriv.get("open_interest_usdt", radar_st.get("open_interest_usdt", 0.0)) or 0.0),
                        "oi_delta_15m_pct": float(deriv.get("oi_delta_15m_pct", radar_st.get("oi_delta_15m_pct", 0.0)) or 0.0),
                        "oi_delta_1h_pct": float(deriv.get("oi_delta_1h_pct", radar_st.get("oi_delta_1h_pct", 0.0)) or 0.0),
                        "funding_rate_pct": funding_pct,
                        "funding_interval_hours": fund_int_hrs,
                    },
                ),
            }

        # Fetch Top-20 Order Book snapshot (cached 25s) BEFORE verdict generation so both 15m & 5m check Whale Walls!
        ob_raw: Dict[str, Any] = {}
        ob_live = evaluate_orderbook_and_spread(live_px, live_px * 1.0001, [], [])
        ob_cache = getattr(self, "_ob_ttl_cache", None)
        if ob_cache is None:
            ob_cache = {}
            self._ob_ttl_cache = ob_cache
        now_ob = time.time()
        if symbol in ob_cache and (now_ob - ob_cache[symbol][0]) < 25.0:
            ob_raw = ob_cache[symbol][1]
        elif not self.client.is_weight_high():
            try:
                ob_raw = await self.client.get_orderbook_snapshot(symbol, limit=20)
                if ob_raw:
                    ob_cache[symbol] = (now_ob, ob_raw)
            except Exception:
                ob_raw = {}
        if ob_raw and (ob_raw.get("bids") or ob_raw.get("asks")):
            ob_live = evaluate_orderbook_and_spread(
                best_bid=float(ob_raw.get("best_bid", 0.0)),
                best_ask=float(ob_raw.get("best_ask", 0.0)),
                bids=ob_raw.get("bids", []),
                asks=ob_raw.get("asks", []),
            )
            ob_live["significant_bid_walls"] = ob_raw.get("significant_bid_walls", [])
            ob_live["significant_ask_walls"] = ob_raw.get("significant_ask_walls", [])
            ob_live["largest_bid_wall"] = ob_raw.get("largest_bid_wall")
            ob_live["largest_ask_wall"] = ob_raw.get("largest_ask_wall")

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
                funding_interval_hours=fund_int_hrs,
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
                ob_walls=ob_raw,
                funding_vel_1h_pct=funding_vel_1h,
            )
            return tf15_loc, macro_loc, traps_loc, sq_intel_loc, verdict15_loc

        tf15, macro, traps, sq_intel, verdict15 = await asyncio.to_thread(_compute_15m_eval)
        if symbol in self.radar.market_state:
            self.radar.market_state[symbol]["squeeze_intel"] = sq_intel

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
            trap_codes=traps.get("flag_codes", []),
        )

        # Evaluate 5m Tactical Scalp using clean 5m ATR & structure (v3.1: avoids 3m-ATR stop tightening & saves 28 REST calls/scan)
        has_15m_edge = abs(int(verdict15.get("long_score", 50)) - int(verdict15.get("short_score", 50))) >= 10
        has_open_5m = self._has_open_signal(symbol, "5m") is not None
        if (priority_5m or has_15m_edge or has_open_5m) and not self.client.is_weight_high():
            k5m = self.mover_engine.get_5m_klines(symbol, min_bars=150) if self.mover_engine is not None else []
            if len(k5m) < 150:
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
                and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")
            ):
                return s
        return None

    def _has_opposite_open_signal(self, symbol: str, side: str) -> bool:
        """Prevent conflicting directional signals across 15m and 5m on the exact same coin."""
        opp = "SHORT" if side.upper() == "LONG" else "LONG"
        for s in self.signals.values():
            if (
                s["symbol"] == symbol
                and s.get("side") == opp
                and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")
            ):
                return True
        return False

    def _is_cluster_or_chop_throttled(
        self,
        symbol: str,
        timeframe: str,
        side: str,
        grade: str,
        win_prob: float,
        archetype: str,
        trapped_oi_regime: str,
        now_ms: int,
    ) -> bool:
        """
        Whale v3.3 Capital Protectors:
          1) Chop-Day Filter: on broad CHOP_RANGE_DAY (>=25 liquid coins), reject marginal Grade A continuation trades;
             only surface Grade A+, Trapped-OI, or high-conviction Liquidity-Sweep setups.
          2) 15-Minute Alt-Cluster Throttle: max 2 correlated altcoin fills / imminent ENTER_NOW signals on the same
             side+timeframe within any 15-minute window (unless Grade A+), preventing -4R correlated BTC-wiggle wipeouts.
        """
        if len(self.radar.market_state) >= 25:
            breadth = self.radar.compute_market_breadth()
            if breadth.get("regime") == "CHOP_RANGE_DAY":
                is_trapped_edge = (
                    (side == "LONG" and trapped_oi_regime == "TRAPPED_SHORTS_UNDERWATER")
                    or (side == "SHORT" and trapped_oi_regime == "TRAPPED_LONGS_UNDERWATER")
                )
                is_sweep_edge = "SWEEP" in archetype.upper() and win_prob >= 65.0
                if grade != "A+" and not is_trapped_edge and not is_sweep_edge:
                    return True

        if symbol not in ("BTCUSDT", "ETHUSDT") and grade != "A+":
            burst = [
                s for s in self.signals.values()
                if s["symbol"] not in ("BTCUSDT", "ETHUSDT", symbol)
                and s.get("timeframe") == timeframe
                and s.get("side") == side
                and (
                    (s.get("filled_ms") and 0 <= (now_ms - int(s["filled_ms"])) <= 900_000)
                    or (
                        s.get("lifecycle") == "ENTER_NOW"
                        and 0 <= (now_ms - int(s.get("created_ms", 0))) <= 900_000
                    )
                )
            ]
            if len(burst) >= 2:
                return True
        return False

    def _enforce_sector_slot_cap(
        self,
        symbol: str,
        side: str,
        win_prob: float,
        open_tf_sigs: List[Dict[str, Any]],
        existing: Optional[Dict[str, Any]],
    ) -> Optional[List[Dict[str, Any]]]:
        """
        v5.0 Narrative / Sector Anti-Correlation Slot Cap:
        Prevents taking 3-5 identical-beta sector bets (e.g. PEPE + WIF + BONK + DOGE) as separate risk slots.
        Caps correlated alt sectors (`MEME`, `AI_DEPIN`, `DEFI_RWA`, `L2_INFRA`, `SOL_ECO`, `GAMING_NFT`) to
        max 2 at-risk same-side slots per timeframe (`L1_MAJOR` max 3; `BTC_ETH` / `OTHER` uncapped).
        Allows evicting a weaker unfilled ARMED/ENTER_NOW slot if incoming win_prob beats it by > +1.5%.
        """
        if existing is not None:
            return open_tf_sigs
        from backend.mover_radar import classify_coin_sector

        sec = classify_coin_sector(symbol)
        if sec in ("BTC_ETH", "OTHER"):
            return open_tf_sigs
        sec_cap = 3 if sec == "L1_MAJOR" else 2
        same_sec = [
            s
            for s in open_tf_sigs
            if s.get("side") == side
            and s["lifecycle"] not in ("TP1_LOCKED", "TP2_RUNNER")
            and classify_coin_sector(str(s.get("symbol", ""))) == sec
        ]
        if len(same_sec) < sec_cap:
            return open_tf_sigs
        armed_sec = [s for s in same_sec if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
        if not armed_sec:
            return None
        weakest_sec = min(armed_sec, key=lambda x: float(x.get("win_prob_pct", 0.0)))
        if win_prob <= float(weakest_sec.get("win_prob_pct", 0.0)) + 1.5:
            return None
        self.signals.pop(weakest_sec["id"], None)
        return [s for s in open_tf_sigs if s["id"] != weakest_sec["id"]]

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
        trap_codes: Optional[List[str]] = None,
    ) -> None:
        trap_list = trap_codes or []
        long_sc = int(verdict_pkg.get("long_score", 0))
        short_sc = int(verdict_pkg.get("short_score", 0))
        sq_obj_chk = verdict_pkg.get("squeeze_intel") or {}
        sq_phase_chk = str(sq_obj_chk.get("phase", "NEUTRAL"))

        existing = self._has_open_signal(symbol, timeframe)
        if existing and existing["lifecycle"] in ("IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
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

        # Freeze ARMED / ENTER_NOW levels once issued, OR invalidate promptly if edge decays/flips before fill!
        if existing and existing["lifecycle"] in ("ARMED", "ENTER_NOW"):
            ex_side = existing.get("side", "LONG")
            thesis_flipped = (
                (ex_side == "LONG" and (long_sc - short_sc < 4 or sq_phase_chk == "FIRING_LONG_SQUEEZE" or funding_pct >= 0.08))
                or (ex_side == "SHORT" and (short_sc - long_sc < 4 or sq_phase_chk == "FIRING_SHORT_SQUEEZE" or funding_pct <= -0.055))
            )
            now_chk = int(time.time() * 1000)
            if thesis_flipped:
                existing["lifecycle"] = "INVALIDATED"
                existing["cancel_reason"] = "⚠️ CANCEL LIMIT — 15m Structure/Squeeze Flipped"
                existing["resolved_ms"] = now_chk
                self._queue_tracked_alert_if_changed(existing)
                return
            ex_entry = float(existing["entry_price"])
            existing["distance_to_entry_pct"] = round(((ex_entry - live_price) / max(live_price, 1e-12)) * 100.0, 2)
            self._step_single_signal(existing, live_price, now_chk)
            return

        # Anti-Chop & Two-Sided Conflict Filter (v4.6): require >=13pt spread and counter_score < 50
        if abs(long_sc - short_sc) < 13 or min(long_sc, short_sc) >= 50:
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
            if s.get("timeframe") == timeframe and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")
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
            if ("FUNDING_WHIPSAW" in trap_list or "FUNDING_SETTLEMENT_TRAP" in trap_list) and funding_pct <= -0.032:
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
            if ("FUNDING_WHIPSAW" in trap_list or "FUNDING_SETTLEMENT_TRAP" in trap_list) and funding_pct >= 0.040:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_UPTREND" and btc_sync_15 != "IDIOSYNCRATIC DUMP":
                return
            if sq_phase_15 in ("FIRING_SHORT_SQUEEZE", "EXHAUSTED_DOWN_LONG_NEXT") or obi_15 >= 0.28:
                return
            if liq_draw_15 == "SHORT_LIQ_MAGNET_UP" and not sl_prot_15 and sq_phase_15 not in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
                return

        # Predictable-First Gate B (v5.2): True Structural Entry + Mega-Major vs Altcoin Noise-Safe Stop Floor
        _mega_majors = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"}
        dist_atr = abs(live_price - entry_px) / max(atr, 1e-12)
        if dist_atr > 1.80:
            return
        min_stop_15_pct = (
            0.0044
            if symbol in _mega_majors
            else max(0.0078, min(0.0095, (atr / max(entry_px, 1e-12)) * 0.95))
        )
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

        # Predictable-First Gate C (v4.4): Require closed-candle BOS/CHoCH on 90D/Top reversals & stop -16.72R counter-trend SHORT bleed!
        has_bull_confirm = any(x.get("direction") in ("LONG", "BULL") for x in (struct_15.get("sweeps", [])[-2:] + struct_15.get("bos_choch", [])[-2:]))
        has_bull_bos_15 = any(x.get("direction") in ("LONG", "BULL") for x in struct_15.get("bos_choch", [])[-2:])
        has_bear_bos_15 = any(x.get("direction") in ("SHORT", "BEAR") for x in struct_15.get("bos_choch", [])[-2:])
        trend_4h_15 = str((macro or {}).get("trend_4h", "RANGE"))
        bias_1d_15 = str((macro or {}).get("bias_1d", "NEUTRAL"))
        oi_wash_15 = str(dv_15.get("oi_washout_regime", "NEUTRAL"))
        now_15_cd_ms = int(time.time() * 1000)
        if self._is_on_recent_resolution_cooldown(symbol, side, timeframe, now_15_cd_ms):
            return
        if any(
            k in archetype.upper() for k in ("SWEEP", "CAPITULATION", "REVERSAL", "SPRING", "UTAD")
        ) and self._is_on_recent_reversal_stop_cooldown(symbol, side, timeframe, now_15_cd_ms):
            return
        if archetype == "🌱 CAPITULATION REVERSAL LONG":
            # v6.1: Stop repeat bleeding-laggard knife-catching (e.g. MOVEUSDT 0W-2L): require A+/70.5%+, real BOS/Spring, & non-collapsing RS!
            rs_cap_15 = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
            wr_loc_cap = struct_15.get("whale_reversals") or {}
            has_cap_spring = has_bull_bos_15 or (
                str(wr_loc_cap.get("signal", "")) == "BOTTOM_REVERSAL" and int(wr_loc_cap.get("score", 0) or 0) >= 76
            )
            if (
                not has_bull_confirm
                or not has_cap_spring
                or summary.get("trend") == "DOWNTREND"
                or (trend_4h_15 == "DOWNTREND" and oi_wash_15 not in ("OI_FLUSH_WASHOUT", "CAPITULATION_BOTTOM_CONFIRMED"))
                or (pred.get("grade") != "A+" and float(pred.get("win_prob_pct", 0.0)) < 70.5)
                or rs_cap_15 < -0.85
            ):
                return
        if archetype == "💎 90D BOTTOM REVERSAL LONG":
            # Require actual closed BOS/CHoCH ↑ + non-downtrend 4H, AND cap concurrent 90D base signals to max 2 so slow bases never flood 7/10 slots!
            if not has_bull_bos_15 or summary.get("trend") == "DOWNTREND" or (trend_4h_15 == "DOWNTREND" and oi_wash_15 != "OI_FLUSH_WASHOUT"):
                return
            open_90d = [s for s in open_tf_sigs if s.get("archetype") == "💎 90D BOTTOM REVERSAL LONG" and s.get("symbol") != symbol]
            if len(open_90d) >= 2:
                return
        if archetype in ("🚀 SHORT SQUEEZE FIRING", "🩸 LONG FLUSH SQUEEZE") and dist_atr > 0.35:
            return
        if archetype == "🩸 LONG FLUSH SQUEEZE" and (not has_bear_bos_15 or trend_4h_15 == "UPTREND"):
            return
        # v3.4: Block climax BOS STRUCTURE CONTINUATION (2W/12 = 16.7% WR) unless pulling back near structural zone with calm RSI
        rsi_15_chk = float(summary.get("rsi14", 50.0) or 50.0)
        if archetype == "BOS STRUCTURE CONTINUATION":
            if dist_atr > 0.35 or (side == "LONG" and rsi_15_chk >= 61.0) or (side == "SHORT" and (rsi_15_chk <= 39.0 or trend_4h_15 == "UPTREND")):
                return
        # v5.2: Reject <0.22 ATR chase entries except squeeze/coil breakouts; block knife-catching Whale Bottom Springs
        if dist_atr < 0.22 and archetype not in (
            "VOLATILITY COIL BREAKOUT",
            "🚀 SHORT SQUEEZE FIRING",
            "🩸 LONG FLUSH SQUEEZE",
            "⏳ COILING SHORT SQUEEZE",
        ):
            return
        if archetype in ("🐋 WHALE BOTTOM SPRING", "🐋 CAPITULATION ABSORPTION LONG"):
            if (trend_4h_15 == "DOWNTREND" or summary.get("trend") == "DOWNTREND") and not (
                oi_wash_15 in ("OI_FLUSH_WASHOUT", "CAPITULATION_BOTTOM_CONFIRMED")
                and has_bull_bos_15
                and float(summary.get("adx14") or 20.0) < 30.0
            ):
                return
        # v4.6: Hard Reversal-Conflict Veto + Noise-Safe Stop Floor (0.44% mega-majors, >=0.78% alts)
        wr_inst_15 = (verdict_pkg.get("institutional_intel") or {}).get("whale_reversal") or {}
        wr_loc_15 = struct_15.get("whale_reversals") or {}
        wr_sig_15 = str(wr_inst_15.get("signal") or wr_loc_15.get("signal") or "NONE")
        wr_sc_15 = max(int(wr_inst_15.get("score", 0) or 0), int(wr_loc_15.get("score", 0) or 0))
        if side == "LONG" and wr_sig_15 == "TOP_REVERSAL" and wr_sc_15 >= 68:
            return
        if side == "SHORT" and wr_sig_15 == "BOTTOM_REVERSAL" and wr_sc_15 >= 68:
            return
        stop_dist_15_pct = (abs(entry_px - sl_px) / max(entry_px, 1e-12)) * 100.0
        min_15m_stop_pct = 0.44 if symbol in _mega_majors else 0.78
        if stop_dist_15_pct < min_15m_stop_pct or stop_dist_15_pct > 2.45:
            return
        # v5.3 Hard CHOPPY Regime Veto (CHOPPY went 46.2% WR / -5.72R = 64% of v5.2 losses vs 77.8% WR TRENDING!):
        reg_15_now = str(summary.get("market_regime") or summary.get("vol_regime") or "")
        adx_15_now = float(summary["adx14"]) if summary.get("adx14") is not None else None
        chop_15_now = float(summary["chop14"]) if summary.get("chop14") is not None else None
        is_choppy_15 = (
            reg_15_now == "CHOPPY"
            or (adx_15_now is not None and adx_15_now < 17.5)
            or (chop_15_now is not None and chop_15_now >= 60.0)
        )
        if is_choppy_15:
            # In choppy regimes, block all trend/FVG/squeeze/pullback plays; only permit A+ Sweep Reversals if not dead-flat
            if archetype not in ("LIQUIDITY SWEEP REVERSAL", "4H/1D ZONE LIQ SWEEP"):
                return
            if (adx_15_now is not None and adx_15_now < 15.0) or (chop_15_now is not None and chop_15_now > 61.5):
                return
        # v5.7/v5.8: 15m TREND FVG RETEST Anti-Falling-Knife & Macro-Cycle Alignment Guard
        # Live telemetry showed 15m LONG TREND FVG RETEST went 1W-10L (-7.11R) when Grade-A (<70% prob) resting limits
        # sat inside old FVGs on 90D bottom-quartile downtrends (cyc90 < 26%) or overextended climax tops (ADX > 38).
        if archetype == "TREND FVG RETEST":
            if pred["grade"] != "A+" and float(pred.get("win_prob_pct", 0.0)) < 70.0:
                return
            if summary.get("trend") != ("UPTREND" if side == "LONG" else "DOWNTREND"):
                return
            if adx_15_now is not None and (adx_15_now < 19.0 or adx_15_now > 38.0):
                return
            if side == "LONG":
                if trend_4h_15 == "DOWNTREND" or rsi_15_chk >= 63.0:
                    return
                cyc_pos_fvg = cyc_90d.get("cycle_pos_90d_pct")
                if cyc_pos_fvg is not None and float(cyc_pos_fvg) < 26.0:
                    oi_1h_fvg = float((deriv or {}).get("oi_delta_1h_pct", 0.0) or 0.0)
                    if not (has_bull_confirm and oi_1h_fvg >= 0.50 and pred["grade"] == "A+"):
                        return
            else:
                if trend_4h_15 == "UPTREND" or rsi_15_chk <= 37.0:
                    return
                cyc_pos_fvg = cyc_90d.get("cycle_pos_90d_pct")
                if cyc_pos_fvg is not None and float(cyc_pos_fvg) > 74.0:
                    oi_1h_fvg = float((deriv or {}).get("oi_delta_1h_pct", 0.0) or 0.0)
                    if not (has_bear_bos_15 and oi_1h_fvg >= 0.50 and pred["grade"] == "A+"):
                        return
        # v5.2: Never short relative-strength leaders (rs_vs_btc_pct > +0.35%) without >=86 reversal + Bear BOS
        rs_15_pre = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
        if side == "SHORT" and rs_15_pre > 0.35 and not (wr_sc_15 >= 86 and has_bear_bos_15):
            return
        # v4.6 Anti-Top-Picking Shield + Golden-Era Trend-Aligned SHORT Restoration (+65.55R in v3.2):
        # 1) Block top-picking counter-trend SHORTs (15m/4H UPTREND, UTAD, EXHAUSTED_TOP) without confirmed Bear BOS ↓ + >=84 score.
        # 2) Allow clean trend-following SHORTs when the coin itself is in a genuine 15m DOWNTREND & 4H != UPTREND (unless BTC STRONG_UPTREND).
        if side == "SHORT":
            is_top_fade_15 = archetype in ("🥀 EXHAUSTED TOP REVERSAL SHORT", "🐋 WHALE TOP REVERSAL (UTAD)", "🐋 BLOW-OFF TOP SHORT")
            coin_in_downtrend_15 = (
                summary.get("trend") == "DOWNTREND"
                and trend_4h_15 != "UPTREND"
                and not is_top_fade_15
                and str((macro or {}).get("rs_regime", "IN_LINE")) != "ALPHA_LEADER"
            )
            if is_top_fade_15:
                if not has_bear_bos_15 or (trend_4h_15 != "DOWNTREND" and wr_sc_15 < 82):
                    return
            if trend_4h_15 == "UPTREND" and bias_1d_15 == "BULLISH":
                if not (has_bear_bos_15 and (wr_sc_15 >= 84 or btc_sync_15 == "IDIOSYNCRATIC DUMP")):
                    return
            if symbol != "BTCUSDT" and btc_regime == "UPTREND" and btc_sync_15 != "IDIOSYNCRATIC DUMP":
                if not coin_in_downtrend_15 and not (has_bear_bos_15 and wr_sig_15 == "TOP_REVERSAL" and wr_sc_15 >= 84):
                    return
        # v4.7 Live 5m Micro-Oracle Trap Shield: never walk a 15m LONG directly into a fresh 5m Upthrust/Shooting-Star Ask Ceiling
        # or a 15m SHORT directly into a fresh 5m Wyckoff Liquidity Spring Reclaim!
        mc_15_live = ((self.mover_engine.micro_cache.get(symbol) or (0.0, {}))[1]) if self.mover_engine is not None else {}
        if side == "LONG" and mc_15_live.get("upthrust_trap_short") and mc_15_live.get("bear_cvd_exhaustion"):
            return
        if side == "SHORT" and mc_15_live.get("spring_reclaim_long") and mc_15_live.get("bull_cvd_absorption"):
            return
        if archetype == "TREND FVG RETEST" and "taker_buy_pct" in mc_15_live:
            tb5_fvg = float(mc_15_live.get("taker_buy_pct", 50.0) or 50.0)
            k5_fvg = float(mc_15_live.get("k_chg_5m_cur", 0.0) or 0.0)
            if side == "LONG" and (tb5_fvg < 51.0 or k5_fvg <= -0.35):
                if not (mc_15_live.get("spring_reclaim_long") or mc_15_live.get("bull_cvd_absorption")):
                    return
            elif side == "SHORT" and (tb5_fvg > 49.0 or k5_fvg >= 0.35):
                if not (mc_15_live.get("upthrust_trap_short") or mc_15_live.get("bear_cvd_exhaustion")):
                    return
        # v3.4: Never register a limit signal if live_price has already sliced past entry_price toward stop_loss (falling knife)
        if (side == "LONG" and live_price < entry_px * 0.9975) or (side == "SHORT" and live_price > entry_px * 1.0025):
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
        inst_15 = verdict_pkg.get("institutional_intel") or {}
        oi_quad_15 = (inst_15.get("oi_quadrant") or {})
        pdh_15 = (inst_15.get("pdh_pdl") or {})
        from backend.mover_radar import classify_coin_sector, compute_alt_rotation_regime

        coin_sector_15 = classify_coin_sector(symbol)
        alt_rot_15 = compute_alt_rotation_regime(
            self.radar.market_state,
            self.mover_engine.micro_cache if self.mover_engine is not None else None,
        )
        basis_15 = float(st_15.get("basis_pct", 0.0) or 0.0)
        capital_context = {
            "sector": coin_sector_15,
            "alt_rotation_regime": alt_rot_15["regime"],
            "alt_rotation_badge": alt_rot_15["badge"],
            "adx14": summary.get("adx14"),
            "chop14": summary.get("chop14"),
            "market_regime": summary.get("market_regime") or summary.get("vol_regime", ""),
            "basis_pct": round(basis_15, 4),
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
            "oi_quadrant": oi_quad_15.get("quadrant", "BALANCED_FLOW"),
            "oi_quadrant_badge": oi_quad_15.get("badge", ""),
            "spot_perp_regime": dv_15.get("spot_perp_regime", "NEUTRAL"),
            "spot_perp_label": dv_15.get("spot_perp_label", ""),
            "smart_money_bias": dv_15.get("smart_money_bias", "BALANCED"),
            "whale_long_pct": dv_15.get("whale_long_pct"),
            "crowd_long_pct": dv_15.get("crowd_long_pct"),
            "pdh": pdh_15.get("pdh"),
            "pdl": pdh_15.get("pdl"),
            "pwh": (macro or {}).get("pwh"),
            "pwl": (macro or {}).get("pwl"),
            "weekly_open": (macro or {}).get("weekly_open"),
            "weekly_badge": ((inst_15.get("weekly_levels") or {}).get("weekly_badge", "")),
            "vwap_zscore": inst_15.get("vwap_zscore", 0.0),
            "vwap_band_regime": inst_15.get("vwap_band_regime", "IN_BANDS"),
            "funding_vel_1h_pct": round(float(st_15.get("funding_vel_1h_pct", 0.0) or 0.0), 4),
            "killzone_badge": pdh_15.get("killzone_badge", ""),
            "pdh_sweep_badge": pdh_15.get("sweep_badge", ""),
            "rs_vs_btc_pct": (macro or {}).get("rs_vs_btc_pct", 0.0),
            "rs_zscore": (macro or {}).get("rs_zscore", 0.0),
            "rs_regime": (macro or {}).get("rs_regime", "IN_LINE"),
            "trapped_oi_regime": dv_15.get("trapped_oi_regime", "NONE"),
            "trapped_oi_price": dv_15.get("trapped_oi_price"),
            "trapped_oi_label": dv_15.get("trapped_oi_label", ""),
            "oi_washout_regime": dv_15.get("oi_washout_regime", "NEUTRAL"),
            "venue_count": int(((dv_15.get("multi_exchange") or {}).get("venue_count", 1)) or 1),
            "global_oi_usdt": float(((dv_15.get("multi_exchange") or {}).get("global_oi_usdt", 0.0)) or 0.0),
            "hyperliquid_oi_usdt": float(((dv_15.get("multi_exchange") or {}).get("hyperliquid_oi_usdt", 0.0)) or 0.0),
            "cross_ex_regime": str(((dv_15.get("multi_exchange") or {}).get("regime", "NEUTRAL"))),
            "cross_ex_badge": str(((dv_15.get("multi_exchange") or {}).get("badge", ""))),
        }

        eff_rr = round(abs(tp2_px - entry_px) / max(abs(entry_px - sl_px), 1e-9), 2)
        sel_conf = float(long_sc if side == "LONG" else short_sc)
        sel_counter = float(short_sc if side == "LONG" else long_sc)
        heur_base_15 = float(pred.get("heuristic_win_prob_pct", win_prob)) / 100.0
        # v5.0 BTCDOMUSDT / ETH-BTC Rotation adjustment for altcoins
        rs_15_val = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
        if symbol not in ("BTCUSDT", "ETHUSDT", "BTCDOMUSDT") and alt_rot_15["regime"] != "BALANCED_ROTATION":
            rot_l_15 = float(alt_rot_15["alt_long_logit"] if side == "LONG" else alt_rot_15["alt_short_logit"])
            if side == "LONG" and alt_rot_15["regime"] in ("BTC_DRAIN_HEADWIND", "RISK_OFF_ALT_BLEED") and rs_15_val >= 0.85:
                rot_l_15 = 0.0
            if side == "SHORT" and alt_rot_15["regime"] == "ALTSEASON_ROTATION" and rs_15_val <= -0.85:
                rot_l_15 = 0.0
            if abs(rot_l_15) > 1e-6:
                odd_15 = math.log(max(0.08, min(0.92, heur_base_15)) / (1.0 - max(0.08, min(0.92, heur_base_15))))
                heur_base_15 = 1.0 / (1.0 + math.exp(-(odd_15 + rot_l_15)))

        alpha_ctx_15 = {
            "archetype": archetype,
            "adx14": summary.get("adx14"),
            "chop14": summary.get("chop14"),
            "market_regime": summary.get("market_regime") or summary.get("vol_regime", ""),
            "rs_regime": (macro or {}).get("rs_regime", "IN_LINE"),
            "rs_vs_btc_pct": (macro or {}).get("rs_vs_btc_pct", 0.0),
            "rs_zscore": (macro or {}).get("rs_zscore", 0.0),
            "trapped_oi_regime": dv_15.get("trapped_oi_regime", "NONE"),
            "spot_perp_regime": dv_15.get("spot_perp_regime", "NEUTRAL"),
            "basis_pct": basis_15,
            "cross_ex_regime": str(((dv_15.get("multi_exchange") or {}).get("regime", "NEUTRAL"))),
            "micro_5m": mc_15_live,
        }
        # Single clean Online Self-Learning Calibration using true heuristic baseline (no double-counting!)
        ml_cal = self.learner.score_setup(
            symbol=symbol,
            side=side,
            timeframe=timeframe,
            heuristic_prob=heur_base_15,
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
            alpha_context=alpha_ctx_15,
        )
        if ml_cal.get("quarantined"):
            return
        # Hard ML Veto: veto when promoted linear model actively downgrades setup well below base rate (<50% centered or <=-11% vs model base)
        if self.learner.promoted_linear and (
            float(ml_cal.get("ml_centered_prob_pct", 60.0)) < 50.0
            or float(ml_cal.get("ml_edge_vs_base_pct", 0.0)) <= -11.0
        ):
            return
        win_prob = float(ml_cal["calibrated_win_prob_pct"])
        exp_r = float(ml_cal["calibrated_expected_r"])
        if not self.learner.promoted_linear:
            # Reconcile expected_r when Empirical-Bayes slice posteriors shifted win_prob
            p_dec = win_prob / 100.0
            eff_win_r = 0.5 * max(1.15, eff_rr * 0.55) + 0.5 * eff_rr
            prob_r = round(p_dec * eff_win_r - (1.0 - p_dec), 2)
            exp_r = min(exp_r, prob_r) if prob_r < exp_r else round(0.5 * exp_r + 0.5 * prob_r, 2)
        # v4.0 Multi-Interval Funding Carry Drag: deduct expected funding cost over hold window from Expected R
        fund_iv_15 = max(1, int(self.client.get_symbol_funding_interval(symbol) or 8))
        paid_fund_pct = funding_pct if (side == "LONG" and funding_pct > 0) else (abs(funding_pct) if (side == "SHORT" and funding_pct < 0) else 0.0)
        if paid_fund_pct > 0.0:
            stop_pct_15 = max(0.15, (abs(entry_px - sl_px) / max(entry_px, 1e-12)) * 100.0)
            hold_hrs = 3.0 if timeframe == "15m" else 1.0
            carry_drag_r = min(0.25, (hold_hrs / float(fund_iv_15)) * (paid_fund_pct / stop_pct_15))
            exp_r = round(exp_r - carry_drag_r, 2)
        if not existing and self._has_opposite_open_signal(symbol, side):
            return
        wf_st = pred.get("walk_forward", {})
        wf_n_15 = int(wf_st.get("sample_trades", 0) or 0)
        wf_pf_15 = float(wf_st.get("profit_factor", 1.2) or 1.2)
        wf_90_n = int((wf_90d_15 or {}).get("sample_trades", 0) or 0)
        wf_90_pf = float((wf_90d_15 or {}).get("profit_factor", 1.2) or 1.2)
        neg_wf = (
            (wf_n_15 >= 6 and wf_pf_15 < 1.00)
            or (wf_n_15 >= 3 and wf_pf_15 < 0.92)
            or (wf_90_n >= 10 and wf_90_pf < 0.91 and wf_pf_15 < 1.05)
        )
        if neg_wf:
            return
        play_chk = play.get("checklist") or {}
        if int(play_chk.get("passed", 5)) < 4 or play_chk.get("tier") == "WAIT":
            return
        if win_prob >= 70.5 and eff_rr >= 2.05 and exp_r >= 0.62 and (wf_n_15 >= 4 and wf_pf_15 >= 1.15 and float(wf_st.get("posterior_win_prob", 0.0)) >= 0.54) and float(summary.get("chop14") or 50.0) <= 61.0:
            grade = "A+"
        elif win_prob >= 62.5 and eff_rr >= 1.95 and exp_r >= 0.36:
            grade = "A"
        else:
            return
        if is_choppy_15 and grade != "A+":
            return
        # v5.3: Protect 15m LONG against macro 4H DOWNTREND + 1D BEARISH headwind unless A+ Sweep or strong RS leader
        if side == "LONG" and trend_4h_15 == "DOWNTREND" and bias_1d_15 == "BEARISH":
            if grade != "A+" or ("SWEEP" not in archetype.upper() and rs_15_pre < 0.65):
                return

        # v5.2 Strict Liquidity Gate: block <$8M thin pairs; require A+ & strong WF on $8M-$25M; cap $8M-$25M to <=2 slots
        qvol_15 = float(st_15.get("quote_volume_24h", 0.0) or 0.0)
        is_pinned_15 = symbol in config.DEFAULT_PINNED_WATCHLIST
        if 0.0 < qvol_15 < 8_000_000.0 and not is_pinned_15:
            return
        if archetype == "MULTI-TF CONFLUENCE PULLBACK":
            if (0.0 < qvol_15 < 30_000_000.0 and not is_pinned_15) or wf_n_15 < 6 or wf_pf_15 < 1.35 or float(wf_st.get("posterior_win_prob", 0.0)) < 0.60:
                return
        if 8_000_000.0 <= qvol_15 < 25_000_000.0 and not is_pinned_15:
            if grade != "A+" or wf_n_15 < 5 or wf_pf_15 < 1.20 or float(wf_st.get("posterior_win_prob", 0.0)) < 0.56:
                return
            if not existing:
                open_mid_15 = [
                    s for s in open_tf_sigs
                    if 0.0 < float((s.get("capital_context") or {}).get("quote_volume_24h", 0.0) or 0.0) < 25_000_000.0
                    and s.get("symbol") not in config.DEFAULT_PINNED_WATCHLIST
                ]
                if len(open_mid_15) >= 2:
                    return

        now_ms = int(time.time() * 1000)
        if not existing and self.mover_engine is not None:
            from backend.mover_radar import detect_macro_whipsaw_shock

            btc_st_shk = self.radar.market_state.get("BTCUSDT", {})
            btc_mc_shk = (self.mover_engine.micro_cache.get("BTCUSDT") or (0.0, {}))[1]
            shk_15 = detect_macro_whipsaw_shock(btc_st_shk, btc_mc_shk)
            if shk_15["active"] and (grade != "A+" or "SWEEP" not in archetype.upper()):
                return
        trapped_15 = str(dv_15.get("trapped_oi_regime", "NONE"))
        if not existing and self._is_cluster_or_chop_throttled(
            symbol, timeframe, side, grade, win_prob, archetype, trapped_15, now_ms
        ):
            return

        # v5.0 Narrative / Sector Correlation Cap (max 2 at-risk per correlated alt sector, 3 for L1_MAJOR)
        sec_checked_15 = self._enforce_sector_slot_cap(symbol, side, win_prob, open_tf_sigs, existing)
        if sec_checked_15 is None:
            return
        open_tf_sigs = sec_checked_15

        # Anti-Correlation Directional Cap: max 7 at-risk slots per timeframe on the same side
        # (TP1_LOCKED / TP2_RUNNER trades are BE-protected / risk-free and do not consume directional risk slots)
        same_side_15 = [
            s for s in open_tf_sigs
            if s.get("side") == side and s.get("lifecycle") not in ("TP1_LOCKED", "TP2_RUNNER")
        ]
        if not existing and len(same_side_15) >= 7:
            armed_same = [s for s in same_side_15 if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_same:
                return
            weakest_same = min(armed_same, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if win_prob <= float(weakest_same.get("win_prob_pct", 0.0)) + 1.2:
                return
            self.signals.pop(weakest_same["id"], None)
            open_tf_sigs = [s for s in open_tf_sigs if s["id"] != weakest_same["id"]]

        if not existing and len(open_tf_sigs) >= tf_cap:
            armed_only = [s for s in open_tf_sigs if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_only:
                return
            weakest = min(armed_only, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if win_prob <= float(weakest.get("win_prob_pct", 0.0)) + 1.5:
                return
            self.signals.pop(weakest["id"], None)

        sig_id = existing["id"] if existing else f"{symbol}_{timeframe}_{side}_{now_ms // 1000}"
        dist_entry_pct = round(((entry_px - live_price) / max(live_price, 1e-12)) * 100.0, 2)
        ladder_15 = play.get("entry_ladder") or {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": entry_px,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": round(ez[0] if side == "LONG" else ez[1], price_precision),
        }
        risk_15_u = max(abs(entry_px - sl_px), 1e-12)
        tp3_15 = round(
            (entry_px + max(3.4 * risk_15_u, abs(tp2_px - entry_px) * 1.38))
            if side == "LONG"
            else max(1e-8, entry_px - max(3.4 * risk_15_u, abs(entry_px - tp2_px) * 1.38)),
            price_precision,
        )
        trapped_aligned_15 = (
            (side == "LONG" and trapped_15 == "TRAPPED_SHORTS_UNDERWATER")
            or (side == "SHORT" and trapped_15 == "TRAPPED_LONGS_UNDERWATER")
        )
        alt_rot_runner_15 = bool(
            side == "LONG"
            and alt_rot_15.get("runner_boost")
            and symbol not in ("BTCUSDT", "BTCDOMUSDT")
            and rs_15_val >= 0.0
        )
        runner_on_15 = bool(trapped_aligned_15 or alt_rot_runner_15 or "SQUEEZE" in archetype.upper() or "BREAKOUT" in archetype.upper())

        record = {
            "id": sig_id,
            "engine_version": "5.3",
            "symbol": symbol,
            "timeframe": timeframe,
            "tab_target": tab_target,
            "side": side,
            "archetype": archetype,
            "whale_reversal": wr_inst_15 if wr_inst_15.get("signal") in ("TOP_REVERSAL", "BOTTOM_REVERSAL") else None,
            "grade": grade,
            "win_prob_pct": win_prob,
            "heuristic_win_prob_pct": float(pred.get("heuristic_win_prob_pct", win_prob)),
            "expected_r": exp_r,
            "ml_calibration": ml_cal,
            "alpha_context": {k: v for k, v in alpha_ctx_15.items() if k != "micro_5m"},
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
            "entry_ladder": ladder_15,
            "stop_loss": sl_px,
            "active_stop_loss": sl_px,
            "tp1": tp1_px,
            "tp2": tp2_px,
            "tp3": tp3_15,
            "runner_enabled": runner_on_15,
            "rr_ratio": eff_rr,
            "max_leverage": int(play.get("max_leverage", 3)),
            "trigger": play.get("trigger", ""),
            "rationale": self._filter_directional_rationale(side, list(verdict_pkg.get("rationale", [])), archetype),
            "liquidity_context": liquidity_context,
            "management": play.get("management") or {},
            "price_precision": price_precision,
            "created_ms": existing["created_ms"] if existing else now_ms,
            "updated_ms": now_ms,
            "expires_ms": existing["expires_ms"] if (existing and existing.get("expires_ms")) else (now_ms + (45 * 60 * 1000 if timeframe == "15m" else 20 * 60 * 1000)),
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

    def _is_on_recent_resolution_cooldown(
        self,
        symbol: str,
        side: str,
        timeframe: str,
        now_ms: int,
    ) -> bool:
        """v6.5 Anti-Duplicate Cooldown: prevent re-arming the same (symbol, side, timeframe) within 30m (15m TF) / 15m (5m TF) after resolution."""
        cd_ms = (30 * 60 * 1000) if timeframe == "15m" else (15 * 60 * 1000)
        for s_old in self.signals.values():
            if (
                s_old.get("symbol") == symbol
                and s_old.get("side") == side
                and s_old.get("timeframe") == timeframe
                and s_old.get("lifecycle") in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT")
            ):
                res_t = int(s_old.get("resolved_ms") or s_old.get("updated_ms") or 0)
                if res_t > 0 and 0 <= (now_ms - res_t) < cd_ms:
                    return True
        return False

    def _is_on_recent_reversal_stop_cooldown(
        self,
        symbol: str,
        side: str,
        timeframe: str,
        now_ms: int,
        cooldown_ms: int = 180 * 60 * 1000,
    ) -> bool:
        """Block re-firing counter-trend sweep/reversal knife catches on the same (symbol, side, timeframe) for 3h after a stop-out."""
        for s_old in self.signals.values():
            if (
                s_old.get("symbol") == symbol
                and s_old.get("side") == side
                and s_old.get("timeframe") == timeframe
                and s_old.get("lifecycle") in ("STOPPED", "THESIS_ABORT")
            ):
                res_t = int(s_old.get("resolved_ms") or s_old.get("updated_ms") or 0)
                if res_t > 0 and 0 <= (now_ms - res_t) < cooldown_ms:
                    return True
        return False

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
        if existing and existing["lifecycle"] in ("IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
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
        sq_st_chk = (self.radar.market_state.get(symbol, {}).get("squeeze_intel") or {})
        sq_ph_chk = str(sq_st_chk.get("phase", "NEUTRAL"))

        if existing and existing["lifecycle"] in ("ARMED", "ENTER_NOW"):
            ex5_side = existing.get("side", "LONG")
            flipped_5m = (
                (ex5_side == "LONG" and (short_sc >= long_sc + 8 or sq_ph_chk == "FIRING_LONG_SQUEEZE" or funding_pct >= 0.08))
                or (ex5_side == "SHORT" and (long_sc >= short_sc + 8 or sq_ph_chk == "FIRING_SHORT_SQUEEZE" or funding_pct <= -0.055))
            )
            now_5m_chk = int(time.time() * 1000)
            if flipped_5m:
                existing["lifecycle"] = "INVALIDATED"
                existing["cancel_reason"] = "⚠️ CANCEL LIMIT — 5m Micro-Structure Flipped"
                existing["resolved_ms"] = now_5m_chk
                self._queue_tracked_alert_if_changed(existing)
                return
            ex5_entry = float(existing["entry_price"])
            existing["distance_to_entry_pct"] = round(((ex5_entry - live_price) / max(live_price, 1e-12)) * 100.0, 2)
            self._step_single_signal(existing, live_price, now_5m_chk)
            return

        # Anti-Chop & Conflict Filter on 5m (v4.6 Golden-Era 5m Restoration: +66.02R / 59.0% WR in v3.2!):
        # Require >=12pt directional spread, >=56 dominant score, and <49 opposing score
        if abs(long_sc - short_sc) < 12 or max(long_sc, short_sc) < 56 or min(long_sc, short_sc) >= 49:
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

        s5 = tf5.get("summary", {})
        st5_struct = tf5.get("structure", {})
        sq_st = (self.radar.market_state.get(symbol, {}).get("squeeze_intel") or {})
        sq_phase_5m = str(sq_st.get("phase", "NEUTRAL"))
        archetype_5m = classify_setup_archetype(side, st5_struct, s5, funding_pct, in_htf_zone, squeeze_phase=sq_phase_5m)

        wf = walk_forward_backtest(k5m, side=side, archetype=archetype_5m, horizon_bars=16)
        wf_samples = int(wf.get("sample_trades", 0) or 0)
        wf_post = float(wf.get("posterior_win_prob", 0.54))
        wf_pf_5m = float(wf.get("profit_factor", 1.18) or 1.18)
        # v4.6 Balanced 5m Walk-Forward Gate: blocks negative/bleeding 5m edge without choking 55-60% WR Major scalps
        if (wf_samples >= 9 and (wf_post < 0.515 or wf_pf_5m < 1.03)) or (wf_samples >= 5 and wf_pf_5m < 0.94):
            return

        atr = float(s5.get("atr14", live_price * 0.003) or live_price * 0.003)
        entry_px = float(play["entry_price"])
        dist_atr = abs(live_price - entry_px) / max(atr, 1e-12)

        play_liq = play.get("liquidity") or {}
        liq_ov = verdict5.get("liquidity_overview") or {}
        ob_m = ob_metrics or {}
        obi_val = float(ob_m.get("obi", 0.0) or 0.0)
        liq_draw = play_liq.get("liquidity_draw", liq_ov.get("liquidity_draw", "BALANCED_LIQ_RANGE"))
        sl_prot_5m = bool(play_liq.get("sl_protected", False))

        dv_5m_pre = deriv or {}
        oi_d24_5m = float(dv_5m_pre.get("oi_delta_24h_pct", 0.0) or 0.0)
        btc_sync_5m = str((macro or {}).get("btc_sync", "SYNCED"))

        # v5.3 5m Safety Gates: Mega-Major vs Altcoin Stop Floor (0.36% mega, >=0.72% alts, <=2.10% max) + Hard CHOPPY Veto
        _mega_majors_5m = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"}
        stop_dist_5m_pct = (abs(entry_px - sl_5m) / max(entry_px, 1e-12)) * 100.0
        min_5m_stop_pct = 0.36 if symbol in _mega_majors_5m else 0.72
        if stop_dist_5m_pct < min_5m_stop_pct or stop_dist_5m_pct > 2.10 or dist_atr > 1.40:
            return
        reg_5m_now = str(s5.get("market_regime") or s5.get("vol_regime") or "")
        adx_5m_now = float(s5["adx14"]) if s5.get("adx14") is not None else None
        chop_5m_now = float(s5["chop14"]) if s5.get("chop14") is not None else None
        is_choppy_5m = (
            reg_5m_now == "CHOPPY"
            or (adx_5m_now is not None and adx_5m_now < 17.5)
            or (chop_5m_now is not None and chop_5m_now >= 60.0)
        )
        if is_choppy_5m:
            if archetype_5m not in ("LIQUIDITY SWEEP REVERSAL", "4H/1D ZONE LIQ SWEEP"):
                return
            if (adx_5m_now is not None and adx_5m_now < 15.0) or (chop_5m_now is not None and chop_5m_now > 61.5):
                return
        if dist_atr < 0.22 and archetype_5m not in (
            "VOLATILITY COIL BREAKOUT",
            "🚀 SHORT SQUEEZE FIRING",
            "🩸 LONG FLUSH SQUEEZE",
            "⏳ COILING SHORT SQUEEZE",
        ):
            return
        wr_5m_chk = verdict5.get("whale_reversal") or {}
        wr_5m_sig = str(wr_5m_chk.get("signal", "NONE"))
        wr_5m_sc = int(wr_5m_chk.get("score", 0) or 0)
        if (side == "LONG" and wr_5m_sig == "TOP_REVERSAL" and wr_5m_sc >= 68) or (side == "SHORT" and wr_5m_sig == "BOTTOM_REVERSAL" and wr_5m_sc >= 68):
            return
        ema_aligned_5m = (side == "LONG" and s5.get("ema_alignment") == "BULL") or (side == "SHORT" and s5.get("ema_alignment") == "BEAR")
        has_5m_anchor = bool(st5_struct.get("order_blocks") or st5_struct.get("fvgs") or st5_struct.get("sweeps"))
        if (
            dist_atr < 0.06
            and not ema_aligned_5m
            and not has_5m_anchor
            and not in_htf_zone
            and wr_5m_sc < 68
            and sq_phase_5m not in ("FIRING_SHORT_SQUEEZE", "FIRING_LONG_SQUEEZE")
        ):
            return
        if (side == "LONG" and live_price < entry_px * 0.998) or (side == "SHORT" and live_price > entry_px * 1.002):
            return
        chg_1h_5m = (
            ((float(s5.get("last_close", live_price)) - float(k5m[-12]["close"])) / max(float(k5m[-12]["close"]), 1e-12)) * 100.0
            if len(k5m) >= 13
            else 0.0
        )
        oi_q5_pre = classify_price_oi_quadrant(chg_1h_5m, float(dv_5m_pre.get("oi_delta_1h_pct", 0.0) or 0.0))
        oi_quad_5m = str(oi_q5_pre.get("quadrant", "BALANCED_FLOW"))
        oi_wash_5m = str(dv_5m_pre.get("oi_washout_regime", "NEUTRAL"))
        rsi_5m_val = float(s5.get("rsi14", 50.0) or 50.0)
        vwap_z5_val = float(s5.get("vwap_zscore", 0.0) or 0.0)
        rs_5m_pre = str((macro or {}).get("rs_regime", "IN_LINE"))
        if side == "LONG":
            if funding_pct >= 0.075 or rsi_5m_val >= 69.0 or vwap_z5_val >= 2.0:
                return
            if oi_quad_5m == "LONG_LIQUIDATION_FLUSH" and not (
                (wr_5m_sig == "BOTTOM_REVERSAL" and wr_5m_sc >= 74)
                or oi_wash_5m == "CAPITULATION_BOTTOM_CONFIRMED"
            ):
                return
            if oi_wash_5m == "OI_STILL_INFLATING" and chg_1h_5m <= -0.60:
                return
            if ("FUNDING_WHIPSAW" in trap_codes or "FUNDING_SETTLEMENT_TRAP" in trap_codes) and funding_pct <= -0.032:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_DOWNTREND" and btc_sync_5m != "DECOUPLED ALPHA":
                return
            if sq_phase_5m in ("EXHAUSTED_UP_SHORT_NEXT", "FIRING_LONG_SQUEEZE") or obi_val <= -0.25:
                return
            if liq_draw == "LONG_LIQ_MAGNET_DOWN" and not sl_prot_5m and sq_phase_5m not in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG"):
                return
        else:
            if funding_pct <= -0.055 or oi_d24_5m >= 85.0 or rsi_5m_val <= 31.0 or vwap_z5_val <= -2.0:
                return
            if oi_quad_5m == "SHORT_COVERING_BOUNCE" and not (wr_5m_sig == "TOP_REVERSAL" and wr_5m_sc >= 74):
                return
            if rs_5m_pre == "ALPHA_LEADER" and not (wr_5m_sig == "TOP_REVERSAL" and wr_5m_sc >= 74):
                return
            if float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0) > 0.35 and not (wr_5m_sc >= 86 and any(x.get("direction") in ("SHORT", "BEAR") for x in st5_struct.get("bos_choch", [])[-2:])):
                return
            if s5.get("ema_alignment") != "BEAR" and not (any(x.get("direction") in ("SHORT", "BEAR") for x in st5_struct.get("bos_choch", [])[-2:]) and str((macro or {}).get("trend_4h", "RANGE")) != "UPTREND"):
                return
            if ("FUNDING_WHIPSAW" in trap_codes or "FUNDING_SETTLEMENT_TRAP" in trap_codes) and funding_pct >= 0.040:
                return
            if symbol != "BTCUSDT" and btc_regime == "STRONG_UPTREND" and btc_sync_5m != "IDIOSYNCRATIC DUMP":
                return
            if symbol != "BTCUSDT" and btc_regime == "UPTREND" and btc_sync_5m != "IDIOSYNCRATIC DUMP":
                coin_bear_5m = s5.get("ema_alignment") == "BEAR" and str((macro or {}).get("trend_4h", "RANGE")) != "UPTREND"
                if not coin_bear_5m and not (wr_5m_sig == "TOP_REVERSAL" and wr_5m_sc >= 84):
                    return
            if sq_phase_5m in ("EXHAUSTED_DOWN_LONG_NEXT", "FIRING_SHORT_SQUEEZE") or obi_val >= 0.25:
                return
            if liq_draw == "SHORT_LIQ_MAGNET_UP" and not sl_prot_5m and sq_phase_5m not in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
                return

        # Hygiene Gate 3 (v4.4 + v6.1): Require closed-candle BOS/CHoCH + reclaim confirmation on counter-trend 5m sweeps & top-fades
        has_bear_bos_5m = any(x.get("direction") in ("SHORT", "BEAR") for x in st5_struct.get("bos_choch", [])[-2:])
        has_bull_bos_5m = any(x.get("direction") in ("LONG", "BULL") for x in st5_struct.get("bos_choch", [])[-2:])
        has_bull_struct = any(x.get("direction") in ("LONG", "BULL") for x in (st5_struct.get("sweeps", [])[-2:] + st5_struct.get("bos_choch", [])[-2:]))
        trend_4h_5m = str((macro or {}).get("trend_4h", "RANGE"))
        bias_1d_5m = str((macro or {}).get("bias_1d", "NEUTRAL"))
        now_5m_cd_ms = int(time.time() * 1000)
        if self._is_on_recent_resolution_cooldown(symbol, side, "5m", now_5m_cd_ms):
            return
        if any(
            k in archetype_5m.upper() for k in ("SWEEP", "REVERSAL", "SPRING", "UTAD")
        ) and self._is_on_recent_reversal_stop_cooldown(symbol, side, "5m", now_5m_cd_ms):
            return
        if side == "LONG" and archetype_5m in ("4H/1D ZONE LIQ SWEEP", "LIQUIDITY SWEEP REVERSAL"):
            # v6.1: Cure 3W-9L (-4.15R) 5m LONG sweep knife-catching — block laggards & require closed BOS or >=76 Spring + green reclaim bar!
            rs_val_5m_swp = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
            if rs_val_5m_swp < -0.65:
                return
            if s5.get("ema_alignment") == "BEAR" or trend_4h_5m == "DOWNTREND":
                green_reclaim_5m = (
                    len(k5m) < 2
                    or float(k5m[-1].get("close", 0.0)) >= float(k5m[-1].get("open", 0.0))
                    or float(k5m[-2].get("close", 0.0)) > float(k5m[-2].get("open", 0.0))
                )
                if not green_reclaim_5m or not (has_bull_bos_5m or (wr_5m_sig == "BOTTOM_REVERSAL" and wr_5m_sc >= 76)):
                    return
        elif side == "SHORT" and archetype_5m in ("4H/1D ZONE LIQ SWEEP", "LIQUIDITY SWEEP REVERSAL"):
            rs_val_5m_swp = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
            if rs_val_5m_swp > 0.65:
                return
            if s5.get("ema_alignment") == "BULL" or trend_4h_5m == "UPTREND":
                red_reject_5m = (
                    len(k5m) < 2
                    or float(k5m[-1].get("close", 0.0)) <= float(k5m[-1].get("open", 0.0))
                    or float(k5m[-2].get("close", 0.0)) < float(k5m[-2].get("open", 0.0))
                )
                if not red_reject_5m or not (has_bear_bos_5m or (wr_5m_sig == "TOP_REVERSAL" and wr_5m_sc >= 76)):
                    return
        if side == "SHORT":
            if sq_phase_5m == "EXHAUSTED_UP_SHORT_NEXT" and (not has_bear_bos_5m or (trend_4h_5m != "DOWNTREND" and wr_5m_sc < 82)):
                return
            if wr_5m_sig == "TOP_REVERSAL" and not has_bear_bos_5m and trend_4h_5m != "DOWNTREND":
                return
            if trend_4h_5m == "UPTREND" and bias_1d_5m == "BULLISH" and not (has_bear_bos_5m and wr_5m_sc >= 84):
                return
        if side == "LONG" and sq_phase_5m == "EXHAUSTED_DOWN_LONG_NEXT" and not has_bull_struct:
            return
        if side == "LONG" and archetype_5m == "⏳ COILING SHORT SQUEEZE":
            # v6.4: Cure 4W-8L (-3.08R) premature 5m coiling squeeze buys — require pullback cushion + closed 5m BULL BOS + EMA bull + non-downtrend 4H!
            if dist_atr < 0.18 or not has_bull_bos_5m or s5.get("ema_alignment") != "BULL" or trend_4h_5m == "DOWNTREND":
                return

        liq_logit = 0.0
        if side == "LONG":
            if liq_draw == "SHORT_LIQ_MAGNET_UP":
                liq_logit += 0.14
            elif liq_draw == "LONG_LIQ_MAGNET_DOWN":
                liq_logit -= 0.08
            if obi_val <= -0.12:
                liq_logit -= 0.12
            if btc_regime == "DOWNTREND" and btc_sync_5m != "DECOUPLED ALPHA":
                liq_logit -= 0.08
        else:
            if liq_draw == "LONG_LIQ_MAGNET_DOWN":
                liq_logit += 0.14
            elif liq_draw == "SHORT_LIQ_MAGNET_UP":
                liq_logit -= 0.08
            if obi_val >= 0.12:
                liq_logit -= 0.12
            if btc_regime == "UPTREND" and btc_sync_5m != "IDIOSYNCRATIC DUMP":
                liq_logit -= 0.12

        if side == "LONG" and sq_phase_5m in ("FIRING_SHORT_SQUEEZE", "GETTING_READY_LONG"):
            liq_logit += 0.14
        elif side == "SHORT" and sq_phase_5m in ("FIRING_LONG_SQUEEZE", "GETTING_READY_SHORT"):
            liq_logit += 0.14

        # Adjust 5m logit for Spot-vs-Perp CVD, Whale Positioning & symmetric RS vs BTC (v3.1: penalize shorting leaders / longing laggards)
        sp_5m = str(dv_5m_pre.get("spot_perp_regime", "NEUTRAL"))
        sm_5m = str(dv_5m_pre.get("smart_money_bias", "BALANCED"))
        rs_5m = str((macro or {}).get("rs_regime", "IN_LINE"))
        if side == "LONG":
            if sp_5m in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT"):
                liq_logit += 0.06
            elif sp_5m == "PERP_FOMO_BULL_TRAP":
                liq_logit -= 0.14
            if sm_5m == "WHALES_LONG_VS_CROWD":
                liq_logit += 0.05
            if rs_5m == "ALPHA_LEADER":
                liq_logit += 0.05
            elif rs_5m == "WEAK_LAGGARD":
                liq_logit -= 0.22
        else:
            if sp_5m in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP"):
                liq_logit += 0.06
            elif sp_5m == "SPOT_ACCUMULATION_BULL":
                liq_logit -= 0.12
            if sm_5m == "WHALES_SHORT_VS_CROWD":
                liq_logit += 0.05
            if rs_5m == "WEAK_LAGGARD":
                liq_logit += 0.05
            elif rs_5m == "ALPHA_LEADER":
                liq_logit -= 0.22

        # v4.7 Live 5m Micro-Oracle Boost & Trap Veto (CVD Absorption + Wyckoff Spring/UTAD + Tight Coil Press)
        mc_5m_live = ((self.mover_engine.micro_cache.get(symbol) or (0.0, {}))[1]) if self.mover_engine is not None else {}
        trapped_5m_pre = str(dv_5m_pre.get("trapped_oi_regime", "NONE"))
        if side == "LONG":
            if mc_5m_live.get("upthrust_trap_short") or (mc_5m_live.get("upper_wick_rejection") and mc_5m_live.get("bear_cvd_exhaustion")):
                return
            if mc_5m_live.get("bull_cvd_absorption") or mc_5m_live.get("spring_reclaim_long") or mc_5m_live.get("coil_pressing_high"):
                liq_logit += 0.07
            if trapped_5m_pre == "TRAPPED_SHORTS_UNDERWATER":
                liq_logit += 0.06
        else:
            if mc_5m_live.get("spring_reclaim_long") or (mc_5m_live.get("lower_wick_spring") and mc_5m_live.get("bull_cvd_absorption")):
                return
            if mc_5m_live.get("bear_cvd_exhaustion") or mc_5m_live.get("upthrust_trap_short") or mc_5m_live.get("coil_pressing_low"):
                liq_logit += 0.07
            if trapped_5m_pre == "TRAPPED_LONGS_UNDERWATER":
                liq_logit += 0.06
        mex_5m = dv_5m_pre.get("multi_exchange") if isinstance(dv_5m_pre.get("multi_exchange"), dict) else {}
        if side == "LONG":
            liq_logit += float(mex_5m.get("logit_long", 0.0) or 0.0)
        else:
            liq_logit += float(mex_5m.get("logit_short", 0.0) or 0.0)

        if archetype_5m in ("🐋 WHALE BOTTOM SPRING", "🐋 CAPITULATION ABSORPTION LONG"):
            if (trend_4h_5m == "DOWNTREND" or s5.get("trend") == "DOWNTREND") and not (
                oi_wash_5m in ("OI_FLUSH_WASHOUT", "CAPITULATION_BOTTOM_CONFIRMED")
                and has_bull_struct
                and float(s5.get("adx14") or 20.0) < 30.0
            ):
                return
        if archetype_5m == "TREND FVG RETEST" and wf_samples >= 8 and wf_post < 0.52 and wf_pf_5m < 1.15:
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
        oi_q5 = classify_price_oi_quadrant(
            float(s5.get("last_close", 0.0) - float(k5m[-12]["close"])) / max(float(k5m[-12]["close"]), 1e-12) * 100.0 if len(k5m) >= 13 else 0.0,
            float(dv_5m.get("oi_delta_1h_pct", 0.0) or 0.0),
        )
        pdh_5m = analyze_pdh_pdl_and_killzones([], k5m, live_price, pdh_override=(macro or {}).get("pdh"), pdl_override=(macro or {}).get("pdl"))
        from backend.mover_radar import classify_coin_sector, compute_alt_rotation_regime

        coin_sector_5m = classify_coin_sector(symbol)
        alt_rot_5m = compute_alt_rotation_regime(
            self.radar.market_state,
            self.mover_engine.micro_cache if self.mover_engine is not None else None,
        )
        rs_5m_val = float((macro or {}).get("rs_vs_btc_pct", 0.0) or 0.0)
        if symbol not in ("BTCUSDT", "ETHUSDT", "BTCDOMUSDT") and alt_rot_5m["regime"] != "BALANCED_ROTATION":
            rot_l_5m = float(alt_rot_5m["alt_long_logit"] if side == "LONG" else alt_rot_5m["alt_short_logit"])
            if side == "LONG" and alt_rot_5m["regime"] in ("BTC_DRAIN_HEADWIND", "RISK_OFF_ALT_BLEED") and rs_5m_val >= 0.85:
                rot_l_5m = 0.0
            if side == "SHORT" and alt_rot_5m["regime"] == "ALTSEASON_ROTATION" and rs_5m_val <= -0.85:
                rot_l_5m = 0.0
            liq_logit += rot_l_5m

        basis_5m = float(st_5m.get("basis_pct", 0.0) or 0.0)
        capital_context_5m = {
            "sector": coin_sector_5m,
            "alt_rotation_regime": alt_rot_5m["regime"],
            "alt_rotation_badge": alt_rot_5m["badge"],
            "adx14": s5.get("adx14"),
            "chop14": s5.get("chop14"),
            "market_regime": s5.get("market_regime") or s5.get("vol_regime", ""),
            "basis_pct": round(basis_5m, 4),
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
            "oi_quadrant": oi_q5.get("quadrant", "BALANCED_FLOW"),
            "oi_quadrant_badge": oi_q5.get("badge", ""),
            "spot_perp_regime": dv_5m.get("spot_perp_regime", "NEUTRAL"),
            "spot_perp_label": dv_5m.get("spot_perp_label", ""),
            "smart_money_bias": dv_5m.get("smart_money_bias", "BALANCED"),
            "whale_long_pct": dv_5m.get("whale_long_pct"),
            "crowd_long_pct": dv_5m.get("crowd_long_pct"),
            "pdh": pdh_5m.get("pdh"),
            "pdl": pdh_5m.get("pdl"),
            "pwh": (macro or {}).get("pwh"),
            "pwl": (macro or {}).get("pwl"),
            "weekly_open": (macro or {}).get("weekly_open"),
            "vwap_zscore": s5.get("vwap_zscore", 0.0),
            "funding_vel_1h_pct": round(float(st_5m.get("funding_vel_1h_pct", 0.0) or 0.0), 4),
            "killzone_badge": pdh_5m.get("killzone_badge", ""),
            "pdh_sweep_badge": pdh_5m.get("sweep_badge", ""),
            "rs_vs_btc_pct": (macro or {}).get("rs_vs_btc_pct", 0.0),
            "rs_zscore": (macro or {}).get("rs_zscore", 0.0),
            "rs_regime": (macro or {}).get("rs_regime", "IN_LINE"),
            "trapped_oi_regime": dv_5m.get("trapped_oi_regime", "NONE"),
            "trapped_oi_price": dv_5m.get("trapped_oi_price"),
            "trapped_oi_label": dv_5m.get("trapped_oi_label", ""),
            "oi_washout_regime": dv_5m.get("oi_washout_regime", "NEUTRAL"),
            "venue_count": int(((dv_5m.get("multi_exchange") or {}).get("venue_count", 1)) or 1),
            "global_oi_usdt": float(((dv_5m.get("multi_exchange") or {}).get("global_oi_usdt", 0.0)) or 0.0),
            "hyperliquid_oi_usdt": float(((dv_5m.get("multi_exchange") or {}).get("hyperliquid_oi_usdt", 0.0)) or 0.0),
            "cross_ex_regime": str(((dv_5m.get("multi_exchange") or {}).get("regime", "NEUTRAL"))),
            "cross_ex_badge": str(((dv_5m.get("multi_exchange") or {}).get("badge", ""))),
        }

        sel_5m_conf = long_sc if side == "LONG" else short_sc
        sel_5m_counter = short_sc if side == "LONG" else long_sc
        alpha_ctx_5m = {
            "archetype": archetype_5m,
            "adx14": s5.get("adx14"),
            "chop14": s5.get("chop14"),
            "market_regime": s5.get("market_regime") or s5.get("vol_regime", ""),
            "rs_regime": (macro or {}).get("rs_regime", "IN_LINE"),
            "rs_vs_btc_pct": (macro or {}).get("rs_vs_btc_pct", 0.0),
            "rs_zscore": (macro or {}).get("rs_zscore", 0.0),
            "trapped_oi_regime": dv_5m.get("trapped_oi_regime", "NONE"),
            "spot_perp_regime": dv_5m.get("spot_perp_regime", "NEUTRAL"),
            "basis_pct": basis_5m,
            "cross_ex_regime": str(((dv_5m.get("multi_exchange") or {}).get("regime", "NEUTRAL"))),
            "micro_5m": mc_5m_live,
        }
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
            alpha_context=alpha_ctx_5m,
        )
        if pred["grade"] not in ("A+", "A"):
            return
        if is_choppy_5m and pred["grade"] != "A+":
            return
        # Hard ML Veto on 5m: veto when promoted linear model actively downgrades setup well below base rate
        ml_5m = pred.get("ml_calibration") or {}
        if self.learner.promoted_linear and (
            float(ml_5m.get("ml_centered_prob_pct", 60.0)) < 50.0
            or float(ml_5m.get("ml_edge_vs_base_pct", 0.0)) <= -11.0
        ):
            return
        if archetype_5m in ("🚀 SHORT SQUEEZE FIRING", "🩸 LONG FLUSH SQUEEZE") and dist_atr > 0.35:
            return
        if archetype_5m in ("🥀 EXHAUSTED TOP REVERSAL SHORT", "🐋 WHALE TOP REVERSAL (UTAD)", "🐋 BLOW-OFF TOP SHORT", "🩸 LONG FLUSH SQUEEZE"):
            if not has_bear_bos_5m or (trend_4h_5m != "DOWNTREND" and wr_5m_sc < 82):
                return
        if archetype_5m == "BOS STRUCTURE CONTINUATION":
            rsi_5m_chk = float(s5.get("rsi14", 50.0) or 50.0)
            if dist_atr > 0.30 or (side == "LONG" and rsi_5m_chk >= 60.0) or (side == "SHORT" and (rsi_5m_chk <= 40.0 or trend_4h_5m != "DOWNTREND")):
                return
        if not existing and self._has_opposite_open_signal(symbol, side):
            return
        if not existing and self.mover_engine is not None:
            from backend.mover_radar import detect_macro_whipsaw_shock

            btc_st_5s = self.radar.market_state.get("BTCUSDT", {})
            btc_mc_5s = (self.mover_engine.micro_cache.get("BTCUSDT") or (0.0, {}))[1]
            shk_5 = detect_macro_whipsaw_shock(btc_st_5s, btc_mc_5s)
            if shk_5["active"] and (pred["grade"] != "A+" or "SWEEP" not in archetype_5m.upper()):
                return
        now_ms = int(time.time() * 1000)
        trapped_5m = str(dv_5m.get("trapped_oi_regime", "NONE"))
        if not existing and self._is_cluster_or_chop_throttled(
            symbol, "5m", side, pred["grade"], float(pred["win_prob_pct"]), archetype_5m, trapped_5m, now_ms
        ):
            return

        # v5.2 Strict 5m Liquidity Gate: block <$8M thin pairs; require A+ & strong WF on $8M-$25M; cap $8M-$25M to <=2 slots
        qvol_5m = float(st_5m.get("quote_volume_24h", 0.0) or 0.0)
        is_pinned_5m = symbol in config.DEFAULT_PINNED_WATCHLIST
        if 0.0 < qvol_5m < 8_000_000.0 and not is_pinned_5m:
            return
        if archetype_5m == "MULTI-TF CONFLUENCE PULLBACK":
            if (0.0 < qvol_5m < 30_000_000.0 and not is_pinned_5m) or wf_samples < 6 or wf_pf_5m < 1.35 or wf_post < 0.60:
                return

        # Anti-Correlation Directional Cap on 5m: max 7 at-risk slots on same side (TP1_LOCKED/TP2_RUNNER is risk-free)
        open_5m = [
            s for s in self.signals.values()
            if s.get("timeframe") == "5m" and s["lifecycle"] in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")
        ]
        if 8_000_000.0 <= qvol_5m < 25_000_000.0 and not is_pinned_5m:
            if pred["grade"] != "A+" or wf_samples < 5 or wf_pf_5m < 1.20 or wf_post < 0.56:
                return
            if not existing:
                open_mid_5m = [
                    s for s in open_5m
                    if 0.0 < float((s.get("capital_context") or {}).get("quote_volume_24h", 0.0) or 0.0) < 25_000_000.0
                    and s.get("symbol") not in config.DEFAULT_PINNED_WATCHLIST
                ]
                if len(open_mid_5m) >= 2:
                    return
        sec_checked_5m = self._enforce_sector_slot_cap(symbol, side, float(pred["win_prob_pct"]), open_5m, existing)
        if sec_checked_5m is None:
            return
        open_5m = sec_checked_5m
        same_side_5m = [
            s for s in open_5m
            if s.get("side") == side and s.get("lifecycle") not in ("TP1_LOCKED", "TP2_RUNNER")
        ]
        if not existing and len(same_side_5m) >= 7:
            armed_5m_same = [s for s in same_side_5m if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_5m_same:
                return
            weakest_5m_same = min(armed_5m_same, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if float(pred["win_prob_pct"]) <= float(weakest_5m_same.get("win_prob_pct", 0.0)) + 1.2:
                return
            self.signals.pop(weakest_5m_same["id"], None)
            open_5m = [s for s in open_5m if s["id"] != weakest_5m_same["id"]]

        if not existing and len(open_5m) >= 10:
            armed_5m = [s for s in open_5m if s["lifecycle"] in ("ENTER_NOW", "ARMED")]
            if not armed_5m:
                return
            weakest_5m = min(armed_5m, key=lambda x: float(x.get("win_prob_pct", 0.0)))
            if float(pred["win_prob_pct"]) <= float(weakest_5m.get("win_prob_pct", 0.0)) + 1.5:
                return
            self.signals.pop(weakest_5m["id"], None)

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

        ladder_5m = play.get("entry_ladder") or {
            "e1_label": "100% Core Entry",
            "e1_weight": 1.0,
            "e1_price": entry_px,
            "e2_label": "Deep Reserve (0%)",
            "e2_weight": 0.0,
            "e2_price": round(ez[0] if side == "LONG" else ez[1], price_precision),
        }
        tp2_5m_v = float(play["tp2"])
        risk_5m_u = max(abs(entry_px - sl_5m), 1e-12)
        tp3_5m = round(
            (entry_px + max(3.2 * risk_5m_u, abs(tp2_5m_v - entry_px) * 1.35))
            if side == "LONG"
            else max(1e-8, entry_px - max(3.2 * risk_5m_u, abs(entry_px - tp2_5m_v) * 1.35)),
            price_precision,
        )
        trapped_aligned_5m = (
            (side == "LONG" and trapped_5m == "TRAPPED_SHORTS_UNDERWATER")
            or (side == "SHORT" and trapped_5m == "TRAPPED_LONGS_UNDERWATER")
        )
        alt_rot_runner_5m = bool(
            side == "LONG"
            and alt_rot_5m.get("runner_boost")
            and symbol not in ("BTCUSDT", "BTCDOMUSDT")
            and rs_5m_val >= 0.0
        )
        runner_on_5m = bool(trapped_aligned_5m or alt_rot_runner_5m or "SQUEEZE" in archetype_5m.upper() or "BREAKOUT" in archetype_5m.upper())

        wr_5m_obj = verdict5.get("whale_reversal") or {}
        record = {
            "id": sig_id,
            "engine_version": "5.3",
            "symbol": symbol,
            "timeframe": "5m",
            "tab_target": "scalp",
            "side": side,
            "archetype": archetype_5m,
            "whale_reversal": wr_5m_obj if wr_5m_obj.get("signal") in ("TOP_REVERSAL", "BOTTOM_REVERSAL") else None,
            "grade": pred["grade"],
            "win_prob_pct": pred["win_prob_pct"],
            "heuristic_win_prob_pct": pred.get("heuristic_win_prob_pct", pred["win_prob_pct"]),
            "expected_r": pred["expected_r"],
            "ml_calibration": pred.get("ml_calibration"),
            "alpha_context": {k: v for k, v in alpha_ctx_5m.items() if k != "micro_5m"},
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
            "entry_ladder": ladder_5m,
            "stop_loss": float(play["stop_loss"]),
            "active_stop_loss": float(play["stop_loss"]),
            "tp1": float(play["tp1"]),
            "tp2": tp2_5m_v,
            "tp3": tp3_5m,
            "runner_enabled": runner_on_5m,
            "rr_ratio": float(play.get("net_rr", 1.8)),
            "max_leverage": 4,
            "trigger": play.get("trigger", ""),
            "rationale": self._filter_directional_rationale(side, list(verdict5.get("rationale", [])), archetype_5m),
            "liquidity_context": liquidity_context,
            "management": play.get("management") or {},
            "price_precision": price_precision,
            "created_ms": existing["created_ms"] if existing else now_ms,
            "updated_ms": now_ms,
            "expires_ms": existing["expires_ms"] if (existing and existing.get("expires_ms")) else (now_ms + 20 * 60 * 1000),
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
            if lc_before not in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
                continue
            st = self.radar.market_state.get(sig["symbol"])
            if not st:
                continue
            px = float(st.get("last_price") or st.get("mark_price") or 0.0)
            mark_px = float(st.get("mark_price") or px)
            if px <= 0:
                continue
            self._step_single_signal(sig, px, now, mark_px=mark_px)
            if sig["lifecycle"] != lc_before:
                transitioned = True

        if transitioned:
            self._save_persisted()
        return transitioned

    def _get_live_micro_for_signal(self, sig: Dict[str, Any], now_ms: int) -> Dict[str, Any]:
        if isinstance(sig.get("_live_micro"), dict):
            return sig["_live_micro"]
        if self.mover_engine is not None:
            sym = str(sig.get("symbol", ""))
            cached = self.mover_engine.micro_cache.get(sym)
            if cached and (now_ms / 1000.0 - float(cached[0])) <= 150.0:
                return cached[1] or {}
        return {}

    def _get_causal_signal_envelope(
        self,
        sig: Dict[str, Any],
        live_px: float,
        sl_px_chk: float,
        now_ms: int,
    ) -> Dict[str, float]:
        """
        v5.0 Sub-Second Tick & Post-Event Kline High/Low Wick Envelope:
        Strictly inspects ticks & kline bars occurring AFTER `phase_ms` (`exclusive=True`)
        so fast intra-interval wicks trigger fills/targets accurately with zero pre-event contamination.
        """
        if isinstance(sig.get("_replay_bar_env"), dict):
            return dict(sig["_replay_bar_env"])

        sym = str(sig.get("symbol", ""))
        lc = str(sig.get("lifecycle", "ARMED"))
        if lc in ("ENTER_NOW", "ARMED"):
            phase_ms = max(
                int(sig.get("_last_replayed_ms") or 0),
                int(sig.get("created_ms") or now_ms),
                int(sig.get("velocity_brake_ms") or 0),
            )
        else:
            phase_ms = max(
                int(sig.get("_last_replayed_ms") or 0),
                int(sig.get("tp2_ms") or sig.get("tp1_ms") or sig.get("filled_ms") or now_ms),
            )

        env = {"high": live_px, "low": live_px, "mark_high": sl_px_chk, "mark_low": sl_px_chk}
        if not sym or now_ms <= phase_ms or phase_ms <= 0:
            return env

        if hasattr(self.radar, "get_price_envelope_since"):
            r_env = self.radar.get_price_envelope_since(
                sym, phase_ms, live_px, fallback_mark=sl_px_chk, exclusive=True, until_ms=now_ms
            )
            env["high"] = max(env["high"], float(r_env.get("high", live_px)))
            env["low"] = min(env["low"], float(r_env.get("low", live_px)))
            env["mark_high"] = max(env["mark_high"], float(r_env.get("mark_high", sl_px_chk)))
            env["mark_low"] = min(env["mark_low"], float(r_env.get("mark_low", sl_px_chk)))

        has_tick_mark = abs(float(env.get("mark_high", sl_px_chk)) - float(env.get("mark_low", sl_px_chk))) > 1e-12
        if self.mover_engine is not None:
            kbuf_5 = self.mover_engine.kline_5m_buffers.get(sym)
            if kbuf_5:
                for b in kbuf_5:
                    b_open = int(
                        b.get("local_open_ms")
                        or b.get("open_ms")
                        or b.get("open_time")
                        or (int(b.get("time", 0) or 0) * 1000)
                    )
                    if phase_ms < b_open <= now_ms:
                        b_hi = float(b.get("high", live_px) or live_px)
                        b_lo = float(b.get("low", live_px) or live_px)
                        env["high"] = max(env["high"], b_hi)
                        env["low"] = min(env["low"], b_lo)
                        if not has_tick_mark and b.get("is_closed"):
                            env["mark_high"] = max(env["mark_high"], b_hi)
                            env["mark_low"] = min(env["mark_low"], b_lo)
            elif hasattr(self.radar, "kline_15m_buffers"):
                kbuf_15 = self.radar.kline_15m_buffers.get(sym)
                if kbuf_15:
                    for b in kbuf_15:
                        b_open = int(
                            b.get("local_open_ms")
                            or b.get("open_ms")
                            or b.get("open_time")
                            or (int(b.get("time", 0) or 0) * 1000)
                        )
                        if phase_ms < b_open <= now_ms:
                            b_hi = float(b.get("high", live_px) or live_px)
                            b_lo = float(b.get("low", live_px) or live_px)
                            env["high"] = max(env["high"], b_hi)
                            env["low"] = min(env["low"], b_lo)
                            if not has_tick_mark and b.get("is_closed"):
                                env["mark_high"] = max(env["mark_high"], b_hi)
                                env["mark_low"] = min(env["mark_low"], b_lo)
        return env

    def _is_velocity_brake_triggered(self, sig: Dict[str, Any], now_ms: int) -> Tuple[bool, str]:
        """
        v5.0 Velocity-Impact Brake on Resting Limits:
        Holds off filling an ARMED/ENTER_NOW limit when price is crashing/ripping vertically
        into the level on >=59% aggressive opposing taker flow with zero wick bounce (CLV extreme),
        preventing 60-second waterfall knife-catch stop-outs.
        """
        mc = self._get_live_micro_for_signal(sig, now_ms)
        if not mc:
            return False, ""
        side = str(sig.get("side", "LONG")).upper()
        arch_u = str(sig.get("archetype", "")).upper()
        is_pullback_limit = ("FVG" in arch_u) or ("PULLBACK" in arch_u)
        k_chg = float(mc.get("k_chg_5m_cur", 0.0) or 0.0)
        clv = float(mc.get("clv_last", 0.5) or 0.5)
        tb_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
        if side == "LONG":
            k_thr = -0.45 if is_pullback_limit else -0.85
            clv_thr = 0.32 if is_pullback_limit else 0.16
            tb_thr = 46.5 if is_pullback_limit else 41.0
            if (
                k_chg <= k_thr
                and clv <= clv_thr
                and tb_pct <= tb_thr
                and not bool(mc.get("bull_cvd_absorption"))
                and not bool(mc.get("lower_wick_spring"))
                and not bool(mc.get("spring_reclaim_long"))
            ):
                return True, f"🛑 Velocity Brake: 5m waterfall ({k_chg:+.2f}%, {100.0 - tb_pct:.0f}% sellers, CLV {clv:.2f}) — awaiting micro-wick absorption"
        else:
            k_thr = 0.45 if is_pullback_limit else 0.85
            clv_thr = 0.68 if is_pullback_limit else 0.84
            tb_thr = 53.5 if is_pullback_limit else 59.0
            if (
                k_chg >= k_thr
                and clv >= clv_thr
                and tb_pct >= tb_thr
                and not bool(mc.get("bear_cvd_exhaustion"))
                and not bool(mc.get("upper_wick_rejection"))
                and not bool(mc.get("upthrust_trap_short"))
            ):
                return True, f"🛑 Velocity Brake: 5m vertical squeeze ({k_chg:+.2f}%, {tb_pct:.0f}% buyers, CLV {clv:.2f}) — awaiting upper-wick rejection"
        return False, ""

    def _check_in_trade_thesis_abort(
        self,
        sig: Dict[str, Any],
        cur_r_unit: float,
        now_ms: int,
    ) -> Optional[str]:
        """
        v5.0 Smart In-Trade Early Abort:
        Cuts broken IN_TRADE setups at -0.25R..-0.80R (saving ~0.40R-0.70R before full -1.00R SL)
        ONLY after a post-fill grace window when live OI long-flush / short-squeeze, opposite 5m
        Wyckoff trap + CVD flip, or BTC cascade invalidates the entry thesis.
        """
        filled_ms = int(sig.get("filled_ms") or 0)
        if filled_ms <= 0:
            return None
        grace_ms = 180_000 if str(sig.get("timeframe", "15m")) == "5m" else 300_000
        if (now_ms - filled_ms) < grace_ms:
            return None
        if not (-0.85 <= cur_r_unit <= -0.22):
            return None
        if float(sig.get("mfe_r", 0.0) or 0.0) >= 0.65:
            return None

        sym = str(sig.get("symbol", ""))
        side = str(sig.get("side", "LONG")).upper()
        st = self.radar.market_state.get(sym, {}) if sym else {}
        mc = self._get_live_micro_for_signal(sig, now_ms)
        if not st and not mc:
            return None

        oi_d5 = float(st.get("oi_delta_5m_pct", 0.0) or 0.0)
        oi_d15 = float(st.get("oi_delta_15m_pct", 0.0) or 0.0)
        chg5 = float(mc.get("k_chg_5m_cur", st.get("change_5m_pct", 0.0)) or 0.0)
        tb5 = float(mc.get("taker_buy_pct", 50.0) or 50.0)
        btc_st = self.radar.market_state.get("BTCUSDT", {})
        btc_15 = float(btc_st.get("change_15m_pct", 0.0) or 0.0)

        if side == "LONG":
            if (oi_d5 <= -1.3 or oi_d15 <= -2.1) and chg5 <= -0.35 and tb5 <= 45.5:
                return f"🛡️ Early Abort: Heavy OI Long Flush ({min(oi_d5, oi_d15):+.1f}% OI, {100.0 - tb5:.0f}% sellers)"
            if (bool(mc.get("upthrust_trap_short")) or bool(mc.get("upper_wick_rejection"))) and (bool(mc.get("bear_cvd_exhaustion")) or tb5 <= 44.5) and chg5 <= -0.25:
                return "🛡️ Early Abort: Fresh 5m Upthrust Rejection + Bearish Flow Flip"
            if sym != "BTCUSDT" and btc_15 <= -0.95 and chg5 <= -0.40 and tb5 <= 45.5:
                return f"🛡️ Early Abort: BTC Cascade ({btc_15:+.2f}% 15m) dragging altcoin support"
        else:
            if (oi_d5 <= -1.4 or oi_d5 >= 1.8 or oi_d15 >= 2.5) and chg5 >= 0.35 and tb5 >= 54.5:
                return f"🛡️ Early Abort: Aggressive Short Squeeze ({oi_d5:+.1f}% 5m OI, {tb5:.0f}% buyers)"
            if (bool(mc.get("spring_reclaim_long")) or bool(mc.get("lower_wick_spring"))) and (bool(mc.get("bull_cvd_absorption")) or tb5 >= 55.5) and chg5 >= 0.25:
                return "🛡️ Early Abort: Fresh 5m Wyckoff Spring Reclaim + Bullish Flow Flip"
            if sym != "BTCUSDT" and btc_15 >= 0.95 and chg5 >= 0.40 and tb5 >= 54.5:
                return f"🛡️ Early Abort: BTC Squeeze Rip ({btc_15:+.2f}% 15m) breaking short ceiling"
        return None

    def _step_single_signal(
        self,
        sig: Dict[str, Any],
        live_px: float,
        now_ms: int,
        mark_px: Optional[float] = None,
        _replaying: bool = False,
    ) -> None:
        if not _replaying and sig.get("lifecycle") in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
            sym_r = str(sig.get("symbol", ""))
            lc_r = str(sig.get("lifecycle", "ARMED"))
            if lc_r in ("ENTER_NOW", "ARMED"):
                base_phase_ms = max(
                    int(sig.get("_last_replayed_ms") or 0),
                    int(sig.get("created_ms") or now_ms),
                    int(sig.get("velocity_brake_ms") or 0),
                )
            else:
                base_phase_ms = max(
                    int(sig.get("_last_replayed_ms") or 0),
                    int(sig.get("tp2_ms") or sig.get("tp1_ms") or sig.get("filled_ms") or now_ms),
                )
            kbuf_r = None
            bar_dur_ms = 300_000
            if self.mover_engine is not None and sym_r in self.mover_engine.kline_5m_buffers:
                kbuf_r = self.mover_engine.kline_5m_buffers.get(sym_r)
                bar_dur_ms = 299_000
            elif hasattr(self.radar, "kline_15m_buffers") and sym_r in self.radar.kline_15m_buffers:
                kbuf_r = self.radar.kline_15m_buffers.get(sym_r)
                bar_dur_ms = 899_000
            if kbuf_r and now_ms > base_phase_ms:
                def _bo_ms(b_obj: Dict[str, Any]) -> int:
                    return int(b_obj.get("open_ms") or b_obj.get("open_time") or (int(b_obj.get("time", 0) or 0) * 1000))

                missed_bars = sorted(
                    [
                        b_obj
                        for b_obj in kbuf_r
                        if _bo_ms(b_obj) > base_phase_ms
                        and bool(b_obj.get("is_closed", True))
                        and (_bo_ms(b_obj) + bar_dur_ms) <= now_ms
                    ],
                    key=_bo_ms,
                )
                if len(missed_bars) >= 2:
                    try:
                        for b_obj in missed_bars:
                            if sig.get("lifecycle") not in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
                                break
                            b_o = _bo_ms(b_obj)
                            b_end = min(now_ms, b_o + bar_dur_ms)
                            b_hi = float(b_obj.get("high", live_px) or live_px)
                            b_lo = float(b_obj.get("low", live_px) or live_px)
                            b_cl = float(b_obj.get("close", live_px) or live_px)
                            sig["_replay_bar_env"] = {
                                "high": b_hi,
                                "low": b_lo,
                                "mark_high": b_hi,
                                "mark_low": b_lo,
                            }
                            self._step_single_signal(sig, b_cl, b_end, mark_px=b_cl, _replaying=True)
                            sig["_last_replayed_ms"] = b_end
                    finally:
                        sig.pop("_replay_bar_env", None)
                    if sig.get("lifecycle") not in ("ENTER_NOW", "ARMED", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER"):
                        return

        sl_px_chk = float(mark_px) if (mark_px is not None and mark_px > 0) else live_px
        sig["live_price"] = live_px
        sig["updated_ms"] = now_ms
        side = sig["side"]
        entry = float(sig["entry_price"])
        ez = sig.get("entry_zone", [entry, entry])
        sl = float(sig["stop_loss"])
        tp1 = float(sig["tp1"])
        tp2 = float(sig["tp2"])
        prec = int(sig.get("price_precision", 4))
        lc = sig["lifecycle"]

        env = self._get_causal_signal_envelope(sig, live_px, sl_px_chk, now_ms)
        hi_px = env["high"]
        lo_px = env["low"]
        sl_hi_chk = env["mark_high"]
        sl_lo_chk = env["mark_low"]

        # Stage 1: Waiting for fill (ENTER_NOW / ARMED):
        #   - v4.4 Single-Tranche Core (e1_weight=1.0): 100% fill at E1 (eliminates 0.60x winner penalty / 1.00x loser averaging!)
        #   - Explicit 60%/40% Deep E2 Ladder: E1 (60% Core @ entry) + E2 (40% Deep Discount)
        #   - Legacy 40%/60% Front-Run Ladder: E1 (40% Zone Edge) + E2 (60% Core @ entry)
        ladder = sig.get("entry_ladder") if isinstance(sig.get("entry_ladder"), dict) else None
        e1_px = float(ladder["e1_price"]) if (ladder and ladder.get("e1_price")) else None
        e2_px = float(ladder["e2_price"]) if (ladder and ladder.get("e2_price")) else None
        e1_lbl_str = str((ladder or {}).get("e1_label", ""))
        e1_weight_cfg = float(
            ladder["e1_weight"]
            if (ladder and ladder.get("e1_weight") is not None)
            else (0.60 if "60%" in e1_lbl_str else (0.40 if "40%" in e1_lbl_str else 1.0))
        )
        has_deep_e2 = bool(
            e1_weight_cfg < 0.99
            and e2_px is not None
            and (
                (side == "LONG" and sl < e2_px < entry * 0.9995 and (e1_px is None or abs(e1_px - entry) <= entry * 0.0005))
                or (side == "SHORT" and entry * 1.0005 < e2_px < sl and (e1_px is None or abs(e1_px - entry) <= entry * 0.0005))
            )
        )
        if lc in ("ENTER_NOW", "ARMED"):
            was_braked = bool(sig.get("velocity_brake_active"))
            if side == "LONG":
                if sl_lo_chk <= sl:
                    sig["lifecycle"] = "INVALIDATED"
                    sig["resolved_ms"] = now_ms
                    return
                would_touch_long = lo_px <= entry * 1.0001 or (
                    e1_px is not None and e1_px > entry * 1.0001 and lo_px <= e1_px * 1.0001
                )
                if would_touch_long:
                    braked, brake_msg = self._is_velocity_brake_triggered(sig, now_ms)
                    if braked:
                        sig["velocity_brake_active"] = True
                        sig["velocity_brake_ms"] = now_ms
                        sig["velocity_brake_reason"] = brake_msg
                        return
                    if was_braked:
                        sig["velocity_brake_active"] = False
                if hi_px >= tp1 and sig.get("fill_price") is None and not would_touch_long:
                    sig["lifecycle"] = "MISSED_RUN"
                    sig["resolved_ms"] = now_ms
                    return
                limit_fill_l = (
                    min(live_px, entry)
                    if (was_braked and live_px < entry and abs(live_px - sl) >= 0.65 * max(abs(entry - sl), 1e-12))
                    else entry
                )
                if has_deep_e2 and e2_px is not None:
                    if sl_lo_chk > sl and lo_px <= e2_px * 1.0001:
                        sig["lifecycle"] = "IN_TRADE"
                        sig["filled_weight"] = 1.0
                        sig["tranche_mode"] = "E1_E2_FULL"
                        sig["e1_touched"] = True
                        sig["fill_price"] = round(0.60 * entry + 0.40 * e2_px, prec + 1)
                        sig["filled_ms"] = now_ms
                    elif sl_lo_chk > sl and lo_px <= entry * 1.0001:
                        sig["lifecycle"] = "IN_TRADE"
                        sig["filled_weight"] = 0.60
                        sig["tranche_mode"] = "E1_60PCT_CORE"
                        sig["e1_touched"] = True
                        sig["fill_price"] = limit_fill_l
                        sig["filled_ms"] = now_ms
                elif sl_lo_chk > sl and lo_px <= entry * 1.0001:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"
                    sig["e1_touched"] = True
                    blended = (
                        round(0.40 * e1_px + 0.60 * limit_fill_l, prec + 1)
                        if (e1_px is not None and entry < e1_px < tp1)
                        else limit_fill_l
                    )
                    sig["fill_price"] = blended
                    sig["filled_ms"] = now_ms
                elif e1_px is not None and e1_px > entry * 1.0001 and sl_lo_chk > sl and lo_px <= e1_px * 1.0001:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["e1_touched"] = True
                    sig["filled_weight"] = 0.40
                    sig["tranche_mode"] = "E1_40PCT"
                    sig["fill_price"] = e1_px
                    sig["filled_ms"] = now_ms
            else:
                if sl_hi_chk >= sl:
                    sig["lifecycle"] = "INVALIDATED"
                    sig["resolved_ms"] = now_ms
                    return
                would_touch_short = hi_px >= entry * 0.9999 or (
                    e1_px is not None and e1_px < entry * 0.9999 and hi_px >= e1_px * 0.9999
                )
                if would_touch_short:
                    braked_s, brake_msg_s = self._is_velocity_brake_triggered(sig, now_ms)
                    if braked_s:
                        sig["velocity_brake_active"] = True
                        sig["velocity_brake_ms"] = now_ms
                        sig["velocity_brake_reason"] = brake_msg_s
                        return
                    if was_braked:
                        sig["velocity_brake_active"] = False
                if lo_px <= tp1 and sig.get("fill_price") is None and not would_touch_short:
                    sig["lifecycle"] = "MISSED_RUN"
                    sig["resolved_ms"] = now_ms
                    return
                limit_fill_s = (
                    max(live_px, entry)
                    if (was_braked and live_px > entry and abs(live_px - sl) >= 0.65 * max(abs(entry - sl), 1e-12))
                    else entry
                )
                if has_deep_e2 and e2_px is not None:
                    if sl_hi_chk < sl and hi_px >= e2_px * 0.9999:
                        sig["lifecycle"] = "IN_TRADE"
                        sig["filled_weight"] = 1.0
                        sig["tranche_mode"] = "E1_E2_FULL"
                        sig["e1_touched"] = True
                        sig["fill_price"] = round(0.60 * entry + 0.40 * e2_px, prec + 1)
                        sig["filled_ms"] = now_ms
                    elif sl_hi_chk < sl and hi_px >= entry * 0.9999:
                        sig["lifecycle"] = "IN_TRADE"
                        sig["filled_weight"] = 0.60
                        sig["tranche_mode"] = "E1_60PCT_CORE"
                        sig["e1_touched"] = True
                        sig["fill_price"] = limit_fill_s
                        sig["filled_ms"] = now_ms
                elif sl_hi_chk < sl and hi_px >= entry * 0.9999:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"
                    sig["e1_touched"] = True
                    blended_s = (
                        round(0.40 * e1_px + 0.60 * limit_fill_s, prec + 1)
                        if (e1_px is not None and tp1 < e1_px < entry)
                        else limit_fill_s
                    )
                    sig["fill_price"] = blended_s
                    sig["filled_ms"] = now_ms
                elif e1_px is not None and e1_px < entry * 0.9999 and sl_hi_chk < sl and hi_px >= e1_px * 0.9999:
                    sig["lifecycle"] = "IN_TRADE"
                    sig["e1_touched"] = True
                    sig["filled_weight"] = 0.40
                    sig["tranche_mode"] = "E1_40PCT"
                    sig["fill_price"] = e1_px
                    sig["filled_ms"] = now_ms

            if sig["lifecycle"] in ("ENTER_NOW", "ARMED") and now_ms > int(sig.get("expires_ms", now_ms + 1)):
                sig["lifecycle"] = "EXPIRED"
                sig["resolved_ms"] = now_ms
            if not _replaying:
                sig["_last_replayed_ms"] = now_ms
            self._queue_tracked_alert_if_changed(sig)
            return

        # Scale partial fills up to 100% blended fill when price reaches the deeper tranche!
        if lc == "IN_TRADE" and float(sig.get("filled_weight", 1.0)) < 0.99:
            t_mode = str(sig.get("tranche_mode", ""))
            if t_mode == "E1_60PCT_CORE" and has_deep_e2 and e2_px is not None:
                if side == "LONG" and (lo_px <= e2_px * 1.0001 or sl_lo_chk <= sl):
                    prev_f = float(sig.get("fill_price") or entry)
                    sig["fill_price"] = round(0.60 * prev_f + 0.40 * e2_px, prec + 1)
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"
                elif side == "SHORT" and (hi_px >= e2_px * 0.9999 or sl_hi_chk >= sl):
                    prev_f = float(sig.get("fill_price") or entry)
                    sig["fill_price"] = round(0.60 * prev_f + 0.40 * e2_px, prec + 1)
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"
            else:
                if side == "LONG" and sl_lo_chk > sl and lo_px <= entry * 1.0001:
                    prev_f = float(sig.get("fill_price") or entry)
                    sig["fill_price"] = round(0.40 * prev_f + 0.60 * entry, prec + 1)
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"
                elif side == "SHORT" and sl_hi_chk < sl and hi_px >= entry * 0.9999:
                    prev_f = float(sig.get("fill_price") or entry)
                    sig["fill_price"] = round(0.40 * prev_f + 0.60 * entry, prec + 1)
                    sig["filled_weight"] = 1.0
                    sig["tranche_mode"] = "E1_E2_FULL"

        # Stage 2: Filled & Active (IN_TRADE or TP1_LOCKED) — weighted by `filled_weight` (0.40 or 1.0)
        w = max(0.1, min(1.0, float(sig.get("filled_weight", 1.0))))
        fill = float(sig.get("fill_price") or entry)
        orig_risk = max(abs(entry - sl), 1e-12)
        eff_risk = max(abs(fill - sl), 0.70 * orig_risk, 1e-12)
        cur_sl = float(sig.get("active_stop_loss") or sl)
        tp1_r = abs(tp1 - fill) / eff_risk
        tp2_r = abs(tp2 - fill) / eff_risk
        tp3 = float(sig.get("tp3") or (tp2 + 0.8 * abs(tp2 - tp1) if side == "LONG" else max(1e-8, tp2 - 0.8 * abs(tp1 - tp2))))
        tp3_r = abs(tp3 - fill) / eff_risk
        runner_on = bool(sig.get("runner_enabled", False))
        fee_r = round(min(0.45, (fill * 0.00075) / eff_risk) * w, 3)

        if side == "LONG":
            cur_r_unit = (live_px - fill) / eff_risk
            mfe_now = (hi_px - fill) / eff_risk
            sig["mfe_r"] = round(max(float(sig.get("mfe_r", 0.0) or 0.0), mfe_now), 3)
            sig["unrealized_r"] = round(cur_r_unit * w, 2)
            if lc == "IN_TRADE":
                if sl_lo_chk <= cur_sl:
                    if bool(sig.get("be_locked")):
                        lock_r = max(0.02, (cur_sl - fill) / eff_risk)
                        sig["lifecycle"] = "TP1_BE_WIN"
                        sig["realized_r"] = round(lock_r * w, 2)
                        sig["realized_r_net"] = round(max(0.01, sig["realized_r"] - fee_r), 2)
                    elif bool(sig.get("half_risk_locked")):
                        stop_r = (cur_sl - fill) / eff_risk
                        sig["lifecycle"] = "STOPPED"
                        sig["realized_r"] = round(stop_r * w, 2)
                        sig["realized_r_net"] = round(stop_r * w - fee_r, 2)
                    else:
                        sig["lifecycle"] = "STOPPED"
                        sig["realized_r"] = round(-1.0 * w, 2)
                        sig["realized_r_net"] = round(-1.0 * w - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif hi_px >= tp3 and runner_on:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif hi_px >= tp2:
                    if runner_on:
                        sig["lifecycle"] = "TP2_RUNNER"
                        sig["tp2_ms"] = now_ms
                        sig["active_stop_loss"] = round(fill + 0.65 * (tp2 - fill), prec + 1)
                        sig["ratchet_stage"] = "LOCKED_TP2_RUNNER"
                    else:
                        gross_r = round((0.5 * tp1_r + 0.5 * tp2_r) * w, 2)
                        sig["lifecycle"] = "TP2_WON"
                        sig["realized_r"] = gross_r
                        sig["realized_r_net"] = round(gross_r - fee_r, 2)
                        sig["fee_r"] = fee_r
                        sig["resolved_ms"] = now_ms
                elif hi_px >= tp1:
                    sig["lifecycle"] = "TP1_LOCKED"
                    sig["tp1_ms"] = now_ms
                    sig["active_stop_loss"] = fill  # Move runner SL to Breakeven ONLY after TP1 banks 50%!
                elif now_ms > int(sig.get("filled_ms") or 0):
                    # v5.3 Anti-Choke: NEVER lock +0.03R BE at +0.85R (choked 21/36 winning trades at +0.04R with 0 TP2_WON!).
                    # Only tighten downside to -0.35R cushion if trade already pushed >= +1.05R and faded back <= +0.15R.
                    if float(sig["mfe_r"]) >= 1.05 and cur_r_unit <= 0.15 and not bool(sig.get("be_locked")):
                        half_sl = round(fill - 0.35 * eff_risk, prec + 1)
                        if half_sl > cur_sl:
                            sig["active_stop_loss"] = half_sl
                            sig["half_risk_locked"] = True
                            sig["ratchet_stage"] = "CUSHION_105R"
            elif lc == "TP1_LOCKED":
                # v5.7 Strict Causal Ordering: test active runner_sl BEFORE TP2/TP3 and BEFORE ratcheting trail!
                runner_sl = float(sig.get("active_stop_loss") or fill)
                if sl_lo_chk <= runner_sl:
                    runner_r = max(0.0, (runner_sl - fill) / eff_risk)
                    gross_r = round((0.5 * tp1_r + 0.5 * runner_r) * w, 2)
                    sig["lifecycle"] = "TP1_BE_WIN"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif hi_px >= tp3 and runner_on:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif hi_px >= tp2:
                    if runner_on:
                        sig["lifecycle"] = "TP2_RUNNER"
                        sig["tp2_ms"] = now_ms
                        sig["active_stop_loss"] = round(fill + 0.65 * (tp2 - fill), prec + 1)
                        sig["ratchet_stage"] = "LOCKED_TP2_RUNNER"
                    else:
                        gross_r = round((0.5 * tp1_r + 0.5 * tp2_r) * w, 2)
                        sig["lifecycle"] = "TP2_WON"
                        sig["realized_r"] = gross_r
                        sig["realized_r_net"] = round(gross_r - fee_r, 2)
                        sig["fee_r"] = fee_r
                        sig["resolved_ms"] = now_ms
                elif max(cur_r_unit, mfe_now) >= 2.05 and runner_sl < tp1:
                    sig["active_stop_loss"] = tp1
                    sig["ratchet_stage"] = "LOCKED_TP1"
            elif lc == "TP2_RUNNER":
                # Test EXISTING runner_sl first (zero same-envelope self-stop lookahead!)
                prior_runner_sl = float(sig.get("active_stop_loss") or tp1)
                if sl_lo_chk <= prior_runner_sl:
                    trail_r = max(tp1_r, (prior_runner_sl - fill) / eff_risk)
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * trail_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_trailed"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif hi_px >= tp3:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                else:
                    cand_trail = round(fill + 0.70 * max(tp2 - fill, hi_px - fill), prec + 1)
                    sig["active_stop_loss"] = max(prior_runner_sl, cand_trail)
        else:
            cur_r_unit = (fill - live_px) / eff_risk
            mfe_now_s = (fill - lo_px) / eff_risk
            sig["mfe_r"] = round(max(float(sig.get("mfe_r", 0.0) or 0.0), mfe_now_s), 3)
            sig["unrealized_r"] = round(cur_r_unit * w, 2)
            if lc == "IN_TRADE":
                if sl_hi_chk >= cur_sl:
                    if bool(sig.get("be_locked")):
                        lock_r_s = max(0.02, (fill - cur_sl) / eff_risk)
                        sig["lifecycle"] = "TP1_BE_WIN"
                        sig["realized_r"] = round(lock_r_s * w, 2)
                        sig["realized_r_net"] = round(max(0.01, sig["realized_r"] - fee_r), 2)
                    elif bool(sig.get("half_risk_locked")):
                        stop_r_s = (fill - cur_sl) / eff_risk
                        sig["lifecycle"] = "STOPPED"
                        sig["realized_r"] = round(stop_r_s * w, 2)
                        sig["realized_r_net"] = round(stop_r_s * w - fee_r, 2)
                    else:
                        sig["lifecycle"] = "STOPPED"
                        sig["realized_r"] = round(-1.0 * w, 2)
                        sig["realized_r_net"] = round(-1.0 * w - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif lo_px <= tp3 and runner_on:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif lo_px <= tp2:
                    if runner_on:
                        sig["lifecycle"] = "TP2_RUNNER"
                        sig["tp2_ms"] = now_ms
                        sig["active_stop_loss"] = round(fill - 0.65 * (fill - tp2), prec + 1)
                        sig["ratchet_stage"] = "LOCKED_TP2_RUNNER"
                    else:
                        gross_r = round((0.5 * tp1_r + 0.5 * tp2_r) * w, 2)
                        sig["lifecycle"] = "TP2_WON"
                        sig["realized_r"] = gross_r
                        sig["realized_r_net"] = round(gross_r - fee_r, 2)
                        sig["fee_r"] = fee_r
                        sig["resolved_ms"] = now_ms
                elif lo_px <= tp1:
                    sig["lifecycle"] = "TP1_LOCKED"
                    sig["tp1_ms"] = now_ms
                    sig["active_stop_loss"] = fill
                elif now_ms > int(sig.get("filled_ms") or 0):
                    if float(sig["mfe_r"]) >= 1.05 and cur_r_unit <= 0.15 and not bool(sig.get("be_locked")):
                        half_sl_s = round(fill + 0.35 * eff_risk, prec + 1)
                        if half_sl_s < cur_sl:
                            sig["active_stop_loss"] = half_sl_s
                            sig["half_risk_locked"] = True
                            sig["ratchet_stage"] = "CUSHION_105R"
            elif lc == "TP1_LOCKED":
                runner_sl_s = float(sig.get("active_stop_loss") or fill)
                if sl_hi_chk >= runner_sl_s:
                    runner_r_s = max(0.0, (fill - runner_sl_s) / eff_risk)
                    gross_r = round((0.5 * tp1_r + 0.5 * runner_r_s) * w, 2)
                    sig["lifecycle"] = "TP1_BE_WIN"
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif lo_px <= tp3 and runner_on:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif lo_px <= tp2:
                    if runner_on:
                        sig["lifecycle"] = "TP2_RUNNER"
                        sig["tp2_ms"] = now_ms
                        sig["active_stop_loss"] = round(fill - 0.65 * (fill - tp2), prec + 1)
                        sig["ratchet_stage"] = "LOCKED_TP2_RUNNER"
                    else:
                        gross_r = round((0.5 * tp1_r + 0.5 * tp2_r) * w, 2)
                        sig["lifecycle"] = "TP2_WON"
                        sig["realized_r"] = gross_r
                        sig["realized_r_net"] = round(gross_r - fee_r, 2)
                        sig["fee_r"] = fee_r
                        sig["resolved_ms"] = now_ms
                elif max(cur_r_unit, mfe_now_s) >= 2.05 and runner_sl_s > tp1:
                    sig["active_stop_loss"] = tp1
                    sig["ratchet_stage"] = "LOCKED_TP1"
            elif lc == "TP2_RUNNER":
                prior_runner_sl_s = float(sig.get("active_stop_loss") or tp1)
                if sl_hi_chk >= prior_runner_sl_s:
                    trail_r_s = max(tp1_r, (fill - prior_runner_sl_s) / eff_risk)
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * trail_r_s) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_trailed"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                elif lo_px <= tp3:
                    gross_r = round((0.50 * tp1_r + 0.25 * tp2_r + 0.25 * tp3_r) * w, 2)
                    sig["lifecycle"] = "TP2_WON"
                    sig["runner_hit_tp3"] = True
                    sig["realized_r"] = gross_r
                    sig["realized_r_net"] = round(gross_r - fee_r, 2)
                    sig["fee_r"] = fee_r
                    sig["resolved_ms"] = now_ms
                else:
                    cand_trail_s = round(fill - 0.70 * max(fill - tp2, fill - lo_px), prec + 1)
                    sig["active_stop_loss"] = min(prior_runner_sl_s, cand_trail_s)

        # v5.2 Smart In-Trade Early Abort (-0.22R..-0.85R thesis invalidation scratch before full -1.00R SL)
        if sig["lifecycle"] == "IN_TRADE" and not bool(sig.get("be_locked")):
            abort_msg = self._check_in_trade_thesis_abort(sig, cur_r_unit, now_ms)
            if abort_msg:
                sig["lifecycle"] = "THESIS_ABORT"
                sig["abort_reason"] = abort_msg
                sig["realized_r"] = round(max(-0.95 * w, cur_r_unit * w), 2)
                sig["realized_r_net"] = round(sig["realized_r"] - fee_r, 2)
                sig["fee_r"] = fee_r
                sig["resolved_ms"] = now_ms

        # Active trade time-stop so flat filled setups don't lock slots forever (6h for 15m, 2h for 5m)
        if sig["lifecycle"] == "IN_TRADE" and sig.get("filled_ms"):
            max_hold_ms = (6 * 3600 * 1000) if sig.get("timeframe") == "15m" else (2 * 3600 * 1000)
            if (now_ms - int(sig["filled_ms"])) >= max_hold_ms:
                cur_r_val = float(sig.get("unrealized_r", 0.0))
                sig["lifecycle"] = "TIME_EXIT"
                sig["realized_r"] = round(max(-1.0 * w, min(1.5 * w, cur_r_val)), 2)
                sig["realized_r_net"] = round(sig["realized_r"] - fee_r, 2)
                sig["fee_r"] = fee_r
                sig["resolved_ms"] = now_ms

        # Continuous Self-Learning Hook & Tracked Manual Trade Alert Hook
        if not _replaying:
            sig["_last_replayed_ms"] = now_ms
        self._queue_tracked_alert_if_changed(sig)
        resolved_states = ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT")
        if sig["lifecycle"] in resolved_states and lc not in resolved_states:
            try:
                self.learner.record_predicted_trade(sig, auto_retrain=True)
            except Exception as exc:
                logger.debug("Learner record_predicted_trade warning: %s", exc)

    def _compute_ticket_sizing(self, sig: Dict[str, Any]) -> Dict[str, Any]:
        equity = float(self.manual_state.get("equity_usd", 1000.0) or 1000.0)
        base_risk_pct = float(self.manual_state.get("risk_pct", 1.0) or 1.0)

        # Whale v3.3 Conviction-Tiered Risk Multiplier (1.25x Apex Whale A+, 1.0x Core A+/High-A, 0.65x Defensive A)
        grade = str(sig.get("grade", "A"))
        wp = float(sig.get("win_prob_pct", 65.0) or 65.0)
        side = str(sig.get("side", "LONG")).upper()
        cap = sig.get("capital_context") if isinstance(sig.get("capital_context"), dict) else {}
        trapped_reg = str(cap.get("trapped_oi_regime", "NONE"))
        sp_reg = str(cap.get("spot_perp_regime", "NEUTRAL"))
        sm_b = str(cap.get("smart_money_bias", "BALANCED"))
        whale_aligned = (
            (side == "LONG" and (trapped_reg == "TRAPPED_SHORTS_UNDERWATER" or sp_reg in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT") or sm_b == "WHALES_LONG_VS_CROWD"))
            or (side == "SHORT" and (trapped_reg == "TRAPPED_LONGS_UNDERWATER" or sp_reg in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP") or sm_b == "WHALES_SHORT_VS_CROWD"))
        )
        if grade == "A+" and wp >= 71.0 and whale_aligned:
            risk_mult = 1.25
            conv_tier = "APEX_WHALE"
            conv_badge = "🐋 1.25x APEX WHALE"
        elif grade == "A+" or wp >= 66.0 or (grade == "A" and whale_aligned):
            risk_mult = 1.0
            conv_tier = "CORE_HIGH"
            conv_badge = "🎯 1.0x CORE"
        else:
            risk_mult = 0.65
            conv_tier = "DEFENSIVE_A"
            conv_badge = "🛡️ 0.65x DEFENSIVE"

        eff_risk_pct = base_risk_pct * risk_mult
        risk_usd = equity * (eff_risk_pct / 100.0)
        entry = float(sig.get("entry_price") or 0.0)
        sl = float(sig.get("stop_loss") or 0.0)
        ladder = sig.get("entry_ladder") if isinstance(sig.get("entry_ladder"), dict) else {}
        e1_p = float(ladder.get("e1_price") or entry)
        e2_p = float(ladder.get("e2_price") or entry)
        e1_lbl_sz = str(ladder.get("e1_label", ""))
        is_legacy_frontrun = ladder.get("e1_weight") is None and abs(e1_p - entry) > 1e-6
        e1_w_sz = float(
            ladder["e1_weight"]
            if ladder.get("e1_weight") is not None
            else (0.60 if "60%" in e1_lbl_sz else (0.40 if ("40%" in e1_lbl_sz or is_legacy_frontrun) else 1.0))
        )
        is_deep_e2 = e1_w_sz < 0.99 and abs(e1_p - entry) <= 1e-9 and abs(e2_p - sl) < abs(entry - sl) - 1e-12
        if e1_w_sz >= 0.99:
            weighted_stop = abs(entry - sl)
            e1_share = 1.0
        elif is_deep_e2:
            weighted_stop = 0.60 * abs(e1_p - sl) + 0.40 * abs(e2_p - sl)
            e1_share = 0.60
        else:
            weighted_stop = 0.40 * abs(e1_p - sl) + 0.60 * abs(entry - sl)
            e1_share = 0.40
        # Include 0.075% round-trip maker/taker fee buffer so true risk never exceeds target risk_usd
        eff_stop_dist = weighted_stop + (entry * 0.00075)
        if entry <= 0 or eff_stop_dist <= 0:
            return {"risk_usd": round(risk_usd, 2), "total_qty": 0.0, "e1_qty": 0.0, "e2_qty": 0.0, "notional_usd": 0.0}
        meta = self.client.symbols_meta.get(sig.get("symbol", ""), {})
        step = float(meta.get("stepSize", 0.001) or 0.001)
        q_prec = int(meta.get("quantityPrecision", 3))
        p_prec = int(sig.get("price_precision") or meta.get("pricePrecision", 4) or 4)
        lev = max(1, int(sig.get("max_leverage", 3) or 3))

        raw_qty = min(risk_usd / eff_stop_dist, (equity * 0.95 * lev) / entry)
        if step > 0:
            tot_qty = round(math.floor((raw_qty + 1e-12) / step) * step, q_prec)
            e1_q = round(math.floor(((tot_qty * e1_share) + 1e-12) / step) * step, q_prec)
            e2_q = round(max(0.0, tot_qty - e1_q), q_prec)
        else:
            tot_qty = round(raw_qty, 3)
            e1_q = round(tot_qty * e1_share, 3)
            e2_q = round(tot_qty - e1_q, 3)
        notional = round(tot_qty * entry, 2)

        # Isolated Liquidation Price & SL Safety Buffer
        mmr_pct = 0.60 if lev <= 5 else (1.25 if lev <= 10 else 2.25)
        est_liq_dist_pct = max(0.2, (100.0 / lev - mmr_pct) / (1.0 + mmr_pct / 100.0))
        est_liq_px = entry * (1.0 - est_liq_dist_pct / 100.0) if side == "LONG" else entry * (1.0 + est_liq_dist_pct / 100.0)
        stop_pct = (abs(entry - sl) / entry) * 100.0
        liq_buf_pct = round(est_liq_dist_pct - stop_pct, 2)
        liq_safe = liq_buf_pct >= max(stop_pct * 0.35, 1.2)

        return {
            "risk_usd": round(risk_usd, 2),
            "risk_pct_eff": round(eff_risk_pct, 2),
            "risk_mult": risk_mult,
            "conviction_tier": conv_tier,
            "conviction_badge": conv_badge,
            "total_qty": tot_qty,
            "e1_qty": e1_q,
            "e2_qty": e2_q,
            "notional_usd": notional,
            "margin_usd": round(notional / lev, 2),
            "leverage": lev,
            "est_liq_price": round(est_liq_px, p_prec),
            "liq_buffer_pct": liq_buf_pct,
            "liq_safe": liq_safe,
        }

    def _compute_portfolio_heat(self, active_sigs: List[Dict[str, Any]]) -> Dict[str, Any]:
        tracked_map = self.manual_state.get("tracked_signals") or {}
        risk_pct = float(self.manual_state.get("risk_pct", 1.0) or 1.0)
        max_heat = float(self.manual_state.get("max_heat_pct", 4.0) or 4.0)
        equity = float(self.manual_state.get("equity_usd", 1000.0) or 1000.0)

        tracked_open = [s for s in active_sigs if s["id"] in tracked_map]
        # TP1_LOCKED trades have SL at Breakeven or +1.4R Ratchet -> 0.0% downside risk!
        at_risk = [s for s in tracked_open if s["lifecycle"] in ("ARMED", "ENTER_NOW", "IN_TRADE")]
        long_risk_cnt = sum(1 for s in at_risk if s["side"] == "LONG")
        short_risk_cnt = sum(1 for s in at_risk if s["side"] == "SHORT")
        open_heat_pct = round(
            sum(float((s.get("sizing") or {}).get("risk_pct_eff", risk_pct)) for s in at_risk),
            2,
        )
        open_heat_usd = round(equity * (open_heat_pct / 100.0), 2)

        # v4.0 BTC-Beta-Weighted Net Portfolio Heat (captures hidden single-factor BTC tail risk on correlated alts!)
        def _btc_beta(sym_s: str) -> float:
            if sym_s == "BTCUSDT":
                return 1.0
            if sym_s in ("ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"):
                return 1.25
            return 1.55

        net_beta_heat_pct = round(
            sum(
                float((s.get("sizing") or {}).get("risk_pct_eff", risk_pct))
                * _btc_beta(str(s.get("symbol", "")))
                * (1.0 if s.get("side") == "LONG" else -1.0)
                for s in at_risk
            ),
            2,
        )

        warning = ""
        if open_heat_pct > max_heat:
            warning = f"⚠️ Portfolio Heat {open_heat_pct:.1f}% exceeds {max_heat:.1f}% cap — wait for TP1 BE lock before adding!"
        elif abs(net_beta_heat_pct) > max_heat * 1.25:
            dom_b = "LONG" if net_beta_heat_pct > 0 else "SHORT"
            warning = f"⚠️ Net BTC-Beta Heat {net_beta_heat_pct:+.1f}% ({dom_b}) — heavy correlated BTC tail risk!"
        elif max(long_risk_cnt, short_risk_cnt) >= 3:
            dom_s = "SHORT" if short_risk_cnt >= 3 else "LONG"
            warning = f"⚠️ {max(long_risk_cnt, short_risk_cnt)} correlated {dom_s} trades at risk — beware BTC beta snapback!"

        return {
            "equity_usd": equity,
            "risk_pct": risk_pct,
            "max_heat_pct": max_heat,
            "tracked_open_count": len(tracked_open),
            "at_risk_count": len(at_risk),
            "risk_free_locked_count": len(tracked_open) - len(at_risk),
            "open_heat_pct": open_heat_pct,
            "open_heat_usd": open_heat_usd,
            "net_beta_heat_pct": net_beta_heat_pct,
            "long_at_risk": long_risk_cnt,
            "short_at_risk": short_risk_cnt,
            "warning": warning,
            "has_webhook": bool(
                self.manual_state.get("discord_webhook_url")
                or (self.manual_state.get("telegram_bot_token") and self.manual_state.get("telegram_chat_id"))
            ),
            "discord_webhook_url": self.manual_state.get("discord_webhook_url", ""),
            "telegram_bot_token_set": bool(self.manual_state.get("telegram_bot_token")),
            "telegram_chat_id": self.manual_state.get("telegram_chat_id", ""),
            "recent_alerts": (self.manual_state.get("recent_alerts") or [])[:8],
        }

    @staticmethod
    def _compute_edge_attribution(resolved_pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _bucket_session(ms: int) -> str:
            if ms <= 0:
                return "Intraday"
            hr = ((ms // 1000) % 86400) / 3600.0
            if 7.0 <= hr < 10.5:
                return "🇬🇧 London Open"
            if 12.5 <= hr < 16.5:
                return "🇺🇸 NY Open"
            if 0.0 <= hr < 7.0:
                return "🇯🇵 Asia Range"
            return "🌐 Intraday / Close"

        def _agg(items: List[Dict[str, Any]], key_fn: Callable[[Dict[str, Any]], str]) -> List[Dict[str, Any]]:
            groups: Dict[str, List[float]] = {}
            for s in items:
                k = key_fn(s)
                r = float(s.get("realized_r_net") if s.get("realized_r_net") is not None else (s.get("realized_r") or 0.0))
                groups.setdefault(k, []).append(r)
            out = []
            for k, rs in groups.items():
                n = len(rs)
                w = sum(1 for x in rs if x > 0)
                out.append(
                    {
                        "label": k,
                        "trades": n,
                        "wins": w,
                        "losses": n - w,
                        "win_rate_pct": round((w / n) * 100.0, 1),
                        "net_r": round(sum(rs), 2),
                    }
                )
            out.sort(key=lambda d: (d["net_r"], d["win_rate_pct"]), reverse=True)
            return out

        return {
            "by_archetype": _agg(resolved_pool, lambda s: str(s.get("archetype", "Pullback")))[:6],
            "by_session": _agg(resolved_pool, lambda s: _bucket_session(int(s.get("filled_ms") or s.get("created_ms") or 0))),
            "by_timeframe": _agg(resolved_pool, lambda s: f"{s.get('timeframe', '15m')} {'Swing' if s.get('timeframe') == '15m' else 'Scalp'}"),
            "by_side": _agg(resolved_pool, lambda s: str(s.get("side", "LONG"))),
        }

    def get_dashboard_payload(self) -> Dict[str, Any]:
        all_sigs = list(self.signals.values())
        open_states = ("ENTER_NOW", "IN_TRADE", "TP1_LOCKED", "TP2_RUNNER", "ARMED")
        active = [s for s in all_sigs if s["lifecycle"] in open_states]
        resolved_trades = [
            s for s in all_sigs if s["lifecycle"] in ("TP2_WON", "TP1_BE_WIN", "STOPPED", "TIME_EXIT", "THESIS_ABORT")
        ]

        tracked_map = self.manual_state.get("tracked_signals") or {}
        for s in active:
            s["is_tracked"] = s["id"] in tracked_map
            s["sizing"] = self._compute_ticket_sizing(s)
        for s in resolved_trades[:30]:
            s["is_tracked"] = s["id"] in tracked_map

        # Rank active: Tracked first -> A+ > A > B -> IN_TRADE/ENTER_NOW -> win_prob_pct desc
        grade_rank = {"A+": 3, "A": 2, "B": 1, "C": 0}
        lc_rank = {"TP2_RUNNER": 5, "IN_TRADE": 4, "TP1_LOCKED": 4, "ENTER_NOW": 3, "ARMED": 2}
        active.sort(
            key=lambda s: (
                1 if s.get("is_tracked") else 0,
                grade_rank.get(s.get("grade", "C"), 0),
                lc_rank.get(s.get("lifecycle", ""), 0),
                float(s.get("win_prob_pct", 0.0)),
            ),
            reverse=True,
        )
        resolved_trades.sort(key=lambda s: int(s.get("resolved_ms") or s.get("updated_ms") or 0), reverse=True)

        # Separate clean post-v2.8 / v3.1+ resting-limit trades from poisoned v2.9/v3.0 saturation-era records
        v28_epoch_ms = 1_796_286_900_000  # 2026-12-03T08:35:00Z
        clean_resolved = [
            s
            for s in resolved_trades
            if (not self.persist)
            or (
                str(s.get("engine_version", "")) not in ("2.9", "3.0")
                and (
                    str(s.get("engine_version", "")) in (
                        "2.8", "3.1", "3.2", "3.3", "3.4", "3.5", "3.9",
                        "4.0", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8", "4.9",
                        "5.0", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7", "5.8", "5.9",
                    )
                    or int(s.get("created_ms") or 0) >= v28_epoch_ms
                )
            )
        ]
        kpi_pool = clean_resolved if clean_resolved else resolved_trades

        def _net_r(s: Dict[str, Any]) -> float:
            v = s.get("realized_r_net") if s.get("realized_r_net") is not None else s.get("realized_r")
            return float(v or 0.0)

        wins = sum(1 for s in kpi_pool if _net_r(s) > 0.0)
        total_res = len(kpi_pool)
        win_rate = round((wins / total_res) * 100.0, 1) if total_res > 0 else None
        cum_r = round(sum(_net_r(s) for s in kpi_pool), 2)
        unreal_r = round(
            sum(float(s.get("unrealized_r") or 0.0) for s in active if s["lifecycle"] in ("IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")),
            2,
        )

        return {
            "last_scan_ms": self.last_scan_ms,
            "scan_count": self.scan_count,
            "stats": {
                "active_signals": len(active),
                "a_plus_count": sum(1 for s in active if s.get("grade") == "A+"),
                "in_trade_count": sum(1 for s in active if s["lifecycle"] in ("IN_TRADE", "TP1_LOCKED", "TP2_RUNNER")),
                "resolved_count": total_res,
                "legacy_resolved_count": max(0, len(resolved_trades) - len(clean_resolved)),
                "verified_win_rate_pct": win_rate,
                "cumulative_realized_r": cum_r,
                "open_unrealized_r": unreal_r,
            },
            "ml_model": self.learner.get_status_payload(),
            "market_breadth": self.radar.compute_market_breadth(),
            "manual_portfolio": self._compute_portfolio_heat(active),
            "attribution": self._compute_edge_attribution(kpi_pool),
            "active_signals": active,
            "resolved_signals": (clean_resolved + [s for s in resolved_trades if s not in clean_resolved])[:30],
        }
