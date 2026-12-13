"""
Complete Institutional Binance Spot Trading Engine (backend/spot_engine.py)

Connects to public Binance Spot REST v3 (https://api.binance.com/api/v3):
1. Strict Tradable Spot USDT Pair Filter (excludes stablecoins, fiat, & leveraged UP/DOWN tokens)
2. Whole-Market Spot Opportunity Scanner + Spot-vs-Perp Whale Accumulation Divergence
3. Dual Timeframe (1H Execution + 4H Swing + Silent 1D Macro) Spot Structure & CVD Engine
4. 3-Tranche Whale DCA Accumulation Planner & 0.10% / 0.075% (BNB 25% Off) Spot Allocation Sizer
5. Persisted Demo / Paper Spot Portfolio & DCA Bag Tracker (data/spot_portfolio.json)
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp

from backend import config
from backend.analyzer import analyze_silent_macro, analyze_timeframe
from backend.binance_client import _decimal_places_from_step, parse_kline_row
from backend.market_radar import MarketRadar
from backend.scalp_engine import compute_cvd_from_klines, evaluate_orderbook_and_spread
from backend.signal_predictor import calibrate_setup_prediction, walk_forward_backtest

logger = logging.getLogger("perppulse.spot")

SPOT_REST_BASES = [
    "https://api.binance.com",
    "https://api1.binance.com",
]

SPOT_STANDARD_FEE_PCT = 0.10     # 0.100% standard Binance Spot fee
SPOT_BNB_FEE_PCT = 0.075         # 0.075% with BNB 25% Spot discount
SPOT_PORTFOLIO_FILE = config.DATA_DIR / "spot_portfolio.json"

EXCLUDED_STABLE_AND_FIAT_BASES: Set[str] = {
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE", "USD1", "USDT",
    "AEUR", "EUR", "EURI", "GBP", "TRY", "BRL", "ARS", "JPY", "AUD", "BIDR",
    "IDRT", "UAH", "PLN", "RON", "ZAR", "MXN", "COP", "CZK", "VAI", "XUSD",
}


def is_tradable_spot_usdt(sym_info: Dict[str, Any]) -> bool:
    """Allow active unleveraged Spot USDT pairs while blocking stablecoins & UP/DOWN tokens."""
    symbol = str(sym_info.get("symbol", "")).upper()
    base = str(sym_info.get("baseAsset", "")).upper()
    quote = str(sym_info.get("quoteAsset", "")).upper()
    status = str(sym_info.get("status", "")).upper()

    if not symbol or quote != "USDT" or status != "TRADING":
        return False
    if not sym_info.get("isSpotTradingAllowed", True):
        return False
    if base in EXCLUDED_STABLE_AND_FIAT_BASES:
        return False
    if any(base.endswith(suf) for suf in ("UP", "DOWN", "BULL", "BEAR")):
        return False
    return True


def calculate_spot_allocation(
    portfolio_usdt: float,
    allocation_pct: float,
    entry_price: float,
    stop_loss: float,
    tp1: float,
    tp2: float,
    bnb_discount: bool = True,
    step_size: float = 0.0001,
) -> Dict[str, Any]:
    """
    1x Unleveraged Spot Allocation & Risk Calculator:
    - Zero liquidation risk, zero funding drag.
    - Computes exact coin qty, entry/exit Spot fees (0.10% or 0.075% BNB),
      dollar risk if structural invalidation stop is honored, and net profit at TP1/TP2.
    """
    if portfolio_usdt <= 0 or entry_price <= 0:
        return {"valid": False, "error": "Portfolio balance and entry price must be > 0."}

    alloc_pct = max(1.0, min(100.0, float(allocation_pct)))
    capital_usdt = portfolio_usdt * (alloc_pct / 100.0)
    fee_pct = SPOT_BNB_FEE_PCT if bnb_discount else SPOT_STANDARD_FEE_PCT

    raw_qty = capital_usdt / (entry_price * (1.0 + fee_pct / 100.0))
    qty = math.floor((raw_qty + 1e-12) / step_size) * step_size if step_size > 0 else raw_qty
    cost_usdt = qty * entry_price
    entry_fee_usd = cost_usdt * (fee_pct / 100.0)
    total_spend_usdt = cost_usdt + entry_fee_usd

    stop_px = float(stop_loss) if stop_loss > 0 else entry_price * 0.94
    if stop_px >= entry_price:
        return {"valid": False, "error": "Spot stop-loss must be below entry price."}
    stop_exit_fee = (qty * stop_px) * (fee_pct / 100.0)
    downside_usd = max(0.0, (entry_price - stop_px) * qty + entry_fee_usd + stop_exit_fee)
    portfolio_risk_pct = (downside_usd / portfolio_usdt) * 100.0

    def _net_gain(tp_px: float) -> float:
        if tp_px <= 0:
            return 0.0
        gross = (tp_px - entry_price) * qty
        exit_fee = (qty * tp_px) * (fee_pct / 100.0)
        return round(gross - entry_fee_usd - exit_fee, 2)

    net_tp1 = _net_gain(tp1)
    net_tp2 = _net_gain(tp2)
    blended_net_usd = round(0.5 * net_tp1 + 0.5 * net_tp2, 2)
    net_rr = round(net_tp2 / max(downside_usd, 1e-9), 2) if downside_usd > 0 else 0.0
    tp2_exit_fee = (qty * (tp2 if tp2 > 0 else entry_price)) * (fee_pct / 100.0)

    return {
        "valid": qty > 0,
        "allocation_pct": round(alloc_pct, 1),
        "capital_deployed_usdt": round(total_spend_usdt, 2),
        "qty_coins": round(qty, 8),
        "fee_rate_pct": fee_pct,
        "round_trip_fees_usd": round(entry_fee_usd + tp2_exit_fee, 2),
        "downside_if_stopped_usd": round(downside_usd, 2),
        "portfolio_risk_pct": round(portfolio_risk_pct, 2),
        "liquidation_price": None,  # 1x Spot ownership — never liquidated
        "net_profit_tp1_usd": net_tp1,
        "net_profit_tp2_usd": net_tp2,
        "blended_50_50_profit_usd": blended_net_usd,
        "net_rr": net_rr,
    }


def classify_spot_opportunity(
    ticker: Dict[str, Any],
    perp_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classify a Spot USDT pair into an institutional Spot trading phase and score (0-99),
    fusing 24h range geometry, VWAP relationship, volume, and Spot-vs-Perp whale divergence.
    """
    px = float(ticker.get("lastPrice", 0.0) or 0.0)
    hi = float(ticker.get("highPrice", 0.0) or 0.0)
    lo = float(ticker.get("lowPrice", 0.0) or 0.0)
    vwap = float(ticker.get("weightedAvgPrice", 0.0) or 0.0)
    chg24 = float(ticker.get("priceChangePercent", 0.0) or 0.0)
    vol24 = float(ticker.get("quoteVolume", 0.0) or 0.0)

    pos_pct = ((px - lo) / (hi - lo) * 100.0) if (px > 0 and hi > lo > 0) else 50.0
    off_hi = ((px - hi) / hi * 100.0) if (px > 0 and hi > 0) else 0.0
    off_lo = ((px - lo) / lo * 100.0) if (px > 0 and lo > 0) else 0.0
    vwap_diff_pct = ((px - vwap) / vwap * 100.0) if (px > 0 and vwap > 0) else 0.0

    # Cross-check against Perpetual Futures positioning if available
    p_st = perp_state or {}
    perp_px = float(p_st.get("mark_price") or p_st.get("last_price") or 0.0)
    funding = float(p_st.get("funding_rate_pct", 0.0) or 0.0)
    has_perp = perp_px > 0
    spot_prem_bps = round(((px - perp_px) / perp_px) * 10_000.0, 1) if (px > 0 and perp_px > 0) else 0.0

    if has_perp and (spot_prem_bps >= 4.0 or (funding <= -0.015 and chg24 >= -2.0)):
        flow_tag = "🐋 WHALE SPOT ACCUMULATION"
        flow_bonus = 10
    elif has_perp and funding >= 0.035:
        flow_tag = "⚠️ PERP FROTH (WAIT DIP)"
        flow_bonus = -8
    elif has_perp:
        flow_tag = "⚖️ SPOT-PERP BALANCED"
        flow_bonus = 2
    else:
        flow_tag = "💎 PURE SPOT PAIR"
        flow_bonus = 3

    vol_score = min(12, int(math.log10(max(vol24, 1_000_000.0) / 1_000_000.0) * 5.0))

    # 1. Extended / Take-Profit Zone (protect Spot buyers from FOMO chasing tops!)
    if chg24 >= 22.0 or (chg24 >= 12.0 and off_hi <= -4.5):
        score = min(94, 65 + int(min(20.0, chg24 * 0.5)) + max(0, -flow_bonus))
        return {
            "phase": "TAKE_PROFIT_ZONE",
            "badge": "💰 EXTENDED • TAKE PROFIT",
            "action": "TRIM / WAIT DIP",
            "score": score,
            "flow_tag": flow_tag,
            "spot_prem_bps": spot_prem_bps,
            "funding_rate_pct": funding if has_perp else None,
            "pos_24h_pct": round(pos_pct, 1),
            "off_high_pct": round(off_hi, 2),
            "off_low_pct": round(off_lo, 2),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "reason": f"+{chg24:.1f}% 24h rally ({off_hi:.1f}% off high) — lock partial Spot gains; re-bid VWAP/support",
        }

    # 2. Spot Breakout Ignition (strong upper-range expansion backed by Spot volume)
    if 3.5 <= chg24 < 22.0 and pos_pct >= 74.0 and off_hi >= -2.8 and funding < 0.035:
        score = min(96, 66 + vol_score + flow_bonus + int(min(10.0, chg24 * 0.6)))
        return {
            "phase": "SPOT_BREAKOUT",
            "badge": "🚀 SPOT BREAKOUT BUY",
            "action": "BUY BREAKOUT / RETEST",
            "score": score,
            "flow_tag": flow_tag,
            "spot_prem_bps": spot_prem_bps,
            "funding_rate_pct": funding if has_perp else None,
            "pos_24h_pct": round(pos_pct, 1),
            "off_high_pct": round(off_hi, 2),
            "off_low_pct": round(off_lo, 2),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "reason": f"Holding {pos_pct:.0f}% of 24h range (+{chg24:.1f}%) above Spot VWAP • {flow_tag}",
        }

    # 3. Whale Accumulation Dip Buy (healthy pullback / bounce off 24h low in liquid asset)
    if (-15.0 <= chg24 <= 1.5 and 12.0 <= pos_pct <= 48.0 and off_lo >= 1.2) or (funding <= -0.02 and off_lo >= 1.8):
        score = min(95, 64 + vol_score + max(0, flow_bonus) + (8 if funding <= -0.02 else 3))
        return {
            "phase": "ACCUMULATION_DIP_BUY",
            "badge": "💎 WHALE DIP ACCUMULATION",
            "action": "DCA / BUY ZONE",
            "score": score,
            "flow_tag": flow_tag,
            "spot_prem_bps": spot_prem_bps,
            "funding_rate_pct": funding if has_perp else None,
            "pos_24h_pct": round(pos_pct, 1),
            "off_high_pct": round(off_hi, 2),
            "off_low_pct": round(off_lo, 2),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "reason": f"Discounted ({chg24:+.1f}% 24h) + bouncing +{off_lo:.1f}% off 24h low • ideal 3-tranche DCA",
        }

    # 4. Trend Pullback to Spot VWAP
    if 1.0 <= chg24 <= 14.0 and abs(vwap_diff_pct) <= 1.8 and pos_pct >= 42.0:
        score = min(92, 62 + vol_score + max(0, flow_bonus))
        return {
            "phase": "TREND_PULLBACK",
            "badge": "📈 TREND VWAP RETEST",
            "action": "SWING BUY",
            "score": score,
            "flow_tag": flow_tag,
            "spot_prem_bps": spot_prem_bps,
            "funding_rate_pct": funding if has_perp else None,
            "pos_24h_pct": round(pos_pct, 1),
            "off_high_pct": round(off_hi, 2),
            "off_low_pct": round(off_lo, 2),
            "vwap_diff_pct": round(vwap_diff_pct, 2),
            "reason": f"Constructive +{chg24:.1f}% trend retesting 24h Spot VWAP ({vwap_diff_pct:+.2f}%)",
        }

    return {
        "phase": "RANGE_WATCH",
        "badge": "⚖️ SPOT CONSOLIDATION",
        "action": "WAIT DEMAND ZONE",
        "score": max(35, 48 + vol_score),
        "flow_tag": flow_tag,
        "spot_prem_bps": spot_prem_bps,
        "funding_rate_pct": funding if has_perp else None,
        "pos_24h_pct": round(pos_pct, 1),
        "off_high_pct": round(off_hi, 2),
        "off_low_pct": round(off_lo, 2),
        "vwap_diff_pct": round(vwap_diff_pct, 2),
        "reason": f"Consolidating ({chg24:+.1f}% 24h, {pos_pct:.0f}% range); bid lower support shelf",
    }


def build_spot_dca_plan(
    symbol: str,
    tf_1h: Dict[str, Any],
    tf_4h: Dict[str, Any],
    macro: Dict[str, Any],
    cvd_meta: Dict[str, Any],
    ob_metrics: Dict[str, Any],
    spot_intel: Dict[str, Any],
    tick_size: float = 0.01,
) -> Dict[str, Any]:
    """
    Build a deterministic Long-Only Spot Accumulation & Swing Plan:
    - 3-Tranche DCA Buy Ladder (40% / 35% / 25%) + Weighted Avg Entry
    - Structural Capital-Preservation Stop-Loss (below SSL / 4H Floor)
    - 3-Stage Take-Profit Targets (TP1 40%, TP2 40%, TP3 20% Moonbag)
    - Walk-Forward Spot Backtest Win Probability & Grade
    """
    s1h = tf_1h.get("summary", {})
    s4h = tf_4h.get("summary", {})
    st1h = tf_1h.get("structure", {})
    price = float(s1h.get("last_close", 0.0) or 0.0)
    atr1h = float(s1h.get("atr14", price * 0.012) or price * 0.012)

    def _rt(v: float) -> float:
        if tick_size <= 0 or price <= 0:
            return round(v, 6)
        prec = max(0, int(round(-math.log10(tick_size)))) if tick_size < 1 else 0
        return round(round(v / tick_size) * tick_size, prec + 1)

    # Compute Spot Confluence Score (0-100)
    score = 42
    notes: List[str] = []

    if macro.get("bias_1d") == "BULLISH":
        score += 15
        notes.append("1D Macro Trend BULLISH (Spot tailwind)")
    elif macro.get("bias_1d") == "BEARISH":
        score -= 8
        notes.append("1D Macro Counter-Trend (use staggered DCA)")

    if macro.get("trend_4h") == "UPTREND" or s4h.get("trend") == "UPTREND":
        score += 12
        notes.append("4H Market Structure Higher-Highs / Higher-Lows")

    vwap1h = s1h.get("vwap")
    if vwap1h and price >= vwap1h:
        score += 7
        notes.append("Trading above Session Spot VWAP")

    if cvd_meta.get("divergence") == "BULL_ABSORPTION" or float(cvd_meta.get("cvd_now", 0.0)) > 0:
        score += 9
        notes.append("Positive Spot Taker Buy CVD (real spot accumulation)")

    obi = float(ob_metrics.get("obi", 0.0) or 0.0)
    if obi >= 0.15:
        score += 8
        notes.append(f"Spot Order Book Bid Wall ({ob_metrics.get('bid_share_pct', 50):.0f}% Bids)")

    if "WHALE SPOT ACCUMULATION" in str(spot_intel.get("flow_tag", "")):
        score += 10
        notes.append(spot_intel["flow_tag"])
    elif "PERP FROTH" in str(spot_intel.get("flow_tag", "")):
        score -= 10
        notes.append("Perp funding frothy — avoid market chasing; use DCA bids")

    sweeps1h = st1h.get("sweeps", [])
    if sweeps1h and sweeps1h[-1].get("direction") == "LONG":
        score += 9
        notes.append(f"1H {sweeps1h[-1]['label']} reclaimed")

    score = int(max(15, min(98, score)))

    # Anchor 3-Tranche DCA Ladder to Bull FVGs / 1H Support / 4H Floor
    fvgs_bull = [f for f in st1h.get("fvgs", []) if f["direction"] == "BULL" and f["top"] <= price * 1.003]
    sup_zones = sorted([z for z in st1h.get("sr_zones", []) if z["mid"] <= price], key=lambda z: abs(price - z["mid"]))
    floor_4h = macro.get("nearest_floor")
    ceil_4h = macro.get("nearest_ceiling")

    if fvgs_bull:
        t1 = min(price, fvgs_bull[-1]["top"])
        t2 = fvgs_bull[-1]["bottom"]
    elif sup_zones:
        t1 = min(price * 0.998, sup_zones[0]["top"])
        t2 = sup_zones[0]["bottom"]
    else:
        t1 = price - 0.25 * atr1h
        t2 = price - 0.75 * atr1h

    t1 = min(price, max(t1, price - 1.2 * atr1h))
    t2 = min(t1 - 0.25 * atr1h, max(t2, price - 2.0 * atr1h))
    t3 = max(floor_4h["bottom"] if (floor_4h and floor_4h["bottom"] > price - 2.8 * atr1h) else (t2 - 0.55 * atr1h), price * 0.88)
    t3 = min(t3, t2 - 0.20 * atr1h)

    avg_entry = 0.40 * t1 + 0.35 * t2 + 0.25 * t3

    # Protect structural stop below SSL Long Stops / Tranche 3
    liq_map = st1h.get("liquidity_map", {})
    ssl_pools = liq_map.get("long_liq_pools", [])
    raw_sl = t3 - 0.50 * atr1h
    sl_guard = "Below DCA Tranche 3 & 1H Structural Low"
    for lp in ssl_pools:
        if (raw_sl - 0.35 * atr1h) <= lp["band_low"] <= t2:
            raw_sl = min(raw_sl, lp["band_low"] - 0.15 * atr1h)
            sl_guard = f"Protected below Spot DemandLow ({_rt(lp['price'])})"
            break
    stop_loss = max(tick_size, min(t3 - 0.15 * atr1h, max(raw_sl, avg_entry * 0.91)))
    risk = max(avg_entry - stop_loss, tick_size)

    bsl_pools = liq_map.get("short_liq_pools", [])
    tp1 = avg_entry + 1.55 * risk
    tp2 = avg_entry + 2.65 * risk
    tp3 = avg_entry + 4.00 * risk

    if bsl_pools:
        c1 = [p["price"] for p in bsl_pools if (avg_entry + 1.2 * risk) <= p["price"] <= (avg_entry + 2.1 * risk)]
        if c1:
            tp1 = c1[0]
        c2 = [p["price"] for p in bsl_pools if (avg_entry + 2.1 * risk) < p["price"] <= (avg_entry + 3.6 * risk)]
        if c2:
            tp2 = c2[0]
    if ceil_4h and ceil_4h["bottom"] >= avg_entry + 2.0 * risk:
        tp2 = min(tp2, ceil_4h["bottom"]) if ceil_4h["bottom"] <= avg_entry + 3.4 * risk else tp2
        tp3 = max(tp2 + 0.9 * risk, ceil_4h["top"])

    rr_tp2 = round((tp2 - avg_entry) / risk, 2)
    wf = walk_forward_backtest(tf_1h.get("candles", []), side="LONG", horizon_bars=24)
    dist_atr = abs(price - t1) / max(atr1h, 1e-12)
    pred = calibrate_setup_prediction(
        confluence_score=score,
        counter_score=max(20, 95 - score),
        rr_ratio=rr_tp2,
        entry_distance_atr=dist_atr,
        atr_pct=float(s1h.get("atr_pct", 1.2) or 1.2),
        rvol=float(s1h.get("effective_rvol", 1.0) or 1.0),
        wf_stats=wf,
        trap_codes=[],
        side="LONG",
        funding_rate_pct=float(spot_intel.get("funding_rate_pct") or 0.0),
        liquidity_bonus_logit=0.14 if "WHALE SPOT" in str(spot_intel.get("flow_tag", "")) else 0.0,
    )

    if spot_intel.get("phase") == "TAKE_PROFIT_ZONE":
        verdict = "TAKE PROFIT / WAIT DIP"
    elif score >= 68 and rr_tp2 >= 2.0:
        verdict = "STRONG SPOT BUY / DCA" if dist_atr <= 0.45 else "STAGE DCA BIDS"
    elif score >= 54:
        verdict = "ACCUMULATE ON DIPS"
    else:
        verdict = "WAIT LOWER SUPPORT"

    return {
        "symbol": symbol,
        "verdict": verdict,
        "confluence_score": score,
        "grade": pred["grade"],
        "win_prob_pct": pred["win_prob_pct"],
        "expected_r": pred["expected_r"],
        "walk_forward": wf,
        "rationale": notes[:5] if notes else ["Spot market consolidating; use patient limit DCA bids"],
        "tranches": [
            {"label": "Tranche 1 (40% • Initial Bid)", "weight_pct": 40, "price": _rt(t1)},
            {"label": "Tranche 2 (35% • Value Zone)", "weight_pct": 35, "price": _rt(t2)},
            {"label": "Tranche 3 (25% • Deep Wick)", "weight_pct": 25, "price": _rt(t3)},
        ],
        "avg_entry": _rt(avg_entry),
        "stop_loss": _rt(stop_loss),
        "sl_guard": sl_guard,
        "tp1": _rt(tp1),
        "tp2": _rt(tp2),
        "tp3": _rt(tp3),
        "rr_ratio": rr_tp2,
        "management": {
            "dca_rule": f"40% @ {_rt(t1)} • 35% @ {_rt(t2)} • 25% @ {_rt(t3)} (Avg {_rt(avg_entry)})",
            "exit_rule": f"Sell 40% @ {_rt(tp1)} (lock cost basis) • 40% @ {_rt(tp2)} • Hold 20% moonbag → {_rt(tp3)}",
            "protection": f"1x Spot (Zero Liquidation) • Hard Trend Stop if 4H closes < {_rt(stop_loss)}",
        },
    }


class BinanceSpotEngine:
    """Async Binance Spot Market Scanner, Chart Snapshot Builder & Paper Spot Portfolio."""

    def __init__(self, radar: MarketRadar) -> None:
        self.radar = radar
        self._session: Optional[aiohttp.ClientSession] = None
        self._sem = asyncio.Semaphore(5)

        self.spot_meta: Dict[str, Dict[str, Any]] = {}
        self._meta_ts: float = 0.0
        self._tickers_cache: Tuple[float, Dict[str, Dict[str, Any]]] = (0.0, {})

        # Paper Spot Wallet & Bag Holdings
        self.cash_usdt: float = 1000.0
        self.starting_cash_usdt: float = 1000.0
        self.holdings: Dict[str, Dict[str, Any]] = {}
        self.closed_trades: List[Dict[str, Any]] = []
        self._portfolio_lock = asyncio.Lock()
        self._load_portfolio()

    async def ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15, connect=8))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _spot_get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        session = await self.ensure_session()
        last_err: Optional[Exception] = None
        async with self._sem:
            for base in SPOT_REST_BASES:
                try:
                    async with session.get(f"{base}{path}", params=params) as resp:
                        if resp.status == 200:
                            return await resp.json()
                        txt = await resp.text()
                        last_err = RuntimeError(f"Spot HTTP {resp.status}: {txt[:160]}")
                except Exception as exc:
                    last_err = exc
        raise last_err or RuntimeError("Spot REST request failed")

    async def get_spot_exchange_info(self) -> Dict[str, Dict[str, Any]]:
        now = time.time()
        if self.spot_meta and (now - self._meta_ts) < 6 * 3600:
            return self.spot_meta
        data = await self._spot_get("/api/v3/exchangeInfo", params={"permissions": "SPOT"})
        parsed: Dict[str, Dict[str, Any]] = {}
        for s in data.get("symbols", []):
            if not is_tradable_spot_usdt(s):
                continue
            sym = s["symbol"].upper()
            tick_size = 0.01
            price_prec = 4
            step_size = 0.0001
            qty_prec = 4
            min_notional = 5.0
            for f in s.get("filters", []):
                ft = f.get("filterType")
                if ft == "PRICE_FILTER":
                    price_prec, tick_size = _decimal_places_from_step(f.get("tickSize", "0.01"))
                elif ft == "LOT_SIZE":
                    qty_prec, step_size = _decimal_places_from_step(f.get("stepSize", "0.0001"))
                elif ft in ("NOTIONAL", "MIN_NOTIONAL"):
                    min_notional = float(f.get("minNotional", 5.0) or 5.0)
            parsed[sym] = {
                "symbol": sym,
                "baseAsset": s["baseAsset"],
                "quoteAsset": "USDT",
                "pricePrecision": price_prec,
                "quantityPrecision": qty_prec,
                "tickSize": tick_size,
                "stepSize": step_size,
                "minNotional": min_notional,
            }
        self.spot_meta = parsed
        self._meta_ts = now
        logger.info("Loaded %d active Binance Spot USDT pairs", len(parsed))
        return parsed

    async def get_all_spot_tickers_cached(self) -> Dict[str, Dict[str, Any]]:
        now = time.time()
        if self._tickers_cache[1] and (now - self._tickers_cache[0]) < 10.0:
            return self._tickers_cache[1]
        meta = await self.get_spot_exchange_info()
        raw = await self._spot_get("/api/v3/ticker/24hr")
        by_sym: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw, list):
            for it in raw:
                sym = str(it.get("symbol", "")).upper()
                if sym in meta:
                    by_sym[sym] = it
        self._tickers_cache = (now, by_sym)
        return by_sym

    async def get_spot_klines(self, symbol: str, interval: str, limit: int = 180) -> List[Dict[str, Any]]:
        raw = await self._spot_get(
            "/api/v3/klines",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )
        return [parse_kline_row(r) for r in raw]

    async def get_spot_orderbook(self, symbol: str, limit: int = 20) -> Dict[str, Any]:
        raw = await self._spot_get("/api/v3/depth", params={"symbol": symbol.upper(), "limit": limit})
        bids = [(float(p), float(q)) for p, q in raw.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in raw.get("asks", [])]
        return {
            "best_bid": bids[0][0] if bids else 0.0,
            "best_ask": asks[0][0] if asks else 0.0,
            "bids": bids,
            "asks": asks,
        }

    async def get_spot_market_overview(self, min_vol_usdt: float = 5_000_000.0) -> Dict[str, Any]:
        meta = await self.get_spot_exchange_info()
        tickers = await self.get_all_spot_tickers_cached()

        rows: List[Dict[str, Any]] = []
        for sym, t in tickers.items():
            vol = float(t.get("quoteVolume", 0.0) or 0.0)
            if vol < min_vol_usdt:
                continue
            m = meta.get(sym, {})
            perp_st = self.radar.market_state.get(sym)
            intel = classify_spot_opportunity(t, perp_st)
            rows.append(
                {
                    "symbol": sym,
                    "base": m.get("baseAsset", sym.replace("USDT", "")),
                    "price_precision": m.get("pricePrecision", 4),
                    "last_price": float(t.get("lastPrice", 0.0) or 0.0),
                    "change_24h_pct": round(float(t.get("priceChangePercent", 0.0) or 0.0), 2),
                    "high_24h": float(t.get("highPrice", 0.0) or 0.0),
                    "low_24h": float(t.get("lowPrice", 0.0) or 0.0),
                    "vwap_24h": float(t.get("weightedAvgPrice", 0.0) or 0.0),
                    "quote_volume_24h": round(vol, 0),
                    "intel": intel,
                }
            )

        rows.sort(key=lambda r: (r["intel"]["phase"] != "RANGE_WATCH", r["intel"]["score"], r["quote_volume_24h"]), reverse=True)

        dip_buys = [r for r in rows if r["intel"]["phase"] == "ACCUMULATION_DIP_BUY"]
        breakouts = [r for r in rows if r["intel"]["phase"] == "SPOT_BREAKOUT"]
        pullbacks = [r for r in rows if r["intel"]["phase"] == "TREND_PULLBACK"]
        take_profits = [r for r in rows if r["intel"]["phase"] == "TAKE_PROFIT_ZONE"]
        whale_spot = [r for r in rows if "WHALE SPOT" in r["intel"]["flow_tag"]]

        return {
            "timestamp_ms": int(time.time() * 1000),
            "min_volume_usdt": min_vol_usdt,
            "summary": {
                "total_spot_pairs": len(meta),
                "liquid_pairs": len(rows),
                "dip_buy_count": len(dip_buys),
                "breakout_count": len(breakouts),
                "pullback_count": len(pullbacks),
                "whale_accum_count": len(whale_spot),
                "take_profit_count": len(take_profits),
            },
            "rows": rows[:90],
            "portfolio": self._build_portfolio_payload(tickers),
        }

    async def build_spot_symbol_snapshot(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.upper()
        if not sym.endswith("USDT"):
            sym += "USDT"
        meta_map = await self.get_spot_exchange_info()
        if sym not in meta_map:
            raise ValueError(f"Unsupported Binance Spot USDT pair: {sym}")

        meta = meta_map[sym]
        tickers_task = self.get_all_spot_tickers_cached()
        k1h_task = self.get_spot_klines(sym, "1h", limit=200)
        k4h_task = self.get_spot_klines(sym, "4h", limit=160)
        k1d_task = self.get_spot_klines(sym, "1d", limit=120)
        ob_task = self.get_spot_orderbook(sym, limit=20)

        tickers, k1h, k4h, k1d, ob_raw = await asyncio.gather(
            tickers_task, k1h_task, k4h_task, k1d_task, ob_task
        )
        t24 = tickers.get(sym, {})
        px = float(t24.get("lastPrice") or (k1h[-1]["close"] if k1h else 0.0))

        tf_1h = analyze_timeframe(k1h, "1h")
        tf_4h = analyze_timeframe(k4h, "4h")
        macro = analyze_silent_macro(k4h, k1d, px)
        cvd_series, cvd_meta = compute_cvd_from_klines(k1h)
        ob_metrics = evaluate_orderbook_and_spread(
            ob_raw["best_bid"], ob_raw["best_ask"], ob_raw["bids"], ob_raw["asks"]
        )
        perp_st = self.radar.market_state.get(sym)
        spot_intel = classify_spot_opportunity(t24, perp_st)
        plan = build_spot_dca_plan(
            symbol=sym,
            tf_1h=tf_1h,
            tf_4h=tf_4h,
            macro=macro,
            cvd_meta=cvd_meta,
            ob_metrics=ob_metrics,
            spot_intel=spot_intel,
            tick_size=float(meta.get("tickSize", 0.01)),
        )

        return {
            "symbol": sym,
            "timestamp_ms": int(time.time() * 1000),
            "meta": meta,
            "ticker": {
                "last_price": px,
                "change_24h_pct": round(float(t24.get("priceChangePercent", 0.0) or 0.0), 2),
                "high_24h": float(t24.get("highPrice", 0.0) or 0.0),
                "low_24h": float(t24.get("lowPrice", 0.0) or 0.0),
                "vwap_24h": float(t24.get("weightedAvgPrice", 0.0) or 0.0),
                "quote_volume_24h": float(t24.get("quoteVolume", 0.0) or 0.0),
                "best_bid": ob_metrics["best_bid"],
                "best_ask": ob_metrics["best_ask"],
                "spread_pct": ob_metrics["spread_pct"],
            },
            "spot_intel": spot_intel,
            "macro": macro,
            "orderbook": ob_metrics,
            "cvd": {"series": cvd_series, "meta": cvd_meta},
            "tf_1h": tf_1h,
            "tf_4h": tf_4h,
            "plan": plan,
            "portfolio": self._build_portfolio_payload(tickers),
        }

    # ------------------------------------------------------------------
    # Persisted Demo / Paper Spot Bag & DCA Portfolio
    # ------------------------------------------------------------------
    def _load_portfolio(self) -> None:
        try:
            if SPOT_PORTFOLIO_FILE.exists():
                raw = json.loads(SPOT_PORTFOLIO_FILE.read_text(encoding="utf-8"))
                self.cash_usdt = float(raw.get("cash_usdt", 1000.0))
                self.starting_cash_usdt = float(raw.get("starting_cash_usdt", 1000.0))
                self.holdings = dict(raw.get("holdings", {}))
                self.closed_trades = list(raw.get("closed_trades", []))[:50]
        except Exception as exc:
            logger.debug("Could not load spot_portfolio.json: %s", exc)

    def _save_portfolio(self) -> None:
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            tmp_file = SPOT_PORTFOLIO_FILE.with_suffix(".json.tmp")
            tmp_file.write_text(
                json.dumps(
                    {
                        "cash_usdt": round(self.cash_usdt, 4),
                        "starting_cash_usdt": round(self.starting_cash_usdt, 2),
                        "holdings": self.holdings,
                        "closed_trades": self.closed_trades[:50],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_file.replace(SPOT_PORTFOLIO_FILE)
        except Exception as exc:
            logger.debug("Could not save spot_portfolio.json: %s", exc)

    def _build_portfolio_payload(self, tickers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        bags: List[Dict[str, Any]] = []
        holdings_val = 0.0
        for sym, pos in list(self.holdings.items()):
            qty = float(pos.get("qty", 0.0))
            if qty <= 0:
                continue
            avg_px = float(pos.get("avg_entry", 0.0))
            live_px = float((tickers.get(sym) or {}).get("lastPrice") or pos.get("last_price") or avg_px)
            pos["last_price"] = live_px
            mkt_val = qty * live_px
            cost_val = qty * avg_px
            pnl_usd = mkt_val - cost_val
            pnl_pct = ((live_px - avg_px) / max(avg_px, 1e-12)) * 100.0
            holdings_val += mkt_val
            bags.append(
                {
                    **pos,
                    "market_value_usdt": round(mkt_val, 2),
                    "unrealized_pnl_usd": round(pnl_usd, 2),
                    "unrealized_pnl_pct": round(pnl_pct, 2),
                }
            )
        total_eq = self.cash_usdt + holdings_val
        net_pnl = total_eq - self.starting_cash_usdt
        return {
            "cash_usdt": round(self.cash_usdt, 2),
            "holdings_value_usdt": round(holdings_val, 2),
            "total_equity_usdt": round(total_eq, 2),
            "starting_cash_usdt": round(self.starting_cash_usdt, 2),
            "total_pnl_usd": round(net_pnl, 2),
            "total_pnl_pct": round((net_pnl / max(self.starting_cash_usdt, 1.0)) * 100.0, 2),
            "bags": bags,
            "closed_trades": self.closed_trades[:25],
        }

    async def buy_spot_paper(
        self,
        symbol: str,
        usdt_amount: float,
        bnb_discount: bool = True,
        tp1: float = 0.0,
        tp2: float = 0.0,
        stop_loss: float = 0.0,
    ) -> Dict[str, Any]:
        sym = symbol.upper()
        meta_map = await self.get_spot_exchange_info()
        if sym not in meta_map:
            raise ValueError(f"Unsupported Spot pair: {sym}")
        spend = float(usdt_amount)
        if spend < 5.0:
            raise ValueError("Minimum Spot order size is $5.00 USDT.")

        async with self._portfolio_lock:
            if spend > self.cash_usdt:
                raise ValueError(f"Insufficient Spot USDT cash (${self.cash_usdt:.2f} available).")

            ob = await self.get_spot_orderbook(sym, limit=5)
            tickers = await self.get_all_spot_tickers_cached()
            fill_px = float(ob["best_ask"] or (tickers.get(sym) or {}).get("lastPrice") or 0.0)
            if fill_px <= 0:
                raise ValueError("Could not fetch live Spot ask price.")

            fee_pct = SPOT_BNB_FEE_PCT if bnb_discount else SPOT_STANDARD_FEE_PCT
            fee_usd = spend * (fee_pct / 100.0)
            net_usdt = spend - fee_usd
            qty_bought = net_usdt / fill_px

            self.cash_usdt -= spend
            cur = self.holdings.get(sym)
            if cur and float(cur.get("qty", 0.0)) > 0:
                old_qty = float(cur["qty"])
                old_cost = old_qty * float(cur["avg_entry"])
                new_qty = old_qty + qty_bought
                new_avg = (old_cost + spend) / new_qty
                cur["qty"] = new_qty
                cur["avg_entry"] = new_avg
                cur["dca_count"] = int(cur.get("dca_count", 1)) + 1
                if tp1 > 0:
                    cur["tp1"] = tp1
                if tp2 > 0:
                    cur["tp2"] = tp2
                if stop_loss > 0:
                    cur["stop_loss"] = stop_loss
            else:
                self.holdings[sym] = {
                    "symbol": sym,
                    "qty": qty_bought,
                    "avg_entry": spend / qty_bought,
                    "last_price": fill_px,
                    "tp1": tp1,
                    "tp2": tp2,
                    "stop_loss": stop_loss,
                    "dca_count": 1,
                    "price_precision": meta_map[sym].get("pricePrecision", 4),
                    "opened_ms": int(time.time() * 1000),
                }
            self._save_portfolio()
            return self._build_portfolio_payload(tickers)

    async def sell_spot_paper(
        self,
        symbol: str,
        sell_pct: float = 100.0,
        bnb_discount: bool = True,
    ) -> Dict[str, Any]:
        sym = symbol.upper()
        async with self._portfolio_lock:
            pos = self.holdings.get(sym)
            if not pos or float(pos.get("qty", 0.0)) <= 0:
                raise ValueError(f"No active Spot holding for {sym}.")

            pct = max(10.0, min(100.0, float(sell_pct)))
            ob = await self.get_spot_orderbook(sym, limit=5)
            tickers = await self.get_all_spot_tickers_cached()
            exit_px = float(ob["best_bid"] or (tickers.get(sym) or {}).get("lastPrice") or pos["avg_entry"])

            total_qty = float(pos["qty"])
            sell_qty = total_qty * (pct / 100.0)
            rem_qty = total_qty - sell_qty
            # Liquidate residual dust (<$1) into proceeds instead of destroying portfolio equity!
            if pct >= 99.9 or rem_qty * exit_px < 1.0:
                sell_qty = total_qty
                rem_qty = 0.0
                pct = 100.0

            gross_usdt = sell_qty * exit_px
            fee_pct = SPOT_BNB_FEE_PCT if bnb_discount else SPOT_STANDARD_FEE_PCT
            fee_usd = gross_usdt * (fee_pct / 100.0)
            net_proceeds = gross_usdt - fee_usd

            cost_basis = sell_qty * float(pos["avg_entry"])
            realized_pnl = net_proceeds - cost_basis
            self.cash_usdt += net_proceeds

            if rem_qty <= 0.0:
                self.holdings.pop(sym, None)
            else:
                pos["qty"] = rem_qty

            self.closed_trades.insert(
                0,
                {
                    "symbol": sym,
                    "sold_pct": round(pct, 0),
                    "avg_entry": round(float(pos["avg_entry"]), 6),
                    "exit_price": round(exit_px, 6),
                    "proceeds_usdt": round(net_proceeds, 2),
                    "realized_pnl_usd": round(realized_pnl, 2),
                    "closed_ms": int(time.time() * 1000),
                },
            )
            self._save_portfolio()
            return self._build_portfolio_payload(tickers)

    async def reset_spot_paper(self, starting_cash: float = 1000.0) -> Dict[str, Any]:
        async with self._portfolio_lock:
            self.starting_cash_usdt = max(50.0, float(starting_cash))
            self.cash_usdt = self.starting_cash_usdt
            self.holdings.clear()
            self.closed_trades.clear()
            self._save_portfolio()
            tickers = await self.get_all_spot_tickers_cached()
            return self._build_portfolio_payload(tickers)
