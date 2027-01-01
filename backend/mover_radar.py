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
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import aiohttp
import numpy as np

from backend import config
from backend.analyzer import (
    analyze_silent_macro,
    compute_adx_and_chop,
    compute_atr,
    compute_rsi,
    equiv_8h_funding,
)
from backend.binance_client import (
    BinanceFuturesClient,
    connect_binance_stream,
    parse_ws_kline,
)
from backend.market_radar import MarketRadar
from backend.online_learner import get_online_learner
from backend.scalp_engine import compute_ema

logger = logging.getLogger("perppulse.movers")


MOVER_OUTCOMES_FILE: Path = config.DATA_DIR / "mover_outcomes.json"

_SECTOR_EXACT: Dict[str, str] = {
    # Core Benchmark Majors
    "BTC": "BTC_ETH",
    "ETH": "BTC_ETH",
    "BTCDOM": "BTC_ETH",
    # L1 Smart-Contract Majors
    "SOL": "L1_MAJOR",
    "BNB": "L1_MAJOR",
    "XRP": "L1_MAJOR",
    "ADA": "L1_MAJOR",
    "AVAX": "L1_MAJOR",
    "TRX": "L1_MAJOR",
    "DOT": "L1_MAJOR",
    "TON": "L1_MAJOR",
    "SUI": "L1_MAJOR",
    "APT": "L1_MAJOR",
    "NEAR": "L1_MAJOR",
    "SEI": "L1_MAJOR",
    "TIA": "L1_MAJOR",
    "INJ": "L1_MAJOR",
    "ATOM": "L1_MAJOR",
    "HBAR": "L1_MAJOR",
    "LTC": "L1_MAJOR",
    "BCH": "L1_MAJOR",
    "ETC": "L1_MAJOR",
    "ICP": "L1_MAJOR",
    "ALGO": "L1_MAJOR",
    "FTM": "L1_MAJOR",
    "S": "L1_MAJOR",
    "SONIC": "L1_MAJOR",
    "BERA": "L1_MAJOR",
    "KAS": "L1_MAJOR",
    # High-Beta Meme Basket
    "DOGE": "MEME",
    "PEPE": "MEME",
    "SHIB": "MEME",
    "WIF": "MEME",
    "BONK": "MEME",
    "FLOKI": "MEME",
    "BOME": "MEME",
    "MEME": "MEME",
    "TURBO": "MEME",
    "NEIRO": "MEME",
    "CAT": "MEME",
    "POPCAT": "MEME",
    "PNUT": "MEME",
    "ACT": "MEME",
    "GOAT": "MEME",
    "MOODENG": "MEME",
    "CHILLGUY": "MEME",
    "FARTCOIN": "MEME",
    "TRUMP": "MEME",
    "MELANIA": "MEME",
    "BRETT": "MEME",
    "MOG": "MEME",
    "SATS": "MEME",
    "ORDI": "MEME",
    "DOGS": "MEME",
    "PEOPLE": "MEME",
    "BABYDOGE": "MEME",
    "CHEEMS": "MEME",
    "PONKE": "MEME",
    "MYRO": "MEME",
    # AI & DePIN Narrative
    "FET": "AI_DEPIN",
    "TAO": "AI_DEPIN",
    "RENDER": "AI_DEPIN",
    "RNDR": "AI_DEPIN",
    "WLD": "AI_DEPIN",
    "ARKM": "AI_DEPIN",
    "VIRTUAL": "AI_DEPIN",
    "AIXBT": "AI_DEPIN",
    "AI16Z": "AI_DEPIN",
    "GRIFFAIN": "AI_DEPIN",
    "ZEREBRO": "AI_DEPIN",
    "SWARMS": "AI_DEPIN",
    "GRASS": "AI_DEPIN",
    "IO": "AI_DEPIN",
    "ATH": "AI_DEPIN",
    "AKT": "AI_DEPIN",
    "PHB": "AI_DEPIN",
    "AGIX": "AI_DEPIN",
    "OCEAN": "AI_DEPIN",
    "NMR": "AI_DEPIN",
    "COOKIE": "AI_DEPIN",
    "KAITO": "AI_DEPIN",
    "VANA": "AI_DEPIN",
    "FIL": "AI_DEPIN",
    "AR": "AI_DEPIN",
    "THETA": "AI_DEPIN",
    "LPT": "AI_DEPIN",
    "GLM": "AI_DEPIN",
    # DeFi & RWA Yield
    "UNI": "DEFI_RWA",
    "AAVE": "DEFI_RWA",
    "LINK": "DEFI_RWA",
    "MKR": "DEFI_RWA",
    "ENA": "DEFI_RWA",
    "ONDO": "DEFI_RWA",
    "PENDLE": "DEFI_RWA",
    "LDO": "DEFI_RWA",
    "CRV": "DEFI_RWA",
    "SNX": "DEFI_RWA",
    "COMP": "DEFI_RWA",
    "DYDX": "DEFI_RWA",
    "GMX": "DEFI_RWA",
    "JUP": "DEFI_RWA",
    "RAY": "DEFI_RWA",
    "CAKE": "DEFI_RWA",
    "SUSHI": "DEFI_RWA",
    "1INCH": "DEFI_RWA",
    "EIGEN": "DEFI_RWA",
    "ETHFI": "DEFI_RWA",
    "USUAL": "DEFI_RWA",
    "MORPHO": "DEFI_RWA",
    "COW": "DEFI_RWA",
    "CETUS": "DEFI_RWA",
    "ORCA": "DEFI_RWA",
    "RSR": "DEFI_RWA",
    "OM": "DEFI_RWA",
    "TRU": "DEFI_RWA",
    "POLYX": "DEFI_RWA",
    # L2 Scaling & Modular Infra
    "ARB": "L2_INFRA",
    "OP": "L2_INFRA",
    "POL": "L2_INFRA",
    "MATIC": "L2_INFRA",
    "STRK": "L2_INFRA",
    "ZK": "L2_INFRA",
    "MANTA": "L2_INFRA",
    "METIS": "L2_INFRA",
    "IMX": "L2_INFRA",
    "STX": "L2_INFRA",
    "BLAST": "L2_INFRA",
    "SCROLL": "L2_INFRA",
    "LINEA": "L2_INFRA",
    "MOVE": "L2_INFRA",
    "ZRO": "L2_INFRA",
    "W": "L2_INFRA",
    "AXL": "L2_INFRA",
    "ALT": "L2_INFRA",
    "DYM": "L2_INFRA",
    "SAGA": "L2_INFRA",
    "OMNI": "L2_INFRA",
    "BB": "L2_INFRA",
    # Solana Ecosystem Beta
    "JTO": "SOL_ECO",
    "PYTH": "SOL_ECO",
    "TNSR": "SOL_ECO",
    "DRIFT": "SOL_ECO",
    "KMNO": "SOL_ECO",
    "ZEUS": "SOL_ECO",
    "SOLAYER": "SOL_ECO",
    "ME": "SOL_ECO",
    "PENGU": "SOL_ECO",
    # Gaming & Metaverse
    "AXS": "GAMING_NFT",
    "SAND": "GAMING_NFT",
    "MANA": "GAMING_NFT",
    "GALA": "GAMING_NFT",
    "APE": "GAMING_NFT",
    "BLUR": "GAMING_NFT",
    "BEAMX": "GAMING_NFT",
    "PIXEL": "GAMING_NFT",
    "PORTAL": "GAMING_NFT",
    "RONIN": "GAMING_NFT",
    "YGG": "GAMING_NFT",
    "ILV": "GAMING_NFT",
    "MAGIC": "GAMING_NFT",
    "PRIME": "GAMING_NFT",
    "NOT": "GAMING_NFT",
    "HMSTR": "GAMING_NFT",
    "CATI": "GAMING_NFT",
    "ANIME": "GAMING_NFT",
}


def classify_coin_sector(symbol: str) -> str:
    """Classify any Binance USD-M perp into an institutional narrative/correlation bucket."""
    s = str(symbol or "").strip().upper().replace("/", "").replace(":USDT", "")
    if s.endswith("USDT"):
        s = s[:-4]
    for pref in ("1000000", "10000", "1000", "1M"):
        if s.startswith(pref) and len(s) > len(pref):
            s = s[len(pref) :]
            break
    if s in _SECTOR_EXACT:
        return _SECTOR_EXACT[s]
    if any(tok in s for tok in ("DOGE", "PEPE", "SHIB", "BONK", "FLOKI", "INU", "CAT", "MEME", "FROG")):
        return "MEME"
    if any(tok in s for tok in ("AI", "GPT", "AGI")):
        return "AI_DEPIN"
    return "OTHER"


def compute_alt_rotation_regime(
    market_state: Dict[str, Dict[str, Any]],
    micro_cache: Optional[Dict[str, Tuple[float, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Compute live Altseason Rotation vs BTC Dominance Liquidity-Drain regime using free Binance
    `BTCDOMUSDT` perp + `ETHUSDT` vs `BTCUSDT` (`ETH/BTC`) relative momentum.
    """
    mc_map = micro_cache or {}
    btc_st = market_state.get("BTCUSDT", {})
    eth_st = market_state.get("ETHUSDT", {})
    dom_st = market_state.get("BTCDOMUSDT", {})

    btc_mc = (mc_map.get("BTCUSDT") or (0.0, {}))[1]
    eth_mc = (mc_map.get("ETHUSDT") or (0.0, {}))[1]
    dom_mc = (mc_map.get("BTCDOMUSDT") or (0.0, {}))[1]

    btc_15m = float(btc_mc.get("k_chg_15m", btc_st.get("change_15m_pct", 0.0)) or 0.0)
    btc_24h = float(btc_st.get("change_24h_pct", 0.0) or 0.0)
    eth_15m = float(eth_mc.get("k_chg_15m", eth_st.get("change_15m_pct", 0.0)) or 0.0)
    eth_24h = float(eth_st.get("change_24h_pct", 0.0) or 0.0)

    has_dom = bool(dom_st and float(dom_st.get("last_price", 0.0) or 0.0) > 0)
    has_eth = bool(eth_st and float(eth_st.get("last_price", 0.0) or 0.0) > 0)
    dom_15m = float(dom_mc.get("k_chg_15m", dom_st.get("change_15m_pct", 0.0)) or 0.0) if has_dom else 0.0
    dom_24h = float(dom_st.get("change_24h_pct", 0.0) or 0.0) if has_dom else 0.0

    eth_btc_15m = round(eth_15m - btc_15m, 3) if has_eth else 0.0
    eth_btc_24h = round(eth_24h - btc_24h, 2) if has_eth else 0.0

    regime = "BALANCED_ROTATION"
    badge = ""
    alt_long_pts = 0
    alt_short_pts = 0
    alt_long_logit = 0.0
    alt_short_logit = 0.0
    runner_boost = False

    if (
        ((has_dom and (dom_15m <= -0.18 or dom_24h <= -0.60)) and (not has_eth or eth_btc_15m >= 0.08 or eth_btc_24h >= 0.40))
        or ((not has_dom) and has_eth and eth_btc_15m >= 0.35 and eth_btc_24h >= 1.10)
    ) and btc_15m > -0.85:
        regime = "ALTSEASON_ROTATION"
        dom_txt = f"BTCDOM {dom_15m:+.2f}%" if has_dom else "ETH Leading"
        badge = f"🔥 ALT ROTATION ({dom_txt} • ETH/BTC {eth_btc_15m:+.2f}%)"
        alt_long_pts = 3
        alt_short_pts = -3
        alt_long_logit = 0.05
        alt_short_logit = -0.07
        runner_boost = True
    elif (
        (btc_15m >= 0.35 or btc_24h >= 1.50)
        and ((has_dom and (dom_15m >= 0.22 or dom_24h >= 0.75)) or (has_eth and eth_btc_15m <= -0.38))
        and (not has_eth or eth_btc_15m <= -0.10)
    ):
        regime = "BTC_DRAIN_HEADWIND"
        dom_txt = f"BTCDOM {dom_15m:+.2f}%" if has_dom else f"ETH/BTC {eth_btc_15m:+.2f}%"
        badge = f"🧲 BTC DOMINANCE DRAIN (BTC ↑ • {dom_txt})"
        alt_long_pts = -5
        alt_short_pts = 0
        alt_long_logit = -0.08
        alt_short_logit = 0.0
    elif (
        (btc_15m <= -0.35 or btc_24h <= -1.20)
        and ((has_dom and (dom_15m >= 0.22 or dom_24h >= 0.70)) or (has_eth and eth_btc_15m <= -0.35))
    ):
        regime = "RISK_OFF_ALT_BLEED"
        dom_txt = f"BTCDOM {dom_15m:+.2f}%" if has_dom else f"ETH/BTC {eth_btc_15m:+.2f}%"
        badge = f"🩸 RISK-OFF ALT BLEED (BTC ↓ • {dom_txt})"
        alt_long_pts = -6
        alt_short_pts = 4
        alt_long_logit = -0.09
        alt_short_logit = 0.06

    return {
        "regime": regime,
        "badge": badge,
        "has_btcdom": has_dom,
        "btcdom_change_15m_pct": round(dom_15m, 3),
        "btcdom_change_24h_pct": round(dom_24h, 2),
        "eth_btc_15m_pct": eth_btc_15m,
        "eth_btc_24h_pct": eth_btc_24h,
        "alt_long_pts": alt_long_pts,
        "alt_short_pts": alt_short_pts,
        "alt_long_logit": alt_long_logit,
        "alt_short_logit": alt_short_logit,
        "runner_boost": runner_boost,
    }


def detect_macro_whipsaw_shock(
    btc_st: Dict[str, Any],
    btc_mc: Optional[Dict[str, Any]] = None,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detect High-Impact Macro / Headline Whipsaw Shocks (CPI / FOMC / NFP / Fed two-sided liquidation spikes):
      1) Live 5m BTC two-sided whipsaw candle (range >= 1.05% with BOTH upper & lower wicks >= 28% of bar).
      2) Scheduled US Macro Release Windows (08:30 ET CPI/NFP = 12:25-12:45 or 13:25-13:45 UTC; Wed 14:00 ET FOMC = 17:55-18:35 or 18:55-19:35 UTC)
         when paired with elevated >= 1.45x BTC 5m volume/volatility surge.
    """
    ts = now_s if now_s is not None else time.time()
    mc = btc_mc or {}
    two_sided_bar = bool(mc.get("two_sided_whipsaw_bar", False))
    bar_rng_pct = float(mc.get("last_bar_range_pct", 0.0) or 0.0)
    rvol = max(float(mc.get("rvol_5m", 1.0) or 1.0), float(btc_st.get("vol_pace_5m_mult", 1.0) or 1.0))

    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    hm = dt.hour * 60 + dt.minute
    is_us_830_window = dt.weekday() < 5 and ((12 * 60 + 25) <= hm <= (12 * 60 + 45) or (13 * 60 + 25) <= hm <= (13 * 60 + 45))
    is_fomc_window = dt.weekday() == 2 and ((17 * 60 + 55) <= hm <= (18 * 60 + 35) or (18 * 60 + 55) <= hm <= (19 * 60 + 35))
    scheduled_spike = (is_us_830_window or is_fomc_window) and (rvol >= 1.55 or bar_rng_pct >= 0.75)

    if two_sided_bar and bar_rng_pct >= 1.05:
        return {
            "active": True,
            "kind": "LIVE_MACRO_WHIPSAW",
            "badge": f"⚡ MACRO WHIPSAW SHIELD ACTIVE (BTC {bar_rng_pct:.2f}% 2-Sided Spike)",
        }
    if scheduled_spike:
        lbl = "FOMC Window" if is_fomc_window else "US Macro Data Window (CPI/NFP)"
        return {
            "active": True,
            "kind": "SCHEDULED_MACRO_WINDOW",
            "badge": f"📅 {lbl} Volatility Shield ({rvol:.1f}x BTC Vol)",
        }
    return {"active": False, "kind": "NONE", "badge": ""}


def _apply_institutional_post_overlays(
    winner: Dict[str, Any],
    st: Dict[str, Any],
    mc: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Apply v4.8 Prop-Desk Post-Overlays cleanly to the winning LONG/SHORT mover candidate:
      1) 4H / 1D Macro Ceiling & Floor Overhead Room (`htf_ceiling_dist_pct` / `htf_floor_dist_pct`)
      2) Live Perp-vs-Spot Basis Divergence (`basis_pct` from mark_price vs index_price — 0 API cost!)
      3) Whale Block Execution Concentration (`whale_ticket_mult` >= 2.1x normal trade size)
      4) Global BTC Cascade / Rip Kill-Switch & Macro Whipsaw Shield
    """
    if winner["direction"] == "NEUTRAL":
        return winner
    is_long = winner["direction"] == "LONG"
    sc = int(winner["score"])
    notes_extra: List[str] = []

    # 1) 4H / 1D Overhead Ceiling & Support Floor Room Check
    ceil_dist = st.get("htf_ceiling_dist_pct")
    flr_dist = st.get("htf_floor_dist_pct")
    ceil_tf = str(st.get("htf_ceiling_tf", "4H") or "4H")
    flr_tf = str(st.get("htf_floor_tf", "4H") or "4H")
    htf_sky_badge = ""
    htf_wall_blocked = False
    if is_long and ceil_dist is not None:
        cd = float(ceil_dist)
        if 0.0 <= cd < 0.75:
            return {
                "direction": "NEUTRAL",
                "stage": "NONE",
                "setup_type": "NONE",
                "is_pre_pump": False,
                "badge": "NEUTRAL",
                "score": 0,
                "readiness_pct": 0,
                "reason": f"Blocked: {cd:.2f}% under {ceil_tf} resistance wall",
                "playbook": "",
                "htf_wall_blocked": True,
                "htf_sky_badge": f"⚠️ {cd:.2f}% Under {ceil_tf} Wall",
            }
        elif cd >= 3.0:
            sc += 3
            htf_sky_badge = f"🟢 +{cd:.1f}% {ceil_tf} Sky"
    elif (not is_long) and flr_dist is not None:
        fd = float(flr_dist)
        if 0.0 <= fd < 0.75:
            return {
                "direction": "NEUTRAL",
                "stage": "NONE",
                "setup_type": "NONE",
                "is_pre_pump": False,
                "badge": "NEUTRAL",
                "score": 0,
                "readiness_pct": 0,
                "reason": f"Blocked: {fd:.2f}% above {flr_tf} support floor",
                "playbook": "",
                "htf_wall_blocked": True,
                "htf_sky_badge": f"⚠️ {fd:.2f}% Above {flr_tf} Floor",
            }
        elif fd >= 3.0:
            sc += 3
            htf_sky_badge = f"🟢 -{fd:.1f}% {flr_tf} Room"

    # 2) Live Perp-vs-Spot Basis Divergence (Spot Whales Leading vs Leveraged Perp Retail FOMO!)
    mark_px = float(st.get("mark_price", 0.0) or 0.0)
    idx_px = float(st.get("index_price", 0.0) or 0.0)
    basis_pct = float(
        st["basis_pct"]
        if st.get("basis_pct") is not None
        else (((mark_px - idx_px) / idx_px * 100.0) if (mark_px > 0 and idx_px > 0) else 0.0)
    )
    basis_badge = ""
    if is_long:
        if basis_pct <= -0.05:
            sc += 4
            basis_badge = f"💎 Spot Leading ({basis_pct:+.2f}% Basis)"
            notes_extra.append("Spot Whales Leading")
        elif basis_pct >= 0.24:
            sc -= 9
            basis_badge = f"⚠️ Perp FOMO (+{basis_pct:.2f}% Basis)"
    else:
        if basis_pct >= 0.18:
            sc += 4
            basis_badge = f"🪤 Long Basis Heavy (+{basis_pct:.2f}%)"
        elif basis_pct <= -0.24:
            sc -= 8
            basis_badge = f"⚠️ Perp Short Crowd ({basis_pct:+.2f}%)"

    # 3) Whale Block Trade Size Concentration (from 5m quote_volume / trades)
    w_mult = float(mc.get("whale_ticket_mult", 1.0) or 1.0)
    tb_p = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    whale_block_badge = ""
    if w_mult >= 2.1:
        if is_long and tb_p >= 52.5:
            sc += 4
            whale_block_badge = f"🐋 {w_mult:.1f}x Whale Blocks"
        elif (not is_long) and tb_p <= 47.5:
            sc += 4
            whale_block_badge = f"🐋 {w_mult:.1f}x Whale Dumps"

    # 4) Global BTC Cascade / Rip Kill-Switch & Macro Whipsaw Shield
    btc_reg = str(st.get("btc_regime_state", "NORMAL"))
    rs15 = float(st.get("rs_15m_vs_btc", 0.0) or 0.0)
    sym_s = str(st.get("symbol", ""))
    if sym_s != "BTCUSDT":
        if is_long and btc_reg == "BTC_FLUSH_CASCADE" and rs15 < 0.80:
            sc -= 14
        elif (not is_long) and btc_reg == "BTC_SQUEEZE_RIP" and rs15 > -0.80:
            sc -= 14
    if bool(st.get("macro_shock_active", False)):
        sc -= 12

    # 5) 4-Exchange Global OI & Hyperliquid Whale vs Binance Retail Positioning Consensus
    mex = st.get("multi_exchange") if isinstance(st.get("multi_exchange"), dict) else {}
    mex_pts = int(mex.get("long_pts", 0) if is_long else mex.get("short_pts", 0))
    sc += mex_pts
    mex_badge = str(mex.get("badge", "") or "")
    mex_sum = str(mex.get("summary", "") or "")
    if mex_pts >= 4 and mex_sum:
        notes_extra.insert(0, mex_sum)

    # 6) v5.0 BTCDOMUSDT & ETH/BTC Altseason Rotation vs BTC Liquidity-Drain Adjustment
    rot = st.get("alt_rotation") if isinstance(st.get("alt_rotation"), dict) else {}
    rot_reg = str(rot.get("regime", "BALANCED_ROTATION"))
    rot_badge = ""
    if sym_s not in ("BTCUSDT", "ETHUSDT", "BTCDOMUSDT") and rot_reg != "BALANCED_ROTATION":
        if is_long:
            if rot_reg == "ALTSEASON_ROTATION":
                sc += int(rot.get("alt_long_pts", 3))
                rot_badge = "🔥 Alt Rotation"
            elif rot_reg in ("BTC_DRAIN_HEADWIND", "RISK_OFF_ALT_BLEED") and rs15 < 0.65:
                sc += int(rot.get("alt_long_pts", -5))
                rot_badge = "🧲 BTCDOM Drain" if rot_reg == "BTC_DRAIN_HEADWIND" else "🩸 Alt Bleed"
        else:
            if rot_reg == "RISK_OFF_ALT_BLEED" and rs15 <= 0.15:
                sc += int(rot.get("alt_short_pts", 4))
                rot_badge = "🩸 Alt Bleed Tailwind"
            elif rot_reg == "ALTSEASON_ROTATION" and rs15 > -0.45:
                sc += int(rot.get("alt_short_pts", -3))

    # v5.2: Cap total net overlay inflation at +10 points (and final score at 96) to prevent 99/100 saturation
    base_sc_raw = int(winner["score"])
    sc = min(base_sc_raw + 10, sc)

    er_val = float(mc.get("er_12", 0.0) or 0.0) if "er_12" in mc else 0.0
    bars_held = int(mc.get("bars_above_e21_8", 0) if is_long else mc.get("bars_below_e21_8", 0)) if "er_12" in mc else 0
    cont_pct = min(99, int(round(er_val * 65.0 + (bars_held / 8.0) * 35.0))) if "er_12" in mc else 0
    cont_badge = ""
    if winner.get("stage") == "CONTINUOUS_TREND" or (cont_pct >= 58 and bars_held >= 6):
        side_sym = ">" if is_long else "<"
        cont_badge = f"🌊 {bars_held}/8 Bars {side_sym} EMA21 • {int(round(er_val * 100))}% Smooth"

    out = dict(winner)
    out["score"] = max(0, min(96, sc))
    out["readiness_pct"] = max(0, min(96, sc))
    out["continuity_pct"] = cont_pct
    out["bars_on_trend_8"] = bars_held
    out["continuity_badge"] = cont_badge
    out["chg_30m_pct"] = round(float(mc.get("k_chg_30m", 0.0) or 0.0), 2)
    out["chg_1h_pct"] = round(float(mc.get("k_chg_1h", 0.0) or 0.0), 2)
    out["sector"] = classify_coin_sector(sym_s)
    out["alt_rotation_regime"] = rot_reg
    out["alt_rotation_badge"] = rot_badge
    out["basis_pct"] = round(basis_pct, 4)
    out["basis_badge"] = basis_badge
    out["htf_sky_badge"] = htf_sky_badge
    out["htf_wall_blocked"] = htf_wall_blocked
    out["whale_ticket_mult"] = round(w_mult, 2)
    out["whale_block_badge"] = whale_block_badge
    out["cross_ex_regime"] = str(mex.get("regime", "NEUTRAL"))
    out["cross_ex_badge"] = mex_badge
    out["venue_count"] = int(mex.get("venue_count", 1) or 1)
    out["global_oi_usdt"] = float(mex.get("global_oi_usdt", 0.0) or 0.0)
    out["hyperliquid_oi_usdt"] = float(mex.get("hyperliquid_oi_usdt", 0.0) or 0.0)
    if notes_extra and notes_extra[0] not in out.get("reason", ""):
        out["reason"] = f"{out['reason']} • {notes_extra[0]}" if out.get("reason") else notes_extra[0]
    return out


def evaluate_directional_mover(
    st: Dict[str, Any],
    micro: Optional[Dict[str, Any]] = None,
    min_vol_usdt: float = 0.0,
) -> Dict[str, Any]:
    """
    Score ANY USDT perpetual (zero coins ignored) for:
      - Early Pre-Pump Whale Accumulation (`🐋 PRE-PUMP LOADING → LONG`, before breakout candle fires)
      - Imminent Coil / Bull-Flag Continuation (`GETTING_READY`)
      - Active High-Velocity Breakout / Breakdown (`IGNITING_NOW`)
    Fuses Tier-1 whole-market telemetry, whole-market OI delta rings, and live 5m kline taker order-flow (`micro`).
    """
    neutral = {
        "direction": "NEUTRAL",
        "stage": "NONE",
        "setup_type": "NONE",
        "is_pre_pump": False,
        "badge": "NEUTRAL",
        "score": 0,
        "readiness_pct": 0,
        "reason": "No directional ignition",
        "playbook": "",
    }

    vol24 = float(st.get("quote_volume_24h", 0.0) or 0.0)
    px = float(st.get("last_price", 0.0) or 0.0)
    if px <= 0 or (min_vol_usdt > 0 and "quote_volume_24h" in st and vol24 < min_vol_usdt):
        return neutral

    hi24 = float(st.get("high_24h", 0.0) or 0.0)
    lo24 = float(st.get("low_24h", 0.0) or 0.0)
    vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)

    ring_1m = float(st.get("change_1m_pct", 0.0) or 0.0)
    ring_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
    ring_15m = float(st.get("change_15m_pct", 0.0) or 0.0)
    chg24h = float(st.get("change_24h_pct", 0.0) or 0.0)
    vol_pace = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
    fund = equiv_8h_funding(
        float(st.get("funding_rate_pct", 0.0) or 0.0),
        st.get("funding_interval_hours", 8),
    )
    oi_d5m = float(st.get("oi_delta_5m_pct", 0.0) or 0.0)
    oi_d15m = float(st.get("oi_delta_15m_pct", 0.0) or 0.0)
    oi_d1h = float(st.get("oi_delta_1h_pct", 0.0) or 0.0)
    s_liq = float(st.get("short_liq_15m_usd", 0.0) or 0.0)
    l_liq = float(st.get("long_liq_15m_usd", 0.0) or 0.0)

    has_range = hi24 > lo24 > 0
    pos24 = ((px - lo24) / (hi24 - lo24) * 100.0) if has_range else 50.0
    off_hi = ((px - hi24) / hi24 * 100.0) if (hi24 > 0) else 0.0
    off_lo = ((px - lo24) / lo24 * 100.0) if (lo24 > 0) else 0.0
    above_vwap = (px >= vwap24) if vwap24 > 0 else (chg24h >= 0)

    mc = micro or {}
    # Fuse ring-buffer velocity with real 5m kline velocity (v4.7: suppress stale bar-2 impulse if bar-2 wicked out & rejected!)
    k_5m_cur = float(mc.get("k_chg_5m_cur", 0.0) or 0.0)
    k_5m_impulse = float(mc.get("k_chg_5m_impulse", 0.0) or 0.0)
    k_15m = float(mc.get("k_chg_15m", 0.0) or 0.0)
    prev_bar_rejected_up = bool(mc.get("prev_bar_rejected_up", False))
    prev_bar_rejected_dn = bool(mc.get("prev_bar_rejected_dn", False))

    chg1m = ring_1m
    chg5m_up = max(
        ring_5m,
        k_5m_cur,
        k_5m_impulse if (k_5m_cur >= -0.22 and not prev_bar_rejected_up) else ring_5m,
    )
    chg5m_dn = min(
        ring_5m,
        k_5m_cur,
        k_5m_impulse if (k_5m_cur <= 0.22 and not prev_bar_rejected_dn) else ring_5m,
    )
    chg15m = k_15m if abs(k_15m) > abs(ring_15m) else ring_15m

    rvol5 = float(mc.get("rvol_5m", max(vol_pace, float(st.get("rvol_15m", 1.0) or 1.0))) or 1.0)
    taker_buy_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    sustained_buy_pct = float(mc.get("sustained_buy_pct_6", taker_buy_pct) or taker_buy_pct)
    impulse_buy_pct = float(mc.get("impulse_taker_buy_pct", taker_buy_pct) or taker_buy_pct)
    eff_buy_pct = max(taker_buy_pct, impulse_buy_pct) if chg5m_up > 0.4 else taker_buy_pct
    eff_sell_pct = max(100.0 - taker_buy_pct, 100.0 - float(mc.get("impulse_taker_sell_low_pct", taker_buy_pct))) if chg5m_dn < -0.4 else (100.0 - taker_buy_pct)
    sustained_sell_pct = 100.0 - sustained_buy_pct

    comp_ratio = float(mc.get("compression_ratio", 1.0) or 1.0)
    vol_squeeze_tight = bool(mc.get("vol_squeeze_tight", comp_ratio <= 0.72))
    brk_up_5m = bool(mc.get("breakout_up_12", False))
    brk_dn_5m = bool(mc.get("breakout_down_12", False))
    ema_bull = bool(mc.get("ema_bull_stack", above_vwap and chg15m >= 0))
    ema_bear = bool(mc.get("ema_bear_stack", (not above_vwap) and chg15m <= 0))
    higher_lows_3 = bool(mc.get("higher_lows_3", False))
    lower_highs_3 = bool(mc.get("lower_highs_3", False))
    trades_recent_3 = int(mc.get("trades_recent_3", 60) or 60)
    rsi5 = float(mc.get("rsi_5m", st.get("rsi_15m", 50.0)) or 50.0)
    eff_vol_mult = max(vol_pace, rvol5)

    # v4.7 Predictive Candle Physics, CVD Absorption/Exhaustion, Wyckoff Spring/UTAD & BTC Relative Strength
    clv_last = float(mc.get("clv_last", 0.55) or 0.55)
    upper_wick_rej = bool(mc.get("upper_wick_rejection", False))
    lower_wick_spr = bool(mc.get("lower_wick_spring", False))
    bull_cvd_abs = bool(mc.get("bull_cvd_absorption", False))
    bear_cvd_exh = bool(mc.get("bear_cvd_exhaustion", False))
    spring_long = bool(mc.get("spring_reclaim_long", False))
    utad_short = bool(mc.get("upthrust_trap_short", False))
    coil_top_prox = bool(mc.get("coil_pressing_high", False))
    coil_bot_prox = bool(mc.get("coil_pressing_low", False))
    ema21_stretch_atr = float(mc.get("ema21_stretch_atr", 0.0) or 0.0)

    # v5.1 Multi-Candle Trend Continuity & Anti-Sawtooth Chop Physics (from 96x5m klines)
    has_kline_continuity = "er_12" in mc
    er_6 = float(mc.get("er_6", 0.42) or 0.42)
    er_12 = float(mc.get("er_12", 0.42) or 0.42)
    k_chg_30m = float(mc.get("k_chg_30m", chg15m) or 0.0)
    k_chg_1h = float(mc.get("k_chg_1h", k_chg_30m) or 0.0)
    sustained_buy_pct_12 = float(mc.get("sustained_buy_pct_12", sustained_buy_pct) or sustained_buy_pct)
    sustained_sell_pct_12 = 100.0 - sustained_buy_pct_12
    bars_above_e21_8 = int(mc.get("bars_above_e21_8", 6 if ema_bull else 2))
    bars_below_e21_8 = int(mc.get("bars_below_e21_8", 6 if ema_bear else 2))
    green_bars_6 = int(mc.get("green_bars_6", 4 if chg15m > 0 else 2))
    red_bars_6 = int(mc.get("red_bars_6", 4 if chg15m < 0 else 2))
    chop_alternations_6 = int(mc.get("chop_alternations_6", 2))
    e21_slope_30m_pct = float(mc.get("e21_slope_30m_pct", 0.25 if ema_bull else (-0.25 if ema_bear else 0.0)) or 0.0)
    ema_ribbon_bull = bool(mc.get("ema_ribbon_bull", ema_bull))
    ema_ribbon_bear = bool(mc.get("ema_ribbon_bear", ema_bear))

    rs_5m = float(st.get("rs_5m_vs_btc", 0.0) or 0.0)
    rs_15m = float(st.get("rs_15m_vs_btc", 0.0) or 0.0)
    btc_5m = float(st.get("btc_change_5m_pct", 0.0) or 0.0)
    btc_15m = float(st.get("btc_change_15m_pct", 0.0) or 0.0)
    trapped_oi_reg = str(st.get("trapped_oi_regime", "NONE"))
    sp_regime = str(st.get("spot_perp_regime", "NEUTRAL"))
    sm_bias = str(st.get("smart_money_bias", "BALANCED"))

    rs_alpha_long = (rs_15m >= 0.55 and btc_15m <= 0.25) or (rs_5m >= 0.40 and btc_5m <= 0.10)
    rs_weak_short = (rs_15m <= -0.55 and btc_15m >= -0.25) or (rs_5m <= -0.40 and btc_5m >= -0.10)
    passive_beta_long = btc_5m >= 0.45 and abs(rs_5m) <= 0.12 and eff_vol_mult < 1.15 and oi_d15m < 0.4
    passive_beta_short = btc_5m <= -0.45 and abs(rs_5m) <= 0.12 and eff_vol_mult < 1.15 and oi_d15m < 0.4

    # Block dead/frozen ghost tickers (1 random $10 trade on an inactive perp) without blocking real small-cap awakenings!
    if "quote_volume_24h" in st and 0 < vol24 < 120_000.0 and trades_recent_3 < 15 and eff_vol_mult < 1.8:
        return neutral

    # v5.1 Hard Anti-Sawtooth Chop Veto + v5.4 15m/4H Structural Chop & Range-Box Veto:
    has_htf_15m = "regime_15m" in mc
    htf_15m_chop = bool(mc.get("htf_15m_chop", False))
    htf_15m_bull = bool(mc.get("htf_15m_bull", True))
    htf_15m_bear = bool(mc.get("htf_15m_bear", True))
    box_4h_ceiling_trap = bool(mc.get("box_4h_ceiling_trap", False))
    box_4h_floor_trap = bool(mc.get("box_4h_floor_trap", False))

    if has_kline_continuity:
        is_sawtooth_chop = er_12 < 0.20 and er_6 < 0.24 and chop_alternations_6 >= 4
        is_whipsaw_noise = bool(mc.get("two_sided_whipsaw_bar", False)) and er_12 < 0.26
        has_whale_coil_override = (
            (comp_ratio <= 0.68 and (oi_d1h >= 1.8 or oi_d15m >= 0.9 or bull_cvd_abs or bear_cvd_exh))
            or spring_long
            or utad_short
        )
        if (is_sawtooth_chop or is_whipsaw_noise) and not has_whale_coil_override:
            return neutral

    if has_htf_15m and htf_15m_chop:
        brk24_up_5m = bool(mc.get("breakout_up_24", False))
        brk24_dn_5m = bool(mc.get("breakout_down_24", False))
        has_htf_break_or_reversal = (
            spring_long
            or utad_short
            or ((brk_up_5m or brk24_up_5m) and eff_vol_mult >= 1.35 and eff_buy_pct >= 53.2)
            or ((brk_dn_5m or brk24_dn_5m) and eff_vol_mult >= 1.35 and eff_sell_pct >= 53.2)
            or (comp_ratio <= 0.72 and (oi_d1h >= 1.6 or oi_d15m >= 0.85))
        )
        if not has_htf_break_or_reversal:
            return neutral

    sq_phase = str((st.get("squeeze_intel") or {}).get("phase", "NEUTRAL"))
    # Directional trap vetoes: never buy blow-off tops / active long-liquidation cascades, never short rocket short-squeezes!
    veto_long_trap = (
        sq_phase == "FIRING_LONG_SQUEEZE"
        or fund >= 0.085
        or (chg24h >= 55.0 and rsi5 >= 78.0)
    )
    veto_short_trap = (
        (sq_phase == "FIRING_SHORT_SQUEEZE" and not (off_hi <= -6.0 and chg15m <= -1.8))
        or (fund <= -0.065 and chg15m > -1.8)
    )

    candidates: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 0A. 🐋 PRE-PUMP WHALE ACCUMULATION LONG (Catches DYMUSDT-style bases 15-90m BEFORE the big candle!)
    # ------------------------------------------------------------------
    # v5.3 High-Precision Pre-Pump Filter (eliminates 110-trade -51.14R sideways micro-cap flood & 94-96 score saturation!):
    # Requires >=3 real footprints (or confirmed Spring / >=2.4% OI surge + tight coil), non-dumping 15m structure,
    # and strict institutional proof on <$8M thin tickers while never ignoring genuine DYM/SMALLGEM OI+coil wake-ups!
    min_chg15_pre_l = -1.80 if spring_long else -0.95
    not_already_pumped = (
        min_chg15_pre_l <= chg15m <= 1.80
        and -0.32 <= k_5m_cur <= 0.95
        and chg24h < 24.0
        and 38.0 <= rsi5 <= 67.5
        and 18.0 <= pos24 <= 88.0
        and not upper_wick_rej
        and not utad_short
        and ((not has_kline_continuity) or er_12 >= 0.22 or comp_ratio <= 0.74 or spring_long)
    )
    base_holding_long = (above_vwap and (ema_bull or higher_lows_3 or comp_ratio <= 0.76)) or spring_long or (ema_bull and higher_lows_3 and chg5m_up >= 0.08)
    absorb_buy_pct = max(eff_buy_pct, sustained_buy_pct)
    fp_oi_long = (oi_d15m >= 0.95 or oi_d1h >= 1.85 or oi_d5m >= 0.55) and k_5m_cur >= -0.20 and chg15m >= -0.65
    fp_coil_absorb = (comp_ratio <= 0.76 or vol_squeeze_tight) and absorb_buy_pct >= 53.5
    fp_early_vol = eff_vol_mult >= 1.40 and absorb_buy_pct >= 54.5 and 0.08 <= chg5m_up <= 0.95
    fp_short_trap = (fund <= -0.015 or trapped_oi_reg == "TRAPPED_SHORTS_UNDERWATER") and (above_vwap or higher_lows_3 or spring_long) and absorb_buy_pct >= 52.0
    fp_staircase = higher_lows_3 and ema_bull and sustained_buy_pct >= 52.8 and comp_ratio <= 0.85
    mex_pre = st.get("multi_exchange") if isinstance(st.get("multi_exchange"), dict) else {}
    mex_reg = str(mex_pre.get("regime", "NEUTRAL"))
    fp_cross_ex_long = mex_reg in ("HL_WHALES_LONG_VS_BINANCE_SHORTS", "BYBIT_LEADING_LONG", "GLOBAL_4EX_OI_SURGE_BULL")
    fp_cvd_or_spring = bull_cvd_abs or spring_long or sp_regime in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT") or sm_bias == "WHALES_LONG_VS_CROWD" or fp_cross_ex_long
    fp_rs_coil = rs_alpha_long and comp_ratio <= 0.80 and absorb_buy_pct >= 53.0
    has_real_whale_fuel_long = bool(fp_oi_long or fp_short_trap or fp_cvd_or_spring or fp_rs_coil or (fp_early_vol and absorb_buy_pct >= 56.0))
    fp_long_cnt = sum((fp_oi_long, fp_coil_absorb, fp_early_vol, fp_short_trap, fp_staircase, fp_cvd_or_spring, fp_rs_coil))
    sub_8m_verified_long = (
        vol24 == 0.0
        or vol24 >= 8_000_000.0
        or (
            (oi_d1h >= 2.20 or oi_d15m >= 1.20 or spring_long)
            and (comp_ratio <= 0.74 or spring_long)
            and absorb_buy_pct >= 55.0
        )
    )
    strong_pre_long_catalyst = (
        fp_long_cnt >= 3
        or (spring_long and absorb_buy_pct >= 54.5)
        or (fp_cross_ex_long and comp_ratio <= 0.76 and absorb_buy_pct >= 53.2)
        or (fp_oi_long and (oi_d1h >= 2.40 or oi_d15m >= 1.30) and (comp_ratio <= 0.76 or absorb_buy_pct >= 54.5))
    )

    if (
        not veto_long_trap
        and not (box_4h_ceiling_trap and not spring_long)
        and not_already_pumped
        and base_holding_long
        and has_real_whale_fuel_long
        and sub_8m_verified_long
        and strong_pre_long_catalyst
    ):
        sc = 63 + min(5, fp_long_cnt) * 3
        eff_oi_boost = max(oi_d1h, oi_d15m * 1.8, oi_d5m * 2.5)
        sc += min(7, int(max(0.0, eff_oi_boost) * 1.8))
        sc += 3 if comp_ratio <= 0.68 else (2 if comp_ratio <= 0.76 else 0)
        sc += min(5, int(max(0.0, absorb_buy_pct - 51.5) * 0.8))
        sc += 3 if fund <= -0.020 else (1 if fund < 0.0 else 0)
        sc += 2 if (above_vwap and ema_bull) else 0
        sc += 3 if (coil_top_prox or spring_long) else 0
        sc += 3 if rs_alpha_long else 0
        why_pre: List[str] = []
        if spring_long:
            why_pre.append("5m Liquidity Spring Reclaim")
        if fp_oi_long:
            oi_tag = f"1h OI +{oi_d1h:.1f}%" if oi_d1h >= 1.2 else f"15m OI +{max(oi_d15m, oi_d5m):.2f}%"
            why_pre.append(f"{oi_tag} Stealth Loading")
        if bull_cvd_abs:
            why_pre.append(f"CVD Bid Absorption ({absorb_buy_pct:.0f}% Buyers)")
        elif fp_coil_absorb:
            why_pre.append(f"Tight Coil ({int(max(8, (1.0 - comp_ratio) * 100))}%) + {absorb_buy_pct:.0f}% Buyer Absorption")
        elif absorb_buy_pct >= 52.5:
            why_pre.append(f"{absorb_buy_pct:.0f}% Taker Absorption")
        if rs_alpha_long and len(why_pre) < 3:
            why_pre.append(f"RS +{max(rs_15m, rs_5m):.1f}% vs BTC")
        if fp_early_vol and len(why_pre) < 3:
            why_pre.append(f"{eff_vol_mult:.1f}x Early Vol Wake-Up")
        if fp_short_trap and len(why_pre) < 3:
            why_pre.append(f"Shorts Trapped ({fund:+.3f}% Fund)")
        if fp_staircase and len(why_pre) < 3:
            why_pre.append("3-Bar Higher Lows > EMA21")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "PRE_PUMP_ACCUMULATION_LONG",
                "is_pre_pump": True,
                "badge": "🐋 SPRING ABSORPTION → LONG" if (spring_long and not fp_oi_long) else "🐋 PRE-PUMP LOADING → LONG",
                "score": min(93, sc),
                "readiness_pct": min(93, sc),
                "reason": " • ".join(why_pre[:3]),
                "playbook": "EARLY ENTRY BEFORE BREAKOUT: Accumulate resting limit at 5m EMA9/21 coil support; tight stop below 6-bar coil floor.",
            }
        )

    # ------------------------------------------------------------------
    # 0B. 🪤 PRE-DUMP STEALTH DISTRIBUTION SHORT (Crowded Longs + Seller Absorption / UTAD Before Breakdown)
    # ------------------------------------------------------------------
    max_chg15_pre_s = 1.80 if utad_short else 0.95
    not_already_dumped = (
        -1.80 <= chg15m <= max_chg15_pre_s
        and -0.95 <= k_5m_cur <= 0.32
        and chg24h > -24.0
        and 32.5 <= rsi5 <= 64.0
        and 12.0 <= pos24 <= 92.0
        and not lower_wick_spr
        and not spring_long
        and ((not has_kline_continuity) or er_12 >= 0.22 or comp_ratio <= 0.74 or utad_short)
    )
    ceiling_stalling_short = ((not above_vwap) and (ema_bear or lower_highs_3 or comp_ratio <= 0.76)) or utad_short or (ema_bear and lower_highs_3 and chg5m_dn <= -0.08)
    absorb_sell_pct = max(eff_sell_pct, sustained_sell_pct)
    fp_oi_short = (oi_d15m >= 0.95 or oi_d1h >= 1.95) and ((not above_vwap) or utad_short) and k_5m_cur <= 0.18 and chg15m <= 0.55
    fp_coil_distrib = (comp_ratio <= 0.76 or vol_squeeze_tight) and absorb_sell_pct >= 53.5
    fp_early_sell_vol = eff_vol_mult >= 1.40 and absorb_sell_pct >= 54.5 and -0.95 <= chg5m_dn <= -0.08
    fp_long_trap = (fund >= 0.016 or trapped_oi_reg == "TRAPPED_LONGS_UNDERWATER") and ((not above_vwap) or lower_highs_3 or utad_short) and absorb_sell_pct >= 52.0
    fp_lh_staircase = lower_highs_3 and ema_bear and sustained_sell_pct >= 52.8 and comp_ratio <= 0.85
    fp_cross_ex_short = mex_reg in ("HL_WHALES_SHORT_VS_BINANCE_LONGS", "BYBIT_LEADING_SHORT", "GLOBAL_4EX_OI_SURGE_BEAR")
    fp_cvd_or_utad = bear_cvd_exh or utad_short or sp_regime in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP") or sm_bias == "WHALES_SHORT_VS_CROWD" or fp_cross_ex_short
    fp_rs_weak = rs_weak_short and comp_ratio <= 0.80 and absorb_sell_pct >= 53.0
    has_real_whale_fuel_short = bool(fp_oi_short or fp_long_trap or fp_cvd_or_utad or fp_rs_weak or (fp_early_sell_vol and absorb_sell_pct >= 56.0))
    fp_short_cnt = sum((fp_oi_short, fp_coil_distrib, fp_early_sell_vol, fp_long_trap, fp_lh_staircase, fp_cvd_or_utad, fp_rs_weak))
    sub_8m_verified_short = (
        vol24 == 0.0
        or vol24 >= 8_000_000.0
        or (
            (oi_d1h >= 2.20 or oi_d15m >= 1.20 or utad_short)
            and (comp_ratio <= 0.74 or utad_short)
            and absorb_sell_pct >= 55.0
        )
    )
    strong_pre_short_catalyst = (
        fp_short_cnt >= 3
        or (utad_short and absorb_sell_pct >= 54.5)
        or (fp_cross_ex_short and comp_ratio <= 0.76 and absorb_sell_pct >= 53.2)
        or (fp_oi_short and (oi_d1h >= 2.40 or oi_d15m >= 1.30) and (comp_ratio <= 0.76 or absorb_sell_pct >= 54.5))
    )

    if (
        not veto_short_trap
        and not (box_4h_floor_trap and not utad_short)
        and not_already_dumped
        and ceiling_stalling_short
        and has_real_whale_fuel_short
        and sub_8m_verified_short
        and strong_pre_short_catalyst
    ):
        sc = 63 + min(5, fp_short_cnt) * 3
        sc += min(6, int(max(0.0, max(oi_d1h, oi_d15m * 1.8)) * 1.7)) if fp_oi_short else 0
        sc += 3 if comp_ratio <= 0.68 else (2 if comp_ratio <= 0.76 else 0)
        sc += min(5, int(max(0.0, absorb_sell_pct - 51.5) * 0.8))
        sc += 3 if fund >= 0.022 else 0
        sc += 3 if (coil_bot_prox or utad_short) else 0
        sc += 3 if rs_weak_short else 0
        why_ps: List[str] = []
        if utad_short:
            why_ps.append("5m Upthrust Sweep Rejection")
        if fp_oi_short:
            why_ps.append(f"OI +{max(oi_d1h, oi_d15m):.1f}% Stalling < VWAP")
        if bear_cvd_exh:
            why_ps.append(f"CVD Ask Ceiling ({absorb_sell_pct:.0f}% Sellers)")
        elif fp_coil_distrib:
            why_ps.append(f"Weak Coil + {absorb_sell_pct:.0f}% Seller Supply")
        elif absorb_sell_pct >= 52.5:
            why_ps.append(f"{absorb_sell_pct:.0f}% Taker Supply")
        if rs_weak_short and len(why_ps) < 3:
            why_ps.append(f"Weak RS {min(rs_15m, rs_5m):.1f}% vs BTC")
        if fp_long_trap and len(why_ps) < 3:
            why_ps.append(f"Crowded Longs (+{fund:.3f}% Fund)")
        if fp_early_sell_vol and len(why_ps) < 3:
            why_ps.append(f"{eff_vol_mult:.1f}x Supply Wake-Up")
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "PRE_DUMP_DISTRIBUTION_SHORT",
                "is_pre_pump": True,
                "badge": "🪤 UPTHRUST TRAP → SHORT" if (utad_short and not fp_oi_short) else "🪤 STEALTH DISTRIB → SHORT",
                "score": min(92, sc),
                "readiness_pct": min(92, sc),
                "reason": " • ".join(why_ps[:3]),
                "playbook": "EARLY SHORT BEFORE BREAKDOWN: Place resting ask near 5m EMA9/21 ceiling; tight stop above 6-bar coil high.",
            }
        )

    # ------------------------------------------------------------------
    # 0C. 🚀 WAVE-1 FRESH BASE BREAKOUT LONG (Catches Liquid & Mid-Cap Coins AT THE START of Expansion!)
    # ------------------------------------------------------------------
    brk_up_24 = bool(mc.get("breakout_up_24", False))
    brk_dn_24 = bool(mc.get("breakout_down_24", False))
    base_24_rng_pct = float(mc.get("base_24_rng_pct", mc.get("base_24_range_pct", 99.0)) or 99.0)
    net_flow_b = 0.58 * taker_buy_pct + 0.42 * sustained_buy_pct
    net_flow_s = 100.0 - net_flow_b
    trend_4h_st = str(st.get("trend_4h", "RANGE"))
    bias_1d_st = str(st.get("bias_1d", "NEUTRAL"))

    if (
        not veto_long_trap
        and not box_4h_ceiling_trap
        and not upper_wick_rej
        and not utad_short
        and -5.5 <= chg24h <= 9.0
        and 20.0 <= pos24 <= 92.0
        and abs(k_chg_1h) <= 2.65
        and 0.36 <= chg5m_up <= 1.85
        and chg15m >= 0.32
        and 46.0 <= rsi5 <= 71.5
        and abs(ema21_stretch_atr) <= 2.45
        and brk_up_24
        and base_24_rng_pct <= 3.85
        and above_vwap
        and ("clv_last" not in mc or clv_last >= 0.60)
        and eff_vol_mult >= 1.38
        and net_flow_b >= 53.0
        and not (trend_4h_st == "DOWNTREND" and bias_1d_st == "BEARISH" and rs_15m < 0.65)
    ):
        sc = 74
        sc += min(7, int(max(0.0, eff_vol_mult - 1.2) * 3.8))
        sc += 4 if brk_up_24 else 2
        sc += 4 if comp_ratio <= 0.72 else (2 if comp_ratio <= 0.80 else 0)
        sc += 4 if net_flow_b >= 55.0 else 2
        sc += 3 if (oi_d15m >= 0.60 or oi_d1h >= 1.10) else 0
        sc += 3 if rs_alpha_long else 0
        sc += 2 if base_24_rng_pct <= 2.50 else 0
        sc += 2 if vol24 >= 15_000_000.0 else 0
        why_w1 = [
            f"Wave-1 2h Base Break (+{chg5m_up:.2f}% 5m)",
            f"{eff_vol_mult:.1f}x Vol Surge",
            f"{net_flow_b:.0f}% Net Buyers",
        ]
        if oi_d15m >= 0.60 or oi_d1h >= 1.10:
            why_w1[2] = f"OI +{max(oi_d1h, oi_d15m):.1f}% + {net_flow_b:.0f}% Buyers"
        candidates.append(
            {
                "direction": "LONG",
                "stage": "IGNITING_NOW",
                "setup_type": "WAVE1_BASE_BREAKOUT_LONG",
                "badge": "🚀 WAVE-1 BREAKOUT → LONG",
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": " • ".join(why_w1),
                "playbook": "WAVE-1 FRESH EXPANSION: Enter LONG on breakout-lip / 5m EMA9 retest right as multi-hour base breaks.",
            }
        )

    # ------------------------------------------------------------------
    # 1A. 🌊 CONTINUOUS MULTI-CANDLE LONG TREND (Sustained Smooth Institutional Staircase — Zero Chop!)
    # ------------------------------------------------------------------
    # v6.3: Unlock active pumping leaders (+9%..+34% 24h near highs) & healthy EMA9 pullbacks while blocking RSI>=76.5/80 blow-offs & decelerating stalling tops!
    ema21_px_ref = float(mc.get("ema21", 0.0) or 0.0)
    ema21_dist_pct = (abs(px - ema21_px_ref) / ema21_px_ref * 100.0) if (ema21_px_ref > 0 and px > 0) else 0.0
    clv_last_ref = float(mc.get("clv_last", 0.5) or 0.5)
    flow_b12_pre = max(sustained_buy_pct, sustained_buy_pct_12)
    elite_smooth_long = (
        er_12 >= 0.50
        and (vol24 == 0.0 or vol24 >= 4_500_000.0)
        and ema21_dist_pct <= 3.35
        and k_chg_1h <= 6.20
        and (flow_b12_pre >= 52.5 or taker_buy_pct >= 53.2)
    )
    htf_macro_ok_long = not (trend_4h_st == "DOWNTREND" and bias_1d_st == "BEARISH" and not (rs_15m >= 0.85 and oi_d1h >= 1.80))
    not_parabolic_climax_long = (
        (vol24 == 0.0 or vol24 >= 2_000_000.0)
        and htf_macro_ok_long
        and eff_vol_mult >= 0.90
        and (chg24h < 32.0 or (vol24 >= 15_000_000.0 and chg24h < 44.0 and er_12 >= 0.52))
        and k_5m_cur <= 2.15
        and chg15m <= 3.85
        and ((ema21_dist_pct <= 2.65 and k_chg_1h <= 5.20) or elite_smooth_long)
        and not (rsi5 >= 76.5 and (chg24h >= 10.0 or k_chg_1h >= 3.3 or ema21_dist_pct >= 2.30 or clv_last_ref < 0.55))
        and not (pos24 >= 94.0 and chg24h >= 14.0 and rsi5 >= 73.5 and not brk_up_5m)
        and not (pos24 >= 97.5 and chg24h >= 20.0 and (rsi5 >= 74.5 or ema21_dist_pct >= 2.65))
    )
    min_15m_pace_l = max(
        0.20,
        k_chg_30m * (0.26 if (chg24h >= 14.0 and pos24 >= 88.0 and not brk_up_5m) else 0.18),
    )
    min_green_6_l = 3 if (bars_above_e21_8 >= 6 and er_12 >= 0.42) else 4
    max_alt_6_l = 4 if (bars_above_e21_8 >= 7 and er_12 >= 0.44) else 3
    if (
        has_kline_continuity
        and not veto_long_trap
        and not passive_beta_long
        and not box_4h_ceiling_trap
        and ((not has_htf_15m) or (htf_15m_bull and not htf_15m_chop) or (brk_up_5m and er_12 >= 0.48 and eff_vol_mult >= 1.35))
        and not_parabolic_climax_long
        and chg15m >= min_15m_pace_l
        and k_chg_30m >= 0.42
        and k_chg_1h >= 0.75
        and k_5m_cur >= -0.32
        and ("clv_last" not in mc or clv_last_ref >= 0.36 or k_5m_cur >= 0.05)
        and above_vwap
        and (ema_ribbon_bull or ema_bull)
        and e21_slope_30m_pct >= 0.13
        and (er_12 >= 0.36 or er_6 >= 0.44)
        and bars_above_e21_8 >= 6
        and green_bars_6 >= min_green_6_l
        and chop_alternations_6 <= max_alt_6_l
        and (flow_b12_pre >= 51.5 or taker_buy_pct >= 52.8 or oi_d1h >= 0.80)
        and rsi5 >= 44.0
        and not upper_wick_rej
        and not utad_short
    ):
        flow_b12 = flow_b12_pre
        sc = 72
        sc += min(10, int(er_12 * 14.0))
        sc += min(6, int(max(0.0, k_chg_1h - 0.8) * 2.0))
        sc += 4 if bars_above_e21_8 >= 7 else 2
        sc += 4 if flow_b12 >= 53.5 else (2 if flow_b12 >= 52.0 else 0)
        sc += 3 if oi_d1h >= 1.0 else 0
        sc += 4 if rs_alpha_long else 0
        candidates.append(
            {
                "direction": "LONG",
                "stage": "CONTINUOUS_TREND",
                "setup_type": "CONTINUOUS_TREND_LONG",
                "badge": "🌊 CONTINUOUS LONG",
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": (
                    f"Smooth 1h {k_chg_1h:+.1f}% (30m {k_chg_30m:+.1f}%) • "
                    f"{bars_above_e21_8}/8 Bars > EMA21 ({int(round(er_12 * 100))}% Smooth) • {flow_b12:.0f}% Buyers"
                ),
                "playbook": "CONTINUOUS UPTREND: Enter LONG on shallow 5m EMA9 pullback; trail stop below rising EMA21 spine.",
            }
        )

    # ------------------------------------------------------------------
    # 1. ⚡ IGNITING LONG NOW (Verified Volume + Buyer + Close Quality — Zero Fakeout Wick Chasing!)
    # ------------------------------------------------------------------
    fresh_up_vel = (
        (chg5m_up >= 0.65 and chg15m >= 0.60 and (brk_up_5m or eff_vol_mult >= 1.35))
        or (chg1m >= 0.45 and chg5m_up >= 0.55 and eff_vol_mult >= 1.35)
        or (chg5m_up >= 1.25 and k_5m_cur >= -0.25)
        or (brk_up_5m and chg5m_up >= 0.45 and eff_vol_mult >= 1.30)
    )
    vwap_or_force_reclaim_long = (
        above_vwap
        or (brk_up_5m and chg5m_up >= 0.85 and eff_buy_pct >= 53.8)
        or (chg5m_up >= 1.30 and chg15m >= 0.85 and eff_buy_pct >= 54.0 and eff_vol_mult >= 1.45)
    )
    clv_ok_long = ("clv_last" not in mc) or clv_last >= 0.54 or k_5m_impulse >= 1.50
    healthy_long_structure = (
        chg24h < 68.0
        and rsi5 < 78.0
        and ema21_stretch_atr < 2.40
        and chg5m_up < 4.20
        and clv_ok_long
        and not upper_wick_rej
        and not utad_short
        and not box_4h_ceiling_trap
        and not bool(mc.get("two_sided_whipsaw_bar"))
        and (off_hi >= -11.0 or pos24 >= 55.0 or brk_up_5m or chg5m_up >= 1.30)
    )
    buyer_backed = (eff_buy_pct >= 52.8 and sustained_buy_pct >= 51.0 and eff_vol_mult >= 1.25) or (eff_vol_mult >= 1.65 and eff_buy_pct >= 52.0) or s_liq >= 4000.0
    if not veto_long_trap and fresh_up_vel and vwap_or_force_reclaim_long and healthy_long_structure and buyer_backed:
        sc = 66
        sc += min(9, int(min(chg5m_up, 1.95) * 4.2 + max(0.0, min(chg1m, 0.8)) * 2.5))
        sc += min(9, int(max(0.0, min(eff_vol_mult, 3.2) - 1.0) * 4.0))
        sc += 6 if brk_up_5m else (4 if pos24 >= 74.0 else 0)
        sc += 5 if eff_buy_pct >= 54.5 else 0
        sc += 4 if (2.5 <= chg24h <= 38.0 and ema_bull) else 0
        sc += 4 if fund <= 0.012 else 0
        sc += 4 if rs_alpha_long else (-6 if passive_beta_long else 0)
        sc += 3 if clv_last >= 0.72 else 0
        if has_kline_continuity:
            if er_12 >= 0.36 and bars_above_e21_8 >= 6:
                sc += 4
            elif k_chg_1h <= -1.50 and not (brk_up_5m and eff_vol_mult >= 1.80):
                sc -= 9
        if ema21_stretch_atr >= 2.25 or rsi5 >= 75.5 or chg5m_up >= 2.85:
            sc -= 12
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
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Enter LONG on tight breakout-lip / 5m EMA9 retest; buyers & volume expanding upward.",
            }
        )

    # ------------------------------------------------------------------
    # 2. 🔋 COILING / BULL-FLAG FOR LONG (De-Noised: Unlocks +8.5%..+55% Pumping Leaders Consolidating Above EMA9/21!)
    # ------------------------------------------------------------------
    coiling_near_highs = 60.0 <= pos24 <= 99.8 and above_vwap and -0.85 <= chg15m <= 3.40 and chg24h < 75.0 and not box_4h_ceiling_trap
    is_hot_leader_flag = (
        chg24h >= 8.5
        and (vol24 == 0.0 or vol24 >= 4_000_000.0)
        and pos24 >= 62.0
        and ema_bull
        and k_5m_cur >= -0.60
        and ((not has_kline_continuity) or er_12 >= 0.28 or green_bars_6 >= 3)
    )
    stealth_accumulation = (
        is_hot_leader_flag
        or (comp_ratio <= 0.75 and ema_bull and max(eff_buy_pct, sustained_buy_pct) >= 52.8)
        or (comp_ratio <= 0.78 and eff_buy_pct >= 54.5 and eff_vol_mult >= 1.25 and chg5m_up >= 0.15)
        or (comp_ratio <= 0.78 and oi_d1h >= 1.35 and chg5m_up >= 0.08 and max(eff_buy_pct, sustained_buy_pct) >= 52.5)
    )
    if not veto_long_trap and coiling_near_highs and stealth_accumulation and rsi5 < 76.0:
        sc = 61
        sc += 9 if is_hot_leader_flag else 0
        sc += 7 if comp_ratio <= 0.74 else (4 if comp_ratio <= 0.84 else (2 if is_hot_leader_flag else 0))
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
    # 3. 🌱 SWEEP & RECLAIM LONG (v6.2: Strict Wyckoff Spring / Wick Reclaim Above EMA9 — Zero Dead-Cat Downtrend Bounces!)
    # ------------------------------------------------------------------
    ema9_swp_l = float(mc.get("ema9", 0.0) or 0.0)
    reclaimed_ema9_l = (ema9_swp_l <= 0.0) or (px >= ema9_swp_l * 0.999)
    has_spring_or_wick_l = spring_long or lower_wick_spr or ("spring_reclaim_long" not in mc and "lower_wick_spring" not in mc and eff_vol_mult >= 1.65)
    if (
        not veto_long_trap
        and (chg24h <= -2.0 or pos24 <= 46.0)
        and chg5m_up >= 0.58
        and chg15m >= 0.38
        and ("k_chg_5m_cur" not in mc or k_5m_cur >= 0.18)
        and ("clv_last" not in mc or clv_last >= 0.56)
        and reclaimed_ema9_l
        and has_spring_or_wick_l
        and ((eff_buy_pct >= 53.8 and eff_vol_mult >= 1.30) or eff_vol_mult >= 1.65 or spring_long)
    ):
        sc = 64 + min(12, int(chg5m_up * 4.8)) + (6 if eff_buy_pct >= 55.0 else 2) + (5 if fund <= -0.01 else 0) + (3 if eff_vol_mult >= 1.6 else 0)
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
        2.5 <= chg24h <= 34.0
        and 28.0 <= pos24 <= 68.0
        and -7.5 <= off_hi <= -1.0
        and 38.0 <= rsi5 <= 64.0
        and ((not has_kline_continuity) or (er_12 >= 0.24 and k_chg_1h >= -0.45))
    )
    dip_buyers_stepping_in = (
        chg5m_up >= 0.28
        and chg15m >= -0.45
        and above_vwap
        and (ema_bull or bull_cvd_abs)
        and eff_buy_pct >= 52.2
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
    # 4A. 🌊 CONTINUOUS MULTI-CANDLE SHORT TREND (Sustained Smooth Institutional Downtrend — Zero Chop!)
    # ------------------------------------------------------------------
    # v6.3: Unlock steady institutional downtrends (>=0.94x vol + verified 12-bar supply or OI/funding/RS) while still blocking hollow counter-4H drifts!
    flow_s12_pre = max(sustained_sell_pct, sustained_sell_pct_12)
    elite_smooth_short = (
        er_12 >= 0.50
        and (vol24 == 0.0 or vol24 >= 4_500_000.0)
        and ema21_dist_pct <= 3.35
        and k_chg_1h >= -6.20
        and (flow_s12_pre >= 52.8 or (100.0 - taker_buy_pct) >= 53.5)
    )
    htf_macro_ok_short = not (trend_4h_st == "UPTREND" and (bias_1d_st == "BULLISH" or rs_15m > -0.60))
    short_supply_catalyst = bool(
        oi_d15m >= 0.35
        or oi_d1h >= 0.75
        or fund >= 0.014
        or rs_15m <= -0.40
        or sp_regime in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP")
        or (flow_s12_pre >= 53.0 and er_12 >= 0.44 and bars_below_e21_8 >= 7)
    )
    liq_or_oi_ok_short = (
        vol24 == 0.0
        or vol24 >= 3_000_000.0
        or (oi_d1h >= 1.20 and eff_vol_mult >= 1.15)
        or (flow_s12_pre >= 53.5 and er_12 >= 0.48)
    )
    not_parabolic_climax_short = (
        (vol24 == 0.0 or vol24 >= 2_000_000.0)
        and liq_or_oi_ok_short
        and htf_macro_ok_short
        and short_supply_catalyst
        and eff_vol_mult >= 0.94
        and (chg24h > -30.0 or (vol24 >= 15_000_000.0 and chg24h > -40.0 and er_12 >= 0.52))
        and k_5m_cur >= -2.10
        and chg15m >= -3.65
        and ((ema21_dist_pct <= 2.45 and k_chg_1h >= -4.80) or elite_smooth_short)
        and not (rsi5 <= 24.5 and not elite_smooth_short and (chg24h <= -10.0 or k_chg_1h <= -3.3 or ema21_dist_pct >= 2.25 or clv_last_ref > 0.45))
        and not (rsi5 <= 21.5)
        and not (pos24 <= 7.0 and chg24h <= -13.0 and rsi5 <= 27.0 and not brk_dn_5m and not elite_smooth_short)
        and not (pos24 <= 3.0 and chg24h <= -14.0 and rsi5 <= 26.5)
    )
    max_15m_pace_s = min(
        -0.20,
        k_chg_30m * (0.26 if (chg24h <= -14.0 and pos24 <= 12.0 and not brk_dn_5m) else 0.18),
    )
    min_red_6_s = 3 if (bars_below_e21_8 >= 6 and er_12 >= 0.42) else 4
    max_alt_6_s = 4 if (bars_below_e21_8 >= 7 and er_12 >= 0.44) else 3
    if (
        has_kline_continuity
        and not veto_short_trap
        and not passive_beta_short
        and not box_4h_floor_trap
        and ((not has_htf_15m) or (htf_15m_bear and not htf_15m_chop) or (brk_dn_5m and er_12 >= 0.48 and eff_vol_mult >= 1.35))
        and not_parabolic_climax_short
        and chg15m <= max_15m_pace_s
        and k_chg_30m <= -0.42
        and k_chg_1h <= -0.75
        and k_5m_cur <= 0.30
        and ("clv_last" not in mc or clv_last_ref <= 0.64 or k_5m_cur <= -0.05)
        and (not above_vwap)
        and (ema_ribbon_bear or ema_bear)
        and e21_slope_30m_pct <= -0.13
        and (er_12 >= 0.36 or er_6 >= 0.44)
        and bars_below_e21_8 >= 6
        and red_bars_6 >= min_red_6_s
        and chop_alternations_6 <= max_alt_6_s
        and (flow_s12_pre >= 52.0 or (100.0 - taker_buy_pct) >= 53.0 or fund >= 0.016)
        and rsi5 <= 56.0
        and not lower_wick_spr
        and not spring_long
    ):
        flow_s12 = flow_s12_pre
        sc = 72
        sc += min(10, int(er_12 * 14.0))
        sc += min(6, int(max(0.0, abs(k_chg_1h) - 0.8) * 2.0))
        sc += 4 if bars_below_e21_8 >= 7 else 2
        sc += 4 if flow_s12 >= 53.5 else (2 if flow_s12 >= 52.0 else 0)
        sc += 3 if fund >= 0.015 else 0
        sc += 4 if rs_weak_short else 0
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "CONTINUOUS_TREND",
                "setup_type": "CONTINUOUS_TREND_SHORT",
                "badge": "🌊 CONTINUOUS SHORT",
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": (
                    f"Smooth 1h {k_chg_1h:+.1f}% (30m {k_chg_30m:+.1f}%) • "
                    f"{bars_below_e21_8}/8 Bars < EMA21 ({int(round(er_12 * 100))}% Smooth) • {flow_s12:.0f}% Sellers"
                ),
                "playbook": "CONTINUOUS DOWNTREND: Enter SHORT on shallow 5m EMA9 lower-high bounce; trail stop above falling EMA21 spine.",
            }
        )

    # ------------------------------------------------------------------
    # 4B. 🩸 WAVE-1 FRESH BASE BREAKDOWN SHORT (True Tight 2h Box Crack Only — Never Shorts Already-Dumped Bottoms!)
    # ------------------------------------------------------------------
    if (
        not veto_short_trap
        and not box_4h_floor_trap
        and not lower_wick_spr
        and not spring_long
        and -8.5 <= chg24h <= 5.5
        and 20.0 <= pos24 <= 80.0
        and abs(k_chg_1h) <= 2.65
        and -1.85 <= chg5m_dn <= -0.36
        and chg15m <= -0.32
        and 30.0 <= rsi5 <= 54.0
        and abs(ema21_stretch_atr) <= 2.45
        and brk_dn_24
        and base_24_rng_pct <= 3.85
        and (not above_vwap)
        and ("clv_last" not in mc or clv_last <= 0.40)
        and eff_vol_mult >= 1.38
        and net_flow_s >= 53.0
        and not (trend_4h_st == "UPTREND" and bias_1d_st == "BULLISH" and rs_15m > -0.65)
    ):
        sc = 74
        sc += min(7, int(max(0.0, eff_vol_mult - 1.2) * 3.8))
        sc += 4 if brk_dn_24 else 2
        sc += 4 if comp_ratio <= 0.72 else (2 if comp_ratio <= 0.80 else 0)
        sc += 4 if net_flow_s >= 55.0 else 2
        sc += 3 if (oi_d15m >= 0.60 or oi_d1h >= 1.10 or fund >= 0.015) else 0
        sc += 3 if rs_weak_short else 0
        sc += 2 if base_24_rng_pct <= 2.50 else 0
        sc += 2 if vol24 >= 15_000_000.0 else 0
        why_w1s = [
            f"Wave-1 2h Floor Crack ({chg5m_dn:+.2f}% 5m)",
            f"{eff_vol_mult:.1f}x Dump Vol",
            f"{net_flow_s:.0f}% Net Sellers",
        ]
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "IGNITING_NOW",
                "setup_type": "WAVE1_BASE_BREAKDOWN_SHORT",
                "badge": "🩸 WAVE-1 BREAKDOWN → SHORT",
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": " • ".join(why_w1s),
                "playbook": "WAVE-1 FRESH BREAKDOWN: Enter SHORT on broken floor / 5m EMA9 retest right as multi-hour support cracks.",
            }
        )

    # ------------------------------------------------------------------
    # 4. 🩸 DUMPING SHORT NOW (Verified Dump Volume + Sellers + Close Quality — Zero Oversold Bottom Chasing!)
    # ------------------------------------------------------------------
    fresh_dn_vel = (
        (chg5m_dn <= -0.65 and chg15m <= -0.60 and (brk_dn_5m or eff_vol_mult >= 1.35))
        or (chg1m <= -0.45 and chg5m_dn <= -0.55 and eff_vol_mult >= 1.35)
        or (chg5m_dn <= -1.25 and k_5m_cur <= 0.25)
        or (brk_dn_5m and chg5m_dn <= -0.45 and eff_vol_mult >= 1.30)
    )
    vwap_or_force_crack_short = (
        (not above_vwap)
        or off_hi <= -2.2
        or (brk_dn_5m and chg5m_dn <= -0.85 and eff_sell_pct >= 53.8)
        or (chg5m_dn <= -1.30 and chg15m <= -0.85 and eff_sell_pct >= 54.0 and eff_vol_mult >= 1.45)
    )
    clv_ok_short = ("clv_last" not in mc) or clv_last <= 0.46 or k_5m_impulse <= -1.50
    not_oversold_dn = (
        clv_ok_short
        and ema21_stretch_atr > -2.40
        and chg5m_dn > -4.20
        and not lower_wick_spr
        and not spring_long
        and not box_4h_floor_trap
        and not bool(mc.get("two_sided_whipsaw_bar"))
        and ((chg24h > -55.0 and rsi5 > 22.0 and (off_lo >= 1.0 or pos24 <= 48.0 or off_hi <= -2.2)) or (brk_dn_5m and rsi5 > 22.0))
    )
    seller_backed = (eff_sell_pct >= 52.8 and sustained_sell_pct >= 51.0 and eff_vol_mult >= 1.25) or (eff_vol_mult >= 1.65 and eff_sell_pct >= 52.0) or l_liq >= 4000.0
    if not veto_short_trap and fresh_dn_vel and vwap_or_force_crack_short and not_oversold_dn and seller_backed:
        sc = 66
        sc += min(9, int(min(abs(chg5m_dn), 1.95) * 4.2 + min(abs(min(0.0, chg1m)), 0.8) * 2.5))
        sc += min(9, int(max(0.0, min(eff_vol_mult, 3.2) - 1.0) * 4.0))
        sc += 6 if brk_dn_5m else (4 if pos24 <= 28.0 else 0)
        sc += 5 if eff_sell_pct >= 54.5 else 0
        sc += 5 if fund >= 0.015 else 0
        sc += 4 if rs_weak_short else (-6 if passive_beta_short else 0)
        sc += 3 if ("clv_last" in mc and clv_last <= 0.28) else 0
        if has_kline_continuity:
            if er_12 >= 0.36 and bars_below_e21_8 >= 6:
                sc += 4
            elif k_chg_1h >= 1.50 and not (brk_dn_5m and eff_vol_mult >= 1.80):
                sc -= 9
        if ema21_stretch_atr <= -2.25 or rsi5 <= 24.5 or chg5m_dn <= -2.85:
            sc -= 12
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
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Enter SHORT on tight breakdown-lip / 5m EMA9 retest; ride forced long liquidations into lower SSL.",
            }
        )

    # ------------------------------------------------------------------
    # 5. ⚠️ COILING FOR SHORT (De-Noised: Unlocks -8.5%..-48% Bear-Flag Continuations Below EMA9/21!)
    # ------------------------------------------------------------------
    coiling_near_lows = 0.2 <= pos24 <= 38.0 and (not above_vwap) and -3.2 <= chg15m <= 0.35 and chg24h > -52.0 and not box_4h_floor_trap
    is_bear_flag = (
        chg24h <= -8.5
        and (vol24 == 0.0 or vol24 >= 4_000_000.0)
        and pos24 <= 38.0
        and ema_bear
        and k_5m_cur <= 0.50
        and ((not has_kline_continuity) or er_12 >= 0.28 or red_bars_6 >= 3)
    )
    stealth_distribution = (
        is_bear_flag
        or (comp_ratio <= 0.75 and ema_bear and max(eff_sell_pct, sustained_sell_pct) >= 52.8)
        or (comp_ratio <= 0.78 and eff_sell_pct >= 54.5 and eff_vol_mult >= 1.25 and chg5m_dn <= -0.15)
        or (comp_ratio <= 0.78 and oi_d1h >= 1.35 and chg5m_dn <= -0.08 and max(eff_sell_pct, sustained_sell_pct) >= 52.5)
    )
    if not veto_short_trap and coiling_near_lows and stealth_distribution and rsi5 > 24.0:
        sc = 61 + (8 if is_bear_flag else 0)
        sc += 7 if comp_ratio <= 0.74 else (4 if comp_ratio <= 0.84 else (2 if is_bear_flag else 0))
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
                "setup_type": "BEAR_FLAG_COIL_SHORT" if is_bear_flag else "PRE_BREAKDOWN_COIL_SHORT",
                "badge": "⚠️ BEAR-FLAG → NEXT SHORT" if is_bear_flag else "⚠️ WEAK COIL → NEXT SHORT",
                "score": min(94, sc),
                "readiness_pct": min(94, sc),
                "reason": " • ".join(why[:3]),
                "playbook": "Prepare SHORT near EMA9/VWAP rejection before local support floor gives way.",
            }
        )

    # ------------------------------------------------------------------
    # 6. 🥀 PUMP REJECTION SHORT (v6.2: Strict UTAD / Upper-Wick Rejection Below EMA9 — Zero Strong-Leader Fades!)
    # ------------------------------------------------------------------
    ema9_swp_s = float(mc.get("ema9", 0.0) or 0.0)
    rejected_ema9_s = (ema9_swp_s <= 0.0) or (px <= ema9_swp_s * 1.001)
    has_utad_or_wick_s = utad_short or upper_wick_rej or ("upthrust_trap_short" not in mc and "upper_wick_rejection" not in mc and eff_vol_mult >= 1.65)
    if (
        not veto_short_trap
        and (chg24h >= 2.5 or (off_hi <= -2.0 and pos24 >= 54.0))
        and chg5m_dn <= -0.58
        and chg15m <= -0.42
        and ("k_chg_5m_cur" not in mc or k_5m_cur <= -0.18)
        and ("clv_last" not in mc or clv_last <= 0.44)
        and rejected_ema9_s
        and has_utad_or_wick_s
        and ((eff_sell_pct >= 53.8 and eff_vol_mult >= 1.30) or eff_vol_mult >= 1.65 or utad_short)
    ):
        sc = 64 + min(12, int(abs(chg5m_dn) * 4.6)) + (6 if eff_sell_pct >= 55.0 else 2) + (6 if fund >= 0.015 else 0) + (3 if eff_vol_mult >= 1.6 else 0)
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
        -34.0 <= chg24h <= -2.5
        and 32.0 <= pos24 <= 72.0
        and 1.0 <= off_lo <= 7.5
        and 36.0 <= rsi5 <= 62.0
        and ((not has_kline_continuity) or (er_12 >= 0.24 and k_chg_1h <= 0.45))
    )
    bounce_sellers_stepping_in = (
        chg5m_dn <= -0.28
        and chg15m <= 0.45
        and (not above_vwap)
        and (ema_bear or bear_cvd_exh)
        and eff_sell_pct >= 52.2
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

    candidates.sort(
        key=lambda c: (
            int(c["score"]),
            1 if (c.get("is_pre_pump") or str(c.get("setup_type", "")).startswith("WAVE1_")) else 0,
        ),
        reverse=True,
    )
    winner = candidates[0]
    if "is_pre_pump" not in winner:
        winner["is_pre_pump"] = False
    primary_out = _apply_institutional_post_overlays(winner, st, mc)
    if len(candidates) > 1:
        alt_list: List[Dict[str, Any]] = []
        for alt_c in candidates[1:]:
            if "is_pre_pump" not in alt_c:
                alt_c = {**alt_c, "is_pre_pump": False}
            ov_alt = _apply_institutional_post_overlays(alt_c, st, mc)
            if ov_alt.get("direction") != "NEUTRAL":
                alt_list.append(ov_alt)
        # Prefer confirmed trend/breakout candidates over passive pre-coils during pure-mode fallback
        alt_list.sort(key=lambda c: (0 if c.get("is_pre_pump") else 1, int(c.get("score", 0))), reverse=True)
        primary_out["alt_candidates"] = alt_list
    return primary_out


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
        "is_pre_pump": False,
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
    fund = equiv_8h_funding(
        float(st.get("funding_rate_pct", 0.0) or 0.0),
        st.get("funding_interval_hours", 8),
    )
    oi_d5m = float(st.get("oi_delta_5m_pct", 0.0) or 0.0)
    oi_d15m = float(st.get("oi_delta_15m_pct", 0.0) or 0.0)
    oi_d1h = float(st.get("oi_delta_1h_pct", 0.0) or 0.0)

    has_range = hi24 > lo24 > 0
    pos24 = ((px - lo24) / (hi24 - lo24) * 100.0) if has_range else 50.0
    off_hi = ((px - hi24) / hi24 * 100.0) if (hi24 > 0) else 0.0
    above_vwap = (px >= vwap24) if vwap24 > 0 else (chg24h >= 0)

    mc = micro or {}
    k_5m_cur = float(mc.get("k_chg_5m_cur", 0.0) or 0.0)
    k_5m_imp = float(mc.get("k_chg_5m_impulse", 0.0) or 0.0)
    k_15m = float(mc.get("k_chg_15m", 0.0) or 0.0)

    prev_rej_up_m = bool(mc.get("prev_bar_rejected_up", False))
    prev_rej_dn_m = bool(mc.get("prev_bar_rejected_dn", False))
    chg5m_up = max(ring_5m, k_5m_cur, k_5m_imp if (k_5m_cur >= -0.22 and not prev_rej_up_m) else ring_5m)
    chg5m_dn = min(ring_5m, k_5m_cur, k_5m_imp if (k_5m_cur <= 0.22 and not prev_rej_dn_m) else ring_5m)
    chg15m = k_15m if abs(k_15m) > abs(ring_15m) else ring_15m

    rvol5 = float(mc.get("rvol_5m", max(vol_pace, float(st.get("rvol_15m", 1.0) or 1.0))) or 1.0)
    eff_vol = max(vol_pace, rvol5)
    tb_pct = float(mc.get("taker_buy_pct", 50.0) or 50.0)
    sus_tb = float(mc.get("sustained_buy_pct_6", tb_pct) or tb_pct)
    imp_tb = float(mc.get("impulse_taker_buy_pct", tb_pct) or tb_pct)
    imp_ts_low = float(mc.get("impulse_taker_sell_low_pct", tb_pct) or tb_pct)
    eff_buy = max(tb_pct, imp_tb) if chg5m_up > 0.20 else tb_pct
    eff_sell = max(100.0 - tb_pct, 100.0 - imp_ts_low) if chg5m_dn < -0.20 else (100.0 - tb_pct)
    sus_sell = 100.0 - sus_tb

    comp_ratio = float(mc.get("compression_ratio", 1.0) or 1.0)
    brk_up = bool(mc.get("breakout_up_12", False))
    brk_dn = bool(mc.get("breakout_down_12", False))
    ema_bull = bool(mc.get("ema_bull_stack", above_vwap and chg15m >= 0))
    ema_bear = bool(mc.get("ema_bear_stack", (not above_vwap) and chg15m <= 0))
    higher_lows_3 = bool(mc.get("higher_lows_3", False))
    lower_highs_3 = bool(mc.get("lower_highs_3", False))
    rsi5 = float(mc.get("rsi_5m", st.get("rsi_15m", 50.0)) or 50.0)

    upper_wick_m = bool(mc.get("upper_wick_rejection", False))
    lower_wick_m = bool(mc.get("lower_wick_spring", False))
    bull_cvd_m = bool(mc.get("bull_cvd_absorption", False))
    bear_cvd_m = bool(mc.get("bear_cvd_exhaustion", False))
    spring_m = bool(mc.get("spring_reclaim_long", False))
    utad_m = bool(mc.get("upthrust_trap_short", False))
    rs_15m_m = float(st.get("rs_15m_vs_btc", 0.0) or 0.0)
    btc_15m_m = float(st.get("btc_change_15m_pct", 0.0) or 0.0)
    rs_alpha_m = rs_15m_m >= 0.45 and btc_15m_m <= 0.25
    rs_weak_m = rs_15m_m <= -0.45 and btc_15m_m >= -0.25
    trapped_m = str(st.get("trapped_oi_regime", "NONE"))
    sp_reg_m = str(st.get("spot_perp_regime", "NEUTRAL"))

    sq_phase = str((st.get("squeeze_intel") or {}).get("phase", "NEUTRAL"))
    veto_long = sq_phase == "FIRING_LONG_SQUEEZE" or fund >= 0.080 or (chg24h >= 42.0 and rsi5 >= 78.0) or upper_wick_m or utad_m
    veto_short = (sq_phase == "FIRING_SHORT_SQUEEZE" and off_hi > -5.0) or (fund <= -0.060 and chg15m > -1.5) or lower_wick_m or spring_m

    candidates: List[Dict[str, Any]] = []

    # 0A. 🐋 MAJOR PRE-PUMP LOADING → LONG (Institutional OI Buildup + Tight Coil / CVD / Spring Absorption Before Move!)
    maj_quiet_long = -2.4 <= chg15m <= 1.05 and -0.30 <= k_5m_cur <= 0.70 and 20.0 <= pos24 <= 88.0 and 38.0 <= rsi5 <= 67.5
    maj_absorb_b = max(eff_buy, sus_tb)
    mfp_oi_l = (oi_d15m >= 0.70 or oi_d1h >= 1.50 or oi_d5m >= 0.40) and k_5m_cur >= -0.20
    mfp_coil_l = comp_ratio <= 0.80 and maj_absorb_b >= 52.8
    mfp_fund_l = (fund <= -0.012 or trapped_m == "TRAPPED_SHORTS_UNDERWATER") and (above_vwap or higher_lows_3 or spring_m) and maj_absorb_b >= 51.2
    mfp_hl_l = higher_lows_3 and ema_bull and sus_tb >= 52.0 and comp_ratio <= 0.90
    mfp_cvd_l = bull_cvd_m or spring_m or sp_reg_m in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT") or rs_alpha_m
    has_maj_fuel_l = bool(mfp_oi_l or mfp_fund_l or mfp_cvd_l)
    mfp_l_cnt = sum((mfp_oi_l, mfp_coil_l, mfp_fund_l, mfp_hl_l, mfp_cvd_l))
    if not veto_long and maj_quiet_long and has_maj_fuel_l and (above_vwap or ema_bull or higher_lows_3 or spring_m) and mfp_l_cnt >= 2:
        sc = 68 + min(5, mfp_l_cnt) * 4 + min(8, int(max(0.0, max(oi_d1h, oi_d15m * 1.8)) * 2.2)) + (4 if comp_ratio <= 0.70 else 2) + (3 if rs_alpha_m else 0)
        why_ml = []
        if spring_m:
            why_ml.append("5m Spring Reclaim")
        if mfp_oi_l:
            why_ml.append(f"OI +{max(oi_d1h, oi_d15m):.1f}% Whale Loading")
        if bull_cvd_m:
            why_ml.append(f"CVD Bid Absorption ({maj_absorb_b:.0f}% Buyers)")
        elif mfp_coil_l:
            why_ml.append(f"Tight Coil + {maj_absorb_b:.0f}% Buyers")
        if rs_alpha_m and len(why_ml) < 3:
            why_ml.append(f"RS +{rs_15m_m:.1f}% vs BTC")
        if mfp_fund_l and len(why_ml) < 3:
            why_ml.append(f"Neg Fund {fund:+.3f}%")
        if mfp_hl_l and len(why_ml) < 3:
            why_ml.append("Higher-Low Base > EMA21")
        candidates.append(
            {
                "direction": "LONG",
                "stage": "GETTING_READY",
                "setup_type": "MAJOR_PRE_PUMP_LONG",
                "is_pre_pump": True,
                "badge": "🐋 MAJOR PRE-PUMP → LONG",
                "score": min(97, sc),
                "readiness_pct": min(97, sc),
                "reason": " • ".join(why_ml[:3]),
                "playbook": "Accumulate resting LONG at 5m EMA9/21 coil support before institutional breakout.",
            }
        )

    # 0B. 🪤 MAJOR STEALTH DISTRIB → SHORT
    maj_quiet_short = -1.05 <= chg15m <= 2.4 and -0.70 <= k_5m_cur <= 0.30 and 12.0 <= pos24 <= 90.0 and 32.5 <= rsi5 <= 65.0
    maj_absorb_s = max(eff_sell, sus_sell)
    mfp_oi_s = (oi_d15m >= 0.75 or oi_d1h >= 1.60) and ((not above_vwap) or utad_m) and k_5m_cur <= 0.20
    mfp_coil_s = comp_ratio <= 0.80 and maj_absorb_s >= 53.0
    mfp_fund_s = (fund >= 0.015 or trapped_m == "TRAPPED_LONGS_UNDERWATER") and ((not above_vwap) or lower_highs_3 or utad_m) and maj_absorb_s >= 51.5
    mfp_lh_s = lower_highs_3 and ema_bear and sus_sell >= 52.0 and comp_ratio <= 0.90
    mfp_cvd_s = bear_cvd_m or utad_m or sp_reg_m in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP") or rs_weak_m
    has_maj_fuel_s = bool(mfp_oi_s or mfp_fund_s or mfp_cvd_s)
    mfp_s_cnt = sum((mfp_oi_s, mfp_coil_s, mfp_fund_s, mfp_lh_s, mfp_cvd_s))
    if not veto_short and maj_quiet_short and has_maj_fuel_s and ((not above_vwap) or ema_bear or lower_highs_3 or utad_m) and mfp_s_cnt >= 2:
        sc = 68 + min(5, mfp_s_cnt) * 4 + (4 if comp_ratio <= 0.70 else 2) + (4 if fund >= 0.02 else 0) + (3 if rs_weak_m else 0)
        why_ms = []
        if utad_m:
            why_ms.append("5m Upthrust Trap")
        if mfp_oi_s:
            why_ms.append(f"OI +{max(oi_d1h, oi_d15m):.1f}% Stalling < VWAP")
        if bear_cvd_m:
            why_ms.append(f"CVD Ask Ceiling ({maj_absorb_s:.0f}% Sellers)")
        elif mfp_coil_s:
            why_ms.append(f"Weak Coil + {maj_absorb_s:.0f}% Sellers")
        if rs_weak_m and len(why_ms) < 3:
            why_ms.append(f"Weak RS {rs_15m_m:.1f}% vs BTC")
        if mfp_fund_s and len(why_ms) < 3:
            why_ms.append(f"Crowded +{fund:.3f}% Fund")
        candidates.append(
            {
                "direction": "SHORT",
                "stage": "GETTING_READY",
                "setup_type": "MAJOR_PRE_DUMP_SHORT",
                "is_pre_pump": True,
                "badge": "🪤 MAJOR DISTRIB → SHORT",
                "score": min(96, sc),
                "readiness_pct": min(96, sc),
                "reason": " • ".join(why_ms[:3]),
                "playbook": "Place resting SHORT ask at 5m EMA9/21 ceiling before institutional breakdown.",
            }
        )

    # 1. ⚡ LIQUID BREAKOUT LONG
    if (
        not veto_long
        and ((chg5m_up >= 0.42 and chg15m >= 0.45) or (brk_up and chg5m_up >= 0.25))
        and (above_vwap or (brk_up and chg5m_up >= 0.70 and eff_buy >= 53.5))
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
        not veto_long
        and (chg15m >= 0.85 or (chg24h >= 1.8 and chg5m_up >= 0.20 and chg15m >= 0.35))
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
        not veto_long
        and pos24 <= 46.0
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
        not veto_long
        and 54.0 <= pos24 <= 94.0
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
        not veto_short
        and ((chg5m_dn <= -0.42 and chg15m <= -0.45) or (brk_dn and chg5m_dn <= -0.25))
        and ((not above_vwap) or off_hi <= -2.0 or (brk_dn and chg5m_dn <= -0.70 and eff_sell >= 53.5))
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
        not veto_short
        and (chg15m <= -0.85 or (chg24h <= -1.8 and chg5m_dn <= -0.20 and chg15m <= -0.35))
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
        not veto_short
        and pos24 >= 54.0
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
        not veto_short
        and 6.0 <= pos24 <= 46.0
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
    candidates.sort(
        key=lambda c: (
            int(c["score"]),
            1 if (c.get("is_pre_pump") or str(c.get("setup_type", "")).startswith("WAVE1_")) else 0,
        ),
        reverse=True,
    )
    win_m = candidates[0]
    if "is_pre_pump" not in win_m:
        win_m["is_pre_pump"] = False
    return _apply_institutional_post_overlays(win_m, st, mc)


class MarketDirectionalMoverEngine:
    """
    Zero-Blind-Spot Whole-Market Next-Long, Next-Short & Pre-Pump Accumulation Engine:
      1) Subscribes to sharded live `<symbol>@kline_5m` WebSockets across 100% of active USDT Perpetuals (0 REST weight!).
      2) Runs a background Round-Robin 5m History Seeder + 1-weight `/fapi/v1/openInterest` Ring Sweeper across ALL coins
         so no mid-cap or small-cap coin (e.g. DYMUSDT, TAGUSDT) is ever ignored while sitting quietly in a pre-pump base.
      3) Ranks Pre-Pump Whale Accumulation (`🐋 PRE-PUMP LOADING`) & Coiling Setups FIRST and filters weak <70 score noise.
    """

    def __init__(
        self,
        client: BinanceFuturesClient,
        radar: MarketRadar,
        on_update: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        persist_outcomes: bool = False,
        outcomes_file: Optional[Path] = None,
    ) -> None:
        self.client = client
        self.radar = radar
        self.on_update = on_update
        self.learner = get_online_learner()
        self.multi_ex: Optional[Any] = None
        self.persist_outcomes = persist_outcomes
        self.outcomes_file = outcomes_file or MOVER_OUTCOMES_FILE

        self.micro_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.htf_room_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.tracked_outcomes: Dict[str, Dict[str, Any]] = {}
        # v5.1 Signal Persistence & Anti-Flicker Hysteresis Memory: symbol -> active directional thesis lock
        self._signal_persistence: Dict[str, Dict[str, Any]] = {}
        self.kline_5m_buffers: Dict[str, Deque[Dict[str, Any]]] = {}
        self._gap_reseed_set: set[str] = set()
        self.oi_rings: Dict[str, Deque[Tuple[float, float]]] = {}
        self._seed_5m_cursor: int = 0
        self._oi_sweep_cursor: int = 0
        self._snap_cache: Dict[Tuple[float, bool], Tuple[float, Dict[str, Any]]] = {}
        self._majors_snap_cache: Tuple[float, float, Dict[str, Any]] = (0.0, -1.0, {})
        self._fetch_sem = asyncio.Semaphore(6)
        self.recent_ignitions: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._alert_cooldowns: Dict[Tuple[str, str], float] = {}
        self._alert_cooldown_sec: float = 600.0  # 10m cooldown per (symbol, direction)
        self.last_deep_scan_ms: int = 0
        self._stop_evt = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self._aux_tasks: List[asyncio.Task] = []
        if self.persist_outcomes:
            self._load_persisted_outcomes()

    async def start(self) -> None:
        self._stop_evt.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._deep_micro_loop(), name="mover-ignition-loop")
        self._aux_tasks = [t for t in self._aux_tasks if not t.done()]
        if not self._aux_tasks:
            self._aux_tasks = [
                asyncio.create_task(self._whole_market_5m_ws_supervisor(), name="mover-5m-ws-mesh"),
                asyncio.create_task(self._whole_market_oi_sweep_loop(), name="mover-oi-sweeper"),
            ]

    async def stop(self) -> None:
        self._stop_evt.set()
        all_tasks = ([self._task] if self._task else []) + list(self._aux_tasks)
        for t in all_tasks:
            if t and not t.done():
                t.cancel()
        for t in all_tasks:
            if t:
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._aux_tasks.clear()

    def get_5m_klines(self, symbol: str, min_bars: int = 55) -> List[Dict[str, Any]]:
        """Return live WS-maintained 5m kline buffer if deep & fresh (<=10m), saving SignalPredictor REST calls."""
        buf = self.kline_5m_buffers.get(symbol.upper())
        if not buf or len(buf) < min_bars:
            return []
        if (time.time() - float(buf[-1].get("time", 0) or 0)) > 600.0:
            return []
        return list(buf)

    async def _whole_market_5m_ws_supervisor(self) -> None:
        """Maintain sharded `<symbol>@kline_5m` WebSocket streams across 100% of valid USDT perpetuals (zero REST weight)."""
        shard_tasks: List[asyncio.Task] = []
        active_universe: List[str] = []
        try:
            while not self._stop_evt.is_set():
                syms = sorted(self.radar.valid_symbols or set(self.radar.market_state.keys()))
                if len(syms) >= 20 and syms != active_universe:
                    for t in shard_tasks:
                        if not t.done():
                            t.cancel()
                    if shard_tasks:
                        await asyncio.gather(*shard_tasks, return_exceptions=True)
                    shard_tasks.clear()
                    active_universe = syms
                    chunk_sz = 80  # Safe ~1.7KB WS URL length (immune to HTTP 414) & well within Binance connection limits
                    for idx_s in range(0, len(active_universe), chunk_sz):
                        chunk = active_universe[idx_s : idx_s + chunk_sz]
                        shard_tasks.append(
                            asyncio.create_task(
                                self._run_5m_ws_shard(idx_s // chunk_sz, chunk),
                                name=f"mover-5m-shard-{idx_s // chunk_sz}",
                            )
                        )
                    logger.info(
                        "Whole-Market @kline_5m Mesh active across ALL %d USDT Perps (%d WS shards, 0 REST weight)",
                        len(active_universe),
                        len(shard_tasks),
                    )
                try:
                    await asyncio.wait_for(self._stop_evt.wait(), timeout=30.0)
                except asyncio.TimeoutError:
                    pass
        finally:
            for t in shard_tasks:
                if not t.done():
                    t.cancel()
            if shard_tasks:
                await asyncio.gather(*shard_tasks, return_exceptions=True)

    async def _run_5m_ws_shard(self, shard_id: int, symbols: List[str]) -> None:
        streams_q = "/".join(f"{s.lower()}@kline_5m" for s in symbols)
        backoff = 1.5
        while not self._stop_evt.is_set():
            try:
                session = await self.client.ensure_session()
                ws, _ = await connect_binance_stream(session, streams_q)
                backoff = 1.5
                try:
                    async for msg in ws:
                        if self._stop_evt.is_set():
                            break
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            payload = json.loads(msg.data)
                            data = payload.get("data", payload)
                            if isinstance(data, dict) and data.get("e") == "kline":
                                self._ingest_ws_5m_kline(data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.debug("5m WS shard %d reconnecting in %.1fs (%s)", shard_id, backoff, exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.8, 20.0)

    def _ingest_ws_5m_kline(self, event: Dict[str, Any]) -> None:
        sym = str(event.get("s", "")).upper()
        k = event.get("k")
        if not sym or not isinstance(k, dict):
            return
        candle = parse_ws_kline(k, event_ms=int(event.get("E") or 0))
        buf = self.kline_5m_buffers.get(sym)
        if buf is None:
            buf = deque(maxlen=192)
            self.kline_5m_buffers[sym] = buf
        if buf and int(buf[-1]["time"]) == int(candle["time"]):
            buf[-1] = candle
        elif not buf or int(candle["time"]) > int(buf[-1]["time"]):
            if buf and (int(candle["time"]) - int(buf[-1]["time"])) > 600:
                buf.clear()
                self._gap_reseed_set.add(sym)
            buf.append(candle)
        if len(buf) >= 18:
            now_s = time.time()
            prev = self.micro_cache.get(sym)
            # Recompute on closed bar or every ~4s per active symbol to keep CPU ultra-light across 535 coins
            if candle.get("is_closed") or not prev or (now_s - prev[0]) >= 4.0:
                self._update_micro_from_klines(sym, list(buf), now_s=now_s)

    async def _whole_market_oi_sweep_loop(self) -> None:
        """
        Continuously sweeps lightweight 1-weight `/fapi/v1/openInterest` across ALL active USDT perpetuals
        so even quiet mid-caps/small-caps (like DYMUSDT before ignition) have live 5m/15m/1h OI delta tracking!
        """
        await asyncio.sleep(5.0)
        while not self._stop_evt.is_set():
            try:
                all_syms = sorted(self.radar.valid_symbols or set(self.radar.market_state.keys()))
                if all_syms and not self.client.is_weight_high() and self.client.used_weight_1m < 1350:
                    n_all = len(all_syms)
                    batch_sz = 18 if self.client.used_weight_1m < 1050 else 12
                    start = self._oi_sweep_cursor % n_all
                    batch = [all_syms[(start + i) % n_all] for i in range(min(batch_sz, n_all))]
                    self._oi_sweep_cursor = (start + batch_sz) % n_all

                    async def _poll_one_oi(s: str) -> None:
                        async with self._fetch_sem:
                            oi_c = await self.client.get_open_interest_fast(s)
                            if oi_c > 0:
                                self._record_oi_sample(s, oi_c)

                    await asyncio.gather(*(_poll_one_oi(sym) for sym in batch), return_exceptions=True)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Whole-market OI sweep warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=2.6)
            except asyncio.TimeoutError:
                pass

    def _record_oi_sample(self, symbol: str, oi_coins: float, now_s: Optional[float] = None) -> None:
        if oi_coins <= 0:
            return
        ts = now_s if now_s is not None else time.time()
        ring = self.oi_rings.get(symbol)
        if ring is None:
            ring = deque(maxlen=64)
            self.oi_rings[symbol] = ring
        if ring and (ts - ring[-1][0]) < 20.0:
            ring[-1] = (ts, oi_coins)
        else:
            ring.append((ts, oi_coins))

        st = self.radar.market_state.get(symbol)
        if st is None:
            return
        px = float(st.get("last_price", 0.0) or 0.0)
        if px > 0:
            st["open_interest_usdt"] = round(oi_coins * px, 2)

        def _delta_since(min_age_s: float, max_age_s: float) -> Optional[float]:
            for t_old, c_old in reversed(ring):
                age = ts - t_old
                if min_age_s <= age <= max_age_s and c_old > 0:
                    return round(((oi_coins - c_old) / c_old) * 100.0, 2)
            return None

        d5 = _delta_since(180.0, 600.0)
        d15 = _delta_since(600.0, 1500.0)
        d1h = _delta_since(2100.0, 5400.0)
        if d5 is not None:
            st["oi_delta_5m_pct"] = d5
        if d15 is not None:
            st["oi_delta_15m_pct"] = d15
        if d1h is not None:
            st["oi_delta_1h_pct"] = d1h
        elif d15 is not None and abs(float(st.get("oi_delta_1h_pct", 0.0) or 0.0)) < 1e-6:
            st["oi_delta_1h_pct"] = d15

    async def _deep_micro_loop(self) -> None:
        await asyncio.sleep(3.0)
        while not self._stop_evt.is_set():
            try:
                await self.refresh_top_candidates_once(max_fetch=20)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Mover micro loop warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass

    async def refresh_top_candidates_once(self, max_fetch: int = 30) -> Dict[str, Any]:
        """
        Zero-Ignored-Coin Pre-Ranker + Round-Robin 5m History Seeder across ALL active USDT Perpetuals:
          - Scores BOTH active movers AND quiet VWAP/base pre-pump coils (no $1.5M volume exclusion!).
          - Continuously seeds any unseeded coin via `_seed_5m_cursor` so 100% of coins have deep 5m history,
            after which the live `@kline_5m` WS mesh keeps every coin updated in real time at 0 REST weight!
        """
        now = time.time()
        scored_pre: List[Tuple[float, str]] = []
        all_active_syms: List[str] = []

        for sym, st in list(self.radar.market_state.items()):
            px = float(st.get("last_price", 0.0) or 0.0)
            if px <= 0:
                continue
            all_active_syms.append(sym)
            qvol = float(st.get("quote_volume_24h", 0.0) or 0.0)
            c1 = abs(float(st.get("change_1m_pct", 0.0) or 0.0))
            c5 = abs(float(st.get("change_5m_pct", 0.0) or 0.0))
            c15 = abs(float(st.get("change_15m_pct", 0.0) or 0.0))
            c24 = abs(float(st.get("change_24h_pct", 0.0) or 0.0))
            vp = float(st.get("vol_pace_5m_mult", 1.0) or 1.0)
            fund = float(st.get("funding_rate_pct", 0.0) or 0.0)
            oi15 = float(st.get("oi_delta_15m_pct", 0.0) or 0.0)
            oi1h = float(st.get("oi_delta_1h_pct", 0.0) or 0.0)
            vwap24 = float(st.get("vwap_24h", 0.0) or 0.0)
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos = ((px - lo24) / (hi24 - lo24)) if hi24 > lo24 > 0 else 0.5
            edge_prox = abs(pos - 0.5) * 1.4
            trend_pullback_bonus = 2.4 if (2.5 <= c24 <= 28.0 and 0.28 <= pos <= 0.72 and c5 >= 0.22) else 0.0
            # Quiet Base Pre-Pump Priority Bonus: boosts flat coiling coins (like DYMUSDT) with OI buildup / neg funding / VWAP reclaim!
            near_vwap = vwap24 > 0 and -0.008 <= ((px - vwap24) / vwap24) <= 0.025
            quiet_coil_bonus = 0.0
            if c15 <= 1.6 and 0.20 <= pos <= 0.86 and qvol >= 300_000.0:
                if oi15 >= 0.6 or oi1h >= 1.4:
                    quiet_coil_bonus += 5.5
                if fund <= -0.014 and px >= vwap24:
                    quiet_coil_bonus += 3.5
                if near_vwap and vp >= 1.25:
                    quiet_coil_bonus += 3.0
            heat = (
                c1 * 5.0
                + c5 * 3.5
                + c15 * 1.6
                + c24 * 0.24
                + max(0.0, vp - 1.0) * 3.8
                + edge_prox
                + trend_pullback_bonus
                + quiet_coil_bonus
                + (6.0 if qvol >= 30_000_000.0 else (3.5 if qvol >= 10_000_000.0 else 0.0))
                + (5.5 if (c24 <= 11.0 and c5 >= 0.35 and vp >= 1.35 and qvol >= 4_000_000.0) else 0.0)
            )
            scored_pre.append((heat, sym))

        scored_pre.sort(reverse=True)
        open_tracked_urgent = [
            r["symbol"]
            for r in self.tracked_outcomes.values()
            if r.get("status") in ("ARMED", "IN_TRADE", "TP1_LOCKED")
            and r.get("symbol") in self.radar.market_state
            and (
                len(self.kline_5m_buffers.get(r["symbol"], ())) < 18
                or r["symbol"] not in self.micro_cache
                or (now - self.micro_cache[r["symbol"]][0]) >= 50.0
            )
        ]
        gap_urgent = [s for s in list(self._gap_reseed_set) if s in self.radar.market_state][:12]
        for gs in gap_urgent:
            self._gap_reseed_set.discard(gs)
        # Urgent unseeded active movers: if any coin is pumping/dumping right now without 5m micro, seed it IMMEDIATELY!
        igniting_unseeded = [
            sym
            for _, sym in scored_pre[:180]
            if (len(self.kline_5m_buffers.get(sym, ())) < 18 or sym not in self.micro_cache)
            and (
                abs(float(self.radar.market_state.get(sym, {}).get("change_5m_pct", 0.0) or 0.0)) >= 0.40
                or abs(float(self.radar.market_state.get(sym, {}).get("change_15m_pct", 0.0) or 0.0)) >= 0.85
            )
        ][:12]
        # Only REST-fetch symbols that aren't already kept fresh by the live @kline_5m WebSocket mesh (150s fallback vs 45s)
        need_seed_priority = list(
            dict.fromkeys(
                open_tracked_urgent
                + gap_urgent
                + igniting_unseeded
                + [
                    sym
                    for _, sym in scored_pre[:140]
                    if len(self.kline_5m_buffers.get(sym, ())) < 18
                    or sym not in self.micro_cache
                    or (now - self.micro_cache[sym][0]) >= 150.0
                ]
            )
        )[: max(12, max_fetch // 2 + len(open_tracked_urgent))]

        # Round-Robin Whole-Market Seeder: sweeps through ALL remaining coins so ZERO coins are ever ignored!
        all_active_syms.sort()
        rr_targets: List[str] = []
        if all_active_syms:
            n_u = len(all_active_syms)
            pri_set = set(need_seed_priority)
            checked = 0
            cursor = self._seed_5m_cursor % n_u
            while checked < n_u and len(rr_targets) < max(8, max_fetch - len(need_seed_priority)):
                cand = all_active_syms[cursor]
                cursor = (cursor + 1) % n_u
                checked += 1
                if cand in pri_set:
                    continue
                if len(self.kline_5m_buffers.get(cand, ())) < 18 or cand not in self.micro_cache:
                    rr_targets.append(cand)
            self._seed_5m_cursor = cursor

        # Reserved Top-50 Majors guarantee if any major still lacks 5m buffer
        majors_by_vol = sorted(
            [
                (float(st.get("quote_volume_24h", 0.0) or 0.0), sym)
                for sym, st in self.radar.market_state.items()
                if float(st.get("quote_volume_24h", 0.0) or 0.0) >= 20_000_000.0
                and float(st.get("last_price", 0.0) or 0.0) > 0
            ],
            reverse=True,
        )
        chosen_set = set(need_seed_priority + rr_targets)
        stale_majors = [
            sym
            for _, sym in majors_by_vol[:50]
            if sym not in chosen_set
            and (len(self.kline_5m_buffers.get(sym, ())) < 18 or sym not in self.micro_cache or (now - self.micro_cache[sym][0]) >= 60.0)
        ][:8]
        fetch_batch = need_seed_priority + rr_targets + stale_majors

        if fetch_batch and not self.client.is_weight_high():
            async def _bounded_fetch(s: str) -> None:
                async with self._fetch_sem:
                    await self._fetch_5m_micro(s)

            await asyncio.gather(*(_bounded_fetch(sym) for sym in fetch_batch), return_exceptions=True)

        # v6.1 Warm 4H / 1D Macro Ceiling, Floor & Trend Cache across Top 14 Active Pure/Liquid Candidates per scan (15m TTL)
        if not self.client.is_weight_high():
            htf_candidates = [
                sym
                for _, sym in scored_pre[:80]
                if (
                    float(self.radar.market_state.get(sym, {}).get("quote_volume_24h", 0.0) or 0.0) >= 3_000_000.0
                    or sym in self.micro_cache
                )
                and (sym not in self.htf_room_cache or (now - self.htf_room_cache[sym][0]) >= 900.0)
            ][:14]
            if htf_candidates:
                async def _warm_htf(s: str) -> None:
                    async with self._fetch_sem:
                        await self._refresh_htf_room(s)

                await asyncio.gather(*(_warm_htf(sym) for sym in htf_candidates), return_exceptions=True)

        self.last_deep_scan_ms = int(time.time() * 1000)
        if isinstance(self._snap_cache, dict):
            self._snap_cache.clear()
        else:
            self._snap_cache = {}
        self._majors_snap_cache = (0.0, -1.0, {})
        snap = self.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
        majors_snap = self.get_majors_session_snapshot()
        await self._emit_new_ignition_alerts(snap)
        if self.on_update:
            await self.on_update({"type": "movers_update", "data": snap})
            await self.on_update({"type": "majors_update", "data": majors_snap})
        return snap

    async def _fetch_5m_micro(self, symbol: str) -> None:
        sym_u = symbol.upper()
        klines = await self.client.get_klines(sym_u, "5m", limit=96)
        if len(klines) < 18:
            return
        self.kline_5m_buffers[sym_u] = deque(klines, maxlen=192)
        self._update_micro_from_klines(sym_u, klines)

        # v4.7 Minute-0 Historical OI Backfill: eliminate the 45-minute cold-start OI blindness on unseeded top candidates!
        st = self.radar.market_state.get(sym_u)
        ring = self.oi_rings.get(sym_u)
        if (
            st is not None
            and (not ring or len(ring) < 2)
            and abs(float(st.get("oi_delta_15m_pct", 0.0) or 0.0)) < 1e-6
            and not self.client.is_weight_high()
            and len(getattr(self.client, "_futures_data_ts", ())) < 230
        ):
            try:
                oi_hist = await self.client._get(
                    "/futures/data/openInterestHist",
                    params={"symbol": sym_u, "period": "5m", "limit": 13},
                )
                if isinstance(oi_hist, list) and len(oi_hist) >= 4:
                    now_ts = time.time()
                    for idx_h, item in enumerate(oi_hist):
                        c_val = float(item.get("sumOpenInterest", 0.0) or 0.0)
                        ts_h = float(item.get("timestamp", 0) or 0) / 1000.0
                        if ts_h <= 0:
                            ts_h = now_ts - (len(oi_hist) - 1 - idx_h) * 300.0
                        if c_val > 0:
                            self._record_oi_sample(sym_u, c_val, now_s=ts_h)
                    latest_usd = float(oi_hist[-1].get("sumOpenInterestValue", 0.0) or 0.0)
                    if latest_usd > 0:
                        st["open_interest_usdt"] = round(latest_usd, 2)
            except Exception:
                pass

    def _update_micro_from_klines(self, symbol: str, klines: List[Dict[str, Any]], now_s: Optional[float] = None) -> None:
        if len(klines) < 18:
            return
        opens = np.array([float(c["open"]) for c in klines], dtype=float)
        closes = np.array([float(c["close"]) for c in klines], dtype=float)
        highs = np.array([float(c["high"]) for c in klines], dtype=float)
        lows = np.array([float(c["low"]) for c in klines], dtype=float)
        qvols = np.array([float(c.get("quote_volume", 0.0) or 0.0) for c in klines], dtype=float)
        tb_qvols = np.array([float(c.get("taker_buy_quote", 0.0) or 0.0) for c in klines], dtype=float)
        trades_arr = np.array([int(c.get("trades", 0) or 0) for c in klines], dtype=int)

        e9 = compute_ema(closes, 9)
        e21 = compute_ema(closes, 21)
        e50 = compute_ema(closes, 50)
        atr14 = compute_atr(highs, lows, closes, 14)
        rsi14 = compute_rsi(closes, 14)

        atr_val = float(atr14[-1]) if not np.isnan(atr14[-1]) and atr14[-1] > 0 else float(closes[-1]) * 0.004
        rsi_val = 50.0 if np.isnan(rsi14[-1]) else float(rsi14[-1])

        # Exact kline 5m, 15m, 30m & 1h returns (strictly 5m single-bar impulse, plus smooth 30m/1h trend horizons)
        k_chg_5m_cur = ((closes[-1] - opens[-1]) / max(opens[-1], 1e-12)) * 100.0
        k_chg_5m_prev = ((closes[-2] - opens[-2]) / max(opens[-2], 1e-12)) * 100.0
        k_chg_15m = ((closes[-1] - closes[-4]) / max(closes[-4], 1e-12)) * 100.0
        k_chg_30m = ((closes[-1] - closes[-7]) / max(closes[-7], 1e-12)) * 100.0 if len(closes) >= 7 else k_chg_15m
        k_chg_1h = ((closes[-1] - closes[-13]) / max(closes[-13], 1e-12)) * 100.0 if len(closes) >= 13 else k_chg_30m
        k_chg_5m_impulse = k_chg_5m_prev if abs(k_chg_5m_prev) > abs(k_chg_5m_cur) else k_chg_5m_cur

        # v5.1 Kaufman Directional Efficiency Ratio (ER = |net_move| / sum(|bar_moves|)): 0.0 = pure chop, >= 0.40 = smooth continuous trend!
        diffs_6 = np.abs(np.diff(closes[-7:])) if len(closes) >= 7 else np.abs(np.diff(closes))
        er_6 = float(abs(closes[-1] - closes[-7]) / max(float(np.sum(diffs_6)), 1e-12)) if len(closes) >= 7 else 0.35
        diffs_12 = np.abs(np.diff(closes[-13:])) if len(closes) >= 13 else diffs_6
        er_12 = float(abs(closes[-1] - closes[-13]) / max(float(np.sum(diffs_12)), 1e-12)) if len(closes) >= 13 else er_6

        idx_e8 = slice(-9, -1) if len(closes) >= 9 else slice(0, -1)
        bars_above_e21_8 = int(np.sum(closes[idx_e8] >= e21[idx_e8] * 0.9992))
        bars_below_e21_8 = int(np.sum(closes[idx_e8] <= e21[idx_e8] * 1.0008))
        c6_sl = closes[-7:-1] if len(closes) >= 7 else closes[:-1]
        o6_sl = opens[-7:-1] if len(opens) >= 7 else opens[:-1]
        signs_6 = np.where(c6_sl >= o6_sl, 1, -1)
        green_bars_6 = int(np.sum(signs_6 > 0))
        red_bars_6 = int(np.sum(signs_6 < 0))
        chop_alternations_6 = int(np.sum(signs_6[1:] != signs_6[:-1])) if len(signs_6) >= 2 else 0
        e21_slope_30m_pct = ((float(e21[-1]) - float(e21[-7])) / max(float(e21[-7]), 1e-12)) * 100.0 if len(e21) >= 7 else 0.0

        base_q = float(np.mean(qvols[-18:-2])) if len(qvols) >= 18 else max(float(np.mean(qvols)), 1.0)
        # Exclude immature live unclosed 5m candle (<20% avg volume) from single-bar taker dominance to prevent 0%/100% 1-trade spikes
        tot_q3 = float(np.sum(qvols[-3:]))
        tb_pct = (float(np.sum(tb_qvols[-3:])) / tot_q3 * 100.0) if tot_q3 > 0 else 50.0
        tot_q6 = float(np.sum(qvols[-7:-1])) if len(qvols) >= 7 else tot_q3
        sustained_tb_6 = (float(np.sum(tb_qvols[-7:-1])) / tot_q6 * 100.0) if (len(qvols) >= 7 and tot_q6 > 0) else tb_pct
        tot_q12 = float(np.sum(qvols[-13:-1])) if len(qvols) >= 13 else tot_q6
        sustained_tb_12 = (float(np.sum(tb_qvols[-13:-1])) / tot_q12 * 100.0) if (len(qvols) >= 13 and tot_q12 > 0) else sustained_tb_6
        tot_q_prior6 = float(np.sum(qvols[-13:-7])) if len(qvols) >= 13 else tot_q6
        prior_tb_6 = (float(np.sum(tb_qvols[-13:-7])) / tot_q_prior6 * 100.0) if (len(qvols) >= 13 and tot_q_prior6 > 0) else sustained_tb_6
        valid_tb_idx = [-3, -2] + ([-1] if float(qvols[-1]) >= 0.20 * base_q else [])
        bar_tb_pcts = [
            (float(tb_qvols[k]) / max(float(qvols[k]), 1e-9) * 100.0) if qvols[k] > 0 else 50.0
            for k in valid_tb_idx
        ]
        rvol_5m = max(float(qvols[-1]), float(qvols[-2])) / max(base_q, 1e-9)

        recent_rng = float(np.max(highs[-6:-1]) - np.min(lows[-6:-1]))
        prior_rng = float(np.max(highs[-18:-6]) - np.min(lows[-18:-6])) * 0.55
        comp_ratio = recent_rng / max(prior_rng, 1e-12)
        atr_slice_base = atr14[-16:-4] if len(atr14) >= 16 else atr14[:-2]
        valid_atr_base = atr_slice_base[~np.isnan(atr_slice_base)]
        mean_atr_base = float(np.mean(valid_atr_base)) if len(valid_atr_base) > 0 else atr_val
        vol_squeeze_tight = bool(comp_ratio <= 0.74 and atr_val <= mean_atr_base * 0.88)

        hi_24 = float(np.max(highs[-25:-1])) if len(highs) >= 25 else float(np.max(highs[-14:-1]))
        lo_24 = float(np.min(lows[-25:-1])) if len(lows) >= 25 else float(np.min(lows[-14:-1]))
        base_24_rng_pct = ((hi_24 - lo_24) / max(lo_24, 1e-12)) * 100.0 if lo_24 > 0 else 99.0
        hi_12 = float(np.max(highs[-14:-1]))
        lo_12 = float(np.min(lows[-14:-1]))
        hi_6 = float(np.max(highs[-7:]))
        lo_6 = float(np.min(lows[-7:]))
        hi_3 = float(np.max(highs[-4:]))
        lo_3 = float(np.min(lows[-4:]))
        px_now = float(closes[-1])
        # Closed-bar 3-candle Higher-Low / Lower-High staircase detection for early pre-pump loading
        higher_lows_3 = bool(len(lows) >= 5 and lows[-2] >= lows[-3] * 0.9995 and lows[-3] >= lows[-4] * 0.9995 and closes[-2] >= opens[-3])
        lower_highs_3 = bool(len(highs) >= 5 and highs[-2] <= highs[-3] * 1.0005 and highs[-3] <= highs[-4] * 1.0005 and closes[-2] <= opens[-3])

        # v4.7 Candle Physics (CLV & Shooting-Star / Hammer Wick Rejection) + Wyckoff Spring / UTAD + CVD Absorption
        rng_last = max(float(highs[-1] - lows[-1]), 1e-12)
        rng_prev = max(float(highs[-2] - lows[-2]), 1e-12)
        clv_last = float((closes[-1] - lows[-1]) / rng_last) if highs[-1] > lows[-1] else 0.5
        clv_prev = float((closes[-2] - lows[-2]) / rng_prev) if highs[-2] > lows[-2] else 0.5
        upper_wick_last = float((highs[-1] - max(opens[-1], closes[-1])) / rng_last) if highs[-1] > lows[-1] else 0.0
        lower_wick_last = float((min(opens[-1], closes[-1]) - lows[-1]) / rng_last) if highs[-1] > lows[-1] else 0.0
        upper_wick_prev = float((highs[-2] - max(opens[-2], closes[-2])) / rng_prev) if highs[-2] > lows[-2] else 0.0
        lower_wick_prev = float((min(opens[-2], closes[-2]) - lows[-2]) / rng_prev) if highs[-2] > lows[-2] else 0.0

        significant_bar_last = rng_last >= 0.75 * atr_val
        significant_bar_prev = rng_prev >= 0.75 * atr_val
        upper_wick_rejection = bool(
            (significant_bar_last and upper_wick_last >= 0.50 and clv_last <= 0.40)
            or (significant_bar_prev and upper_wick_prev >= 0.52 and clv_prev <= 0.38 and closes[-1] <= closes[-2])
        )
        lower_wick_spring = bool(
            (significant_bar_last and lower_wick_last >= 0.50 and clv_last >= 0.60)
            or (significant_bar_prev and lower_wick_prev >= 0.52 and clv_prev >= 0.62 and closes[-1] >= closes[-2])
        )
        prev_bar_rejected_up = bool(
            k_chg_5m_prev > 0.35
            and (
                (upper_wick_prev >= 0.48 and clv_prev <= 0.44)
                or (closes[-1] < opens[-2] + 0.35 * max(0.0, closes[-2] - opens[-2]))
            )
        )
        prev_bar_rejected_dn = bool(
            k_chg_5m_prev < -0.35
            and (
                (lower_wick_prev >= 0.48 and clv_prev >= 0.56)
                or (closes[-1] > opens[-2] - 0.35 * max(0.0, opens[-2] - closes[-2]))
            )
        )

        # Wyckoff 5m Liquidity Spring (sweeps prior 10-bar support low & reclaims) and Upthrust / UTAD (sweeps prior 10-bar high & rejects)
        ref_sup_lo = float(np.min(lows[-13:-2])) if len(lows) >= 13 else float(np.min(lows[:-2]))
        ref_res_hi = float(np.max(highs[-13:-2])) if len(highs) >= 13 else float(np.max(highs[:-2]))
        spring_reclaim_long = bool(
            (min(float(lows[-1]), float(lows[-2])) < ref_sup_lo - 0.04 * atr_val)
            and px_now > ref_sup_lo
            and clv_last >= 0.56
            and tb_pct >= 51.5
        )
        upthrust_trap_short = bool(
            (max(float(highs[-1]), float(highs[-2])) > ref_res_hi + 0.04 * atr_val)
            and px_now < ref_res_hi
            and clv_last <= 0.44
            and tb_pct <= 48.5
        )

        # CVD Limit-Wall Absorption / Exhaustion Divergence (price held flat/dipped while net taker delta accelerated!)
        chg_4bars = ((closes[-1] - closes[-5]) / max(closes[-5], 1e-12)) * 100.0 if len(closes) >= 5 else k_chg_15m
        tb_accel = tb_pct - prior_tb_6
        bull_cvd_absorption = bool(
            -0.90 <= chg_4bars <= 0.55
            and (tb_pct >= 55.2 or (tb_pct >= 53.5 and tb_accel >= 2.5))
            and (higher_lows_3 or px_now >= float(e21[-1]) * 0.998)
            and not upper_wick_rejection
        )
        bear_cvd_exhaustion = bool(
            -0.55 <= chg_4bars <= 0.90
            and (tb_pct <= 44.8 or (tb_pct <= 46.5 and tb_accel <= -2.5))
            and (lower_highs_3 or px_now <= float(e21[-1]) * 1.002)
            and not lower_wick_spring
        )

        coil_pressing_high = bool(comp_ratio <= 0.78 and higher_lows_3 and 0.0 <= (hi_12 - px_now) <= 0.38 * atr_val and tb_pct >= 52.5)
        coil_pressing_low = bool(comp_ratio <= 0.78 and lower_highs_3 and 0.0 <= (px_now - lo_12) <= 0.38 * atr_val and tb_pct <= 47.5)
        ema21_stretch_atr = float((px_now - float(e21[-1])) / max(atr_val, 1e-12))

        # v4.8 Whale Block Trade Size Concentration (quote_volume / trades) & Macro Two-Sided Whipsaw Detection
        ticket_sizes = qvols / np.maximum(trades_arr.astype(float), 1.0)
        base_tickets = ticket_sizes[-16:-2] if len(ticket_sizes) >= 16 else ticket_sizes[:-2]
        pos_tickets = base_tickets[base_tickets > 0]
        med_ticket = float(np.median(pos_tickets)) if len(pos_tickets) > 0 else 1.0
        cur_ticket = float(max(ticket_sizes[-1], ticket_sizes[-2])) if len(ticket_sizes) >= 2 else med_ticket
        whale_ticket_mult = float(cur_ticket / max(med_ticket, 1.0)) if int(np.sum(trades_arr[-2:])) >= 20 else 1.0

        last_bar_range_pct = float((highs[-1] - lows[-1]) / max(closes[-1], 1e-12) * 100.0)
        prev_bar_range_pct = float((highs[-2] - lows[-2]) / max(closes[-2], 1e-12) * 100.0)
        two_sided_whipsaw_bar = bool(
            (last_bar_range_pct >= 1.05 and upper_wick_last >= 0.28 and lower_wick_last >= 0.28)
            or (prev_bar_range_pct >= 1.05 and upper_wick_prev >= 0.28 and lower_wick_prev >= 0.28)
        )

        micro_info = {
            "atr_5m": atr_val,
            "rsi_5m": round(rsi_val, 1),
            "ema9": float(e9[-1]),
            "ema21": float(e21[-1]),
            "ema50": float(e50[-1]),
            "ema21_stretch_atr": round(ema21_stretch_atr, 3),
            "ema21_slope_30m_pct": round(float(e21_slope_30m_pct), 3),
            "ema_bull_stack": bool(px_now >= e9[-1] and e9[-1] >= e21[-1] * 0.998),
            "ema_bear_stack": bool(px_now <= e9[-1] and e9[-1] <= e21[-1] * 1.002),
            "ema_ribbon_bull": bool(px_now >= e9[-1] * 0.999 and e9[-1] >= e21[-1] * 0.999 and e21[-1] >= e50[-1] * 0.998),
            "ema_ribbon_bear": bool(px_now <= e9[-1] * 1.001 and e9[-1] <= e21[-1] * 1.001 and e21[-1] <= e50[-1] * 1.002),
            "k_chg_5m_cur": round(float(k_chg_5m_cur), 3),
            "k_chg_5m_impulse": round(float(k_chg_5m_impulse), 3),
            "k_chg_15m": round(float(k_chg_15m), 3),
            "k_chg_30m": round(float(k_chg_30m), 3),
            "k_chg_1h": round(float(k_chg_1h), 3),
            "er_6": round(float(er_6), 3),
            "er_12": round(float(er_12), 3),
            "bars_above_e21_8": bars_above_e21_8,
            "bars_below_e21_8": bars_below_e21_8,
            "green_bars_6": green_bars_6,
            "red_bars_6": red_bars_6,
            "chop_alternations_6": chop_alternations_6,
            "taker_buy_pct": round(tb_pct, 1),
            "sustained_buy_pct_6": round(sustained_tb_6, 1),
            "sustained_buy_pct_12": round(sustained_tb_12, 1),
            "taker_buy_accel": round(float(tb_accel), 2),
            "impulse_taker_buy_pct": round(max(bar_tb_pcts), 1),
            "impulse_taker_sell_low_pct": round(min(bar_tb_pcts), 1),
            "rvol_5m": round(rvol_5m, 2),
            "compression_ratio": round(comp_ratio, 3),
            "vol_squeeze_tight": vol_squeeze_tight,
            "breakout_up_12": bool(px_now > hi_12),
            "breakout_down_12": bool(px_now < lo_12),
            "breakout_up_24": bool(px_now > hi_24),
            "breakout_down_24": bool(px_now < lo_24),
            "base_24_rng_pct": round(base_24_rng_pct, 3),
            "hi_24": hi_24,
            "lo_24": lo_24,
            "higher_lows_3": higher_lows_3,
            "lower_highs_3": lower_highs_3,
            "clv_last": round(clv_last, 3),
            "upper_wick_rejection": upper_wick_rejection,
            "lower_wick_spring": lower_wick_spring,
            "prev_bar_rejected_up": prev_bar_rejected_up,
            "prev_bar_rejected_dn": prev_bar_rejected_dn,
            "spring_reclaim_long": spring_reclaim_long,
            "upthrust_trap_short": upthrust_trap_short,
            "bull_cvd_absorption": bull_cvd_absorption,
            "bear_cvd_exhaustion": bear_cvd_exhaustion,
            "coil_pressing_high": coil_pressing_high,
            "coil_pressing_low": coil_pressing_low,
            "whale_ticket_mult": round(whale_ticket_mult, 2),
            "last_bar_range_pct": round(max(last_bar_range_pct, prev_bar_range_pct), 3),
            "two_sided_whipsaw_bar": two_sided_whipsaw_bar,
            "trades_recent_3": int(np.sum(trades_arr[-3:])),
            "hi_12": hi_12,
            "lo_12": lo_12,
            "hi_6": hi_6,
            "lo_6": lo_6,
            "hi_3": hi_3,
            "lo_3": lo_3,
        }
        # v5.7/v6.3 Wall-Clock Aligned Closed 15m Resampling + Live Partial-15m Breakout Direction Awareness
        if len(closes) >= 48:
            closed_kl = [c for c in klines if c.get("is_closed", True)]
            if len(closed_kl) < 45:
                closed_kl = list(klines)

            def _bar_sec_5m(b_item: Dict[str, Any], idx_b: int) -> int:
                t_raw = int(b_item.get("time") or 0)
                if t_raw <= 0:
                    ms_raw = int(b_item.get("open_ms") or b_item.get("open_time") or 0)
                    t_raw = (ms_raw // 1000) if ms_raw > 0 else (idx_b * 300)
                elif t_raw > 10_000_000_000:
                    t_raw = t_raw // 1000
                return t_raw

            buckets_15m: Dict[int, List[Dict[str, Any]]] = {}
            for idx_b, b_item in enumerate(closed_kl):
                buckets_15m.setdefault(_bar_sec_5m(b_item, idx_b) // 900, []).append(b_item)
            sorted_15m_items = sorted(buckets_15m.items())
            full_15m = [grp for _, grp in sorted_15m_items if len(grp) == 3]
            if len(full_15m) >= 14:
                h15 = np.array([max(float(x["high"]) for x in grp) for grp in full_15m], dtype=float)
                l15 = np.array([min(float(x["low"]) for x in grp) for grp in full_15m], dtype=float)
                c15 = np.array([float(grp[-1]["close"]) for grp in full_15m], dtype=float)
            else:
                m3 = (len(closes) // 3) * 3
                h15 = np.max(highs[-m3:].reshape(-1, 3), axis=1)
                l15 = np.min(lows[-m3:].reshape(-1, 3), axis=1)
                c15 = closes[-m3:].reshape(-1, 3)[:, -1]
            reg15 = compute_adx_and_chop(h15, l15, c15, 14)
            e20_15 = compute_ema(c15, min(20, len(c15)))

            # Include forming partial 15m bucket (minutes 1-14 of a live pump!) for directional EMA20/+DI/-DI so fresh breakouts aren't lagged 14m
            live_buckets_15m: Dict[int, List[Dict[str, Any]]] = {}
            for idx_b, b_item in enumerate(klines):
                live_buckets_15m.setdefault(_bar_sec_5m(b_item, idx_b) // 900, []).append(b_item)
            latest_b_id, latest_b_grp = sorted(live_buckets_15m.items())[-1]
            last_full_id = next((bid for bid, grp in reversed(sorted_15m_items) if len(grp) == 3), -1)
            if len(full_15m) >= 14 and latest_b_id > last_full_id and len(latest_b_grp) >= 1:
                h15_lv = np.append(h15, max(float(x["high"]) for x in latest_b_grp))
                l15_lv = np.append(l15, min(float(x["low"]) for x in latest_b_grp))
                c15_lv = np.append(c15, float(latest_b_grp[-1]["close"]))
                reg15_lv = compute_adx_and_chop(h15_lv, l15_lv, c15_lv, 14)
                e20_15_lv = compute_ema(c15_lv, min(20, len(c15_lv)))
            else:
                c15_lv, e20_15_lv, reg15_lv = c15, e20_15, reg15

            diffs_48 = np.abs(np.diff(closes[-48:]))
            er_48 = float(abs(closes[-1] - closes[-48]) / max(float(np.sum(diffs_48)), 1e-12))
            hi_4h = float(np.max(highs[-48:-1]))
            lo_4h = float(np.min(lows[-48:-1]))
            box_4h_pos = ((px_now - lo_4h) / max(hi_4h - lo_4h, 1e-12) * 100.0) if hi_4h > lo_4h else 50.0
            brk_up_4h = bool(px_now > hi_4h)
            brk_dn_4h = bool(px_now < lo_4h)
            adx15_v = float(reg15["adx14"])
            chop15_v = float(reg15["chop14"])
            pdi15_v = float(reg15["plus_di"])
            mdi15_v = float(reg15["minus_di"])
            pdi15_lv = float(reg15_lv["plus_di"])
            mdi15_lv = float(reg15_lv["minus_di"])
            vol_reg_15 = str(reg15["vol_regime"])
            htf_bull_closed = bool(c15[-1] >= float(e20_15[-1]) * 0.998 and pdi15_v >= mdi15_v * 0.92)
            htf_bull_live = bool(c15_lv[-1] >= float(e20_15_lv[-1]) * 0.998 and pdi15_lv >= mdi15_lv * 0.92)
            htf_bear_closed = bool(c15[-1] <= float(e20_15[-1]) * 1.002 and mdi15_v >= pdi15_v * 0.92)
            htf_bear_live = bool(c15_lv[-1] <= float(e20_15_lv[-1]) * 1.002 and mdi15_lv >= pdi15_lv * 0.92)
            micro_info.update(
                {
                    "adx_15m": adx15_v,
                    "chop_15m": chop15_v,
                    "regime_15m": vol_reg_15,
                    "er_48": round(er_48, 3),
                    "box_4h_pos": round(box_4h_pos, 1),
                    "breakout_up_4h": brk_up_4h,
                    "breakout_down_4h": brk_dn_4h,
                    "box_4h_ceiling_trap": bool(er_48 < 0.22 and box_4h_pos >= 76.0 and not brk_up_4h),
                    "box_4h_floor_trap": bool(er_48 < 0.22 and box_4h_pos <= 24.0 and not brk_dn_4h),
                    "htf_15m_bull": bool(htf_bull_closed or htf_bull_live),
                    "htf_15m_bear": bool(htf_bear_closed or htf_bear_live),
                    "htf_15m_chop": bool(vol_reg_15 == "CHOPPY" and (adx15_v < 17.5 or chop15_v >= 60.5)),
                }
            )
        self.micro_cache[symbol] = (now_s if now_s is not None else time.time(), micro_info)

    async def _refresh_htf_room(self, symbol: str) -> None:
        """Compute silent 4H/1D nearest ceiling & floor distance % so Next Long/Short never buys into a 4H wall."""
        sym_u = symbol.upper()
        st = self.radar.market_state.get(sym_u, {})
        px = float(st.get("last_price", 0.0) or 0.0)
        if px <= 0:
            return
        try:
            k4h, k1d = await self.client.get_macro_klines_cached(sym_u)
            if len(k4h) < 15:
                return
            macro = analyze_silent_macro(k4h, k1d, current_price=px)
            ceil = macro.get("nearest_ceiling")
            flr = macro.get("nearest_floor")
            ceil_dist = round(((float(ceil["bottom"]) - px) / px) * 100.0, 2) if (ceil and float(ceil.get("bottom", 0.0)) > px) else None
            flr_dist = round(((px - float(flr["top"])) / px) * 100.0, 2) if (flr and 0.0 < float(flr.get("top", 0.0)) < px) else None
            self.htf_room_cache[sym_u] = (
                time.time(),
                {
                    "htf_ceiling_dist_pct": ceil_dist,
                    "htf_ceiling_tf": str(ceil.get("timeframe", "4H")) if ceil else "4H",
                    "htf_ceiling_price": float(ceil["bottom"]) if ceil else None,
                    "htf_floor_dist_pct": flr_dist,
                    "htf_floor_tf": str(flr.get("timeframe", "4H")) if flr else "4H",
                    "htf_floor_price": float(flr["top"]) if flr else None,
                    "trend_4h": str(macro.get("trend_4h", "RANGE")),
                    "bias_1d": str(macro.get("bias_1d", "NEUTRAL")),
                },
            )
        except Exception:
            pass

    def _load_persisted_outcomes(self) -> None:
        try:
            if self.outcomes_file.exists():
                raw = json.loads(self.outcomes_file.read_text(encoding="utf-8"))
                now_ms = int(time.time() * 1000)
                raw_items = [
                    rec for rec in raw.get("outcomes", [])
                    if isinstance(rec, dict) and rec.get("id")
                ]
                ordered_asc = sorted(raw_items, key=lambda r: int(r.get("created_ms", 0) or 0))
                last_res_by_dir: Dict[Tuple[str, str], int] = {}
                purged = False
                for rec in ordered_asc:
                    sym_r = str(rec.get("symbol", ""))
                    dir_r = str(rec.get("direction", "LONG")).upper()
                    st_r = str(rec.get("status", ""))
                    c_ms = int(rec.get("created_ms", 0) or 0)
                    res_ms = int(rec.get("resolved_ms", 0) or 0)
                    # Retire stale pre-v5.5 unfilled ARMED or non-ASCII novelty meme trackers on load
                    if st_r == "ARMED" and (
                        str(rec.get("engine_version", "")) not in ("5.5", "5.7", "5.8", "5.9", "6.1", "6.2", "6.3", "6.4", "6.5") or not sym_r.isascii()
                    ):
                        rec["status"] = "EXPIRED"
                        rec["resolved_ms"] = now_ms
                        st_r = "EXPIRED"
                    # v6.5 Hygiene: Purge sub-15s clock-skew phantom outcomes and <20m duplicate post-win/stop re-entry clones
                    if st_r in ("TP2_WON", "TP1_BE_WIN", "STOPPED"):
                        if c_ms > 0 and res_ms > 0 and 0 <= (res_ms - c_ms) < 15_000:
                            purged = True
                            continue
                        prev_res = last_res_by_dir.get((sym_r, dir_r), 0)
                        if prev_res > 0 and c_ms > 0 and 0 <= (c_ms - prev_res) < 20 * 60 * 1000:
                            purged = True
                            continue
                        if res_ms > 0:
                            last_res_by_dir[(sym_r, dir_r)] = max(prev_res, res_ms)
                    self.tracked_outcomes[rec["id"]] = rec
                if purged and self.persist_outcomes:
                    self._save_persisted_outcomes()
        except Exception as exc:
            logger.debug("Could not load mover_outcomes.json: %s", exc)

    def _is_mover_on_loss_cooldown(
        self,
        symbol: str,
        now_ms: int,
        direction: Optional[str] = None,
        setup_type: Optional[str] = None,
    ) -> bool:
        """
        v5.5/v5.8 Anti-Churn, Post-Win Exhaustion & Repeat-Loser Quarantine:
          - 45-minute cooldown after a full STOPPED outcome (20m after small >=-0.50R cushion/early scratch)
          - 60-minute same-direction post-TP2_WON exhaustion cooldown on CONTINUOUS_TREND / PRE_PUMP / COIL setups
            (stops re-buying the exhausted top of BASED/AIOT/UAI/KOMA/AAVE/DOS right after banking TP2!)
          - 25-minute same-direction post-TP1_BE_WIN cooldown on CONTINUOUS_TREND setups
          - 12-hour quarantine if `symbol` went 0W-2L+ or <35% WR (<=-1.5R) across recent mover outcomes
        """
        recent_r: List[float] = []
        latest_stop_ms = 0
        is_trend_or_coil = (setup_type or "") in (
            "CONTINUOUS_TREND_LONG",
            "CONTINUOUS_TREND_SHORT",
            "PRE_PUMP_ACCUMULATION_LONG",
            "PRE_DUMP_DISTRIBUTION_SHORT",
            "PRE_BREAKOUT_COIL_LONG",
            "PRE_BREAKDOWN_COIL_SHORT",
            "BULL_FLAG_COIL_LONG",
            "BEAR_FLAG_COIL_SHORT",
        )
        for rec in self.tracked_outcomes.values():
            if rec.get("symbol") != symbol:
                continue
            # v6.2: When evaluating a specific direction on the live board, NEVER block a coin from Going LONG just because a prior virtual SHORT stopped out!
            if direction and rec.get("direction") and rec.get("direction") != direction:
                continue
            st_r = rec.get("status")
            res_ms = int(rec.get("resolved_ms") or rec.get("created_ms") or 0)
            r_val = float(rec.get("realized_r", 0.0) or 0.0)
            if st_r == "STOPPED" and res_ms > 0:
                latest_stop_ms = max(latest_stop_ms, res_ms)
                if direction is None:
                    cd_window_ms = (60 * 60 * 1000) if r_val > -0.80 else (180 * 60 * 1000)
                else:
                    # Restore v5.8 responsive same-direction board cooldown (45m full stop, 20m scratch) so real movers aren't hidden for 3-12h!
                    cd_window_ms = (20 * 60 * 1000) if r_val >= -0.55 else (45 * 60 * 1000)
                if 0 <= (now_ms - res_ms) < cd_window_ms:
                    return True
            if (
                direction
                and rec.get("direction") == direction
                and res_ms > 0
            ):
                # v6.5 Universal Same-Direction Post-Win Cooldown: prevents instant duplicate re-entries on ALL archetypes!
                if st_r == "TP2_WON":
                    tp2_cd_ms = (60 * 60 * 1000) if is_trend_or_coil else (30 * 60 * 1000)
                    if 0 <= (now_ms - res_ms) < tp2_cd_ms:
                        return True
                if st_r == "TP1_BE_WIN":
                    tp1_cd_ms = (25 * 60 * 1000) if (setup_type or "").startswith("CONTINUOUS_TREND") else (20 * 60 * 1000)
                    if 0 <= (now_ms - res_ms) < tp1_cd_ms:
                        return True
            if st_r in ("TP2_WON", "TP1_BE_WIN", "STOPPED") and res_ms > 0 and 0 <= (now_ms - res_ms) < 12 * 3600 * 1000:
                recent_r.append(r_val)
        min_quar_losses = 3 if direction else 2
        quar_window_ms = (6 * 3600 * 1000) if direction else (12 * 3600 * 1000)
        if len(recent_r) >= min_quar_losses:
            wins = sum(1 for r in recent_r if r > 0)
            if wins == 0 and latest_stop_ms > 0 and 0 <= (now_ms - latest_stop_ms) < quar_window_ms:
                return True
            if len(recent_r) >= 4 and (wins / float(len(recent_r))) < 0.30 and sum(recent_r) <= -2.0:
                if latest_stop_ms > 0 and 0 <= (now_ms - latest_stop_ms) < quar_window_ms:
                    return True
        return False

    def _save_persisted_outcomes(self) -> None:
        if not self.persist_outcomes:
            return
        try:
            self.outcomes_file.parent.mkdir(parents=True, exist_ok=True)
            ordered = sorted(self.tracked_outcomes.values(), key=lambda x: int(x.get("created_ms", 0)), reverse=True)
            active = [r for r in ordered if r.get("status") in ("ARMED", "IN_TRADE", "TP1_LOCKED")]
            resolved = [r for r in ordered if r.get("status") in ("TP2_WON", "TP1_BE_WIN", "STOPPED")][:240]
            keep = active + resolved
            self.tracked_outcomes = {r["id"]: r for r in keep}
            self.outcomes_file.write_text(json.dumps({"outcomes": keep}, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Could not save mover_outcomes.json: %s", exc)

    def _get_setup_calibration_shifts(self) -> Dict[str, int]:
        """
        v6.1 Dynamic Per-Archetype Bayesian Auto-Throttle:
          - Rewards proven >=58% WR (+2.0R+) archetypes with +3 pts
          - Penalizes <38% WR underperformers by -8 pts
          - Auto-quarantines (<28% WR & <=-2.5R over >=8 trades) with -14 pts so broken archetypes cannot bleed the board!
        """
        all_res = [
            rec for rec in self.tracked_outcomes.values()
            if rec.get("status") in ("TP2_WON", "TP1_BE_WIN", "STOPPED")
        ]
        v61_res = [rec for rec in all_res if str(rec.get("engine_version", "")) in ("6.1", "6.2", "6.3", "6.4", "6.5")]
        pool = v61_res if (self.persist_outcomes and (v61_res or any(str(r.get("engine_version", "")) == "5.9" for r in all_res))) else all_res
        by_type: Dict[str, List[float]] = {}
        for rec in pool:
            st_t = str(rec.get("setup_type", "UNKNOWN"))
            by_type.setdefault(st_t, []).append(float(rec.get("realized_r", 0.0) or 0.0))
        shifts: Dict[str, int] = {}
        for st_t, r_list in by_type.items():
            if len(r_list) < 6:
                continue
            wr = sum(1 for r in r_list if r > 0) / float(len(r_list))
            net_r = sum(r_list)
            if wr >= 0.58 and net_r >= 2.0:
                shifts[st_t] = 3
            elif (len(r_list) >= 8 and wr < 0.28 and net_r <= -2.5) or (len(r_list) >= 6 and wr == 0.0 and net_r <= -2.5):
                shifts[st_t] = -14
            elif wr < 0.38 and net_r <= -1.5:
                shifts[st_t] = -8
        return shifts

    def _is_setup_quarantined_live(self, setup_type: str, now_ms: int) -> bool:
        """
        v6.4 3-Hour Rolling Archetype Circuit-Breaker:
        Stops 92-96 raw score saturation from bypassing `-8/-14` pt shifts when an archetype is actively bleeding
        (`0W-4L+` with `<=-2.5R` or `>=8` recent trades at `<30% WR` & `<=-3.5R`), auto-releasing 3h after its last stop.
        """
        v64_pool = sorted(
            [
                rec
                for rec in self.tracked_outcomes.values()
                if rec.get("setup_type") == setup_type
                and rec.get("status") in ("TP2_WON", "TP1_BE_WIN", "STOPPED")
                and (not self.persist_outcomes or str(rec.get("engine_version", "")) in ("6.4", "6.5"))
            ],
            key=lambda x: int(x.get("resolved_ms") or x.get("created_ms") or 0),
            reverse=True,
        )[:10]
        if len(v64_pool) < 4:
            return False
        latest_res_ms = int(v64_pool[0].get("resolved_ms") or v64_pool[0].get("created_ms") or 0)
        if latest_res_ms <= 0 or (now_ms - latest_res_ms) >= 3 * 3600 * 1000:
            return False
        r_vals = [float(r.get("realized_r", 0.0) or 0.0) for r in v64_pool]
        wins = sum(1 for r in r_vals if r > 0)
        net_r = sum(r_vals)
        if wins == 0 and len(r_vals) >= 4 and net_r <= -2.5:
            return True
        if len(r_vals) >= 8 and (wins / float(len(r_vals))) < 0.30 and net_r <= -3.5:
            return True
        return False

    def _advance_mover_rec_once(
        self,
        rec: Dict[str, Any],
        px: float,
        hi_env: float,
        lo_env: float,
        ts_ms: int,
    ) -> bool:
        """Advance a single tracked mover outcome across one causal price window `(lo_env, hi_env, px, ts_ms)`."""
        status = rec.get("status", "")
        if status not in ("ARMED", "IN_TRADE", "TP1_LOCKED"):
            return False
        is_l = rec["direction"] == "LONG"
        entry = float(rec["entry_price"])
        sl = float(rec["stop_loss"])
        tp1 = float(rec["tp1"])
        tp2 = float(rec["tp2"])
        risk = max(abs(entry - sl), 1e-12)
        tp1_r = abs(tp1 - entry) / risk
        tp2_r = abs(tp2 - entry) / risk
        fee_r_m = round(min(0.35, (entry * 0.00075) / risk), 3)
        cur_sl = float(rec.get("active_sl") or sl)
        ord_kind = str(rec.get("order_kind", "LIMIT"))
        changed = False

        if status == "ARMED":
            mc_pair = self.micro_cache.get(rec.get("symbol", ""))
            mc_live = mc_pair[1] if (mc_pair and abs(ts_ms - int(float(mc_pair[0]) * 1000)) <= 95_000) else {}
            if ord_kind == "STOP_TRIGGER":
                if (
                    (is_l and lo_env <= sl)
                    or ((not is_l) and hi_env >= sl)
                    or (ts_ms - int(rec["created_ms"])) > 25 * 60 * 1000
                ):
                    rec["status"] = "EXPIRED"
                    rec["resolved_ms"] = ts_ms
                    changed = True
                elif (is_l and hi_env >= entry) or ((not is_l) and lo_env <= entry):
                    wick_rejected_back = (is_l and px <= entry - 0.12 * risk) or (
                        (not is_l) and px >= entry + 0.12 * risk
                    )
                    weak_live_wick = bool(
                        mc_live
                        and (
                            (is_l and float(mc_live.get("clv_last", 0.65)) <= 0.32 and float(mc_live.get("taker_buy_pct", 52.0)) <= 46.5)
                            or ((not is_l) and float(mc_live.get("clv_last", 0.35)) >= 0.68 and float(mc_live.get("taker_buy_pct", 48.0)) >= 53.5)
                        )
                    )
                    if wick_rejected_back or weak_live_wick:
                        rec["status"] = "EXPIRED"
                        rec["resolved_ms"] = ts_ms
                    else:
                        rec["status"] = "IN_TRADE"
                        rec["filled_ms"] = ts_ms
                    changed = True
            else:
                runaway_no_fill = (
                    (is_l and lo_env > entry and hi_env >= entry + 0.75 * risk)
                    or ((not is_l) and hi_env < entry and lo_env <= entry - 0.75 * risk)
                )
                if (
                    (is_l and lo_env <= sl)
                    or ((not is_l) and hi_env >= sl)
                    or runaway_no_fill
                    or (ts_ms - int(rec["created_ms"])) > 25 * 60 * 1000
                ):
                    rec["status"] = "EXPIRED"
                    rec["resolved_ms"] = ts_ms
                    changed = True
                elif (is_l and lo_env <= entry) or ((not is_l) and hi_env >= entry):
                    # v6.1 Anti-Knife Fill Brake: if live 5m impulse is violently crashing straight through entry with heavy adverse flow, cancel unfilled!
                    knife_crash_through = bool(
                        mc_live
                        and (
                            (
                                is_l
                                and px <= entry - 0.38 * risk
                                and float(mc_live.get("k_chg_5m_cur", 0.0)) <= -0.65
                                and float(mc_live.get("taker_buy_pct", 50.0)) <= 44.0
                                and float(mc_live.get("clv_last", 0.5)) <= 0.25
                            )
                            or (
                                (not is_l)
                                and px >= entry + 0.38 * risk
                                and float(mc_live.get("k_chg_5m_cur", 0.0)) >= 0.65
                                and float(mc_live.get("taker_buy_pct", 50.0)) >= 56.0
                                and float(mc_live.get("clv_last", 0.5)) >= 0.75
                            )
                        )
                    )
                    if knife_crash_through:
                        rec["status"] = "EXPIRED"
                        rec["resolved_ms"] = ts_ms
                    else:
                        rec["status"] = "IN_TRADE"
                        rec["filled_ms"] = ts_ms
                    changed = True
                elif (is_l and hi_env >= tp1) or ((not is_l) and lo_env <= tp1):
                    rec["status"] = "EXPIRED"
                    rec["resolved_ms"] = ts_ms
                    changed = True
        elif status == "IN_TRADE":
            mfe_now_m = ((hi_env - entry) / risk) if is_l else ((entry - lo_env) / risk)
            updated_mfe = max(float(rec.get("mfe_r", 0.0) or 0.0), mfe_now_m)
            rec["mfe_r"] = round(updated_mfe, 3)
            cur_r = ((px - entry) / risk) if is_l else ((entry - px) / risk)
            if (is_l and lo_env <= cur_sl) or ((not is_l) and hi_env >= cur_sl):
                gross_stop_r = ((cur_sl - entry) / risk) if is_l else ((entry - cur_sl) / risk)
                rec["status"] = "STOPPED"
                rec["realized_r"] = round(max(-1.0, min(-0.20, gross_stop_r)) - fee_r_m, 2)
                rec["resolved_ms"] = ts_ms
                changed = True
            elif (is_l and hi_env >= tp2) or ((not is_l) and lo_env <= tp2):
                rec["status"] = "TP2_WON"
                rec["realized_r"] = round(0.5 * tp1_r + 0.5 * tp2_r - fee_r_m, 2)
                rec["resolved_ms"] = ts_ms
                changed = True
            elif (is_l and hi_env >= tp1) or ((not is_l) and lo_env <= tp1):
                rec["status"] = "TP1_LOCKED"
                rec["tp1_ms"] = ts_ms
                # v6.1: Lock runner stop at +0.20R in profit (instead of flat 0.00R Entry) to lift Avg Win R!
                rec["active_sl"] = (entry + 0.20 * risk) if is_l else (entry - 0.20 * risk)
                changed = True
            else:
                if updated_mfe >= 1.05 and cur_r <= 0.15 and not rec.get("cushion_locked"):
                    cush_sl = (entry - 0.35 * risk) if is_l else (entry + 0.35 * risk)
                    if (is_l and cush_sl > cur_sl) or ((not is_l) and cush_sl < cur_sl):
                        rec["active_sl"] = cush_sl
                        rec["cushion_locked"] = True
                        changed = True
                elif updated_mfe >= 0.75 and cur_r <= 0.05 and not rec.get("early_shield_locked") and not rec.get("cushion_locked"):
                    # v6.1 Early +0.75R Half-Risk Shield: stops +0.80R winners from round-tripping into -1.08R full losses!
                    shield_sl = (entry - 0.45 * risk) if is_l else (entry + 0.45 * risk)
                    if (is_l and shield_sl > cur_sl) or ((not is_l) and shield_sl < cur_sl):
                        rec["active_sl"] = shield_sl
                        rec["early_shield_locked"] = True
                        changed = True
                elapsed_in_trade_ms = ts_ms - int(rec.get("filled_ms", ts_ms))
                # v6.4 Live BTC Macro-Shock Half-Risk Shield: protects correlated open movers during sudden BTC cascades/rips!
                if elapsed_in_trade_ms >= 8 * 60 * 1000:
                    btc_st_live = self.radar.market_state.get("BTCUSDT", {})
                    btc_mc_pair = self.micro_cache.get("BTCUSDT")
                    btc_mc_live = btc_mc_pair[1] if (btc_mc_pair and abs(ts_ms - int(float(btc_mc_pair[0]) * 1000)) <= 120_000) else {}
                    btc_5_lv = float(btc_mc_live.get("k_chg_5m_cur", btc_st_live.get("change_5m_pct", 0.0)) or 0.0)
                    btc_15_lv = float(btc_mc_live.get("k_chg_15m", btc_st_live.get("change_15m_pct", 0.0)) or 0.0)
                    mc_sym_pair = self.micro_cache.get(rec.get("symbol", ""))
                    mc_sym_live = mc_sym_pair[1] if (mc_sym_pair and abs(ts_ms - int(float(mc_sym_pair[0]) * 1000)) <= 120_000) else {}
                    sym_5_lv = float(mc_sym_live.get("k_chg_5m_cur", 0.0) or 0.0)
                    sym_tb_lv = float(mc_sym_live.get("taker_buy_pct", 50.0) or 50.0)
                    macro_flush_against = (
                        is_l
                        and (btc_5_lv <= -0.60 or btc_15_lv <= -1.00)
                        and sym_5_lv <= -0.55
                        and sym_tb_lv <= 44.5
                    ) or (
                        (not is_l)
                        and (btc_5_lv >= 0.60 or btc_15_lv >= 1.00)
                        and sym_5_lv >= 0.55
                        and sym_tb_lv >= 55.5
                    )
                    if macro_flush_against:
                        if cur_r <= -0.40:
                            net_r_mf = cur_r - fee_r_m
                            rec["status"] = "STOPPED"
                            rec["realized_r"] = round(max(-1.05, min(-0.20, net_r_mf)), 2)
                            rec["resolved_ms"] = ts_ms
                            rec["_last_replayed_ms"] = ts_ms
                            return True
                        shock_sl = (entry - 0.45 * risk) if is_l else (entry + 0.45 * risk)
                        if (is_l and shock_sl > cur_sl) or ((not is_l) and shock_sl < cur_sl):
                            rec["active_sl"] = shock_sl
                            rec["macro_shield_locked"] = True
                            changed = True

                # v6.4 Relaxed Early-Stall Timer: only cut truly dead 75m trades (`mfe < 0.30R` & `cur_r <= -0.45R`) so healthy 1h trend pullbacks breathe!
                if elapsed_in_trade_ms > 75 * 60 * 1000 and updated_mfe < 0.30 and cur_r <= -0.45:
                    net_r_st = cur_r - fee_r_m
                    rec["status"] = "STOPPED"
                    rec["realized_r"] = round(max(-1.10, min(-0.15, net_r_st)), 2)
                    rec["resolved_ms"] = ts_ms
                    changed = True
                elif elapsed_in_trade_ms > 90 * 60 * 1000 and 0.30 <= updated_mfe < 1.05 and cur_r <= -0.22:
                    net_r_fb = cur_r - fee_r_m
                    rec["status"] = "STOPPED"
                    rec["realized_r"] = round(max(-1.10, min(-0.12, net_r_fb)), 2)
                    rec["resolved_ms"] = ts_ms
                    changed = True
                elif elapsed_in_trade_ms > 135 * 60 * 1000:
                    net_r_t = cur_r - fee_r_m
                    rec["status"] = "TP1_BE_WIN" if net_r_t > 0 else "STOPPED"
                    rec["realized_r"] = round(max(-1.25, min(1.5, net_r_t)), 2)
                    rec["resolved_ms"] = ts_ms
                    changed = True
        elif status == "TP1_LOCKED":
            lock_sl = float(rec.get("active_sl") or entry)
            if (is_l and lo_env <= lock_sl) or ((not is_l) and hi_env >= lock_sl):
                runner_r = max(0.0, ((lock_sl - entry) / risk) if is_l else ((entry - lock_sl) / risk))
                rec["status"] = "TP1_BE_WIN"
                rec["realized_r"] = round(max(0.05, 0.5 * tp1_r + 0.5 * runner_r - fee_r_m), 2)
                rec["resolved_ms"] = ts_ms
                changed = True
            elif (is_l and hi_env >= tp2) or ((not is_l) and lo_env <= tp2):
                rec["status"] = "TP2_WON"
                rec["realized_r"] = round(0.5 * tp1_r + 0.5 * tp2_r - fee_r_m, 2)
                rec["resolved_ms"] = ts_ms
                changed = True

        rec["_last_replayed_ms"] = ts_ms
        return changed

    def step_and_register_mover_outcomes(self, rows: List[Dict[str, Any]], now_ms: Optional[int] = None) -> Dict[str, Any]:
        """
        Step open Next-Long/Short tracked trades against live prices & register top >=77 conviction setups.
        v5.9 Chronological Bar-by-Bar Sleep-Gap Replay:
          - If PC/server slept or missed >=2 five-minute candles, replays `kline_5m_buffers` strictly bar-by-bar
            in chronological order so TP1 -> Breakeven transitions (like CKBUSDT +2.16R) are honored accurately
            instead of collapsing a 3-hour sleep window into one lumped [low, high] stop-out!
        """
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        changed = False

        last_step_ms = int(getattr(self, "_last_outcome_step_ms", 0) or 0)
        if last_step_ms > 0 and (ts_ms - last_step_ms) > 12 * 60 * 1000 and len(self.radar.market_state) >= 50:
            for r_open in self.tracked_outcomes.values():
                if r_open.get("status") in ("ARMED", "IN_TRADE", "TP1_LOCKED") and r_open.get("symbol"):
                    self._gap_reseed_set.add(r_open["symbol"])
            self._wake_reseed_wait_until_ms = ts_ms + 14_000
        self._last_outcome_step_ms = ts_ms
        wake_wait_until = int(getattr(self, "_wake_reseed_wait_until_ms", 0) or 0)

        def _b_open_ms(b: Dict[str, Any]) -> int:
            return int(
                b.get("local_open_ms")
                or b.get("open_ms")
                or b.get("open_time")
                or (int(b.get("time", 0) or 0) * 1000)
            )

        for rec in list(self.tracked_outcomes.values()):
            status = rec.get("status", "")
            if status not in ("ARMED", "IN_TRADE", "TP1_LOCKED"):
                continue
            sym = rec["symbol"]
            if wake_wait_until > ts_ms and len(self.radar.market_state) >= 50:
                mc_entry = self.micro_cache.get(sym)
                if not mc_entry or (ts_ms - int(float(mc_entry[0]) * 1000)) > 120_000:
                    continue
            st = self.radar.market_state.get(sym, {})
            px = float(st.get("last_price", 0.0) or 0.0)
            if px <= 0:
                continue

            phase_ms = max(
                int(rec.get("_last_replayed_ms") or 0),
                int(rec.get("tp1_ms") or rec.get("filled_ms") or rec.get("created_ms") or ts_ms),
            )
            kbuf = self.kline_5m_buffers.get(sym)
            if kbuf and ts_ms > phase_ms:
                closed_missed = sorted(
                    [
                        b
                        for b in kbuf
                        if _b_open_ms(b) > phase_ms
                        and bool(b.get("is_closed", True))
                        and (_b_open_ms(b) + 299_000) <= ts_ms
                    ],
                    key=_b_open_ms,
                )
                if len(closed_missed) >= 2:
                    for b in closed_missed:
                        if rec.get("status") not in ("ARMED", "IN_TRADE", "TP1_LOCKED"):
                            break
                        b_open = _b_open_ms(b)
                        b_end = min(ts_ms, b_open + 299_000)
                        b_hi = float(b.get("high", px) or px)
                        b_lo = float(b.get("low", px) or px)
                        b_cl = float(b.get("close", px) or px)
                        if self._advance_mover_rec_once(rec, b_cl, b_hi, b_lo, b_end):
                            changed = True
                        phase_ms = b_end

            if rec.get("status") not in ("ARMED", "IN_TRADE", "TP1_LOCKED"):
                continue

            phase_ms = max(
                int(rec.get("_last_replayed_ms") or 0),
                int(rec.get("tp1_ms") or rec.get("filled_ms") or rec.get("created_ms") or ts_ms),
            )
            hi_env = px
            lo_env = px
            if ts_ms > phase_ms and hasattr(self.radar, "get_price_envelope_since"):
                r_env = self.radar.get_price_envelope_since(sym, phase_ms, px, exclusive=True, until_ms=ts_ms)
                hi_env = max(hi_env, float(r_env.get("high", px)))
                lo_env = min(lo_env, float(r_env.get("low", px)))
            if kbuf and ts_ms > phase_ms:
                for b in kbuf:
                    bo = _b_open_ms(b)
                    # v6.5 Strict Physical Causality: never include a clock-skewed candle whose open_ms > ts_ms!
                    if phase_ms < bo <= ts_ms:
                        hi_env = max(hi_env, float(b.get("high", px) or px))
                        lo_env = min(lo_env, float(b.get("low", px) or px))

            if self._advance_mover_rec_once(rec, px, hi_env, lo_env, ts_ms):
                changed = True

        open_recs = [
            r for r in self.tracked_outcomes.values()
            if r.get("status") in ("ARMED", "IN_TRADE", "TP1_LOCKED")
        ]
        open_keys = {(r["symbol"], r["direction"]) for r in open_recs}
        open_by_type: Dict[str, int] = {}
        open_by_dir: Dict[str, int] = {"LONG": 0, "SHORT": 0}
        open_by_dir_sector: Dict[Tuple[str, str], int] = {}
        for r in open_recs:
            st_open = str(r.get("setup_type", "OTHER"))
            d_open = str(r.get("direction", "LONG"))
            sec_open = classify_coin_sector(str(r.get("symbol", "")))
            open_by_type[st_open] = open_by_type.get(st_open, 0) + 1
            open_by_dir[d_open] = open_by_dir.get(d_open, 0) + 1
            open_by_dir_sector[(d_open, sec_open)] = open_by_dir_sector.get((d_open, sec_open), 0) + 1

        for row in rows[:20]:
            if int(row.get("score", 0)) < 78 or row.get("htf_wall_blocked"):
                continue
            if "is_pure_tradeable" in row and not bool(row.get("is_pure_tradeable")):
                continue
            d_row = str(row.get("direction", "LONG"))
            if d_row == "SHORT" and int(row.get("score", 0)) < 82:
                continue
            # v6.4 Anti-Correlation Portfolio Cap: max 6 concurrent LONGs, max 4 concurrent SHORTs (10 total), max 2 per alt sector!
            max_dir_slots = 6 if d_row == "LONG" else 4
            if open_by_dir.get(d_row, 0) >= max_dir_slots:
                continue
            sec_row = str(row.get("sector") or classify_coin_sector(str(row.get("symbol", ""))))
            if sec_row not in ("BTC_ETH", "OTHER") and open_by_dir_sector.get((d_row, sec_row), 0) >= 2:
                continue
            st_row = str(row.get("setup_type", "OTHER"))
            # Cap concurrent CONTINUOUS_TREND to max 3 per side & flat Pre-Coils to max 2
            if st_row in ("CONTINUOUS_TREND_LONG", "CONTINUOUS_TREND_SHORT") and open_by_type.get(st_row, 0) >= 3:
                continue
            if st_row in (
                "PRE_PUMP_ACCUMULATION_LONG",
                "PRE_DUMP_DISTRIBUTION_SHORT",
                "PRE_BREAKOUT_COIL_LONG",
                "PRE_BREAKDOWN_COIL_SHORT",
                "BULL_FLAG_COIL_LONG",
                "BEAR_FLAG_COIL_SHORT",
            ) and open_by_type.get(st_row, 0) >= 2 if row.get("order_kind") == "STOP_TRIGGER" else (
                st_row in ("PRE_PUMP_ACCUMULATION_LONG", "PRE_DUMP_DISTRIBUTION_SHORT") and open_by_type.get(st_row, 0) >= 5
            ):
                continue
            k = (row["symbol"], row["direction"])
            if k in open_keys or len(open_keys) >= 10:
                continue
            if self._is_mover_on_loss_cooldown(row["symbol"], ts_ms, direction=d_row, setup_type=st_row):
                continue
            oid = f"MOV_{row['symbol']}_{row['direction']}_{ts_ms}"
            self.tracked_outcomes[oid] = {
                "id": oid,
                "engine_version": "6.5",
                "order_kind": str(row.get("order_kind", "LIMIT")),
                "symbol": row["symbol"],
                "direction": row["direction"],
                "setup_type": row["setup_type"],
                "badge": row["badge"],
                "is_pre_pump": bool(row.get("is_pre_pump")),
                "score": int(row["score"]),
                "entry_price": float(row["entry_price"]),
                "stop_loss": float(row["stop_loss"]),
                "tp1": float(row["tp1"]),
                "tp2": float(row["tp2"]),
                "status": "ARMED",
                "realized_r": None,
                "created_ms": ts_ms,
                "filled_ms": None,
                "resolved_ms": None,
            }
            open_keys.add(k)
            open_by_type[st_row] = open_by_type.get(st_row, 0) + 1
            open_by_dir[d_row] = open_by_dir.get(d_row, 0) + 1
            open_by_dir_sector[(d_row, sec_row)] = open_by_dir_sector.get((d_row, sec_row), 0) + 1
            changed = True

        if changed:
            self._save_persisted_outcomes()
        return self.get_mover_performance_summary()

    def get_mover_performance_summary(self) -> Dict[str, Any]:
        all_resolved = [
            r for r in self.tracked_outcomes.values()
            if r.get("status") in ("TP2_WON", "TP1_BE_WIN", "STOPPED")
        ]
        v64_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) in ("6.4", "6.5")]
        v61_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) in ("6.1", "6.2", "6.3", "6.4", "6.5")]
        v59_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) == "5.9"]
        v58_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) in ("5.8", "5.9")]
        v55_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) in ("5.5", "5.7", "5.8", "5.9")]
        v54_resolved = [r for r in all_resolved if str(r.get("engine_version", "")) == "5.4"]
        resolved = (
            v64_resolved
            if (self.persist_outcomes and (v64_resolved or any(str(r.get("engine_version", "")) == "6.3" for r in all_resolved)))
            else (
                v61_resolved
                if v61_resolved
                else (
                    v59_resolved
                    if (not self.persist_outcomes and v59_resolved)
                    else (
                        []
                        if (self.persist_outcomes and any(str(r.get("engine_version", "")) == "5.9" for r in all_resolved))
                        else (v58_resolved if v58_resolved else (v55_resolved if v55_resolved else (v54_resolved if v54_resolved else all_resolved)))
                    )
                )
            )
        )
        active = [
            r for r in self.tracked_outcomes.values()
            if r.get("status") in ("ARMED", "IN_TRADE", "TP1_LOCKED")
        ]
        wins = sum(1 for r in resolved if float(r.get("realized_r", 0.0) or 0.0) > 0)
        losses = len(resolved) - wins
        net_r = round(sum(float(r.get("realized_r", 0.0) or 0.0) for r in resolved), 2)
        wr = round((wins / len(resolved) * 100.0), 1) if resolved else 0.0
        by_setup: Dict[str, Dict[str, Any]] = {}
        for r in resolved:
            st_k = str(r.get("setup_type", "OTHER"))
            d = by_setup.setdefault(st_k, {"trades": 0, "wins": 0, "net_r": 0.0})
            d["trades"] += 1
            if float(r.get("realized_r", 0.0) or 0.0) > 0:
                d["wins"] += 1
            d["net_r"] = round(d["net_r"] + float(r.get("realized_r", 0.0) or 0.0), 2)
        for d in by_setup.values():
            d["win_rate_pct"] = round((d["wins"] / max(1, d["trades"])) * 100.0, 1)
        return {
            "active_tracked": len(active),
            "resolved_trades": len(resolved),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": wr,
            "net_r": net_r,
            "by_setup_type": by_setup,
        }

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

        for r in snap.get("rows", [])[:16]:
            if "is_pure_tradeable" in r and not bool(r.get("is_pure_tradeable")):
                continue
            is_pre_alert = bool(r.get("is_pre_pump")) and int(r["score"]) >= 82
            is_urgent = (
                is_pre_alert
                or (r["stage"] == "CONTINUOUS_TREND" and int(r["score"]) >= 83)
                or (r["stage"] == "IGNITING_NOW" and int(r["score"]) >= 83)
                or (r["setup_type"] == "BULL_FLAG_COIL_LONG" and int(r["score"]) >= 82)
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
                "is_pre_pump": bool(r.get("is_pre_pump")),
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
                al_type = (
                    ("PRE_PUMP_LONG" if r["direction"] == "LONG" else "PRE_DUMP_SHORT")
                    if is_pre_alert
                    else ("IGNITING_LONG" if r["direction"] == "LONG" else "DUMPING_SHORT")
                )
                await self.on_update(
                    {
                        "type": "radar_alert",
                        "data": {
                            "symbol": r["symbol"],
                            "alert_type": al_type,
                            "price": r["last_price"],
                            "change_24h_pct": r["change_24h_pct"],
                            "reason": f"{r['badge']} • {r['reason']}",
                            "timestamp": now_ms,
                        },
                    }
                )

        snap["recent_ignitions"] = list(self.recent_ignitions)[:20]

    def get_session_snapshot(
        self,
        min_vol_usdt: float = 0.0,
        pure_only: bool = False,
        read_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Build Next-Long, Next-Short & Pre-Pump Accumulation payload across active USDT Perps.
        When `pure_only=True` (v5.4+ Live Futures Sniper Default), strictly emits ONLY verified, liquid,
        multi-timeframe-aligned, high-expectancy setups — zero fake unseeded tickers, zero illiquid/low-tick
        scam-wick contracts, zero passive beta clones, and zero board padding!
        When `read_only=True`, computes the snapshot without mutating `_signal_persistence` or `tracked_outcomes`.
        """
        now_s = time.time()
        eff_min_vol = max(2_000_000.0 if pure_only else 0.0, float(min_vol_usdt))
        if not isinstance(self._snap_cache, dict):
            self._snap_cache = {}
        cache_key = (eff_min_vol, bool(pure_only))
        cached_snap = self._snap_cache.get(cache_key)
        if cached_snap and (now_s - cached_snap[0]) < 2.5:
            return cached_snap[1]
        now_ms = int(now_s * 1000)

        long_rows: List[Dict[str, Any]] = []
        short_rows: List[Dict[str, Any]] = []

        btc_st = self.radar.market_state.get("BTCUSDT", {})
        btc_mc = (self.micro_cache.get("BTCUSDT") or (0.0, {}))[1]
        btc_5m_ref = float(btc_mc.get("k_chg_5m_cur", btc_st.get("change_5m_pct", 0.0)) or 0.0)
        btc_15m_ref = float(btc_mc.get("k_chg_15m", btc_st.get("change_15m_pct", 0.0)) or 0.0)
        btc_1h_ref = float(btc_mc.get("k_chg_1h", 0.0) or 0.0)
        btc_24h_ref = float(btc_st.get("change_24h_pct", 0.0) or 0.0)
        macro_shock = detect_macro_whipsaw_shock(btc_st, btc_mc, now_s=now_s)
        alt_rotation = compute_alt_rotation_regime(self.radar.market_state, self.micro_cache)

        # v5.7 Broad Market-Breadth & Steady-BTC Trend Counter-Trend Shield (stops weak counter-trend SHORTs on green bull days)
        liquid_breadth_rows = [
            s_v for sym_k, s_v in self.radar.market_state.items()
            if sym_k != "BTCDOMUSDT" and float(s_v.get("quote_volume_24h", 0.0) or 0.0) >= 5_000_000.0
        ]
        breadth_green_ratio = (
            sum(1 for s_v in liquid_breadth_rows if float(s_v.get("change_24h_pct", 0.0) or 0.0) > 0.5)
            / float(len(liquid_breadth_rows))
        ) if len(liquid_breadth_rows) >= 12 else 0.50
        breadth_red_ratio = (
            sum(1 for s_v in liquid_breadth_rows if float(s_v.get("change_24h_pct", 0.0) or 0.0) < -0.5)
            / float(len(liquid_breadth_rows))
        ) if len(liquid_breadth_rows) >= 12 else 0.50
        intraday_green_15m_ratio = (
            sum(1 for s_v in liquid_breadth_rows if float(s_v.get("change_15m_pct", 0.0) or 0.0) >= 0.20)
            / float(len(liquid_breadth_rows))
        ) if len(liquid_breadth_rows) >= 12 else 0.0
        intraday_red_15m_ratio = (
            sum(1 for s_v in liquid_breadth_rows if float(s_v.get("change_15m_pct", 0.0) or 0.0) <= -0.20)
            / float(len(liquid_breadth_rows))
        ) if len(liquid_breadth_rows) >= 12 else 0.0
        broad_bull_tape = bool(
            (
                len(liquid_breadth_rows) >= 12
                and breadth_green_ratio >= 0.65
                and btc_24h_ref >= 1.0
                and (btc_15m_ref >= 0.20 or intraday_green_15m_ratio >= 0.55)
            )
            or (btc_1h_ref >= 0.85 and btc_15m_ref >= 0.25 and btc_24h_ref >= 1.8)
        )
        broad_bear_tape = bool(
            (
                len(liquid_breadth_rows) >= 12
                and breadth_red_ratio >= 0.65
                and btc_24h_ref <= -1.0
                and (btc_15m_ref <= -0.20 or intraday_red_15m_ratio >= 0.55)
            )
            or (btc_1h_ref <= -0.85 and btc_15m_ref <= -0.25 and btc_24h_ref <= -1.8)
        )
        # v6.2: Use strictly LIVE intraday BTC/tape direction (never stale 24h red% that locks out LONGs for 18h during recoveries!)
        soft_bear_pullback = bool(
            broad_bear_tape
            or (btc_15m_ref <= -0.38 and btc_5m_ref <= -0.08)
            or (btc_1h_ref <= -0.75 and btc_15m_ref <= -0.15)
        )
        soft_bull_bounce = bool(
            broad_bull_tape
            or (btc_15m_ref >= 0.38 and btc_5m_ref >= 0.08)
            or (btc_1h_ref >= 0.75 and btc_15m_ref >= 0.15)
        )
        # v6.4 Intraday Bull-Bid Guard: stops weak shorts from firing into rising intraday altcoin tape (08:00-14:00 -6.50R short bleed)
        intraday_bull_bid = bool(
            soft_bull_bounce
            or (len(liquid_breadth_rows) >= 12 and intraday_green_15m_ratio >= 0.45 and btc_15m_ref >= 0.12)
        )

        if btc_15m_ref <= -1.15 or btc_5m_ref <= -0.75:
            btc_reg_state = "BTC_FLUSH_CASCADE"
            btc_reg_banner = f"⚠️ BTC FLUSH CASCADE ({btc_15m_ref:+.2f}% 15m) — Weak Beta Longs Suppressed; Showing Decoupled RS Alpha & Shorts"
        elif btc_15m_ref >= 1.15 or btc_5m_ref >= 0.75:
            btc_reg_state = "BTC_SQUEEZE_RIP"
            btc_reg_banner = f"🚀 BTC SQUEEZE RIP ({btc_15m_ref:+.2f}% 15m) — Counter-Trend Shorts Suppressed; Showing Leaders & Squeezes"
        elif broad_bull_tape and not macro_shock["active"]:
            btc_reg_state = "BROAD_BULL_TAPE"
            btc_reg_banner = f"🟢 BROAD BULL TAPE ({breadth_green_ratio * 100.0:.0f}% Green Breadth • BTC {btc_24h_ref:+.1f}%) — Weak Shorts Blocked; Decoupled Breakdowns Only"
        elif broad_bear_tape and not macro_shock["active"]:
            btc_reg_state = "BROAD_BEAR_TAPE"
            btc_reg_banner = f"🔴 BROAD BEAR TAPE ({breadth_red_ratio * 100.0:.0f}% Red Breadth • BTC {btc_24h_ref:+.1f}%) — Weak Longs Blocked; Decoupled RS Leaders Only"
        else:
            btc_reg_state = "NORMAL"
            btc_reg_banner = macro_shock["badge"] if macro_shock["active"] else alt_rotation["badge"]
        setup_shifts = self._get_setup_calibration_shifts()
        live_5m_mesh_ready = len(self.kline_5m_buffers) >= 20
        is_live_universe = len(self.radar.market_state) >= 50
        mutate_state = (not read_only) and (pure_only or not is_live_universe)
        if mutate_state:
            # Prune stale persistence locks unseen for > 12 minutes
            for p_sym, p_rec in list(self._signal_persistence.items()):
                if (now_ms - int(p_rec.get("last_seen_ms", 0))) > 12 * 60 * 1000:
                    self._signal_persistence.pop(p_sym, None)

        for sym, st in list(self.radar.market_state.items()):
            if sym == "BTCDOMUSDT":
                continue
            if pure_only and not sym.isascii():
                continue
            cached = self.micro_cache.get(sym)
            micro = cached[1] if (cached and (now_s - cached[0]) < 330.0) else None
            # v5.4 Zero-Fake Rule: in live futures / pure mode / active 5m mesh, NEVER emit blind ticker-ring guesses without real 5m kline microstructure!
            if (pure_only or live_5m_mesh_ready or is_live_universe) and micro is None:
                continue
            dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
            htf_cached = (self.htf_room_cache.get(sym) or (0.0, {}))[1]
            coin_5m_v = float((micro or {}).get("k_chg_5m_cur", st.get("change_5m_pct", 0.0)) or 0.0)
            coin_15m_v = float((micro or {}).get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
            eval_st = {
                **htf_cached,
                **st,
                "open_interest_usdt": float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0),
                "oi_delta_5m_pct": float(st.get("oi_delta_5m_pct", 0.0) or dv_cached.get("oi_delta_5m_pct", 0.0) or 0.0),
                "oi_delta_15m_pct": float(st.get("oi_delta_15m_pct", 0.0) or dv_cached.get("oi_delta_15m_pct", 0.0) or 0.0),
                "oi_delta_1h_pct": float(st.get("oi_delta_1h_pct", 0.0) or dv_cached.get("oi_delta_1h_pct", 0.0) or 0.0),
                "trapped_oi_regime": dv_cached.get("trapped_oi_regime", st.get("trapped_oi_regime", "NONE")),
                "spot_perp_regime": dv_cached.get("spot_perp_regime", st.get("spot_perp_regime", "NEUTRAL")),
                "smart_money_bias": dv_cached.get("smart_money_bias", st.get("smart_money_bias", "BALANCED")),
                "btc_change_5m_pct": btc_5m_ref,
                "btc_change_15m_pct": btc_15m_ref,
                "btc_regime_state": btc_reg_state,
                "macro_shock_active": macro_shock["active"],
                "alt_rotation": alt_rotation,
                "rs_5m_vs_btc": 0.0 if sym == "BTCUSDT" else round(coin_5m_v - btc_5m_ref, 3),
                "rs_15m_vs_btc": 0.0 if sym == "BTCUSDT" else round(coin_15m_v - btc_15m_ref, 3),
            }
            if self.multi_ex is not None:
                eval_st["multi_exchange"] = self.multi_ex.get_symbol_consensus(sym, eval_st, now_s=now_s)
            primary_verdict = evaluate_directional_mover(eval_st, micro=micro, min_vol_usdt=eff_min_vol)
            if primary_verdict["direction"] == "NEUTRAL" and not primary_verdict.get("alt_candidates"):
                continue

            cand_pool = [primary_verdict] + (list(primary_verdict.get("alt_candidates", ())) if pure_only else [])
            for base_cand in cand_pool:
                verdict = dict(base_cand)
                if verdict.get("direction") == "NEUTRAL":
                    continue
                st_shift = setup_shifts.get(str(verdict.get("setup_type", "")), 0)
                if st_shift:
                    verdict["score"] = max(0, min(99, int(verdict["score"]) + st_shift))
                if sym in self.learner.quarantined_symbols:
                    verdict["score"] = max(0, int(verdict["score"]) - 4)

                # v5.1/v6.3 Signal Persistence Hysteresis & Opposite-Side Anti-Flip Lock (committed only AFTER passing pure verification!)
                raw_sc = int(verdict["score"])
                v_dir = str(verdict["direction"])
                px_cur = float(st.get("last_price", 0.0) or 0.0)
                prev_lock = self._signal_persistence.get(sym)
                held_min = 0.0
                scans_held = 1
                move_since_spotted = 0.0

                if prev_lock and prev_lock.get("direction") != v_dir and (now_ms - int(prev_lock.get("last_seen_ms", 0))) < 12 * 60 * 1000:
                    if raw_sc < 86:
                        continue
                    prev_lock = None

                if prev_lock and prev_lock.get("direction") == v_dir and not bool(verdict.get("htf_wall_blocked", False)):
                    smoothed_f = 0.65 * float(raw_sc) + 0.35 * float(prev_lock.get("smoothed_score", raw_sc))
                    eff_sc = int(round(smoothed_f))
                    if raw_sc < 70 or eff_sc < 72:
                        continue
                    first_ms = int(prev_lock.get("first_seen_ms", now_ms))
                    anchor_px = float(prev_lock.get("anchor_price", px_cur) or px_cur)
                    scans_held = int(prev_lock.get("scans_held", 1)) + 1
                    held_min = round(max(0.0, (now_ms - first_ms) / 60000.0), 1)
                    if anchor_px > 0 and px_cur > 0:
                        raw_mv_sp = ((px_cur - anchor_px) / anchor_px) * 100.0
                        move_since_spotted = round(raw_mv_sp if v_dir == "LONG" else -raw_mv_sp, 2)
                    next_persist_state = {
                        "direction": v_dir,
                        "first_seen_ms": first_ms,
                        "last_seen_ms": now_ms,
                        "anchor_price": anchor_px,
                        "smoothed_score": smoothed_f,
                        "scans_held": scans_held,
                    }
                    verdict["score"] = max(0, min(99, eff_sc))
                else:
                    if raw_sc < 74:
                        continue
                    next_persist_state = {
                        "direction": v_dir,
                        "first_seen_ms": now_ms,
                        "last_seen_ms": now_ms,
                        "anchor_price": px_cur,
                        "smoothed_score": float(raw_sc),
                        "scans_held": 1,
                    }

                meta = self.client.symbols_meta.get(sym, {})
                prec = int(meta.get("pricePrecision", 4))
                px = float(st.get("last_price", 0.0) or 0.0)
                hi24 = float(st.get("high_24h", 0.0) or 0.0)
                lo24 = float(st.get("low_24h", 0.0) or 0.0)
                pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (px > 0 and hi24 > lo24 > 0) else 50.0

                atr = float(micro["atr_5m"]) if micro and micro.get("atr_5m") else max(px * 0.006, (hi24 - lo24) * 0.05 if hi24 > lo24 else px * 0.006)
                is_long = verdict["direction"] == "LONG"
                is_pre = bool(verdict.get("is_pre_pump"))
                stg_now = str(verdict.get("stage", "GETTING_READY"))
                st_type_now = str(verdict.get("setup_type", ""))
                is_trend_flag_coil = st_type_now in ("BULL_FLAG_COIL_LONG", "BEAR_FLAG_COIL_SHORT")
                is_dormant_pre_coil = st_type_now in (
                    "PRE_PUMP_ACCUMULATION_LONG",
                    "PRE_DUMP_DISTRIBUTION_SHORT",
                    "PRE_BREAKOUT_COIL_LONG",
                    "PRE_BREAKDOWN_COIL_SHORT",
                )
                is_flat_pre_coil = is_dormant_pre_coil or is_trend_flag_coil
                # v5.5/v6.3: Convert ALL Pre-Coil / Pre-Pump AND Bull/Bear Flag-Coil setups in Pure Mode into True Outside-Coil
                # Breakout Stop-Triggers (`STOP_TRIGGER`) so wrong-way squeezes/dumps expire UNFILLED at 0.00R!
                use_stop_trigger = bool(pure_only and is_flat_pre_coil)
                order_kind = "STOP_TRIGGER" if use_stop_trigger else "LIMIT"
                is_mega_m = sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT")
                base_risk = max(1.30 * atr, px * (0.0052 if is_mega_m else 0.0090))
                ema9_v = float(micro["ema9"]) if (micro and micro.get("ema9")) else (px - 0.22 * atr if is_long else px + 0.22 * atr)
                ema21_v = float(micro["ema21"]) if (micro and micro.get("ema21")) else ema9_v
                ema_pocket = 0.55 * ema9_v + 0.45 * ema21_v
                max_struct_cap = max(2.75 * atr, px * 0.033)
                max_risk_cap = max(2.45 * atr, px * 0.031)
                if is_long:
                    if use_stop_trigger:
                        hi6_v = float(micro["hi_6"]) if (micro and micro.get("hi_6")) else (px + 0.22 * atr)
                        hi12_v = float(micro["hi_12"]) if (micro and micro.get("hi_12")) else hi6_v
                        coil_ceiling = hi12_v if (hi12_v >= hi6_v and (hi12_v - px) <= 0.95 * atr) else hi6_v
                        entry_raw = max(px + 0.18 * atr, min(max(coil_ceiling + 0.06 * atr, px + 0.18 * atr), px + 0.85 * atr))
                    elif stg_now in ("IGNITING_NOW", "REVERSAL_IGNITION"):
                        entry_raw = min(px - 0.15 * atr, max(px - 0.48 * atr, ema9_v))
                    elif stg_now == "CONTINUOUS_TREND":
                        entry_raw = min(px - 0.18 * atr, max(px - 0.54 * atr, ema9_v))
                    else:
                        entry_raw = min(px - 0.15 * atr, max(px - 0.52 * atr, ema_pocket))
                    entry = round(entry_raw, prec)
                    swing_sl_6 = (float(micro["lo_6"]) - 0.26 * atr) if (micro and micro.get("lo_6")) else (entry - base_risk)
                    # v6.3 Momentum Spine Anchor: if a coin pumped >2.1 ATR over 30m, anchor invalidation to 15m swing + EMA21 spine instead of 30m-old base!
                    if stg_now in ("IGNITING_NOW", "CONTINUOUS_TREND") and micro and (entry - swing_sl_6) > max(2.15 * atr, entry * 0.022):
                        lo3_ref = float(micro.get("lo_3") or micro.get("lo_6") or entry)
                        spine_sl = min(lo3_ref, ema21_v) - 0.26 * atr
                        swing_sl = max(swing_sl_6, min(entry - base_risk, spine_sl))
                    else:
                        swing_sl = swing_sl_6
                    struct_dist = entry - swing_sl
                    if not is_pre and struct_dist > max_struct_cap:
                        continue
                    risk = max(base_risk, min(max_risk_cap, struct_dist)) if struct_dist > 0 else base_risk
                    sl = round(entry - risk, prec)
                    rr_mult = 2.60 if is_pre else 2.45
                    tp1 = round(entry + 1.35 * risk, prec)
                    tp2 = round(entry + rr_mult * risk, prec)
                else:
                    if use_stop_trigger:
                        lo6_v = float(micro["lo_6"]) if (micro and micro.get("lo_6")) else (px - 0.22 * atr)
                        lo12_v = float(micro["lo_12"]) if (micro and micro.get("lo_12")) else lo6_v
                        coil_floor = lo12_v if (0 < lo12_v <= lo6_v and (px - lo12_v) <= 0.95 * atr) else lo6_v
                        entry_raw = min(px - 0.18 * atr, max(min(coil_floor - 0.06 * atr, px - 0.18 * atr), px - 0.85 * atr))
                    elif stg_now in ("IGNITING_NOW", "REVERSAL_IGNITION"):
                        entry_raw = max(px + 0.15 * atr, min(px + 0.48 * atr, ema9_v))
                    elif stg_now == "CONTINUOUS_TREND":
                        entry_raw = max(px + 0.18 * atr, min(px + 0.54 * atr, ema9_v))
                    else:
                        entry_raw = max(px + 0.15 * atr, min(px + 0.52 * atr, ema_pocket))
                    entry = round(entry_raw, prec)
                    swing_sl_6 = (float(micro["hi_6"]) + 0.26 * atr) if (micro and micro.get("hi_6")) else (entry + base_risk)
                    if stg_now in ("IGNITING_NOW", "CONTINUOUS_TREND") and micro and (swing_sl_6 - entry) > max(2.15 * atr, entry * 0.022):
                        hi3_ref = float(micro.get("hi_3") or micro.get("hi_6") or entry)
                        spine_sl = max(hi3_ref, ema21_v) + 0.26 * atr
                        swing_sl = min(swing_sl_6, max(entry + base_risk, spine_sl))
                    else:
                        swing_sl = swing_sl_6
                    struct_dist = swing_sl - entry
                    if not is_pre and struct_dist > max_struct_cap:
                        continue
                    risk = max(base_risk, min(max_risk_cap, struct_dist)) if struct_dist > 0 else base_risk
                    sl = round(entry + risk, prec)
                    rr_mult = 2.60 if is_pre else 2.45
                    tp1 = round(max(px * 0.05, entry - 1.35 * risk), prec)
                    tp2 = round(max(px * 0.05, entry - rr_mult * risk), prec)

                mc = micro or {}
                dist_atr_m = abs(px - entry) / max(atr, 1e-12)
                ml_eval = self.learner.score_setup(
                    symbol=sym,
                    side=verdict["direction"],
                    timeframe="5m",
                    heuristic_prob=min(0.80, 0.38 + verdict["score"] * 0.0040),
                    heuristic_expected_r=round(0.18 + (verdict["score"] - 62) * 0.020, 2),
                    archetype=str(verdict.get("setup_type", "BREAKOUT_IGNITION_LONG" if is_long else "BREAKDOWN_IGNITION_SHORT")),
                    confluence_score=float(verdict["score"]),
                    counter_score=max(30.0, 102.0 - float(verdict["score"])),
                    rr_ratio=rr_mult,
                    entry_distance_atr=dist_atr_m,
                    alpha_context={
                        "archetype": str(verdict.get("setup_type", "")),
                        "spot_perp_regime": str(eval_st.get("spot_perp_regime", "NEUTRAL")),
                        "cross_ex_regime": str(verdict.get("cross_ex_regime", "NEUTRAL")),
                        "micro_5m": mc,
                    },
                )
                disp_5m = float(mc.get("k_chg_5m_impulse", st.get("change_5m_pct", 0.0)) or 0.0)
                if abs(float(st.get("change_5m_pct", 0.0) or 0.0)) > abs(disp_5m):
                    disp_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
                disp_15m = float(mc.get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
                # v6.2: Symmetric 3-bar-verified active impulse taker share (restores v5.8 LONG richness while still blocking net-seller fake spikes!)
                tb_3_p = float(mc.get("taker_buy_pct", 50.0) or 50.0)
                tb_6_p = float(mc.get("sustained_buy_pct_6", tb_3_p) or tb_3_p)
                imp_b_p = float(mc.get("impulse_taker_buy_pct", tb_3_p) or tb_3_p)
                imp_s_p = float(mc.get("impulse_taker_sell_low_pct", tb_3_p) or tb_3_p)
                if is_long:
                    if is_pre:
                        disp_tb = float(max(tb_3_p, tb_6_p))
                    elif tb_3_p >= 50.5:
                        disp_tb = float(max(tb_3_p, 0.58 * imp_b_p + 0.42 * tb_3_p))
                    else:
                        disp_tb = float(tb_3_p)
                else:
                    if is_pre:
                        disp_tb = float(min(tb_3_p, tb_6_p))
                    elif tb_3_p <= 49.5:
                        disp_tb = float(min(tb_3_p, 0.58 * imp_s_p + 0.42 * tb_3_p))
                    else:
                        disp_tb = float(tb_3_p)

                dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
                oi_usdt_row = round(float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0), 0)
                oi_d24_row = round(float(dv_cached.get("oi_delta_24h_pct", 0.0) or 0.0), 2)
                qvol_row = round(float(st.get("quote_volume_24h", 0.0) or 0.0), 0)
                vol_surge_row = round(max(float(st.get("vol_pace_5m_mult", 1.0) or 1.0), float(mc.get("rvol_5m", 1.0))), 2)
                fund_row = round(float(st.get("funding_rate_pct", 0.0) or 0.0), 4)
                fund_8h_row = equiv_8h_funding(fund_row, st.get("funding_interval_hours", 8))
                oi15_row = round(float(eval_st.get("oi_delta_15m_pct", 0.0) or 0.0), 2)
                oi1h_row = round(float(eval_st.get("oi_delta_1h_pct", 0.0) or 0.0), 2)
                rs15_row = float(eval_st["rs_15m_vs_btc"])
                k5_cur_p = float(mc.get("k_chg_5m_cur", disp_5m) or 0.0)
                stretch_p = abs(float(mc.get("ema21_stretch_atr", 0.0) or 0.0))
                rsi5_p = float(mc.get("rsi_5m", 50.0) or 50.0)

                # v5.4/v6.3 Pure Tradeable Futures Verification (ATR-scaled stop ceiling up to 3.60% so high-momentum alt pumpers aren't excluded!)
                tick_sz = float(meta.get("tickSize", 0.0) or (10.0 ** (-prec)))
                actual_risk = abs(entry - sl)
                risk_ticks = int(round(actual_risk / max(tick_sz, 1e-12))) if actual_risk > 0 else 0
                stop_pct_row = (actual_risk / max(entry, 1e-12)) * 100.0
                atr_pct_row = (atr / max(px, 1e-12)) * 100.0
                max_stop_pct_cap = min(3.60, max(2.65, 2.30 * atr_pct_row))
                on_loss_cd = self._is_mover_on_loss_cooldown(
                    sym,
                    now_ms,
                    direction=verdict["direction"],
                    setup_type=st_type_now,
                )

                flow_ok_p = (
                    (is_long and (disp_tb >= 53.2 or bool(mc.get("bull_cvd_absorption"))))
                    or ((not is_long) and (disp_tb <= 46.8 or bool(mc.get("bear_cvd_exhaustion"))))
                )
                cross_reg_p = str(verdict.get("cross_ex_regime", "NEUTRAL"))
                sp_reg_p = str(eval_st.get("spot_perp_regime", "NEUTRAL"))
                trap_oi_p = str(eval_st.get("trapped_oi_regime", "NONE"))
                whale_deriv_ok_p = (
                    (oi15_row >= 0.55 or oi1h_row >= 1.10)
                    or (is_long and (fund_8h_row <= -0.014 or trap_oi_p == "TRAPPED_SHORTS_UNDERWATER" or sp_reg_p in ("SPOT_ACCUMULATION_BULL", "SPOT_LED_BREAKOUT") or cross_reg_p in ("HL_WHALES_LONG_VS_BINANCE_SHORTS", "BYBIT_LEADING_LONG", "GLOBAL_4EX_OI_SURGE_BULL")))
                    or ((not is_long) and (fund_8h_row >= 0.015 or trap_oi_p == "TRAPPED_LONGS_UNDERWATER" or sp_reg_p in ("PERP_FOMO_BULL_TRAP", "SPOT_LED_DUMP") or cross_reg_p in ("HL_WHALES_SHORT_VS_BINANCE_LONGS", "BYBIT_LEADING_SHORT", "GLOBAL_4EX_OI_SURGE_BEAR")))
                    or float(verdict.get("whale_ticket_mult", 1.0) or 1.0) >= 1.85
                    or (vol_surge_row >= 1.80 and ((is_long and disp_tb >= 55.0) or ((not is_long) and disp_tb <= 45.0)))
                )
                rs_or_leader_ok_p = (
                    sym in ("BTCUSDT", "ETHUSDT")
                    or (is_long and rs15_row >= 0.22)
                    or ((not is_long) and rs15_row <= -0.22)
                    or vol_surge_row >= 1.50
                )
                has_15m_p = "regime_15m" in mc
                # v6.3 Consolidation-Breakout Override: a tight 2h base naturally starts with low 15m ADX (`htf_15m_chop=True`);
                # allow verified high-volume 12/24-bar range escapes through immediately instead of waiting 30m until overextended!
                confirmed_5m_range_escape = bool(
                    (
                        is_long
                        and (bool(mc.get("breakout_up_24")) or bool(mc.get("breakout_up_12")))
                        and vol_surge_row >= 1.38
                        and disp_tb >= 53.8
                        and k5_cur_p >= 0.28
                    )
                    or (
                        (not is_long)
                        and (bool(mc.get("breakout_down_24")) or bool(mc.get("breakout_down_12")))
                        and vol_surge_row >= 1.38
                        and disp_tb <= 46.2
                        and k5_cur_p <= -0.28
                    )
                )
                htf_aligned_p = (
                    (not has_15m_p)
                    or confirmed_5m_range_escape
                    or (
                        not bool(mc.get("htf_15m_chop"))
                        and (
                            (is_long and (bool(mc.get("htf_15m_bull")) or bool(mc.get("breakout_up_4h")) or bool(mc.get("spring_reclaim_long"))))
                            or ((not is_long) and (bool(mc.get("htf_15m_bear")) or bool(mc.get("breakout_down_4h")) or bool(mc.get("upthrust_trap_short"))))
                        )
                    )
                    or (
                        ((is_long and bool(mc.get("spring_reclaim_long"))) or ((not is_long) and bool(mc.get("upthrust_trap_short"))))
                        and int(verdict["score"]) >= 86
                    )
                )
                structure_ok_p = htf_aligned_p and (
                    confirmed_5m_range_escape
                    or (has_15m_p and str(mc.get("regime_15m")) in ("TRENDING", "TRANSITION"))
                    or bool(mc.get("breakout_up_12" if is_long else "breakout_down_12"))
                    or bool(mc.get("spring_reclaim_long" if is_long else "upthrust_trap_short"))
                    or float(mc.get("compression_ratio", 1.0) or 1.0) <= 0.75
                    or int(verdict.get("bars_on_trend_8", 0)) >= 6
                )
                inst_conf_cnt = sum((flow_ok_p, whale_deriv_ok_p, rs_or_leader_ok_p, structure_ok_p))
                is_liquid_or_base_escape = bool(
                    qvol_row >= 25_000_000.0
                    or (
                        bool(mc.get("breakout_up_24" if is_long else "breakout_down_24"))
                        and float(mc.get("base_24_rng_pct", 99.0) or 99.0) <= 5.20
                    )
                )
                climax_5m_cap = 2.95 if is_liquid_or_base_escape else 1.95
                stretch_climax_cap = 2.30 if is_liquid_or_base_escape else 1.65
                rsi_long_climax_cap = 75.5 if is_liquid_or_base_escape else 71.0
                rsi_short_climax_cap = 24.5 if is_liquid_or_base_escape else 29.0
                not_late_climax_p = not (
                    st_type_now in ("BREAKOUT_IGNITION_LONG", "BREAKDOWN_IGNITION_SHORT")
                    and (
                        abs(disp_5m) >= climax_5m_cap
                        or stretch_p >= stretch_climax_cap
                        or bool(mc.get("two_sided_whipsaw_bar"))
                        or (is_long and rsi5_p >= rsi_long_climax_cap)
                        or ((not is_long) and rsi5_p <= rsi_short_climax_cap)
                    )
                )
                if st_type_now == "BULL_FLAG_COIL_LONG":
                    # Untouched +3.24R winner in v6.3!
                    coil_break_trigger_ok = bool(
                        (qvol_row == 0.0 or qvol_row >= 4_000_000.0 or oi1h_row >= 1.6)
                        and (not soft_bear_pullback or rs15_row >= 0.45)
                        and (bool(mc.get("coil_pressing_high")) or bool(mc.get("breakout_up_12")) or bool(mc.get("higher_lows_3")))
                        and k5_cur_p >= -0.18
                        and disp_tb >= 53.2
                    )
                elif st_type_now == "BEAR_FLAG_COIL_SHORT":
                    # v6.4: Cure 0W-6L (-5.08R) micro-cap downside stop-hunt trap — require $15M+ depth + UTAD/CVD whale rejection + 1.45x vol!
                    coil_break_trigger_ok = bool(
                        (qvol_row == 0.0 or qvol_row >= 15_000_000.0)
                        and (not intraday_bull_bid or rs15_row <= -0.75)
                        and (bool(mc.get("upthrust_trap_short")) or (bool(mc.get("bear_cvd_exhaustion")) and oi15_row >= 0.85))
                        and (bool(mc.get("coil_pressing_low")) or bool(mc.get("breakout_down_12")))
                        and vol_surge_row >= 1.45
                        and k5_cur_p <= -0.15
                        and disp_tb <= 44.5
                    )
                else:
                    coil_break_trigger_ok = (
                        (not is_dormant_pre_coil)
                        or (
                            (
                                (is_long and (qvol_row == 0.0 or qvol_row >= 5_000_000.0 or oi1h_row >= 2.0 or oi15_row >= 1.10))
                                or ((not is_long) and (qvol_row == 0.0 or qvol_row >= 15_000_000.0))
                            )
                            and (
                                (
                                    is_long
                                    and (not soft_bear_pullback or (bool(mc.get("spring_reclaim_long")) and int(verdict["score"]) >= 89))
                                    and (
                                        (bool(mc.get("spring_reclaim_long")) and vol_surge_row >= 1.30 and disp_tb >= 54.5)
                                        or (
                                            (bool(mc.get("coil_pressing_high")) or bool(mc.get("breakout_up_12")))
                                            and k5_cur_p >= 0.25
                                            and vol_surge_row >= 1.40
                                            and disp_tb >= 55.0
                                        )
                                    )
                                )
                                or (
                                    (not is_long)
                                    and (not intraday_bull_bid or (bool(mc.get("upthrust_trap_short")) and int(verdict["score"]) >= 90 and rs15_row <= -0.75))
                                    and (
                                        (bool(mc.get("upthrust_trap_short")) and vol_surge_row >= 1.40 and disp_tb <= 44.8)
                                        or (
                                            bool(mc.get("bear_cvd_exhaustion"))
                                            and (bool(mc.get("coil_pressing_low")) or bool(mc.get("breakout_down_12")))
                                            and k5_cur_p <= -0.25
                                            and vol_surge_row >= 1.45
                                            and disp_tb <= 44.5
                                        )
                                    )
                                )
                            )
                        )
                    )
                trend_pullback_regime_ok = True
                if st_type_now == "CONTINUOUS_TREND_LONG":
                    chg24_p = float(st.get("change_24h_pct", 0.0) or 0.0)
                    if pos24 >= 95.0 and chg24_p >= 16.0 and rsi5_p >= 73.5 and not bool(mc.get("breakout_up_12")):
                        trend_pullback_regime_ok = False
                    elif soft_bear_pullback:
                        trend_pullback_regime_ok = bool(
                            rs15_row >= 0.50
                            and disp_tb >= 54.0
                            and k5_cur_p >= -0.05
                            and int(verdict["score"]) >= 83
                        )
                elif st_type_now == "CONTINUOUS_TREND_SHORT":
                    chg24_p = float(st.get("change_24h_pct", 0.0) or 0.0)
                    if pos24 <= 5.0 and chg24_p <= -16.0 and rsi5_p <= 26.5 and not bool(mc.get("breakout_down_12")):
                        trend_pullback_regime_ok = False
                    elif soft_bull_bounce:
                        trend_pullback_regime_ok = bool(
                            rs15_row <= -0.50
                            and disp_tb <= 46.0
                            and k5_cur_p <= 0.05
                            and int(verdict["score"]) >= 83
                        )
                elif st_type_now == "BREAKOUT_IGNITION_LONG":
                    clv_ok_brk_l = ("clv_last" not in mc) or float(mc.get("clv_last", 0.65) or 0.65) >= 0.54
                    brk_or_oi_l = bool(mc.get("breakout_up_12")) or oi15_row >= 0.45 or vol_surge_row >= 1.45 or qvol_row == 0.0
                    rs_or_sync_pump_l = (
                        sym in ("BTCUSDT", "ETHUSDT")
                        or rs15_row >= 0.10
                        or (btc_15m_ref >= 0.30 and rs15_row >= -0.18 and vol_surge_row >= 1.50)
                    )
                    trend_pullback_regime_ok = bool(
                        disp_tb >= 53.2
                        and clv_ok_brk_l
                        and brk_or_oi_l
                        and rs_or_sync_pump_l
                    )
                elif st_type_now == "BREAKDOWN_IGNITION_SHORT":
                    clv_ok_brk_s = ("clv_last" not in mc) or float(mc.get("clv_last", 0.35) or 0.35) <= 0.42
                    brk_or_oi_s = bool(mc.get("breakout_down_12")) or oi15_row >= 0.50 or vol_surge_row >= 1.50 or qvol_row == 0.0
                    rs_or_sync_dump_s = (
                        sym in ("BTCUSDT", "ETHUSDT")
                        or rs15_row <= -0.20
                        or (btc_15m_ref <= -0.35 and rs15_row <= 0.12 and vol_surge_row >= 1.55)
                    )
                    trend_pullback_regime_ok = bool(
                        disp_tb <= 46.0
                        and clv_ok_brk_s
                        and brk_or_oi_s
                        and rs_or_sync_dump_s
                    )
                elif st_type_now == "SWEEP_RECLAIM_LONG":
                    # v6.2: Block dead-cat bounce losers in downtrends (must have real Spring/Wick reclaim + >=82 score + non-collapsing HTF/RS!)
                    vwap24_sw = float(st.get("vwap_24h", 0.0) or 0.0)
                    above_vwap_sw = (px >= vwap24_sw) if vwap24_sw > 0 else True
                    trend_4h_sw = str(eval_st.get("trend_4h", "RANGE"))
                    trend_pullback_regime_ok = bool(
                        disp_tb >= 54.0
                        and (above_vwap_sw or bool(mc.get("spring_reclaim_long")))
                        and (bool(mc.get("spring_reclaim_long")) or bool(mc.get("lower_wick_spring")))
                        and not (trend_4h_sw == "DOWNTREND" and not bool(mc.get("htf_15m_bull")) and rs15_row < 0.25)
                        and int(verdict["score"]) >= 82
                    )
                elif st_type_now == "PUMP_ROLLOVER_SHORT":
                    vwap24_sw = float(st.get("vwap_24h", 0.0) or 0.0)
                    below_vwap_sw = (px <= vwap24_sw) if vwap24_sw > 0 else True
                    trend_4h_sw = str(eval_st.get("trend_4h", "RANGE"))
                    trend_pullback_regime_ok = bool(
                        disp_tb <= 46.0
                        and (below_vwap_sw or bool(mc.get("upthrust_trap_short")))
                        and (bool(mc.get("upthrust_trap_short")) or bool(mc.get("upper_wick_rejection")))
                        and not (trend_4h_sw == "UPTREND" and not bool(mc.get("htf_15m_bear")) and rs15_row > -0.25)
                        and int(verdict["score"]) >= 82
                    )

                if is_dormant_pre_coil or st_type_now == "BEAR_FLAG_COIL_SHORT":
                    min_pure_score = 87
                    req_inst_conf = 3
                elif st_type_now == "BULL_FLAG_COIL_LONG":
                    min_pure_score = 79
                    req_inst_conf = 2
                elif st_type_now == "PUMP_ROLLOVER_SHORT":
                    min_pure_score = 85
                    req_inst_conf = 3
                elif st_type_now == "SWEEP_RECLAIM_LONG":
                    min_pure_score = 82
                    req_inst_conf = 3
                elif not is_long:
                    min_pure_score = 82
                    req_inst_conf = 2
                elif st_type_now in ("CONTINUOUS_TREND_LONG", "WAVE1_BASE_BREAKOUT_LONG"):
                    min_pure_score = 76 if (scans_held >= 2 and move_since_spotted >= -0.05) else 77
                    req_inst_conf = 2
                else:
                    min_pure_score = 76 if (scans_held >= 2 and move_since_spotted >= -0.05) else 78
                    req_inst_conf = 2
                setup_quarantined_p = self._is_setup_quarantined_live(st_type_now, now_ms)
                counter_tape_ok_p = True
                if (not is_long) and broad_bull_tape:
                    counter_tape_ok_p = bool(
                        rs15_row <= -0.75
                        and disp_tb <= 45.0
                        and int(verdict["score"]) >= 85
                        and (
                            bool(mc.get("htf_15m_bear"))
                            or bool(mc.get("upthrust_trap_short"))
                            or (not has_15m_p and bool(mc.get("breakout_down_12")))
                        )
                    )
                elif (not is_long) and intraday_bull_bid:
                    counter_tape_ok_p = bool(
                        rs15_row <= -0.55
                        and disp_tb <= 45.0
                        and int(verdict["score"]) >= 85
                    )
                elif is_long and broad_bear_tape:
                    counter_tape_ok_p = bool(
                        rs15_row >= 0.75
                        and disp_tb >= 55.0
                        and int(verdict["score"]) >= 84
                        and (
                            bool(mc.get("htf_15m_bull"))
                            or bool(mc.get("spring_reclaim_long"))
                            or (not has_15m_p and bool(mc.get("breakout_up_12")))
                        )
                    )
                is_pure_tradeable = bool(
                    micro is not None
                    and sym.isascii()
                    and (qvol_row == 0.0 or qvol_row >= max(2_000_000.0, eff_min_vol))
                    and (oi_usdt_row == 0.0 or oi_usdt_row >= 800_000.0)
                    and risk_ticks >= 10
                    and 0.45 <= stop_pct_row <= max_stop_pct_cap
                    and not bool(verdict.get("htf_wall_blocked", False))
                    and not on_loss_cd
                    and not setup_quarantined_p
                    and not_late_climax_p
                    and coil_break_trigger_ok
                    and trend_pullback_regime_ok
                    and counter_tape_ok_p
                    and int(verdict["score"]) >= min_pure_score
                    and float(ml_eval["calibrated_win_prob_pct"]) >= 57.5
                    and float(ml_eval["calibrated_expected_r"]) >= 0.34
                    and flow_ok_p
                    and htf_aligned_p
                    and inst_conf_cnt >= req_inst_conf
                )
                if pure_only and not is_pure_tradeable:
                    continue

                if mutate_state:
                    self._signal_persistence[sym] = next_persist_state

                pure_grade = (
                    "A+"
                    if (is_pure_tradeable and int(verdict["score"]) >= 85 and float(ml_eval["calibrated_win_prob_pct"]) >= 62.5 and inst_conf_cnt >= 3)
                    else ("A" if is_pure_tradeable else "WATCH")
                )
                htf_15m_badge = ""
                if has_15m_p:
                    reg15_lbl = str(mc.get("regime_15m", ""))
                    adx15_lbl = int(round(float(mc.get("adx_15m", 20.0) or 20.0)))
                    if reg15_lbl == "TRENDING":
                        htf_15m_badge = f"15m TREND (ADX {adx15_lbl})"
                    elif reg15_lbl == "TRANSITION":
                        htf_15m_badge = f"15m ALIGNED (ADX {adx15_lbl})"
                    elif confirmed_5m_range_escape:
                        htf_15m_badge = "15m BASE BREAKOUT"

                playbook_txt = (
                    f"⚡ BREAKOUT STOP-TRIGGER: Enter ONLY if price breaks {'above' if is_long else 'below'} {entry:.{prec}f} confirming expansion; cancel if flat."
                    if use_stop_trigger
                    else verdict["playbook"]
                )
                row = {
                    "symbol": sym,
                    "order_kind": order_kind,
                    "is_pure_tradeable": is_pure_tradeable,
                    "pure_grade": pure_grade,
                    "inst_confirmations": int(inst_conf_cnt),
                    "htf_15m_badge": htf_15m_badge,
                    "risk_ticks": risk_ticks,
                    "stop_pct": round(stop_pct_row, 2),
                    "sector": classify_coin_sector(sym),
                    "alt_rotation_regime": verdict.get("alt_rotation_regime", alt_rotation["regime"]),
                    "alt_rotation_badge": verdict.get("alt_rotation_badge", ""),
                    "direction": verdict["direction"],
                    "stage": verdict["stage"],
                    "setup_type": verdict["setup_type"],
                    "is_pre_pump": is_pre,
                    "is_continuous_trend": verdict["stage"] == "CONTINUOUS_TREND" or int(verdict.get("continuity_pct", 0)) >= 62,
                    "continuity_pct": int(verdict.get("continuity_pct", 0)),
                    "continuity_badge": verdict.get("continuity_badge", ""),
                    "bars_on_trend_8": int(verdict.get("bars_on_trend_8", 0)),
                    "held_minutes": held_min,
                    "scans_held": scans_held,
                    "move_since_spotted_pct": move_since_spotted,
                    "change_30m_pct": verdict.get("chg_30m_pct", 0.0),
                    "change_1h_pct": verdict.get("chg_1h_pct", 0.0),
                    "badge": verdict["badge"],
                    "score": verdict["score"],
                    "win_prob_pct": ml_eval["calibrated_win_prob_pct"],
                    "expected_r": ml_eval["calibrated_expected_r"],
                    "reason": verdict["reason"],
                    "playbook": playbook_txt,
                    "last_price": px,
                    "price_precision": prec,
                    "min_notional": float(meta.get("minNotional", 5.0) or 5.0),
                    "entry_price": entry,
                    "stop_loss": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "rr_ratio": rr_mult,
                    "change_1m_pct": round(float(st.get("change_1m_pct", 0.0) or 0.0), 2),
                    "change_5m_pct": round(disp_5m, 2),
                    "change_15m_pct": round(disp_15m, 2),
                    "change_24h_pct": round(float(st.get("change_24h_pct", 0.0) or 0.0), 2),
                    "pos_24h_pct": max(0.0, min(100.0, pos24)),
                    "quote_volume_24h": qvol_row,
                    "open_interest_usdt": oi_usdt_row,
                    "oi_delta_24h_pct": oi_d24_row,
                    "vol_surge_mult": vol_surge_row,
                    "taker_buy_pct": round(disp_tb, 1),
                    "funding_rate_pct": fund_row,
                    "oi_delta_15m_pct": oi15_row,
                    "oi_delta_1h_pct": oi1h_row,
                    "rs_15m_vs_btc": rs15_row,
                    "basis_pct": verdict.get("basis_pct", 0.0),
                    "basis_badge": verdict.get("basis_badge", ""),
                    "htf_sky_badge": verdict.get("htf_sky_badge", ""),
                    "htf_wall_blocked": bool(verdict.get("htf_wall_blocked", False)),
                    "whale_ticket_mult": verdict.get("whale_ticket_mult", 1.0),
                    "whale_block_badge": verdict.get("whale_block_badge", ""),
                    "cross_ex_regime": verdict.get("cross_ex_regime", "NEUTRAL"),
                    "cross_ex_badge": verdict.get("cross_ex_badge", ""),
                    "venue_count": verdict.get("venue_count", 1),
                    "global_oi_usdt": verdict.get("global_oi_usdt", 0.0),
                    "hyperliquid_oi_usdt": verdict.get("hyperliquid_oi_usdt", 0.0),
                }
                if is_long:
                    long_rows.append(row)
                else:
                    short_rows.append(row)
                break

        def _early_priority(r: Dict[str, Any]) -> Tuple[int, int, int, int, float]:
            pure_bit = 1 if r.get("is_pure_tradeable") else 0
            qvol_p = float(r.get("quote_volume_24h", 0.0) or 0.0)
            liq_bonus = 3 if qvol_p >= 30_000_000.0 else (2 if qvol_p >= 10_000_000.0 else (1 if qvol_p >= 5_000_000.0 else 0))
            if pure_only:
                # v6.2: Restore v5.8 Trend-First Priority — True Trend, Wave-1 & Confirmed Breakouts rank ABOVE counter-trend bounces!
                if r.get("setup_type") in (
                    "CONTINUOUS_TREND_LONG",
                    "CONTINUOUS_TREND_SHORT",
                    "WAVE1_BASE_BREAKOUT_LONG",
                    "WAVE1_BASE_BREAKDOWN_SHORT",
                    "BREAKOUT_IGNITION_LONG",
                    "BREAKDOWN_IGNITION_SHORT",
                    "BULL_FLAG_COIL_LONG",
                    "BEAR_FLAG_COIL_SHORT",
                    "TREND_PULLBACK_LONG",
                    "TREND_PULLBACK_SHORT",
                ):
                    pri = 6
                elif r.get("setup_type") in (
                    "SWEEP_RECLAIM_LONG",
                    "PUMP_ROLLOVER_SHORT",
                ):
                    pri = 4
                else:
                    pri = 5
            elif (
                r.get("setup_type") in ("WAVE1_BASE_BREAKOUT_LONG", "WAVE1_BASE_BREAKDOWN_SHORT")
                or r["stage"] == "CONTINUOUS_TREND"
                or (r.get("is_pre_pump") and int(r["score"]) >= 82)
                or r.get("setup_type") in ("BULL_FLAG_COIL_LONG", "BEAR_FLAG_COIL_SHORT")
            ):
                pri = 5
            elif r.get("is_pre_pump"):
                pri = 4
            elif r["stage"] == "IGNITING_NOW":
                pri = 4 if int(r["score"]) >= 84 else 3
            elif r["stage"] == "GETTING_READY":
                pri = 3
            else:
                pri = 2
            return (pure_bit, pri, int(r["score"]) + liq_bonus, int(r.get("continuity_pct", 0)), float(r["vol_surge_mult"]))

        long_rows.sort(key=_early_priority, reverse=True)
        short_rows.sort(key=_early_priority, reverse=True)

        if pure_only:
            # v5.5 Expanded Pure Coverage: up to 24 confirmed moving coins per side (max 4 per correlated alt sector, 6 for L1_MAJOR)
            def _curate_pure_side(side_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                out_s: List[Dict[str, Any]] = []
                sec_counts: Dict[str, int] = {}
                for cand_r in side_rows:
                    sec_k = str(cand_r.get("sector", "OTHER"))
                    if sec_k not in ("BTC_ETH", "OTHER"):
                        cap_s = 6 if sec_k == "L1_MAJOR" else 4
                        if sec_counts.get(sec_k, 0) >= cap_s:
                            continue
                        sec_counts[sec_k] = sec_counts.get(sec_k, 0) + 1
                    out_s.append(cand_r)
                    if len(out_s) >= 24:
                        break
                return out_s

            top_longs = _curate_pure_side(long_rows)
            top_shorts = _curate_pure_side(short_rows)
        else:
            top_longs = long_rows[:120]
            top_shorts = short_rows[:120]

        all_combined = sorted(top_longs + top_shorts, key=_early_priority, reverse=True)
        perf_summary = (
            self.step_and_register_mover_outcomes(all_combined, now_ms=now_ms)
            if mutate_state
            else self.get_mover_performance_summary()
        )
        res = {
            "timestamp_ms": now_ms,
            "last_deep_scan_ms": self.last_deep_scan_ms,
            "min_volume_usdt": eff_min_vol,
            "pure_only": bool(pure_only),
            "market_guard": {
                "btc_regime_state": btc_reg_state,
                "btc_change_5m_pct": round(btc_5m_ref, 2),
                "btc_change_15m_pct": round(btc_15m_ref, 2),
                "broad_bull_tape": broad_bull_tape,
                "broad_bear_tape": broad_bear_tape,
                "breadth_green_pct": round(breadth_green_ratio * 100.0, 1),
                "macro_shock": macro_shock,
                "alt_rotation": alt_rotation,
                "banner": btc_reg_banner,
            },
            "mover_performance": perf_summary,
            "multi_exchange": self.multi_ex.get_health_summary() if self.multi_ex is not None else {"active_venues": 1},
            "summary": {
                "tracked_perps": len(self.radar.market_state),
                "seeded_5m_perps": len(self.kline_5m_buffers),
                "tracked_oi_perps": len(self.oi_rings),
                "total_movers": len(all_combined),
                "pure_tradeable_count": sum(1 for r in all_combined if r.get("is_pure_tradeable")),
                "going_long_count": len(top_longs),
                "going_short_count": len(top_shorts),
                "continuous_trend_count": sum(1 for r in all_combined if r.get("is_continuous_trend")),
                "pre_pump_count": sum(1 for r in all_combined if r.get("is_pre_pump")),
                "igniting_now_count": sum(1 for r in all_combined if r["stage"] == "IGNITING_NOW"),
                "coiling_ready_count": sum(1 for r in all_combined if r["stage"] == "GETTING_READY"),
            },
            "recent_ignitions": list(self.recent_ignitions)[:20],
            "going_long": top_longs,
            "going_short": top_shorts,
            "rows": all_combined,
        }
        if not read_only:
            self._snap_cache[cache_key] = (now_s, res)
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

        btc_st_m = self.radar.market_state.get("BTCUSDT", {})
        btc_mc_m = (self.micro_cache.get("BTCUSDT") or (0.0, {}))[1]
        btc_5m_m = float(btc_mc_m.get("k_chg_5m_cur", btc_st_m.get("change_5m_pct", 0.0)) or 0.0)
        btc_15m_m = float(btc_mc_m.get("k_chg_15m", btc_st_m.get("change_15m_pct", 0.0)) or 0.0)

        alt_rotation_m = compute_alt_rotation_regime(self.radar.market_state, self.micro_cache)
        for sym, st in list(self.radar.market_state.items()):
            if sym == "BTCDOMUSDT":
                continue
            qvol = float(st.get("quote_volume_24h", 0.0) or 0.0)
            px = float(st.get("last_price", 0.0) or 0.0)
            if px <= 0 or qvol < eff_min_vol:
                continue
            tracked_majors += 1
            cached = self.micro_cache.get(sym)
            micro = cached[1] if (cached and (now_s - cached[0]) < 120.0) else None
            dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
            htf_cached_m = (self.htf_room_cache.get(sym) or (0.0, {}))[1]
            coin_5m_m = float((micro or {}).get("k_chg_5m_cur", st.get("change_5m_pct", 0.0)) or 0.0)
            coin_15m_m = float((micro or {}).get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
            eval_st = {
                **htf_cached_m,
                **st,
                "open_interest_usdt": float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0),
                "oi_delta_5m_pct": float(st.get("oi_delta_5m_pct", 0.0) or dv_cached.get("oi_delta_5m_pct", 0.0) or 0.0),
                "oi_delta_15m_pct": float(st.get("oi_delta_15m_pct", 0.0) or dv_cached.get("oi_delta_15m_pct", 0.0) or 0.0),
                "oi_delta_1h_pct": float(st.get("oi_delta_1h_pct", 0.0) or dv_cached.get("oi_delta_1h_pct", 0.0) or 0.0),
                "trapped_oi_regime": dv_cached.get("trapped_oi_regime", st.get("trapped_oi_regime", "NONE")),
                "spot_perp_regime": dv_cached.get("spot_perp_regime", st.get("spot_perp_regime", "NEUTRAL")),
                "smart_money_bias": dv_cached.get("smart_money_bias", st.get("smart_money_bias", "BALANCED")),
                "btc_change_5m_pct": btc_5m_m,
                "btc_change_15m_pct": btc_15m_m,
                "alt_rotation": alt_rotation_m,
                "rs_5m_vs_btc": 0.0 if sym == "BTCUSDT" else round(coin_5m_m - btc_5m_m, 3),
                "rs_15m_vs_btc": 0.0 if sym == "BTCUSDT" else round(coin_15m_m - btc_15m_m, 3),
            }
            if self.multi_ex is not None:
                eval_st["multi_exchange"] = self.multi_ex.get_symbol_consensus(sym, eval_st, now_s=now_s)
            verdict = evaluate_liquid_major_mover(eval_st, micro=micro, min_vol_usdt=eff_min_vol)
            if sym in self.learner.quarantined_symbols:
                verdict = {**verdict, "score": max(0, int(verdict["score"]) - 4)}
            if verdict["direction"] == "NEUTRAL" or verdict["score"] < 68:
                continue

            meta = self.client.symbols_meta.get(sym, {})
            prec = int(meta.get("pricePrecision", 4))
            hi24 = float(st.get("high_24h", 0.0) or 0.0)
            lo24 = float(st.get("low_24h", 0.0) or 0.0)
            pos24 = round(((px - lo24) / (hi24 - lo24) * 100.0), 1) if (hi24 > lo24 > 0) else 50.0
            atr = float(micro["atr_5m"]) if micro and micro.get("atr_5m") else max(px * 0.005, (hi24 - lo24) * 0.05 if hi24 > lo24 else px * 0.005)
            is_long = verdict["direction"] == "LONG"
            is_pre_m = bool(verdict.get("is_pre_pump"))
            is_mega_mj = sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT")
            base_risk_mj = max(1.25 * atr, px * (0.0050 if is_mega_mj else 0.0078))
            ema9_m = float(micro["ema9"]) if (micro and micro.get("ema9")) else (px - 0.26 * atr if is_long else px + 0.26 * atr)
            ema21_m = float(micro["ema21"]) if (micro and micro.get("ema21")) else ema9_m
            ema_pocket_m = 0.55 * ema9_m + 0.45 * ema21_m
            if is_long:
                entry = round(min(px - 0.26 * atr, max(px - 0.72 * atr, ema_pocket_m)), prec)
                swing_sl_m = (float(micro["lo_6"]) - 0.24 * atr) if (micro and micro.get("lo_6")) else (entry - base_risk_mj)
                struct_dist_m = entry - swing_sl_m
                risk = max(base_risk_mj, min(max(2.35 * atr, px * 0.020), struct_dist_m)) if struct_dist_m > 0 else base_risk_mj
                sl = round(entry - risk, prec)
                tp1 = round(entry + 1.45 * risk, prec)
                tp2 = round(entry + (2.55 if is_pre_m else 2.35) * risk, prec)
            else:
                entry = round(max(px + 0.26 * atr, min(px + 0.72 * atr, ema_pocket_m)), prec)
                swing_sl_m = (float(micro["hi_6"]) + 0.24 * atr) if (micro and micro.get("hi_6")) else (entry + base_risk_mj)
                struct_dist_m = swing_sl_m - entry
                risk = max(base_risk_mj, min(max(2.35 * atr, px * 0.020), struct_dist_m)) if struct_dist_m > 0 else base_risk_mj
                sl = round(entry + risk, prec)
                tp1 = round(max(px * 0.05, entry - 1.45 * risk), prec)
                tp2 = round(max(px * 0.05, entry - (2.55 if is_pre_m else 2.35) * risk), prec)

            mc = micro or {}
            disp_5m = float(mc.get("k_chg_5m_impulse", st.get("change_5m_pct", 0.0)) or 0.0)
            if abs(float(st.get("change_5m_pct", 0.0) or 0.0)) > abs(disp_5m):
                disp_5m = float(st.get("change_5m_pct", 0.0) or 0.0)
            disp_15m = float(mc.get("k_chg_15m", st.get("change_15m_pct", 0.0)) or 0.0)
            tb_3_mj = float(mc.get("taker_buy_pct", 50.0) or 50.0)
            tb_6_mj = float(mc.get("sustained_buy_pct_6", tb_3_mj) or tb_3_mj)
            imp_b_mj = float(mc.get("impulse_taker_buy_pct", tb_3_mj) or tb_3_mj)
            imp_s_mj = float(mc.get("impulse_taker_sell_low_pct", tb_3_mj) or tb_3_mj)
            if is_long:
                disp_tb = float(max(tb_3_mj, tb_6_mj) if is_pre_m else (max(tb_3_mj, 0.58 * imp_b_mj + 0.42 * tb_3_mj) if tb_3_mj >= 50.5 else tb_3_mj))
            else:
                disp_tb = float(min(tb_3_mj, tb_6_mj) if is_pre_m else (min(tb_3_mj, 0.58 * imp_s_mj + 0.42 * tb_3_mj) if tb_3_mj <= 49.5 else tb_3_mj))

            dv_cached = (self.client._deriv_cache.get(sym) or (0.0, {}))[1] if hasattr(self.client, "_deriv_cache") else {}
            oi_usdt_row = round(float(dv_cached.get("open_interest_usdt", st.get("open_interest_usdt", 0.0)) or 0.0), 0)

            row = {
                "symbol": sym,
                "sector": classify_coin_sector(sym),
                "alt_rotation_regime": verdict.get("alt_rotation_regime", alt_rotation_m["regime"]),
                "alt_rotation_badge": verdict.get("alt_rotation_badge", ""),
                "direction": verdict["direction"],
                "stage": verdict["stage"],
                "setup_type": verdict["setup_type"],
                "is_pre_pump": is_pre_m,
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
                "rr_ratio": 2.55 if is_pre_m else 2.35,
                "change_5m_pct": round(disp_5m, 2),
                "change_15m_pct": round(disp_15m, 2),
                "change_24h_pct": round(float(st.get("change_24h_pct", 0.0) or 0.0), 2),
                "pos_24h_pct": max(0.0, min(100.0, pos24)),
                "quote_volume_24h": round(qvol, 0),
                "open_interest_usdt": oi_usdt_row,
                "vol_surge_mult": round(max(float(st.get("vol_pace_5m_mult", 1.0) or 1.0), float(mc.get("rvol_5m", 1.0))), 2),
                "taker_buy_pct": round(disp_tb, 1),
                "funding_rate_pct": round(float(st.get("funding_rate_pct", 0.0) or 0.0), 4),
                "oi_delta_15m_pct": round(float(eval_st.get("oi_delta_15m_pct", 0.0) or 0.0), 2),
                "oi_delta_1h_pct": round(float(eval_st.get("oi_delta_1h_pct", 0.0) or 0.0), 2),
                "rs_15m_vs_btc": eval_st["rs_15m_vs_btc"],
                "basis_pct": verdict.get("basis_pct", 0.0),
                "basis_badge": verdict.get("basis_badge", ""),
                "htf_sky_badge": verdict.get("htf_sky_badge", ""),
                "htf_wall_blocked": bool(verdict.get("htf_wall_blocked", False)),
                "whale_ticket_mult": verdict.get("whale_ticket_mult", 1.0),
                "whale_block_badge": verdict.get("whale_block_badge", ""),
                "cross_ex_regime": verdict.get("cross_ex_regime", "NEUTRAL"),
                "cross_ex_badge": verdict.get("cross_ex_badge", ""),
                "venue_count": verdict.get("venue_count", 1),
                "global_oi_usdt": verdict.get("global_oi_usdt", 0.0),
                "hyperliquid_oi_usdt": verdict.get("hyperliquid_oi_usdt", 0.0),
            }
            if is_long:
                long_rows.append(row)
            else:
                short_rows.append(row)

        def _maj_priority(r: Dict[str, Any]) -> Tuple[int, int, float]:
            if r.get("is_pre_pump"):
                p = 5
            elif r["stage"] == "IGNITING_NOW":
                p = 4
            elif r["stage"] == "TREND_GRIND":
                p = 3
            elif r["stage"] == "GETTING_READY":
                p = 3
            else:
                p = 2
            return (p, int(r["score"]), float(r["quote_volume_24h"]))

        long_rows.sort(key=_maj_priority, reverse=True)
        short_rows.sort(key=_maj_priority, reverse=True)
        all_combined = sorted(long_rows + short_rows, key=_maj_priority, reverse=True)

        res = {
            "timestamp_ms": now_ms,
            "last_deep_scan_ms": self.last_deep_scan_ms,
            "min_volume_usdt": eff_min_vol,
            "summary": {
                "tracked_majors": tracked_majors,
                "total_movers": len(all_combined),
                "going_long_count": len(long_rows),
                "going_short_count": len(short_rows),
                "pre_pump_count": sum(1 for r in all_combined if r.get("is_pre_pump")),
                "igniting_now_count": sum(1 for r in all_combined if r["stage"] == "IGNITING_NOW"),
                "grind_count": sum(1 for r in all_combined if r["stage"] == "TREND_GRIND"),
                "reversal_count": sum(1 for r in all_combined if r["stage"] == "REVERSAL_IGNITION"),
            },
            "going_long": long_rows[:50],
            "going_short": short_rows[:50],
            "rows": all_combined[:100],
        }
        self._majors_snap_cache = (now_s, eff_min_vol, res)
        return res
