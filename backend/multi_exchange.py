"""
4-Exchange Global Open Interest & Cross-Venue Whale Divergence Engine (`backend/multi_exchange.py`)

Aggregates 100% free, public, zero-API-key bulk derivatives feeds every ~45s across:
  1. Binance USD-M Perpetuals (via `MarketRadar` + `BinanceFuturesClient`)
  2. Hyperliquid On-Chain Perpetuals (`POST https://api.hyperliquid.xyz/info`, `metaAndAssetCtxs`)
  3. Bybit V5 Linear Perpetuals (`GET https://api.bybit.com/v5/market/tickers?category=linear`)
  4. OKX V5 USDT-SWAP Perpetuals (`GET /api/v5/public/open-interest` + `/api/v5/market/tickers`)

Computes:
  - True 4-Exchange Global Open Interest ($ USD) & synchronized 15m / 1h Global OI expansion
  - 8h-equivalent normalized funding rates across Binance, Hyperliquid & Bybit
  - On-Chain Whale vs Retail CEX Positioning Divergence (`HL_WHALES_LONG_VS_BINANCE_SHORTS`, `HL_WHALES_SHORT_VS_BINANCE_LONGS`)
  - Single-Exchange Fakeout Detection (`BINANCE_ISOLATED_FAKEOUT_LONG` / `SHORT` when Binance spikes alone while external OI drops)
"""
from __future__ import annotations

import asyncio
from collections import deque
import logging
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import aiohttp

logger = logging.getLogger("perppulse.multi_ex")

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
BYBIT_LINEAR_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
OKX_SWAP_OI_URL = "https://www.okx.com/api/v5/public/open-interest?instType=SWAP"
OKX_SWAP_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"

_K_PREFIX_COINS = {"PEPE", "BONK", "SHIB", "FLOKI", "LUNC", "XEC", "SATS", "RATS", "CAT", "MOG", "CHEEMS", "WHY"}


def _parse_contract_scale(base_coin: str) -> Tuple[str, float]:
    """Extract `(core_symbol, unit_multiplier)` from venue contract prefixes/suffixes (k, 1000, 10000, 100000, 1000000, 1M)."""
    b = str(base_coin or "").strip()
    if not b:
        return "", 1.0
    if len(b) >= 4 and b[0] == "k" and b[1:].isupper():
        return b[1:], 1000.0
    bu = b.upper()
    for pfx, mult in (
        ("1000000", 1_000_000.0),
        ("100000", 100_000.0),
        ("10000", 10_000.0),
        ("1000", 1_000.0),
        ("1M", 1_000_000.0),
    ):
        if bu.startswith(pfx) and len(bu) > len(pfx) and bu[len(pfx) :].isalpha():
            return bu[len(pfx) :], mult
    for sfx, mult in (("1000000", 1_000_000.0), ("10000", 10_000.0), ("1000", 1_000.0)):
        if bu.endswith(sfx) and len(bu) > len(sfx) and bu[: -len(sfx)].isalpha():
            return bu[: -len(sfx)], mult
    return bu, 1.0


def map_base_to_binance_symbol(base_coin: str, valid_symbols: Optional[Set[str]] = None) -> Tuple[str, float]:
    """
    Map external venue base coin (e.g. Hyperliquid `kPEPE`, Bybit `10000SATS` / `1000000MOG`, OKX `PEPE`)
    to Binance USDT Perp symbol and return `(binance_symbol, price_scale_factor_to_binance)`.
    """
    b_core, ext_mult = _parse_contract_scale(base_coin)
    if not b_core:
        return "", 1.0

    candidates: List[Tuple[str, float]] = [
        (f"{b_core}USDT", 1.0),
        (f"1000{b_core}USDT", 1000.0),
        (f"10000{b_core}USDT", 10_000.0),
        (f"100000{b_core}USDT", 100_000.0),
        (f"1000000{b_core}USDT", 1_000_000.0),
        (f"1M{b_core}USDT", 1_000_000.0),
    ]
    if valid_symbols:
        # Prefer exact scale match if present
        for sym_c, bin_mult in candidates:
            if sym_c in valid_symbols and abs(bin_mult - ext_mult) < 1e-6:
                return sym_c, 1.0
        for sym_c, bin_mult in candidates:
            if sym_c in valid_symbols:
                return sym_c, (bin_mult / ext_mult)
    if ext_mult > 1.0:
        if ext_mult >= 1_000_000.0:
            return f"1000000{b_core}USDT", 1.0
        if ext_mult >= 10_000.0:
            return f"{int(ext_mult)}{b_core}USDT", 1.0
        return f"1000{b_core}USDT", 1.0
    if b_core in _K_PREFIX_COINS:
        return f"1000{b_core}USDT", 1000.0
    return f"{b_core}USDT", 1.0


def normalize_hyperliquid_payload(
    payload: Any,
    valid_symbols: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Parse Hyperliquid `metaAndAssetCtxs` response `[meta, assetCtxs]`.
    Normalizes Hyperliquid 1h funding decimal into 8h-equivalent percentage (`* 8 * 100`).
    """
    out: Dict[str, Dict[str, float]] = {}
    if not isinstance(payload, list) or len(payload) < 2:
        return out
    meta, ctxs = payload[0], payload[1]
    universe = meta.get("universe", []) if isinstance(meta, dict) else []
    if not isinstance(universe, list) or not isinstance(ctxs, list):
        return out

    for idx, asset in enumerate(universe):
        if idx >= len(ctxs) or not isinstance(asset, dict) or not isinstance(ctxs[idx], dict):
            continue
        if asset.get("isDelisted"):
            continue
        ctx = ctxs[idx]
        sym, px_mult = map_base_to_binance_symbol(str(asset.get("name", "")), valid_symbols)
        if not sym:
            continue
        raw_mark = float(ctx.get("markPx") or ctx.get("midPx") or 0.0)
        raw_oracle = float(ctx.get("oraclePx") or raw_mark or 0.0)
        oi_coins = float(ctx.get("openInterest") or 0.0)
        if raw_mark <= 0 or oi_coins < 0:
            continue
        # Hyperliquid funding is 1-hour rate decimal -> multiply by 8 * 100 for 8h-equiv %!
        fund_1h_dec = float(ctx.get("funding") or 0.0)
        fund_8h_pct = fund_1h_dec * 8.0 * 100.0
        oi_usd = oi_coins * raw_mark
        mark_scaled = raw_mark * px_mult
        basis_pct = ((raw_mark - raw_oracle) / raw_oracle * 100.0) if raw_oracle > 0 else 0.0
        vol_24h = float(ctx.get("dayNtlVlm") or 0.0)
        out[sym] = {
            "oi_usd": round(oi_usd, 2),
            "oi_coins": round(oi_usd / mark_scaled, 6) if mark_scaled > 0 else 0.0,
            "funding_8h_pct": round(fund_8h_pct, 4),
            "mark_price": mark_scaled,
            "oracle_price": raw_oracle * px_mult,
            "basis_pct": round(basis_pct, 4),
            "vol_24h_usd": round(vol_24h, 2),
        }
    return out


def normalize_bybit_payload(
    payload: Any,
    valid_symbols: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Parse Bybit V5 `/v5/market/tickers?category=linear`.
    Normalizes fundingRate to 8h-equivalent % using `fundingIntervalHour`.
    """
    out: Dict[str, Dict[str, float]] = {}
    if not isinstance(payload, dict):
        return out
    rows = (payload.get("result") or {}).get("list", [])
    if not isinstance(rows, list):
        return out

    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_sym = str(item.get("symbol", "")).upper()
        if not raw_sym.endswith("USDT"):
            continue
        sym = raw_sym
        px_mult = 1.0
        if valid_symbols and sym not in valid_symbols:
            base = raw_sym[:-4]
            sym, px_mult = map_base_to_binance_symbol(base, valid_symbols)
        mark_px = float(item.get("markPrice") or item.get("lastPrice") or 0.0)
        idx_px = float(item.get("indexPrice") or mark_px or 0.0)
        oi_usd = float(item.get("openInterestValue") or 0.0)
        if mark_px <= 0 or oi_usd <= 0:
            continue
        f_raw_str = item.get("fundingRate")
        f_dec = float(f_raw_str) if f_raw_str not in (None, "") else 0.0
        iv_hr = max(1.0, float(item.get("fundingIntervalHour") or 8.0))
        fund_8h_pct = f_dec * 100.0 * (8.0 / iv_hr)
        basis_pct = ((mark_px - idx_px) / idx_px * 100.0) if idx_px > 0 else 0.0
        vol_24h = float(item.get("turnover24h") or 0.0)
        mark_scaled = mark_px * px_mult
        out[sym] = {
            "oi_usd": round(oi_usd, 2),
            "oi_coins": round(oi_usd / mark_scaled, 6) if mark_scaled > 0 else 0.0,
            "funding_8h_pct": round(fund_8h_pct, 4),
            "mark_price": mark_scaled,
            "index_price": idx_px * px_mult,
            "basis_pct": round(basis_pct, 4),
            "vol_24h_usd": round(vol_24h, 2),
        }
    return out


def normalize_okx_payload(
    oi_payload: Any,
    tickers_payload: Any,
    valid_symbols: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Parse OKX V5 `/api/v5/public/open-interest?instType=SWAP` + `/api/v5/market/tickers?instType=SWAP`.
    Uses `oiUsd` directly when provided, else `oiCcy * last_price` (base-coin invariant to contract size!).
    """
    out: Dict[str, Dict[str, float]] = {}
    if not isinstance(oi_payload, dict):
        return out
    oi_rows = oi_payload.get("data", [])
    tk_rows = tickers_payload.get("data", []) if isinstance(tickers_payload, dict) else []
    if not isinstance(oi_rows, list):
        return out

    px_map: Dict[str, Tuple[float, float]] = {}
    if isinstance(tk_rows, list):
        for tk in tk_rows:
            if not isinstance(tk, dict):
                continue
            inst = str(tk.get("instId", "")).upper()
            if inst.endswith("-USDT-SWAP"):
                last_p = float(tk.get("last") or 0.0)
                vol_ccy = float(tk.get("volCcy24h") or 0.0)
                px_map[inst] = (last_p, vol_ccy * last_p)

    for row in oi_rows:
        if not isinstance(row, dict):
            continue
        inst = str(row.get("instId", "")).upper()
        if not inst.endswith("-USDT-SWAP"):
            continue
        base = inst[: -len("-USDT-SWAP")]
        sym, px_mult = map_base_to_binance_symbol(base, valid_symbols)
        if not sym:
            continue
        last_px, vol_usd = px_map.get(inst, (0.0, 0.0))
        oi_usd = float(row.get("oiUsd") or 0.0)
        if oi_usd <= 0 and last_px > 0:
            oi_ccy = float(row.get("oiCcy") or 0.0)
            oi_usd = oi_ccy * last_px
        if oi_usd <= 0:
            continue
        mark_scaled = last_px * px_mult if last_px > 0 else 0.0
        out[sym] = {
            "oi_usd": round(oi_usd, 2),
            "oi_coins": round(oi_usd / mark_scaled, 6) if mark_scaled > 0 else 0.0,
            "mark_price": mark_scaled,
            "vol_24h_usd": round(vol_usd, 2),
        }
    return out


def evaluate_cross_exchange_consensus(
    symbol: str,
    binance_st: Dict[str, Any],
    hl: Optional[Dict[str, float]],
    bybit: Optional[Dict[str, float]],
    okx: Optional[Dict[str, float]],
    ext_oi_delta_15m_pct: float = 0.0,
    ext_oi_delta_1h_pct: float = 0.0,
    hl_oi_delta_15m_pct: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute 4-Exchange Global Open Interest & Institutional Whale vs Retail Divergence for `symbol`.
    """
    bin_px = float(binance_st.get("mark_price") or binance_st.get("last_price") or 0.0)
    bin_oi = float(binance_st.get("open_interest_usdt") or 0.0)
    bin_oi_d15 = float(binance_st.get("oi_delta_15m_pct") or 0.0)
    bin_oi_d1h = float(binance_st.get("oi_delta_1h_pct") or 0.0)
    bin_fund_raw = float(binance_st.get("funding_rate_pct") or 0.0)
    bin_iv = max(1.0, float(binance_st.get("funding_interval_hours") or 8.0))
    bin_fund_8h = bin_fund_raw * (8.0 / bin_iv)
    chg_15m = float(binance_st.get("change_15m_pct") or 0.0)
    chg_5m = float(binance_st.get("change_5m_pct") or 0.0)

    hl_oi = float(hl["oi_usd"]) if hl else 0.0
    byb_oi = float(bybit["oi_usd"]) if bybit else 0.0
    okx_oi = float(okx["oi_usd"]) if okx else 0.0
    ext_oi = hl_oi + byb_oi + okx_oi
    global_oi = bin_oi + ext_oi

    venues = (1 if bin_oi > 0 else 0) + (1 if hl_oi > 0 else 0) + (1 if byb_oi > 0 else 0) + (1 if okx_oi > 0 else 0)
    ext_share_pct = round((ext_oi / global_oi * 100.0), 1) if global_oi > 0 else 0.0

    # Weighted 4-Exchange Global OI 15m & 1h % change
    if global_oi > 0 and bin_oi > 0 and ext_oi > 0:
        w_bin = bin_oi / global_oi
        w_ext = ext_oi / global_oi
        global_oi_d15 = round(w_bin * bin_oi_d15 + w_ext * ext_oi_delta_15m_pct, 2)
        global_oi_d1h = round(w_bin * bin_oi_d1h + w_ext * ext_oi_delta_1h_pct, 2)
    elif ext_oi > 0 and abs(ext_oi_delta_15m_pct) > 0:
        global_oi_d15 = round(ext_oi_delta_15m_pct, 2)
        global_oi_d1h = round(ext_oi_delta_1h_pct, 2)
    else:
        global_oi_d15 = round(bin_oi_d15, 2)
        global_oi_d1h = round(bin_oi_d1h, 2)

    hl_fund = float(hl["funding_8h_pct"]) if hl else None
    byb_fund = float(bybit["funding_8h_pct"]) if bybit else None

    # Cross-venue price premium (v5.2: sanity-reject any residual >5% multiplier mismatch!)
    ext_marks = [
        float(x["mark_price"])
        for x in (hl, bybit, okx)
        if x
        and float(x.get("mark_price", 0.0)) > 0
        and (bin_px <= 0 or abs(float(x["mark_price"]) - bin_px) / bin_px <= 0.05)
    ]
    bin_vs_ext_prem_pct = 0.0
    if bin_px > 0 and ext_marks:
        med_ext = sorted(ext_marks)[len(ext_marks) // 2]
        if med_ext > 0:
            bin_vs_ext_prem_pct = round(((bin_px - med_ext) / med_ext) * 100.0, 4)

    regime = "NEUTRAL"
    badge = ""
    summary = ""
    long_pts = 0
    short_pts = 0
    logit_long = 0.0
    logit_short = 0.0

    # 1. Hyperliquid On-Chain Whales vs Binance Retail Funding / OI Divergence (Highest-Alpha Predictor!)
    if hl is not None and hl_oi >= 150_000.0 and hl_fund is not None:
        hl_minus_bin = hl_fund - bin_fund_8h
        if (
            (bin_fund_8h <= 0.004 and hl_minus_bin >= 0.014)
            or (bin_fund_8h <= -0.010 and hl_oi_delta_15m_pct >= 0.80 and hl_minus_bin >= 0.008)
        ):
            regime = "HL_WHALES_LONG_VS_BINANCE_SHORTS"
            badge = "🐋 HL Whales Long vs Bin Shorts"
            summary = f"Hyperliquid whales +{hl_fund:.3f}% vs Binance {bin_fund_8h:+.3f}% (8h-eq)"
            long_pts = 7
            short_pts = -6
            logit_long = 0.08
            logit_short = -0.09
        elif (
            (bin_fund_8h >= 0.014 and hl_minus_bin <= -0.014)
            or (bin_fund_8h >= 0.018 and hl_fund <= -0.004)
        ):
            regime = "HL_WHALES_SHORT_VS_BINANCE_LONGS"
            badge = "🪤 HL Whales Short vs Bin FOMO"
            summary = f"Hyperliquid whales {hl_fund:+.3f}% shorting Binance +{bin_fund_8h:.3f}% longs"
            short_pts = 7
            long_pts = -7
            logit_short = 0.08
            logit_long = -0.09

    # 2. Bybit vs Binance Funding / Positioning Lead (when Hyperliquid didn't already trigger)
    if regime == "NEUTRAL" and bybit is not None and byb_oi >= 400_000.0 and byb_fund is not None:
        byb_minus_bin = byb_fund - bin_fund_8h
        if bin_fund_8h <= -0.005 and byb_minus_bin >= 0.016 and chg_15m >= -0.4:
            regime = "BYBIT_LEADING_LONG"
            badge = "🌐 Bybit Leading Longs"
            summary = f"Bybit +{byb_fund:.3f}% leading Binance {bin_fund_8h:+.3f}%"
            long_pts = 5
            short_pts = -4
            logit_long = 0.05
        elif bin_fund_8h >= 0.016 and byb_minus_bin <= -0.016 and chg_15m <= 0.4:
            regime = "BYBIT_LEADING_SHORT"
            badge = "🌐 Bybit Leading Shorts"
            summary = f"Bybit {byb_fund:+.3f}% fading Binance +{bin_fund_8h:.3f}% FOMO"
            short_pts = 5
            long_pts = -5
            logit_short = 0.05

    # 3. Single-Exchange Binance Fakeout Guard (Binance OI/Price spikes alone while Bybit+OKX+HL OI drops!)
    if regime == "NEUTRAL" and ext_oi >= 500_000.0:
        if (bin_oi_d15 >= 1.40 and ext_oi_delta_15m_pct <= -0.45 and chg_5m > 0.25) or (bin_vs_ext_prem_pct >= 0.24 and chg_5m > 0.3):
            regime = "BINANCE_ISOLATED_FAKEOUT_LONG"
            badge = "⚠️ Bin-Only Pump (Ext OI Dropping)"
            summary = f"Binance OI +{bin_oi_d15:.1f}% alone while external 3-EX OI {ext_oi_delta_15m_pct:+.1f}%"
            long_pts = -6
            short_pts = 3
            logit_long = -0.08
        elif (bin_oi_d15 >= 1.40 and ext_oi_delta_15m_pct <= -0.45 and chg_5m < -0.25) or (bin_vs_ext_prem_pct <= -0.24 and chg_5m < -0.3):
            regime = "BINANCE_ISOLATED_FAKEOUT_SHORT"
            badge = "⚠️ Bin-Only Flush (Ext OI Dropping)"
            summary = f"Binance isolated flush ({bin_vs_ext_prem_pct:+.2f}% vs 3-EX)"
            short_pts = -6
            long_pts = 3
            logit_short = -0.08

    # 4. Synchronized 4-Exchange Global OI Expansion
    if regime == "NEUTRAL" and venues >= 2 and ext_oi > 0:
        eff_g_oi = max(global_oi_d15, global_oi_d1h * 0.55)
        if (global_oi_d15 >= 0.85 or global_oi_d1h >= 1.75) and ext_oi_delta_15m_pct >= 0.35:
            if chg_15m >= -0.15 and chg_5m >= 0.0:
                regime = "GLOBAL_4EX_OI_SURGE_BULL"
                badge = f"🌐 {venues}-EX OI +{max(global_oi_d15, global_oi_d1h):.1f}%"
                summary = f"Synchronized {venues}-exchange OI inflow (+{max(global_oi_d15, global_oi_d1h):.1f}%)"
                long_pts = 5 if eff_g_oi >= 1.2 else 4
                logit_long = 0.06
            elif chg_15m <= -0.25 and chg_5m <= -0.05:
                regime = "GLOBAL_4EX_OI_SURGE_BEAR"
                badge = f"🌐 {venues}-EX Short OI +{max(global_oi_d15, global_oi_d1h):.1f}%"
                summary = f"Synchronized {venues}-exchange short OI build (+{max(global_oi_d15, global_oi_d1h):.1f}%)"
                short_pts = 5 if eff_g_oi >= 1.2 else 4
                logit_short = 0.06

    return {
        "venue_count": venues,
        "global_oi_usdt": round(global_oi, 0),
        "external_oi_usdt": round(ext_oi, 0),
        "external_oi_share_pct": ext_share_pct,
        "hyperliquid_oi_usdt": round(hl_oi, 0),
        "bybit_oi_usdt": round(byb_oi, 0),
        "okx_oi_usdt": round(okx_oi, 0),
        "global_oi_delta_15m_pct": global_oi_d15,
        "global_oi_delta_1h_pct": global_oi_d1h,
        "ext_oi_delta_15m_pct": round(ext_oi_delta_15m_pct, 2),
        "hl_oi_delta_15m_pct": round(hl_oi_delta_15m_pct, 2),
        "binance_funding_8h_pct": round(bin_fund_8h, 4),
        "hyperliquid_funding_8h_pct": round(hl_fund, 4) if hl_fund is not None else None,
        "bybit_funding_8h_pct": round(byb_fund, 4) if byb_fund is not None else None,
        "bin_vs_ext_prem_pct": bin_vs_ext_prem_pct,
        "regime": regime,
        "badge": badge,
        "summary": summary,
        "long_pts": long_pts,
        "short_pts": short_pts,
        "logit_long": logit_long,
        "logit_short": logit_short,
    }


class MultiExchangeAggregator:
    """
    Background 45-second bulk aggregator across Hyperliquid, Bybit V5, and OKX V5 (zero API keys, 4 requests/cycle).
    """

    def __init__(
        self,
        radar: Any,
        poll_interval_sec: float = 45.0,
    ) -> None:
        self.radar = radar
        self.poll_interval_sec = max(20.0, float(poll_interval_sec))
        self.hl_state: Dict[str, Dict[str, float]] = {}
        self.bybit_state: Dict[str, Dict[str, float]] = {}
        self.okx_state: Dict[str, Dict[str, float]] = {}
        self.ext_oi_rings: Dict[str, Deque[Tuple[float, float, float]]] = {}  # (ts_s, ext_oi_usd, hl_oi_usd)
        self.venue_health: Dict[str, Dict[str, Any]] = {
            "hyperliquid": {"ok": False, "symbols": 0, "updated_ms": 0},
            "bybit": {"ok": False, "symbols": 0, "updated_ms": 0},
            "okx": {"ok": False, "symbols": 0, "updated_ms": 0},
        }
        self._session: Optional[aiohttp.ClientSession] = None
        self._stop_evt = asyncio.Event()
        self._task: Optional[asyncio.Task] = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7.0))
        return self._session

    async def start(self) -> None:
        self._stop_evt.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._poll_loop(), name="multi-exchange-aggregator")

    async def stop(self) -> None:
        self._stop_evt.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._session and not self._session.closed:
            await self._session.close()

    async def _poll_loop(self) -> None:
        await asyncio.sleep(2.0)
        while not self._stop_evt.is_set():
            try:
                await self.refresh_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Multi-exchange poll warning: %s", exc)
            try:
                await asyncio.wait_for(self._stop_evt.wait(), timeout=self.poll_interval_sec)
            except asyncio.TimeoutError:
                pass

    async def refresh_once(self) -> Dict[str, Any]:
        session = await self._ensure_session()
        valid = set(getattr(self.radar, "valid_symbols", set()) or getattr(self.radar, "market_state", {}).keys())
        now_s = time.time()
        now_ms = int(now_s * 1000)

        async def _fetch_hl() -> None:
            try:
                async with session.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"}) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        parsed = normalize_hyperliquid_payload(data, valid or None)
                        if parsed:
                            self.hl_state = parsed
                            self.venue_health["hyperliquid"] = {"ok": True, "symbols": len(parsed), "updated_ms": now_ms}
            except Exception as exc:
                logger.debug("Hyperliquid bulk poll skipped: %s", exc)

        async def _fetch_bybit() -> None:
            try:
                async with session.get(BYBIT_LINEAR_TICKERS_URL) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        parsed = normalize_bybit_payload(data, valid or None)
                        if parsed:
                            self.bybit_state = parsed
                            self.venue_health["bybit"] = {"ok": True, "symbols": len(parsed), "updated_ms": now_ms}
            except Exception as exc:
                logger.debug("Bybit bulk poll skipped: %s", exc)

        async def _fetch_okx() -> None:
            try:
                oi_resp, tk_resp = await asyncio.gather(
                    session.get(OKX_SWAP_OI_URL),
                    session.get(OKX_SWAP_TICKERS_URL),
                )
                async with oi_resp, tk_resp:
                    if oi_resp.status == 200 and tk_resp.status == 200:
                        oi_d = await oi_resp.json()
                        tk_d = await tk_resp.json()
                        parsed = normalize_okx_payload(oi_d, tk_d, valid or None)
                        if parsed:
                            self.okx_state = parsed
                            self.venue_health["okx"] = {"ok": True, "symbols": len(parsed), "updated_ms": now_ms}
            except Exception as exc:
                logger.debug("OKX bulk poll skipped: %s", exc)

        await asyncio.gather(_fetch_hl(), _fetch_bybit(), _fetch_okx(), return_exceptions=True)
        self._record_all_oi_rings(now_s=now_s)
        return self.get_health_summary()

    @staticmethod
    def _venue_oi_coins(v_dict: Optional[Dict[str, float]], ref_px: float) -> float:
        """Convert external venue OI to price-invariant base-coin units matching Binance contract scaling."""
        if not v_dict:
            return 0.0
        oi_c = float(v_dict.get("oi_coins", 0.0) or 0.0)
        if oi_c > 0:
            return oi_c
        oi_u = float(v_dict.get("oi_usd", 0.0) or 0.0)
        if oi_u <= 0:
            return 0.0
        v_px = float(v_dict.get("mark_price", 0.0) or 0.0)
        eff_px = v_px if v_px > 0 else ref_px
        return (oi_u / eff_px) if eff_px > 0 else oi_u

    def _record_all_oi_rings(self, now_s: Optional[float] = None) -> None:
        ts = now_s if now_s is not None else time.time()
        all_syms = set(self.hl_state.keys()) | set(self.bybit_state.keys()) | set(self.okx_state.keys())
        mkt_state = getattr(self.radar, "market_state", {}) if self.radar is not None else {}
        for sym in all_syms:
            hl_d = self.hl_state.get(sym)
            byb_d = self.bybit_state.get(sym)
            okx_d = self.okx_state.get(sym)
            ref_px = (
                float((hl_d or {}).get("mark_price", 0.0) or 0.0)
                or float((byb_d or {}).get("mark_price", 0.0) or 0.0)
                or float((okx_d or {}).get("mark_price", 0.0) or 0.0)
                or float((mkt_state.get(sym) or {}).get("last_price", 0.0) or 0.0)
            )
            hl_oi = self._venue_oi_coins(hl_d, ref_px)
            byb_oi = self._venue_oi_coins(byb_d, ref_px)
            okx_oi = self._venue_oi_coins(okx_d, ref_px)
            ext_oi = hl_oi + byb_oi + okx_oi
            if ext_oi <= 0:
                continue
            ring = self.ext_oi_rings.get(sym)
            if ring is None:
                ring = deque(maxlen=96)
                self.ext_oi_rings[sym] = ring
            snap_tuple = (ts, hl_oi, byb_oi, okx_oi)
            if ring and (ts - ring[-1][0]) < 20.0:
                ring[-1] = snap_tuple
            else:
                ring.append(snap_tuple)

    @staticmethod
    def _like_for_like_oi_delta(
        cur_hl: float, cur_byb: float, cur_okx: float,
        old_hl: float, old_byb: float, old_okx: float,
    ) -> float:
        cur_sum = 0.0
        old_sum = 0.0
        for c_v, o_v in ((cur_hl, old_hl), (cur_byb, old_byb), (cur_okx, old_okx)):
            if c_v > 0 and o_v > 0:
                cur_sum += c_v
                old_sum += o_v
        if old_sum <= 0:
            return 0.0
        return ((cur_sum - old_sum) / old_sum) * 100.0

    def _get_ext_oi_deltas(
        self,
        symbol: str,
        cur_ext_oi: float,
        cur_hl_oi: float,
        cur_byb_oi: float = 0.0,
        cur_okx_oi: float = 0.0,
        now_s: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        ring = self.ext_oi_rings.get(symbol)
        if not ring or cur_ext_oi <= 0:
            return 0.0, 0.0, 0.0
        ts = now_s if now_s is not None else time.time()
        ext_d15 = 0.0
        ext_d1h = 0.0
        hl_d15 = 0.0
        got_15 = False
        for item in reversed(ring):
            t_old = float(item[0])
            age = ts - t_old
            if len(item) >= 4:
                o_hl, o_byb, o_okx = float(item[1]), float(item[2]), float(item[3])
                if not got_15 and 600.0 <= age <= 1500.0:
                    ext_d15 = self._like_for_like_oi_delta(cur_hl_oi, cur_byb_oi, cur_okx_oi, o_hl, o_byb, o_okx)
                    if cur_hl_oi > 0 and o_hl > 0:
                        hl_d15 = ((cur_hl_oi - o_hl) / o_hl) * 100.0
                    got_15 = True
                if 2100.0 <= age <= 5400.0:
                    ext_d1h = self._like_for_like_oi_delta(cur_hl_oi, cur_byb_oi, cur_okx_oi, o_hl, o_byb, o_okx)
                    break
            else:
                e_old, h_old = float(item[1]), float(item[2])
                if not got_15 and 600.0 <= age <= 1500.0 and e_old > 0:
                    ext_d15 = ((cur_ext_oi - e_old) / e_old) * 100.0
                    if cur_hl_oi > 0 and h_old > 0:
                        hl_d15 = ((cur_hl_oi - h_old) / h_old) * 100.0
                    got_15 = True
                if 2100.0 <= age <= 5400.0 and e_old > 0:
                    ext_d1h = ((cur_ext_oi - e_old) / e_old) * 100.0
                    break
        if abs(ext_d1h) < 1e-6 and got_15:
            ext_d1h = ext_d15
        return ext_d15, ext_d1h, hl_d15

    def _is_venue_fresh(self, venue_key: str, now_s: float, max_age_s: float = 150.0) -> bool:
        vh = self.venue_health.get(venue_key) or {}
        upd_ms = int(vh.get("updated_ms", 0) or 0)
        if upd_ms <= 0:
            return True
        return (now_s * 1000.0 - float(upd_ms)) <= (max_age_s * 1000.0)

    def get_symbol_consensus(
        self,
        symbol: str,
        binance_st: Optional[Dict[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = now_s if now_s is not None else time.time()
        sym_u = symbol.upper()
        b_st = binance_st if binance_st is not None else (getattr(self.radar, "market_state", {}).get(sym_u, {}))
        hl = self.hl_state.get(sym_u) if self._is_venue_fresh("hyperliquid", ts) else None
        byb = self.bybit_state.get(sym_u) if self._is_venue_fresh("bybit", ts) else None
        okx = self.okx_state.get(sym_u) if self._is_venue_fresh("okx", ts) else None
        ref_px = (
            float((hl or {}).get("mark_price", 0.0) or 0.0)
            or float((byb or {}).get("mark_price", 0.0) or 0.0)
            or float((okx or {}).get("mark_price", 0.0) or 0.0)
            or float((b_st or {}).get("mark_price", 0.0) or (b_st or {}).get("last_price", 0.0) or 0.0)
        )
        hl_oi_c = self._venue_oi_coins(hl, ref_px)
        byb_oi_c = self._venue_oi_coins(byb, ref_px)
        okx_oi_c = self._venue_oi_coins(okx, ref_px)
        ext_oi_c = hl_oi_c + byb_oi_c + okx_oi_c
        ext_d15, ext_d1h, hl_d15 = self._get_ext_oi_deltas(sym_u, ext_oi_c, hl_oi_c, byb_oi_c, okx_oi_c, now_s=ts)
        return evaluate_cross_exchange_consensus(
            sym_u,
            b_st,
            hl=hl,
            bybit=byb,
            okx=okx,
            ext_oi_delta_15m_pct=ext_d15,
            ext_oi_delta_1h_pct=ext_d1h,
            hl_oi_delta_15m_pct=hl_d15,
        )

    def get_health_summary(self) -> Dict[str, Any]:
        active_venues = 1 + sum(1 for v in self.venue_health.values() if v.get("ok"))
        return {
            "active_venues": active_venues,
            "venues": self.venue_health,
            "tracked_multi_ex_symbols": len(set(self.hl_state) | set(self.bybit_state) | set(self.okx_state)),
        }
