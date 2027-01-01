"""Async Binance USD-M Perpetual Futures public REST & WebSocket client."""
from __future__ import annotations

import asyncio
import email.utils
import json
import logging
import math
import time
from collections import deque
from decimal import Decimal
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import aiohttp

from backend import config

logger = logging.getLogger("perppulse.binance")


def _decimal_places_from_step(step_str: str) -> Tuple[int, float]:
    """Convert Binance tickSize/stepSize string (e.g. '0.00010000') to (precision, min_move)."""
    try:
        dec = Decimal(str(step_str)).normalize()
        val = float(dec)
        if val <= 0:
            return 2, 0.01
        tup = dec.as_tuple()
        prec = max(0, -int(tup.exponent))
        return prec, val
    except Exception:
        return 2, 0.01


def is_valid_usdt_perpetual(symbol_info: Dict[str, Any]) -> bool:
    """Strict filter for active Binance USD-M USDT Perpetual contracts (blocks COIN-M & delisted)."""
    symbol = str(symbol_info.get("symbol", ""))
    if not symbol or "_" in symbol:
        # Blocks BTCUSD_PERP, BTCUSDT_261225, etc.
        return False
    if symbol_info.get("contractType") != "PERPETUAL":
        return False
    if symbol_info.get("quoteAsset") != "USDT":
        return False
    if symbol_info.get("status") != "TRADING":
        return False
    return True


def parse_kline_row(row: List[Any], clock_skew_ms: int = 0) -> Dict[str, Any]:
    """Normalize raw Binance /fapi/v1/klines array item into clean numeric dict (with local clock-skew compensation)."""
    open_ms = int(row[0])
    close_ms = int(row[6])
    now_ms = int(time.time() * 1000)
    local_open_ms = (open_ms - int(clock_skew_ms)) if abs(int(clock_skew_ms)) >= 1500 else open_ms
    return {
        "time": open_ms // 1000,  # UTC seconds for TradingView Lightweight Charts
        "open_ms": open_ms,
        "local_open_ms": local_open_ms,
        "close_ms": close_ms,
        "open": float(row[1]),
        "high": float(row[2]),
        "low": float(row[3]),
        "close": float(row[4]),
        "volume": float(row[5]),
        "quote_volume": float(row[7]),
        "trades": int(row[8]),
        "taker_buy_base": float(row[9]),
        "taker_buy_quote": float(row[10]),
        "is_closed": (now_ms + int(clock_skew_ms)) > close_ms,
    }


def parse_ws_kline(k: Dict[str, Any], event_ms: int = 0, recv_ms: Optional[int] = None) -> Dict[str, Any]:
    """Normalize Binance WebSocket kline object ('k') into the same dict format (with local clock-skew compensation)."""
    open_ms = int(k["t"])
    close_ms = int(k["T"])
    local_open_ms = open_ms
    if event_ms and int(event_ms) > 0:
        loc_now = int(recv_ms) if recv_ms is not None else int(time.time() * 1000)
        skew = int(event_ms) - loc_now
        if abs(skew) >= 1500:
            local_open_ms = open_ms - skew
    return {
        "time": open_ms // 1000,
        "open_ms": open_ms,
        "local_open_ms": local_open_ms,
        "close_ms": close_ms,
        "open": float(k["o"]),
        "high": float(k["h"]),
        "low": float(k["l"]),
        "close": float(k["c"]),
        "volume": float(k["v"]),
        "quote_volume": float(k["q"]),
        "trades": int(k.get("n", 0)),
        "taker_buy_base": float(k.get("V", 0.0)),
        "taker_buy_quote": float(k.get("Q", 0.0)),
        "is_closed": bool(k.get("x", False)),
    }


def _fmt_clean_price(px: float) -> str:
    if px >= 1000.0:
        return f"{px:,.2f}"
    if px >= 1.0:
        return f"{px:.4f}".rstrip("0").rstrip(".")
    if px >= 0.001:
        return f"{px:.6f}".rstrip("0").rstrip(".")
    return f"{px:.9f}".rstrip("0").rstrip(".")


def compute_trapped_oi_and_washout(
    hist_15m: List[Dict[str, Any]],
    oi_delta_15m_pct: float,
    oi_delta_1h_pct: float,
    live_price: float = 0.0,
) -> Dict[str, Any]:
    """
    Whale-Brain v3.3/v6.0 Detector:
      1) Finds the exact price (`trapped_oi_price`) where heavy new Open Interest piled in over the last 3h
         and checks if those leveraged traders are now underwater (>= 0.55% offside vs live price).
      2) Classifies `oi_washout_regime` (`OI_FLUSH_WASHOUT` vs `OI_STILL_INFLATING`) to block premature knife-catching.
    """
    trapped_regime = "NONE"
    trapped_px: Optional[float] = None
    trapped_usd = 0.0
    trapped_lbl = ""

    valid_pts: List[Tuple[float, float, float]] = []
    for row in hist_15m or []:
        c = float(row.get("sumOpenInterest", 0.0) or 0.0)
        v = float(row.get("sumOpenInterestValue", 0.0) or 0.0)
        if c > 0 and v > 0:
            valid_pts.append((c, v, v / c))

    if len(valid_pts) >= 3:
        cur_c, cur_v, hist_px = valid_pts[-1]
        cur_px = live_price if live_price > 0 else hist_px
        best_surge_pct = 0.0
        best_px = 0.0
        best_usd = 0.0
        for i in range(1, len(valid_pts)):
            prev_c, _, _ = valid_pts[i - 1]
            c_i, _, px_i = valid_pts[i]
            d1_pct = ((c_i - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0
            d2_pct = 0.0
            px_2 = px_i
            usd_added = max(0.0, (c_i - prev_c) * px_i)
            if i >= 2 and valid_pts[i - 2][0] > 0:
                c_prev2 = valid_pts[i - 2][0]
                d2_pct = ((c_i - c_prev2) / c_prev2) * 100.0
                px_2 = (valid_pts[i - 1][2] + px_i) / 2.0
                usd_added = max(usd_added, max(0.0, (c_i - c_prev2) * px_2))
            eff_surge = max(d1_pct, d2_pct * 0.72)
            if (d1_pct >= 1.2 or d2_pct >= 2.2) and eff_surge > best_surge_pct:
                best_surge_pct = eff_surge
                best_px = px_i if d1_pct >= d2_pct * 0.72 else px_2
                best_usd = usd_added

        if best_px > 0 and cur_px > 0:
            usd_tag = f"${best_usd / 1e6:.1f}M" if best_usd >= 1_000_000 else f"${best_usd / 1e3:.0f}K"
            px_str = _fmt_clean_price(best_px)
            if cur_px <= best_px * 0.9945:
                trapped_regime = "TRAPPED_LONGS_UNDERWATER"
                trapped_px = round(best_px, 8)
                trapped_usd = round(best_usd, 2)
                trapped_lbl = f"🪤 Trapped Longs @ {px_str} ({usd_tag} OI underwater)"
            elif cur_px >= best_px * 1.0055:
                trapped_regime = "TRAPPED_SHORTS_UNDERWATER"
                trapped_px = round(best_px, 8)
                trapped_usd = round(best_usd, 2)
                trapped_lbl = f"🪤 Trapped Shorts @ {px_str} ({usd_tag} OI underwater)"

    if oi_delta_1h_pct <= -2.2 or oi_delta_15m_pct <= -1.2:
        washout_regime = "OI_FLUSH_WASHOUT"
    elif oi_delta_1h_pct >= 2.0 and oi_delta_15m_pct >= 0.4:
        washout_regime = "OI_STILL_INFLATING"
    else:
        washout_regime = "NEUTRAL"

    return {
        "trapped_oi_regime": trapped_regime,
        "trapped_oi_price": trapped_px,
        "trapped_oi_usd": trapped_usd,
        "trapped_oi_label": trapped_lbl,
        "oi_washout_regime": washout_regime,
    }


class BinanceFuturesClient:
    """Rate-limit-aware async client for public Binance USD-M Futures endpoints."""

    def __init__(self, session: Optional[aiohttp.ClientSession] = None) -> None:
        self._external_session = session is not None
        self._session: Optional[aiohttp.ClientSession] = session
        self._sem = asyncio.Semaphore(config.MAX_CONCURRENT_REST)
        self.used_weight_1m: int = 0
        self.last_weight_ts: float = 0.0
        self.clock_skew_ms: int = 0
        self._rate_limit_until: float = 0.0
        self._spot_rate_limit_until: float = 0.0
        self._futures_data_ts: List[float] = []

        # Cached metadata
        self.symbols_meta: Dict[str, Dict[str, Any]] = {}
        self._exchange_info_ts: float = 0.0
        self.funding_intervals: Dict[str, int] = {}
        self._funding_info_ts: float = 0.0
        self._spot_symbols: Optional[set] = None
        self._spot_symbols_ts: float = 0.0

        # Silent 4H / 1D & derivatives short-lived caches
        self._macro_cache: Dict[str, Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
        self._deriv_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._deep_cap_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._ls_ratio_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._spot_flow_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    async def ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=15, connect=8)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._external_session and not self._session.closed:
            await self._session.close()

    def is_weight_high(self) -> bool:
        now = time.time()
        if now < self._rate_limit_until:
            return True
        if now - self.last_weight_ts > 60:
            return False
        return self.used_weight_1m >= config.MAX_WEIGHT_PER_MIN

    async def _get(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        allow_when_heavy: bool = False,
    ) -> Any:
        now = time.time()
        if now < self._rate_limit_until:
            rem = self._rate_limit_until - now
            raise aiohttp.ClientError(f"Binance REST circuit breaker active ({rem:.1f}s remaining) on {path}")

        if path.startswith("/futures/data/"):
            cutoff = now - 300.0
            self._futures_data_ts = [t for t in self._futures_data_ts if t >= cutoff]
            if len(self._futures_data_ts) >= 420 and not allow_when_heavy:
                raise aiohttp.ClientError(f"Throttled /futures/data quota ({len(self._futures_data_ts)}/5m) on {path}")

        if not allow_when_heavy and self.is_weight_high():
            logger.warning("Throttling non-critical REST call %s (used weight=%d)", path, self.used_weight_1m)
            await asyncio.sleep(1.5)

        session = await self.ensure_session()
        url = f"{config.BINANCE_REST_BASE}{path}"

        async with self._sem:
            for attempt in range(3):
                now_loop = time.time()
                if now_loop < self._rate_limit_until:
                    rem = self._rate_limit_until - now_loop
                    raise aiohttp.ClientError(f"Binance REST circuit breaker active ({rem:.1f}s remaining) on {path}")
                try:
                    if path.startswith("/futures/data/"):
                        self._futures_data_ts.append(now_loop)
                    async with session.get(url, params=params) as resp:
                        weight_hdr = resp.headers.get("X-MBX-USED-WEIGHT-1M")
                        if weight_hdr and weight_hdr.isdigit():
                            self.used_weight_1m = int(weight_hdr)
                            self.last_weight_ts = time.time()
                        date_hdr = resp.headers.get("Date")
                        if date_hdr:
                            try:
                                srv_ms = int(email.utils.parsedate_to_datetime(date_hdr).timestamp() * 1000)
                                self.clock_skew_ms = srv_ms - int(time.time() * 1000)
                            except Exception:
                                pass

                        if resp.status == 418:
                            retry_after = float(resp.headers.get("Retry-After", "120"))
                            self._rate_limit_until = max(self._rate_limit_until, time.time() + max(retry_after, 60.0) + 2.0)
                            logger.warning("Binance HTTP 418 IP ban on %s; global circuit breaker set for %.1fs", path, retry_after)
                            raise aiohttp.ClientError(f"Binance HTTP 418 IP ban on {path} (cooldown {retry_after:.0f}s)")

                        if resp.status == 429:
                            retry_after = float(resp.headers.get("Retry-After", "5"))
                            self._rate_limit_until = max(self._rate_limit_until, time.time() + max(retry_after, 2.0) + 1.0)
                            logger.warning("Binance HTTP 429 on %s; global backoff %.1fs", path, retry_after)
                            if retry_after > 15.0 or attempt == 2:
                                raise aiohttp.ClientError(f"Binance HTTP 429 on {path} (backoff {retry_after:.0f}s)")
                            await asyncio.sleep(retry_after + 0.5)
                            continue

                        resp.raise_for_status()
                        return await resp.json()
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    if time.time() < self._rate_limit_until or attempt == 2:
                        raise
                    await asyncio.sleep(0.6 * (attempt + 1))
                    logger.debug("Retrying %s after %s", path, exc)
        raise aiohttp.ClientError(f"Binance REST request exhausted retries on {path}")

    async def get_exchange_info(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """Fetch and strictly whitelist active USDT PERPETUAL contracts (cached 6h)."""
        now = time.time()
        if not force and self.symbols_meta and (now - self._exchange_info_ts) < config.EXCHANGE_INFO_TTL_SEC:
            return self.symbols_meta

        data = await self._get("/fapi/v1/exchangeInfo", allow_when_heavy=True)
        valid: Dict[str, Dict[str, Any]] = {}
        for item in data.get("symbols", []):
            if not is_valid_usdt_perpetual(item):
                continue
            sym = item["symbol"]
            price_prec = int(item.get("pricePrecision", 2))
            qty_prec = int(item.get("quantityPrecision", 3))
            tick_size = 10 ** (-price_prec)
            step_size = 10 ** (-qty_prec)
            min_qty = step_size
            min_notional = 5.0

            for flt in item.get("filters", []):
                ftype = flt.get("filterType")
                if ftype == "PRICE_FILTER" and "tickSize" in flt:
                    price_prec, tick_size = _decimal_places_from_step(flt["tickSize"])
                elif ftype == "LOT_SIZE":
                    if "stepSize" in flt:
                        qty_prec, step_size = _decimal_places_from_step(flt["stepSize"])
                    if "minQty" in flt:
                        min_qty = float(flt["minQty"])
                elif ftype == "MIN_NOTIONAL" and "notional" in flt:
                    min_notional = float(flt["notional"])

            valid[sym] = {
                "symbol": sym,
                "baseAsset": item.get("baseAsset", sym.replace("USDT", "")),
                "quoteAsset": "USDT",
                "pricePrecision": price_prec,
                "tickSize": tick_size,
                "quantityPrecision": qty_prec,
                "stepSize": step_size,
                "minQty": min_qty,
                "minNotional": min_notional,
                "onboardDate": int(item.get("onboardDate", 0)),
            }

        if valid:
            self.symbols_meta = valid
            self._exchange_info_ts = now
            logger.info("Loaded %d active USDT PERPETUAL contracts from exchangeInfo", len(valid))
        return self.symbols_meta

    async def get_funding_info(self, force: bool = False) -> Dict[str, int]:
        """Fetch custom funding intervals (/fapi/v1/fundingInfo); unlisted symbols default to 8h."""
        now = time.time()
        if not force and self._funding_info_ts > 0 and (now - self._funding_info_ts) < config.FUNDING_INFO_TTL_SEC:
            return self.funding_intervals

        try:
            rows = await self._get("/fapi/v1/fundingInfo", allow_when_heavy=True)
            intervals: Dict[str, int] = {}
            if isinstance(rows, list):
                for r in rows:
                    sym = r.get("symbol")
                    hrs = r.get("fundingIntervalHours")
                    if sym and hrs:
                        intervals[str(sym)] = int(hrs)
            self.funding_intervals = intervals
            self._funding_info_ts = now
        except Exception as exc:
            logger.warning("Failed to fetch /fapi/v1/fundingInfo, defaulting intervals to 8h: %s", exc)
        return self.funding_intervals

    def get_symbol_funding_interval(self, symbol: str) -> int:
        return int(self.funding_intervals.get(symbol, 8))

    async def get_klines(self, symbol: str, interval: str, limit: int = 240) -> List[Dict[str, Any]]:
        """Fetch historical klines for 15m, 1h, 4h, or 1d."""
        raw = await self._get(
            "/fapi/v1/klines",
            params={"symbol": symbol.upper(), "interval": interval, "limit": limit},
            allow_when_heavy=interval in ("3m", "5m", "15m", "1h"),
        )
        if not isinstance(raw, list):
            return []
        skew = int(getattr(self, "clock_skew_ms", 0) or 0)
        return [parse_kline_row(r, clock_skew_ms=skew) for r in raw]

    async def get_macro_klines_cached(
        self, symbol: str, force: bool = False
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Fetch 90-Day (540 x 4h = 3 months) & 120-Day (120 x 1d = 4 months) klines with 3m backend cache."""
        sym = symbol.upper()
        now = time.time()
        cached = self._macro_cache.get(sym)
        if not force and cached and (now - cached[0]) < config.MACRO_SCAN_TTL_SEC:
            return cached[1], cached[2]

        k4h, k1d = await asyncio.gather(
            self.get_klines(sym, "4h", limit=540),
            self.get_klines(sym, "1d", limit=120),
        )
        if k4h or k1d:
            if len(self._macro_cache) >= 120:
                oldest_k = min(self._macro_cache, key=lambda k: self._macro_cache[k][0])
                self._macro_cache.pop(oldest_k, None)
            self._macro_cache[sym] = (now, k4h, k1d)
        return k4h, k1d

    async def get_premium_index(self, symbol: Optional[str] = None) -> Any:
        """Fetch live Mark Price, Index Price, Funding Rate, and Next Funding Time."""
        await self.get_funding_info()
        params = {"symbol": symbol.upper()} if symbol else None
        data = await self._get("/fapi/v1/premiumIndex", params=params, allow_when_heavy=True)

        def _enrich(item: Dict[str, Any]) -> Dict[str, Any]:
            sym = item.get("symbol", "")
            mark = float(item.get("markPrice", 0.0) or 0.0)
            index = float(item.get("indexPrice", 0.0) or 0.0)
            basis_pct = ((mark - index) / index * 100.0) if index > 0 else 0.0
            funding_raw = float(item.get("lastFundingRate", 0.0) or 0.0)
            return {
                "symbol": sym,
                "mark_price": mark,
                "index_price": index,
                "basis_pct": basis_pct,
                "funding_rate_raw": funding_raw,
                "funding_rate_pct": funding_raw * 100.0,
                "next_funding_ms": int(item.get("nextFundingTime", 0) or 0),
                "funding_interval_hours": self.get_symbol_funding_interval(sym),
            }

        if isinstance(data, list):
            return [_enrich(x) for x in data]
        if isinstance(data, dict):
            return _enrich(data)
        return {}

    async def get_ticker_24h(self, symbol: str) -> Dict[str, Any]:
        data = await self._get("/fapi/v1/ticker/24hr", params={"symbol": symbol.upper()}, allow_when_heavy=True)
        if not isinstance(data, dict):
            return {}
        qvol = float(data.get("quoteVolume", 0.0) or 0.0)
        trades = int(data.get("count", 0) or 0)
        return {
            "symbol": symbol.upper(),
            "last_price": float(data.get("lastPrice", 0.0) or 0.0),
            "open_24h": float(data.get("openPrice", 0.0) or 0.0),
            "vwap_24h": float(data.get("weightedAvgPrice", 0.0) or 0.0),
            "change_24h_abs": float(data.get("priceChange", 0.0) or 0.0),
            "change_24h_pct": float(data.get("priceChangePercent", 0.0) or 0.0),
            "base_volume_24h": float(data.get("volume", 0.0) or 0.0),
            "quote_volume_24h": qvol,
            "trades_24h": trades,
            "avg_trade_usd": round(qvol / trades, 2) if trades > 0 else 0.0,
            "high_24h": float(data.get("highPrice", 0.0) or 0.0),
            "low_24h": float(data.get("lowPrice", 0.0) or 0.0),
        }

    async def get_open_interest_fast(self, symbol: str) -> float:
        """Lightweight 1-weight /fapi/v1/openInterest poll (zero /futures/data/ quota usage) for whole-market OI rings."""
        sym = symbol.upper()
        data = await self._get("/fapi/v1/openInterest", params={"symbol": sym})
        if isinstance(data, dict):
            return float(data.get("openInterest", 0.0) or 0.0)
        return 0.0

    async def get_derivatives_positioning(
        self, symbol: str, force: bool = False, include_deep_capital: bool = False
    ) -> Dict[str, Any]:
        """
        Fetch Open Interest ($ & coins), 5m/15m/1H/24H/7D/30D Capital Inflow/Outflow,
        Taker Buy/Sell $ Flow, and (when include_deep_capital=True) Top Whale Position L/S %,
        Global Crowd L/S %, Spot 24h Capital Turnover, and Order Book Wall Depth $.
        """
        sym = symbol.upper()
        now = time.time()
        if include_deep_capital:
            deep_c = self._deep_cap_cache.get(sym)
            if not force and deep_c and (now - deep_c[0]) < 25.0:
                return deep_c[1]
        else:
            cached = self._deriv_cache.get(sym)
            if not force and cached and (now - cached[0]) < config.OI_HIST_TTL_SEC:
                return cached[1]

        oi_now_task = self._get("/fapi/v1/openInterest", params={"symbol": sym}, allow_when_heavy=include_deep_capital)
        oi_hist_15m_task = self._get(
            "/futures/data/openInterestHist",
            params={"symbol": sym, "period": "15m", "limit": 12},
            allow_when_heavy=include_deep_capital,
        )
        oi_hist_5m_task = self._get(
            "/futures/data/openInterestHist",
            params={"symbol": sym, "period": "5m", "limit": 3},
            allow_when_heavy=include_deep_capital,
        )
        oi_hist_1d_task = self._get(
            "/futures/data/openInterestHist",
            params={"symbol": sym, "period": "1d", "limit": 30},
            allow_when_heavy=include_deep_capital,
        )
        taker_task = self._get(
            "/futures/data/takerlongshortRatio",
            params={"symbol": sym, "period": "15m", "limit": 8},
            allow_when_heavy=include_deep_capital,
        )

        tasks: List[Any] = [oi_now_task, oi_hist_15m_task, taker_task, oi_hist_5m_task, oi_hist_1d_task]
        if include_deep_capital:
            tasks.extend(
                [
                    self._get("/futures/data/topLongShortPositionRatio", params={"symbol": sym, "period": "15m", "limit": 2}, allow_when_heavy=True),
                    self._get("/futures/data/globalLongShortAccountRatio", params={"symbol": sym, "period": "15m", "limit": 2}, allow_when_heavy=True),
                    self._get("/fapi/v1/depth", params={"symbol": sym, "limit": 20}, allow_when_heavy=True),
                    self._fetch_spot_24h_safe(sym),
                ]
            )

        results = await asyncio.gather(*tasks, return_exceptions=True)

        oi_coins = 0.0
        if isinstance(results[0], dict):
            oi_coins = float(results[0].get("openInterest", 0.0) or 0.0)

        oi_usdt = 0.0
        oi_delta_5m_pct = 0.0
        oi_delta_15m_pct = 0.0
        oi_delta_1h_pct = 0.0
        oi_delta_1h_usd = 0.0
        hist = results[1] if isinstance(results[1], list) else []
        now_ms_oi = int(now * 1000)
        implied_px_1h = 0.0
        if hist:
            latest_val = float(hist[-1].get("sumOpenInterestValue", 0.0) or 0.0)
            latest_coins = float(hist[-1].get("sumOpenInterest", oi_coins) or oi_coins)
            last_hist_ts = int(hist[-1].get("timestamp", 0) or 0)
            implied_px_1h = (latest_val / latest_coins) if (latest_coins > 0 and latest_val > 0) else 0.0
            if oi_coins > 0 and implied_px_1h > 0:
                oi_usdt = oi_coins * implied_px_1h
            else:
                oi_usdt = latest_val
            if oi_coins <= 0:
                oi_coins = latest_coins
            # v6.0: Compare live `oi_coins` against most recent 15m/1h anchor so intra-bar flushes/surges show immediately!
            live_is_newer = oi_coins > 0 and last_hist_ts > 0 and (now_ms_oi - last_hist_ts) >= 180_000
            cur_15m_c = oi_coins if live_is_newer else latest_coins
            if live_is_newer:
                ref_15m = latest_coins
            elif len(hist) >= 2:
                ref_15m = float(hist[-2].get("sumOpenInterest", 0.0) or 0.0)
            else:
                ref_15m = 0.0
            if ref_15m > 0:
                oi_delta_15m_pct = ((cur_15m_c - ref_15m) / ref_15m) * 100.0
            idx_1h = max(0, len(hist) - (4 if live_is_newer else 5))
            prev_1h = float(hist[idx_1h].get("sumOpenInterest", 0.0) or 0.0)
            if prev_1h > 0:
                oi_delta_1h_pct = ((cur_15m_c - prev_1h) / prev_1h) * 100.0
                if implied_px_1h > 0:
                    # Price-neutral capital flow ($) so % and $ always share the exact same sign!
                    oi_delta_1h_usd = (cur_15m_c - prev_1h) * implied_px_1h

        hist_5m = results[3] if isinstance(results[3], list) else []
        if len(hist_5m) >= 2:
            c5_last = float(hist_5m[-1].get("sumOpenInterest", 0.0) or 0.0)
            ts5_last = int(hist_5m[-1].get("timestamp", 0) or 0)
            c5_now = oi_coins if (oi_coins > 0 and ts5_last > 0 and (now_ms_oi - ts5_last) >= 90_000) else c5_last
            c5_prev = c5_last if (c5_now != c5_last and c5_last > 0) else float(hist_5m[-2].get("sumOpenInterest", 0.0) or 0.0)
            if c5_prev > 0:
                oi_delta_5m_pct = ((c5_now - c5_prev) / c5_prev) * 100.0
            if oi_usdt <= 0:
                oi_usdt = float(hist_5m[-1].get("sumOpenInterestValue", 0.0) or 0.0)

        # 24H, 7D & 30D Open Interest Capital Flow ($ and %)
        oi_delta_24h_pct = 0.0
        oi_delta_24h_usd = 0.0
        oi_delta_7d_pct = 0.0
        oi_delta_7d_usd = 0.0
        oi_delta_30d_pct = 0.0
        oi_30d_percentile = 50.0
        oi_30d_high_usd = oi_usdt
        oi_30d_low_usd = oi_usdt
        hist_1d = results[4] if isinstance(results[4], list) else []
        if hist_1d:
            # Filter (val, coin, ts_ms) tuples together so indices always refer to the exact same date
            pairs_1d = [
                (
                    float(x.get("sumOpenInterestValue", 0.0) or 0.0),
                    float(x.get("sumOpenInterest", 0.0) or 0.0),
                    int(x.get("timestamp", 0) or 0),
                )
                for x in hist_1d
                if float(x.get("sumOpenInterestValue", 0.0) or 0.0) > 0 and float(x.get("sumOpenInterest", 0.0) or 0.0) > 0
            ]
            vals_1d = [p[0] for p in pairs_1d]
            coins_1d = [p[1] for p in pairs_1d]
            cur_val = oi_usdt if oi_usdt > 0 else (vals_1d[-1] if vals_1d else 0.0)
            cur_c = oi_coins if oi_coins > 0 else (coins_1d[-1] if coins_1d else 0.0)
            implied_px = (cur_val / cur_c) if (cur_c > 0 and cur_val > 0) else 0.0
            if oi_usdt <= 0 and cur_val > 0:
                oi_usdt = cur_val
            if len(pairs_1d) >= 2 and cur_c > 0:
                p_today_v, p_today_c, ts_today = pairs_1d[-1]
                p_yest_v, p_yest_c, _ = pairs_1d[-2]
                if ts_today > 0 and now_ms_oi >= ts_today:
                    # v6.0 True Rolling 24H Interpolation between today 00:00 UTC and yesterday 00:00 UTC (fixes 48h off-by-one!)
                    age_h = min(24.0, max(0.0, (now_ms_oi - ts_today) / 3_600_000.0))
                    w_yest = (24.0 - age_h) / 24.0
                    p24_c = (1.0 - w_yest) * p_today_c + w_yest * p_yest_c
                    p24_v = (1.0 - w_yest) * p_today_v + w_yest * p_yest_v
                else:
                    p24_v, p24_c = p_yest_v, p_yest_c
                if p24_c > 0:
                    oi_delta_24h_pct = ((cur_c - p24_c) / p24_c) * 100.0
                    oi_delta_24h_usd = (cur_c - p24_c) * implied_px if implied_px > 0 else (cur_val - p24_v)
            if len(pairs_1d) >= 8 and cur_c > 0:
                p7_v, p7_c, _ = pairs_1d[-8]
                oi_delta_7d_pct = ((cur_c - p7_c) / p7_c) * 100.0
                oi_delta_7d_usd = (cur_c - p7_c) * implied_px if implied_px > 0 else (cur_val - p7_v)
            elif len(pairs_1d) == 7 and cur_c > 0:
                p7_v, p7_c, _ = pairs_1d[0]
                oi_delta_7d_pct = ((cur_c - p7_c) / p7_c) * 100.0
                oi_delta_7d_usd = (cur_c - p7_c) * implied_px if implied_px > 0 else (cur_val - p7_v)
            if len(pairs_1d) >= 3 and cur_c > 0:
                p30_v, p30_c, _ = pairs_1d[0]
                oi_delta_30d_pct = ((cur_c - p30_c) / p30_c) * 100.0
                oi_30d_high_usd = max(max(vals_1d), cur_val)
                oi_30d_low_usd = min(min(vals_1d), cur_val)
                if oi_30d_high_usd > oi_30d_low_usd:
                    oi_30d_percentile = ((cur_val - oi_30d_low_usd) / (oi_30d_high_usd - oi_30d_low_usd)) * 100.0

        taker_ratio = 1.0
        taker_buy_vol = 0.0
        taker_sell_vol = 0.0
        taker_2h_buy_vol = 0.0
        taker_2h_sell_vol = 0.0
        perp_buy_pct_1h = 50.0
        taker_rows = results[2] if isinstance(results[2], list) else []
        if taker_rows:
            last_t = taker_rows[-1]
            taker_ratio = float(last_t.get("buySellRatio", 1.0) or 1.0)
            taker_buy_vol = float(last_t.get("buyVol", 0.0) or 0.0)
            taker_sell_vol = float(last_t.get("sellVol", 0.0) or 0.0)
            taker_2h_buy_vol = sum(float(x.get("buyVol", 0.0) or 0.0) for x in taker_rows)
            taker_2h_sell_vol = sum(float(x.get("sellVol", 0.0) or 0.0) for x in taker_rows)
            b_1h = sum(float(x.get("buyVol", 0.0) or 0.0) for x in taker_rows[-4:])
            s_1h = sum(float(x.get("sellVol", 0.0) or 0.0) for x in taker_rows[-4:])
            if (b_1h + s_1h) > 0:
                perp_buy_pct_1h = (b_1h / (b_1h + s_1h)) * 100.0

        # Lightweight cached Whale vs Crowd L/S & Spot 1H CVD Flow (reuse cached L/S as fallback when include_deep_capital=True!)
        if include_deep_capital:
            cached_ls = self._ls_ratio_cache.get(sym)
            ls_info = (
                dict(cached_ls[1])
                if cached_ls
                else {"has_ls_data": False, "whale_long_pct": 50.0, "whale_short_pct": 50.0, "whale_ls_ratio": 1.0, "crowd_long_pct": 50.0, "crowd_short_pct": 50.0, "crowd_ls_ratio": 1.0}
            )
            spot_flow = await self._fetch_spot_1h_flow_safe(sym)
        else:
            ls_info, spot_flow = await asyncio.gather(
                self._get_cached_ls_ratios(sym),
                self._fetch_spot_1h_flow_safe(sym),
            )
        has_ls_data = bool(ls_info.get("has_ls_data", False))
        whale_l_pct = float(ls_info.get("whale_long_pct", 50.0))
        whale_s_pct = float(ls_info.get("whale_short_pct", 50.0))
        whale_ratio = float(ls_info.get("whale_ls_ratio", 1.0))
        crowd_l_pct = float(ls_info.get("crowd_long_pct", 50.0))
        crowd_s_pct = float(ls_info.get("crowd_short_pct", 50.0))
        crowd_ratio = float(ls_info.get("crowd_ls_ratio", 1.0))
        whale_vs_crowd_edge = round(whale_l_pct - crowd_l_pct, 1) if has_ls_data else 0.0
        if not has_ls_data:
            smart_money_bias = "BALANCED"
        elif whale_vs_crowd_edge >= 6.0:
            smart_money_bias = "WHALES_LONG_VS_CROWD"
        elif whale_vs_crowd_edge <= -6.0:
            smart_money_bias = "WHALES_SHORT_VS_CROWD"
        elif whale_l_pct >= 56.0:
            smart_money_bias = "WHALES_NET_LONG"
        elif whale_s_pct >= 56.0:
            smart_money_bias = "WHALES_NET_SHORT"
        else:
            smart_money_bias = "BALANCED"

        has_spot_flow = bool(spot_flow.get("has_spot_flow"))
        spot_buy_pct_1h = float(spot_flow.get("spot_buy_pct_1h", 50.0))
        spot_perp_diff = round(spot_buy_pct_1h - perp_buy_pct_1h, 1) if has_spot_flow else 0.0
        spot_perp_regime = "NEUTRAL"
        spot_perp_label = "Balanced Flow"
        if has_spot_flow:
            if spot_buy_pct_1h >= 52.5 and (spot_perp_diff >= 3.2 or perp_buy_pct_1h <= 49.0):
                spot_perp_regime = "SPOT_ACCUMULATION_BULL"
                spot_perp_label = f"🟢 Spot Accumulating ({spot_buy_pct_1h:.0f}% Spot vs {perp_buy_pct_1h:.0f}% Perp)"
            elif perp_buy_pct_1h >= 53.0 and spot_buy_pct_1h <= 47.5 and spot_perp_diff <= -4.0:
                spot_perp_regime = "PERP_FOMO_BULL_TRAP"
                spot_perp_label = f"⚠️ Perp FOMO Trap ({perp_buy_pct_1h:.0f}% Perp vs {spot_buy_pct_1h:.0f}% Spot Selling)"
            elif spot_buy_pct_1h >= 53.8 and perp_buy_pct_1h >= 52.2:
                spot_perp_regime = "SPOT_LED_BREAKOUT"
                spot_perp_label = f"🟢 Spot+Perp Synced Buying ({spot_buy_pct_1h:.0f}%/{perp_buy_pct_1h:.0f}%)"
            elif spot_buy_pct_1h <= 46.2 and perp_buy_pct_1h <= 47.8:
                spot_perp_regime = "SPOT_LED_DUMP"
                spot_perp_label = f"🔴 Spot+Perp Synced Selling ({100 - spot_buy_pct_1h:.0f}% Sellers)"

        whale_oi_intel = compute_trapped_oi_and_washout(
            hist,
            oi_delta_15m_pct,
            oi_delta_1h_pct,
            live_price=implied_px_1h,
        )

        snapshot: Dict[str, Any] = {
            "funding_interval_hours": self.get_symbol_funding_interval(sym),
            "open_interest_coins": oi_coins,
            "open_interest_usdt": round(oi_usdt, 2),
            "oi_delta_5m_pct": round(oi_delta_5m_pct, 3),
            "oi_delta_15m_pct": round(oi_delta_15m_pct, 3),
            "oi_delta_1h_pct": round(oi_delta_1h_pct, 3),
            "oi_delta_1h_usd": round(oi_delta_1h_usd, 2),
            "trapped_oi_regime": whale_oi_intel["trapped_oi_regime"],
            "trapped_oi_price": whale_oi_intel["trapped_oi_price"],
            "trapped_oi_usd": whale_oi_intel["trapped_oi_usd"],
            "trapped_oi_label": whale_oi_intel["trapped_oi_label"],
            "oi_washout_regime": whale_oi_intel["oi_washout_regime"],
            "oi_delta_24h_pct": round(oi_delta_24h_pct, 2),
            "oi_delta_24h_usd": round(oi_delta_24h_usd, 2),
            "oi_delta_7d_pct": round(oi_delta_7d_pct, 2),
            "oi_delta_7d_usd": round(oi_delta_7d_usd, 2),
            "oi_delta_30d_pct": round(oi_delta_30d_pct, 2),
            "oi_30d_percentile": round(oi_30d_percentile, 1),
            "oi_30d_high_usd": round(oi_30d_high_usd, 2),
            "oi_30d_low_usd": round(oi_30d_low_usd, 2),
            "taker_buy_sell_ratio": round(taker_ratio, 4),
            "taker_buy_vol": taker_buy_vol,
            "taker_sell_vol": taker_sell_vol,
            "taker_2h_buy_coins": taker_2h_buy_vol,
            "taker_2h_sell_coins": taker_2h_sell_vol,
            "perp_buy_pct_1h": round(perp_buy_pct_1h, 1),
            "has_spot_flow": has_spot_flow,
            "spot_buy_pct_1h": round(spot_buy_pct_1h, 1),
            "spot_perp_diff_pct": spot_perp_diff,
            "spot_perp_regime": spot_perp_regime,
            "spot_perp_label": spot_perp_label,
            "whale_long_pct": round(whale_l_pct, 1),
            "whale_short_pct": round(whale_s_pct, 1),
            "whale_ls_ratio": round(whale_ratio, 3),
            "crowd_long_pct": round(crowd_l_pct, 1),
            "crowd_short_pct": round(crowd_s_pct, 1),
            "crowd_ls_ratio": round(crowd_ratio, 3),
            "whale_vs_crowd_diff_pct": whale_vs_crowd_edge,
            "smart_money_bias": smart_money_bias,
        }

        if include_deep_capital and len(results) >= 9:
            w_ok = isinstance(results[5], list) and bool(results[5])
            c_ok = isinstance(results[6], list) and bool(results[6])
            if w_ok and c_ok:
                w_last = results[5][-1]
                whale_l_pct = float(w_last.get("longAccount", 0.5) or 0.5) * 100.0
                whale_s_pct = float(w_last.get("shortAccount", 0.5) or 0.5) * 100.0
                whale_ratio = float(w_last.get("longShortRatio", 1.0) or 1.0)
                c_last = results[6][-1]
                crowd_l_pct = float(c_last.get("longAccount", 0.5) or 0.5) * 100.0
                crowd_s_pct = float(c_last.get("shortAccount", 0.5) or 0.5) * 100.0
                crowd_ratio = float(c_last.get("longShortRatio", 1.0) or 1.0)
                has_ls_data = True
                self._ls_ratio_cache[sym] = (
                    now,
                    {
                        "has_ls_data": True,
                        "whale_long_pct": whale_l_pct,
                        "whale_short_pct": whale_s_pct,
                        "whale_ls_ratio": whale_ratio,
                        "crowd_long_pct": crowd_l_pct,
                        "crowd_short_pct": crowd_s_pct,
                        "crowd_ls_ratio": crowd_ratio,
                    },
                )

            # Top-20 Live Order Book Depth & Biggest Whale Walls
            bid_depth_20_usd = 0.0
            ask_depth_20_usd = 0.0
            max_bid_wall = {"price": 0.0, "usd": 0.0}
            max_ask_wall = {"price": 0.0, "usd": 0.0}
            if isinstance(results[7], dict):
                for p_s, q_s in results[7].get("bids", [])[:20]:
                    p_f, q_f = float(p_s), float(q_s)
                    u = p_f * q_f
                    bid_depth_20_usd += u
                    if u > max_bid_wall["usd"]:
                        max_bid_wall = {"price": p_f, "usd": round(u, 2)}
                for p_s, q_s in results[7].get("asks", [])[:20]:
                    p_f, q_f = float(p_s), float(q_s)
                    u = p_f * q_f
                    ask_depth_20_usd += u
                    if u > max_ask_wall["usd"]:
                        max_ask_wall = {"price": p_f, "usd": round(u, 2)}

            tot_book = bid_depth_20_usd + ask_depth_20_usd
            book_bid_pct = (bid_depth_20_usd / tot_book * 100.0) if tot_book > 0 else 50.0

            spot_info = results[8] if isinstance(results[8], dict) else {"has_spot": False, "spot_volume_24h_usd": 0.0}
            whale_vs_crowd_edge = round(whale_l_pct - crowd_l_pct, 1) if has_ls_data else 0.0
            if not has_ls_data:
                smart_money_bias = "BALANCED"
            elif whale_vs_crowd_edge >= 6.0:
                smart_money_bias = "WHALES_LONG_VS_CROWD"
            elif whale_vs_crowd_edge <= -6.0:
                smart_money_bias = "WHALES_SHORT_VS_CROWD"
            elif whale_l_pct >= 56.0:
                smart_money_bias = "WHALES_NET_LONG"
            elif whale_s_pct >= 56.0:
                smart_money_bias = "WHALES_NET_SHORT"
            else:
                smart_money_bias = "BALANCED"

            snapshot.update(
                {
                    "whale_long_pct": round(whale_l_pct, 1),
                    "whale_short_pct": round(whale_s_pct, 1),
                    "whale_ls_ratio": round(whale_ratio, 3),
                    "crowd_long_pct": round(crowd_l_pct, 1),
                    "crowd_short_pct": round(crowd_s_pct, 1),
                    "crowd_ls_ratio": round(crowd_ratio, 3),
                    "whale_vs_crowd_diff_pct": whale_vs_crowd_edge,
                    "smart_money_bias": smart_money_bias,
                    "bid_depth_20_usd": round(bid_depth_20_usd, 2),
                    "ask_depth_20_usd": round(ask_depth_20_usd, 2),
                    "book_bid_share_pct": round(book_bid_pct, 1),
                    "largest_bid_wall": max_bid_wall,
                    "largest_ask_wall": max_ask_wall,
                    "spot": spot_info,
                }
            )
            # Only cache deep capital if core 1d/15m OI history didn't fail under transient throttle
            if not isinstance(results[1], Exception) and not isinstance(results[4], Exception):
                self._deep_cap_cache[sym] = (now, snapshot)

        if not isinstance(results[1], Exception):
            self._deriv_cache[sym] = (now, snapshot)
        return snapshot

    async def _get_cached_ls_ratios(self, symbol: str) -> Dict[str, Any]:
        """Fetch Top-Trader (Whale) vs Global Retail Account L/S ratios (only caches when BOTH endpoints succeed)."""
        sym = symbol.upper()
        now = time.time()
        hit = self._ls_ratio_cache.get(sym)
        if hit and (now - hit[0]) < 300.0:
            return hit[1]
        out: Dict[str, Any] = {
            "has_ls_data": False,
            "whale_long_pct": 50.0,
            "whale_short_pct": 50.0,
            "whale_ls_ratio": 1.0,
            "crowd_long_pct": 50.0,
            "crowd_short_pct": 50.0,
            "crowd_ls_ratio": 1.0,
        }
        if self.is_weight_high() or self.used_weight_1m >= 1350:
            return out
        try:
            w_res, c_res = await asyncio.gather(
                self._get("/futures/data/topLongShortPositionRatio", params={"symbol": sym, "period": "15m", "limit": 2}),
                self._get("/futures/data/globalLongShortAccountRatio", params={"symbol": sym, "period": "15m", "limit": 2}),
                return_exceptions=True,
            )
            if isinstance(w_res, list) and w_res and isinstance(c_res, list) and c_res:
                wl = w_res[-1]
                cl = c_res[-1]
                out["has_ls_data"] = True
                out["whale_long_pct"] = float(wl.get("longAccount", 0.5) or 0.5) * 100.0
                out["whale_short_pct"] = float(wl.get("shortAccount", 0.5) or 0.5) * 100.0
                out["whale_ls_ratio"] = float(wl.get("longShortRatio", 1.0) or 1.0)
                out["crowd_long_pct"] = float(cl.get("longAccount", 0.5) or 0.5) * 100.0
                out["crowd_short_pct"] = float(cl.get("shortAccount", 0.5) or 0.5) * 100.0
                out["crowd_ls_ratio"] = float(cl.get("longShortRatio", 1.0) or 1.0)
                self._ls_ratio_cache[sym] = (now, out)
        except Exception:
            pass
        return out

    @staticmethod
    def _extract_contract_multiplier(sym: str) -> Tuple[str, float]:
        for pfx, mult in (
            ("1000000", 1_000_000.0),
            ("100000", 100_000.0),
            ("10000", 10_000.0),
            ("1000", 1_000.0),
            ("1M", 1_000_000.0),
        ):
            if sym.startswith(pfx) and len(sym) > len(pfx) + 4 and sym not in ("1000SATSUSDT",):
                return sym[len(pfx) :], mult
        return sym, 1.0

    async def _resolve_spot_symbol_and_scale(self, futures_symbol: str) -> Tuple[Optional[str], float]:
        """Resolve Futures symbol (e.g. 1000PEPEUSDT -> ('PEPEUSDT', 1000.0)) against cached Binance Spot exchangeInfo."""
        sym = futures_symbol.upper()
        now = time.time()
        if self._spot_symbols is None or (now - self._spot_symbols_ts) > 21600.0:
            if now >= self._spot_rate_limit_until:
                try:
                    session = await self.ensure_session()
                    async with self._sem:
                        async with session.get(
                            "https://api.binance.com/api/v3/exchangeInfo?permissions=SPOT",
                            timeout=aiohttp.ClientTimeout(total=8.0),
                        ) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                self._spot_symbols = {
                                    str(s.get("symbol", "")).upper()
                                    for s in data.get("symbols", [])
                                    if s.get("status") == "TRADING"
                                }
                                self._spot_symbols_ts = now
                except Exception:
                    pass
        stripped, mult = self._extract_contract_multiplier(sym)
        if self._spot_symbols:
            if sym in self._spot_symbols:
                return sym, 1.0
            if mult > 1.0 and stripped in self._spot_symbols:
                return stripped, mult
            return None, 1.0
        return (stripped, mult) if mult > 1.0 else (sym, 1.0)

    async def _resolve_spot_symbol(self, futures_symbol: str) -> Optional[str]:
        spot_sym, _ = await self._resolve_spot_symbol_and_scale(futures_symbol)
        return spot_sym

    async def _fetch_spot_1h_flow_safe(self, symbol: str) -> Dict[str, Any]:
        """Fetch Binance Spot 1H Taker Buy/Sell CVD % on 4 CLOSED 15m bars (aligned with Perp takerlongshortRatio)."""
        sym = symbol.upper()
        now = time.time()
        hit = self._spot_flow_cache.get(sym)
        if hit and (now - hit[0]) < 75.0:
            return hit[1]
        if now < self._spot_rate_limit_until:
            return {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
        spot_sym = await self._resolve_spot_symbol(sym)
        if not spot_sym:
            res_none = {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
            self._spot_flow_cache[sym] = (now, res_none)
            return res_none
        try:
            session = await self.ensure_session()
            url = f"https://api.binance.com/api/v3/klines?symbol={spot_sym}&interval=15m&limit=5"
            async with self._sem:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=3.5)) as resp:
                    if resp.status in (429, 418):
                        ra = float(resp.headers.get("Retry-After", "30"))
                        self._spot_rate_limit_until = max(self._spot_rate_limit_until, time.time() + max(ra, 10.0))
                        return {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
                    if resp.status == 400:
                        res_none = {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
                        self._spot_flow_cache[sym] = (now, res_none)
                        return res_none
                    if resp.status != 200:
                        return {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
                    rows = await resp.json()
                    if not isinstance(rows, list) or not rows:
                        return {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}
                    now_ms = int(time.time() * 1000)
                    closed_rows = [r for r in rows if len(r) > 10 and now_ms > int(r[6])][-4:]
                    if not closed_rows:
                        closed_rows = [r for r in rows if len(r) > 10][-4:]
                    tot_q = sum(float(r[7] or 0.0) for r in closed_rows)
                    tb_q = sum(float(r[10] or 0.0) for r in closed_rows)
                    buy_pct = (tb_q / tot_q * 100.0) if tot_q > 0 else 50.0
                    res_ok = {"has_spot_flow": tot_q > 0, "spot_buy_pct_1h": round(buy_pct, 1)}
                    self._spot_flow_cache[sym] = (now, res_ok)
                    return res_ok
        except Exception:
            return {"has_spot_flow": False, "spot_buy_pct_1h": 50.0}

    async def _fetch_spot_24h_safe(self, symbol: str) -> Dict[str, Any]:
        """Fetch live Spot 24h capital volume & contract-scaled Spot price if listed on Binance Spot."""
        if time.time() < self._spot_rate_limit_until:
            return {"has_spot": False, "spot_volume_24h_usd": 0.0}
        spot_sym, scale_mult = await self._resolve_spot_symbol_and_scale(symbol)
        if not spot_sym:
            return {"has_spot": False, "spot_volume_24h_usd": 0.0}
        try:
            session = await self.ensure_session()
            url = f"https://api.binance.com/api/v3/ticker/24hr?symbol={spot_sym}"
            async with self._sem:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=4)) as resp:
                    if resp.status != 200:
                        return {"has_spot": False, "spot_volume_24h_usd": 0.0}
                    d = await resp.json()
                    raw_spot_px = float(d.get("lastPrice", 0.0) or 0.0)
                    return {
                        "has_spot": True,
                        "spot_price": raw_spot_px * scale_mult,
                        "spot_raw_price": raw_spot_px,
                        "spot_scale_mult": scale_mult,
                        "spot_volume_24h_usd": round(float(d.get("quoteVolume", 0.0) or 0.0), 2),
                        "spot_trades_24h": int(d.get("count", 0) or 0),
                    }
        except Exception:
            return {"has_spot": False, "spot_volume_24h_usd": 0.0}

    async def get_orderbook_snapshot(self, symbol: str, limit: int = 500) -> Dict[str, Any]:
        """
        Fetch deep orderbook (default 500 levels, cached 12s, covering +-1.5% depth on BTC/ETH & alts)
        + Top-10 OBI + 5bps-bucketed resting Whale Bid/Ask Walls.
        """
        sym = symbol.upper()
        req_lim = int(limit)
        valid_bins = (5, 10, 20, 50, 100, 500, 1000)
        eff_lim = next((b for b in valid_bins if b >= req_lim), 500)
        now = time.time()
        ob_cache: Dict[Tuple[str, int], Tuple[float, Dict[str, Any]]] = getattr(self, "_ob_snap_cache", {})
        if not hasattr(self, "_ob_snap_cache"):
            self._ob_snap_cache = ob_cache
        if eff_lim >= 100:
            hit = ob_cache.get((sym, eff_lim))
            if hit and (now - hit[0]) < 12.0:
                return hit[1]
        dp = await self._get("/fapi/v1/depth", params={"symbol": sym, "limit": eff_lim}, allow_when_heavy=True)

        bids_all: List[Tuple[float, float]] = []
        asks_all: List[Tuple[float, float]] = []
        if isinstance(dp, dict):
            bids_all = [(float(p), float(q)) for p, q in dp.get("bids", [])[:eff_lim]]
            asks_all = [(float(p), float(q)) for p, q in dp.get("asks", [])[:eff_lim]]

        best_bid = bids_all[0][0] if bids_all else 0.0
        best_ask = asks_all[0][0] if asks_all else 0.0
        mid_px = (best_bid + best_ask) / 2.0 if (best_bid > 0 and best_ask > 0) else (best_bid or best_ask)
        bin_step = max(mid_px * 0.0005, 1e-12) if mid_px > 0 else 1.0  # 5 bps bins

        def _bucket_levels(levels: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
            buckets: Dict[int, Tuple[float, float]] = {}
            for p, q in levels:
                if p <= 0 or q <= 0:
                    continue
                u = p * q
                b_idx = int(round(p / bin_step))
                prev_pw, prev_u = buckets.get(b_idx, (0.0, 0.0))
                buckets[b_idx] = (prev_pw + p * u, prev_u + u)
            return [(pw / u, u) for pw, u in buckets.values() if u > 0]

        bid_notionals = _bucket_levels(bids_all)
        ask_notionals = _bucket_levels(asks_all)
        all_u = sorted([u for _, u in (bid_notionals + ask_notionals)])
        med_u = all_u[len(all_u) // 2] if all_u else 0.0
        tot_side_u = max(sum(u for _, u in bid_notionals), sum(u for _, u in ask_notionals), 1.0)
        # Dynamic book-relative whale wall threshold: detects real $20K-$45K walls on mid-caps while ignoring $50K noise on BTC!
        wall_thr = max(15_000.0, med_u * 3.8, tot_side_u * 0.14)
        sig_bid_walls = [{"price": round(p, 8), "usd": round(u, 2)} for p, u in bid_notionals if u >= wall_thr]
        sig_ask_walls = [{"price": round(p, 8), "usd": round(u, 2)} for p, u in ask_notionals if u >= wall_thr]
        max_bid_pair = max(bid_notionals, key=lambda x: x[1]) if bid_notionals else None
        max_ask_pair = max(ask_notionals, key=lambda x: x[1]) if ask_notionals else None
        max_bid_wall = max(sig_bid_walls, key=lambda x: x["usd"]) if sig_bid_walls else (
            {"price": round(max_bid_pair[0], 8), "usd": round(max_bid_pair[1], 2)} if max_bid_pair else None
        )
        max_ask_wall = max(sig_ask_walls, key=lambda x: x["usd"]) if sig_ask_walls else (
            {"price": round(max_ask_pair[0], 8), "usd": round(max_ask_pair[1], 2)} if max_ask_pair else None
        )
        obi_slice = min(eff_lim, 10)
        bid_10_u = sum(p * q for p, q in bids_all[:obi_slice])
        ask_10_u = sum(p * q for p, q in asks_all[:obi_slice])
        tot_10_u = bid_10_u + ask_10_u
        obi_val = round(((bid_10_u - ask_10_u) / tot_10_u), 4) if tot_10_u > 0 else 0.0
        obi_state = "BID_WALL" if obi_val >= 0.25 else ("ASK_WALL" if obi_val <= -0.25 else "BALANCED")

        res_ob = {
            "best_bid": best_bid,
            "best_ask": best_ask,
            "obi": obi_val,
            "obi_state": obi_state,
            "bid_10_usd": round(bid_10_u, 2),
            "ask_10_usd": round(ask_10_u, 2),
            "bids": bids_all[:obi_slice],
            "asks": asks_all[:obi_slice],
            "bids_full": bids_all[:100],
            "asks_full": asks_all[:100],
            "median_level_usd": round(med_u, 2),
            "significant_bid_walls": sig_bid_walls,
            "significant_ask_walls": sig_ask_walls,
            "largest_bid_wall": max_bid_wall,
            "largest_ask_wall": max_ask_wall,
        }
        if eff_lim >= 100 and (bids_all or asks_all):
            ob_cache[(sym, eff_lim)] = (now, res_ob)
        return res_ob


async def connect_binance_stream(
    session: aiohttp.ClientSession,
    streams_query: str,
) -> Tuple[aiohttp.ClientWebSocketResponse, str]:
    """Connect to Binance 2026 routed /market/stream endpoint first, with fallback if needed."""
    urls = [
        f"{config.BINANCE_WS_MARKET_ROUTED}?streams={streams_query}",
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
            logger.warning("WS connect failed on %s (%s)", url, exc)
    assert last_exc is not None
    raise last_exc


class ActiveExecutionStream:
    """Streams live @kline_15m, @kline_1h, and @markPrice@1s for the currently viewed symbol."""

    def __init__(
        self,
        client: BinanceFuturesClient,
        on_event: Callable[[str, Dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.client = client
        self.on_event = on_event
        self.symbol: str = "BTCUSDT"
        self.whale_prints_60s: Deque[Dict[str, Any]] = deque(maxlen=120)
        self._task: Optional[asyncio.Task] = None
        self._stop_evt = asyncio.Event()
        self._switch_evt = asyncio.Event()

    def record_agg_trade(self, symbol: str, price: float, qty: float, is_buyer_maker: bool, ts_ms: int = 0) -> Optional[Dict[str, Any]]:
        """Track institutional single-fill whale sweeps (>= $35K on alts, >= $100K on BTC/ETH) over rolling 60s."""
        now_ms = ts_ms if ts_ms > 0 else int(time.time() * 1000)
        cutoff = now_ms - 60_000
        while self.whale_prints_60s and int(self.whale_prints_60s[0]["ts_ms"]) < cutoff:
            self.whale_prints_60s.popleft()
        usd = float(price) * float(qty)
        sym_u = symbol.upper()
        min_whale_usd = 100_000.0 if sym_u in ("BTCUSDT", "ETHUSDT") else 35_000.0
        if usd < min_whale_usd:
            return None
        rec = {
            "symbol": sym_u,
            "side": "SELL" if is_buyer_maker else "BUY",
            "price": float(price),
            "qty": float(qty),
            "usd": round(usd, 2),
            "ts_ms": now_ms,
        }
        self.whale_prints_60s.append(rec)
        return rec

    def get_whale_tape_summary(self, now_ms: Optional[int] = None) -> Dict[str, Any]:
        ts = now_ms if now_ms is not None else int(time.time() * 1000)
        cutoff = ts - 60_000
        active = [p for p in self.whale_prints_60s if int(p["ts_ms"]) >= cutoff and p["symbol"] == self.symbol]
        buy_usd = sum(float(p["usd"]) for p in active if p["side"] == "BUY")
        sell_usd = sum(float(p["usd"]) for p in active if p["side"] == "SELL")
        buy_cnt = sum(1 for p in active if p["side"] == "BUY")
        sell_cnt = sum(1 for p in active if p["side"] == "SELL")
        net_usd = buy_usd - sell_usd
        largest = max((float(p["usd"]) for p in active), default=0.0)
        if (buy_cnt >= 2 or buy_usd >= 90_000.0) and net_usd >= 50_000.0 and buy_usd >= sell_usd * 1.6:
            bias = "WHALE_SWEEPING_ASKS"
        elif (sell_cnt >= 2 or sell_usd >= 90_000.0) and net_usd <= -50_000.0 and sell_usd >= buy_usd * 1.6:
            bias = "WHALE_DUMPING_BIDS"
        else:
            bias = "BALANCED"
        return {
            "whale_buy_prints_60s": buy_cnt,
            "whale_sell_prints_60s": sell_cnt,
            "whale_buy_usd_60s": round(buy_usd, 0),
            "whale_sell_usd_60s": round(sell_usd, 0),
            "whale_net_flow_60s_usd": round(net_usd, 0),
            "largest_whale_print_usd": round(largest, 0),
            "whale_tape_bias": bias,
        }

    async def start(self, initial_symbol: str = "BTCUSDT") -> None:
        self.symbol = initial_symbol.upper()
        self._stop_evt.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_loop(), name="active-execution-ws")

    async def switch_symbol(self, new_symbol: str) -> None:
        sym = new_symbol.upper()
        if sym == self.symbol:
            return
        self.symbol = sym
        self.whale_prints_60s.clear()
        self._switch_evt.set()

    async def stop(self) -> None:
        self._stop_evt.set()
        self._switch_evt.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop_evt.is_set():
            sym_lower = self.symbol.lower()
            target_sym = self.symbol
            self._switch_evt.clear()
            # v6.0: Tab 1 only subscribes to 15m/1h klines + 1s markPrice (zero 24/7 @aggTrade task churn; Tab 2 handles @aggTrade on-demand!)
            streams = f"{sym_lower}@kline_15m/{sym_lower}@kline_1h/{sym_lower}@markPrice@1s"
            try:
                session = await self.client.ensure_session()
                ws, connected_url = await connect_binance_stream(session, streams)
                logger.info("ActiveExecutionStream connected (%s) -> %s", target_sym, connected_url)
                backoff = 1.0
                sw_task = asyncio.create_task(self._switch_evt.wait())
                try:
                    while not self._stop_evt.is_set() and not self._switch_evt.is_set():
                        recv_task = asyncio.create_task(ws.receive())
                        done, pending = await asyncio.wait(
                            {recv_task, sw_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if sw_task in done:
                            recv_task.cancel()
                            await asyncio.gather(recv_task, return_exceptions=True)
                            break
                        msg = recv_task.result()
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            payload = json.loads(msg.data)
                            await self._handle_payload(target_sym, payload)
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            break
                finally:
                    if not sw_task.done():
                        sw_task.cancel()
                        await asyncio.gather(sw_task, return_exceptions=True)
                    await ws.close()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_evt.is_set():
                    break
                logger.warning("ActiveExecutionStream error (%s): %s; reconnecting in %.1fs", target_sym, exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.8, 15.0)

    async def _handle_payload(self, symbol: str, payload: Dict[str, Any]) -> None:
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            return
        etype = data.get("e")
        if etype == "kline":
            k = data.get("k", {})
            interval = k.get("i", "15m")
            await self.on_event(
                "kline",
                {
                    "symbol": symbol,
                    "interval": interval,
                    "candle": parse_ws_kline(k),
                },
            )
        elif etype == "markPriceUpdate":
            mark = float(data.get("p", 0.0) or 0.0)
            index = float(data.get("i", 0.0) or 0.0)
            funding_raw = float(data.get("r", 0.0) or 0.0)
            basis_pct = ((mark - index) / index * 100.0) if index > 0 else 0.0
            await self.on_event(
                "mark_price",
                {
                    "symbol": symbol,
                    "mark_price": mark,
                    "index_price": index,
                    "basis_pct": basis_pct,
                    "funding_rate_raw": funding_raw,
                    "funding_rate_pct": funding_raw * 100.0,
                    "next_funding_ms": int(data.get("T", 0) or 0),
                    "funding_interval_hours": self.client.get_symbol_funding_interval(symbol),
                },
            )
        elif etype == "aggTrade":
            px = float(data.get("p", 0.0) or 0.0)
            qty = float(data.get("q", 0.0) or 0.0)
            is_bm = bool(data.get("m", False))
            ts_t = int(data.get("T", 0) or 0)
            w_rec = self.record_agg_trade(symbol, px, qty, is_bm, ts_ms=ts_t)
            if w_rec is not None:
                await self.on_event("whale_print", {**w_rec, **self.get_whale_tape_summary(now_ms=w_rec["ts_ms"])})
