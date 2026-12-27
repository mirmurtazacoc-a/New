"""aiohttp HTTP & WebSocket Cockpit Server for PerpPulse 15M/1H Terminal."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from aiohttp import WSMsgType, web

from backend import config
from backend.ai_synthesis import generate_ai_tactical_synthesis
from backend.analyzer import (
    analyze_silent_macro,
    analyze_timeframe,
    calculate_position_size,
    evaluate_derivatives_traps,
    generate_master_verdict,
)
from backend.binance_client import ActiveExecutionStream, BinanceFuturesClient
from backend.market_radar import MarketRadar, evaluate_squeeze_lifecycle
from backend.mover_radar import MarketDirectionalMoverEngine
from backend.multi_exchange import MultiExchangeAggregator
from backend.scalp_engine import (
    OnDemandScalpStreamManager,
    analyze_scalp_timeframe,
    analyze_silent_scalp_guardrails,
    calculate_fee_adjusted_scalp_size,
    compute_cvd_from_klines,
    evaluate_orderbook_and_spread,
    generate_scalp_verdict,
)
from backend.signal_predictor import MarketSignalPredictor
from backend.auto_trader import MicroAutoScalpBot
from backend.online_learner import get_online_learner
from backend.spot_engine import BinanceSpotEngine, calculate_spot_allocation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("perppulse.server")


class PerpPulseHub:
    """Coordinates Binance data streams, silent 4H/1D macro scanner, radar, and browser clients."""

    def __init__(self) -> None:
        self.binance = BinanceFuturesClient()
        self.learner = get_online_learner()
        self.radar = MarketRadar(self.binance, on_alert=self._broadcast_radar_alert)
        self.multi_ex = MultiExchangeAggregator(self.radar)
        self.movers = MarketDirectionalMoverEngine(
            self.binance, self.radar, on_update=self._on_movers_event, persist_outcomes=True
        )
        self.movers.multi_ex = self.multi_ex
        self.exec_stream = ActiveExecutionStream(self.binance, on_event=self._on_exec_stream_event)
        self.scalp_stream = OnDemandScalpStreamManager(self.binance, on_scalp_event=self._on_scalp_stream_event)
        self.predictor = MarketSignalPredictor(self.binance, self.radar, on_signal_event=self._broadcast)
        self.predictor.mover_engine = self.movers
        self.predictor.multi_ex = self.multi_ex
        self.autobot = MicroAutoScalpBot(
            self.binance, self.radar, self.predictor, on_bot_update=self._broadcast
        )
        self.spot = BinanceSpotEngine(self.radar)

        self.active_symbol: str = "BTCUSDT"
        self.ws_clients: Set[web.WebSocketResponse] = set()
        self.ws_client_tabs: Dict[web.WebSocketResponse, str] = {}

        # Cached execution state for the currently active symbol
        self._active_snapshot: Dict[str, Any] = {}
        self._active_scalp_snapshot: Dict[str, Any] = {}
        self._btc_1h_cache: Tuple[float, List[Dict[str, Any]]] = (0.0, [])
        self._switch_epoch: int = 0
        self._radar_push_task: Optional[asyncio.Task] = None
        self._active_refresh_task: Optional[asyncio.Task] = None
        self._stop_evt = asyncio.Event()

    async def startup(self, app: web.Application) -> None:
        self._stop_evt.clear()
        await self.binance.get_exchange_info()
        await self.binance.get_funding_info()
        await self.radar.start()
        await self.multi_ex.start()
        await self.movers.start()
        await self.exec_stream.start(self.active_symbol)
        await self.predictor.start()
        await self.autobot.start_background_loop()
        # Warm initial BTCUSDT snapshot in background so server binds immediately
        asyncio.create_task(self.build_symbol_snapshot(self.active_symbol))
        self._radar_push_task = asyncio.create_task(self._radar_broadcast_loop(), name="radar-ui-push")
        self._active_refresh_task = asyncio.create_task(self._active_periodic_refresh(), name="active-refresh")

    async def cleanup(self, app: web.Application) -> None:
        self._stop_evt.set()
        for task in (self._radar_push_task, self._active_refresh_task):
            if task and not task.done():
                task.cancel()
        await self.autobot.shutdown()
        await self.predictor.stop()
        await self.movers.stop()
        await self.multi_ex.stop()
        await self.scalp_stream.deactivate()
        await self.exec_stream.stop()
        await self.radar.stop()
        for ws in list(self.ws_clients):
            await ws.close()
        await self.spot.close()
        await self.binance.close()

    async def _get_btc_1h_klines(self) -> List[Dict[str, Any]]:
        now = time.time()
        if self._btc_1h_cache[1] and (now - self._btc_1h_cache[0]) < 60.0:
            return self._btc_1h_cache[1]
        k1h = await self.binance.get_klines("BTCUSDT", "1h", limit=45)
        self._btc_1h_cache = (now, k1h)
        return k1h

    @staticmethod
    def _align_1h_closes_by_time(
        coin_k1h: List[Dict[str, Any]],
        btc_k1h: List[Dict[str, Any]],
    ) -> Tuple[List[float], List[float]]:
        """Join closed 1H candles of coin and BTC strictly by timestamp so RS vs BTC never misaligns."""
        c_closed = coin_k1h[:-1] if (len(coin_k1h) > 3 and not bool(coin_k1h[-1].get("is_closed", True))) else coin_k1h
        b_closed = btc_k1h[:-1] if (len(btc_k1h) > 3 and not bool(btc_k1h[-1].get("is_closed", True))) else btc_k1h
        btc_by_t = {int(b["time"]): float(b["close"]) for b in b_closed if "time" in b and "close" in b}
        c_out: List[float] = []
        b_out: List[float] = []
        for c in c_closed:
            t_c = int(c.get("time", 0) or 0)
            if t_c in btc_by_t:
                c_out.append(float(c["close"]))
                b_out.append(btc_by_t[t_c])
        if len(c_out) >= 6:
            return c_out, b_out
        return [float(c["close"]) for c in c_closed], [float(b["close"]) for b in b_closed]

    async def build_symbol_snapshot(self, symbol: str, force_macro: bool = False) -> Dict[str, Any]:
        """Build complete 15m/1H Execution + Silent 4H/1D Macro + Verdict package (zero 4H/1D raw candles)."""
        sym = symbol.upper()
        meta_map = await self.binance.get_exchange_info()
        if sym not in meta_map:
            raise ValueError(f"Unsupported or non-trading USDT perpetual symbol: {sym}")

        meta = meta_map[sym]
        k15_task = self.binance.get_klines(sym, "15m", limit=220)
        k1h_task = self.binance.get_klines(sym, "1h", limit=200)
        macro_task = self.binance.get_macro_klines_cached(sym, force=force_macro)
        prem_task = self.binance.get_premium_index(sym)
        t24_task = self.binance.get_ticker_24h(sym)
        deriv_task = self.binance.get_derivatives_positioning(sym, include_deep_capital=True)
        ob_task = self.binance.get_orderbook_snapshot(sym, limit=500)
        btc_task = self._get_btc_1h_klines()

        k15, k1h, (k4h, k1d), prem, t24, deriv, ob_snap, btc_k1h = await asyncio.gather(
            k15_task, k1h_task, macro_task, prem_task, t24_task, deriv_task, ob_task, btc_task
        )

        fund_hrs = max(1, int(prem.get("funding_interval_hours", deriv.get("funding_interval_hours", 8)) or 8))
        radar_st = dict(self.radar.market_state.get(sym, {}))
        mex_snap = self.multi_ex.get_symbol_consensus(
            sym,
            {
                **radar_st,
                "open_interest_usdt": float(deriv.get("open_interest_usdt", radar_st.get("open_interest_usdt", 0.0)) or 0.0),
                "oi_delta_15m_pct": float(deriv.get("oi_delta_15m_pct", 0.0) or 0.0),
                "oi_delta_1h_pct": float(deriv.get("oi_delta_1h_pct", 0.0) or 0.0),
                "funding_rate_pct": float(prem.get("funding_rate_pct", 0.0) or 0.0),
                "funding_interval_hours": fund_hrs,
            },
        )
        deriv = {**deriv, "funding_interval_hours": fund_hrs, "multi_exchange": mex_snap}

        def _compute_symbol_pkg() -> Dict[str, Any]:
            tf_15m_loc = analyze_timeframe(k15, "15m")
            tf_1h_loc = analyze_timeframe(k1h, "1h")
            cur_px = float(
                t24.get("last_price")
                or (k15[-1]["close"] if k15 else 0.0)
                or prem.get("mark_price", 0.0)
            )
            coin_1h_closes_loc, btc_1h_closes_loc = self._align_1h_closes_by_time(k1h, btc_k1h)
            macro_loc = analyze_silent_macro(
                klines_4h=k4h,
                klines_1d=k1d,
                current_price=cur_px,
                coin_1h_closes=coin_1h_closes_loc,
                btc_1h_closes=btc_1h_closes_loc if sym != "BTCUSDT" else None,
                deriv=deriv,
            )
            # True rolling 60m & 15m price change (never collapses to 0.00% at top-of-hour / bar open!)
            if len(k15) >= 5 and float(k15[-5].get("open", 0.0) or 0.0) > 0:
                price_change_1h_loc = round(((cur_px - float(k15[-5]["open"])) / float(k15[-5]["open"])) * 100.0, 4)
            else:
                price_change_1h_loc = float(tf_1h_loc.get("summary", {}).get("bar_change_pct", 0.0) or 0.0)

            s15_sum_loc = tf_15m_loc.get("summary", {})
            if len(k15) >= 2 and float(k15[-2].get("open", 0.0) or 0.0) > 0 and not bool(k15[-1].get("is_closed", True)):
                age_15_s = max(0, int(time.time()) - int(k15[-1].get("time", 0) or 0))
                ref_15_open = float(k15[-2]["open"]) if age_15_s < 180 else float(k15[-1]["open"])
                rolling_15m_chg = round(((cur_px - ref_15_open) / max(ref_15_open, 1e-12)) * 100.0, 4)
            else:
                rolling_15m_chg = float(s15_sum_loc.get("bar_change_pct", radar_st.get("change_15m_pct", 0.0)) or 0.0)

            traps_loc = evaluate_derivatives_traps(
                mark_price=float(prem.get("mark_price", cur_px)),
                index_price=float(prem.get("index_price", cur_px)),
                funding_rate_pct=float(prem.get("funding_rate_pct", 0.0)),
                next_funding_ms=int(prem.get("next_funding_ms", 0)),
                oi_delta_1h_pct=float(deriv.get("oi_delta_1h_pct", 0.0)),
                price_change_1h_pct=price_change_1h_loc,
                stretch_4h_ma25_pct=float(macro_loc["stretch_4h_ma25_pct"]),
                stretch_4h_ma99_pct=float(macro_loc["stretch_4h_ma99_pct"]),
                funding_interval_hours=fund_hrs,
            )
            sq_input_loc = {
                **radar_st,
                "last_price": cur_px,
                "high_24h": float(t24.get("high_24h", radar_st.get("high_24h", 0.0))),
                "low_24h": float(t24.get("low_24h", radar_st.get("low_24h", 0.0))),
                "change_24h_pct": float(t24.get("change_24h_pct", radar_st.get("change_24h_pct", 0.0))),
                "quote_volume_24h": float(t24.get("quote_volume_24h", radar_st.get("quote_volume_24h", 0.0))),
                "change_15m_pct": rolling_15m_chg,
                "rvol_15m": float(s15_sum_loc.get("effective_rvol", s15_sum_loc.get("rvol", 1.0)) or 1.0),
                "rsi_15m": float(s15_sum_loc.get("rsi14", 50.0) or 50.0),
                "stretch_4h_ma25_pct": float(macro_loc["stretch_4h_ma25_pct"]),
                "funding_rate_pct": float(prem.get("funding_rate_pct", 0.0)),
                "funding_interval_hours": fund_hrs,
                "basis_pct": float(traps_loc["basis_pct"]),
                "oi_delta_1h_pct": float(deriv.get("oi_delta_1h_pct", 0.0)),
            }
            sq_intel_loc = evaluate_squeeze_lifecycle(sq_input_loc, min_volume_usdt=self.radar.min_volume_usdt)
            verdict_loc = generate_master_verdict(
                symbol=sym,
                tf_15m=tf_15m_loc,
                tf_1h=tf_1h_loc,
                macro=macro_loc,
                traps=traps_loc,
                deriv=deriv,
                funding_rate_pct=float(prem.get("funding_rate_pct", 0.0)),
                tick_size=float(meta.get("tickSize", 0.01)),
                squeeze_intel=sq_intel_loc,
                funding_vel_1h_pct=float(radar_st.get("funding_vel_1h_pct", 0.0) or 0.0),
                ob_walls=ob_snap,
                primary_tf="15m",
            )
            verdict_1h_loc = generate_master_verdict(
                symbol=sym,
                tf_15m=tf_15m_loc,
                tf_1h=tf_1h_loc,
                macro=macro_loc,
                traps=traps_loc,
                deriv=deriv,
                funding_rate_pct=float(prem.get("funding_rate_pct", 0.0)),
                tick_size=float(meta.get("tickSize", 0.01)),
                squeeze_intel=sq_intel_loc,
                funding_vel_1h_pct=float(radar_st.get("funding_vel_1h_pct", 0.0) or 0.0),
                ob_walls=ob_snap,
                primary_tf="1h",
            )
            return {
                "current_price": cur_px,
                "price_change_1h_pct": price_change_1h_loc,
                "tf_15m": tf_15m_loc,
                "tf_1h": tf_1h_loc,
                "macro": macro_loc,
                "traps": traps_loc,
                "squeeze_intel": sq_intel_loc,
                "verdict": verdict_loc,
                "verdict_1h": verdict_1h_loc,
            }

        pkg = await asyncio.to_thread(_compute_symbol_pkg)
        current_price = pkg["current_price"]
        tf_15m = pkg["tf_15m"]
        tf_1h = pkg["tf_1h"]
        macro = pkg["macro"]
        traps = pkg["traps"]
        squeeze_intel = pkg["squeeze_intel"]
        verdict = pkg["verdict"]
        verdict_1h = pkg["verdict_1h"]

        now_ms = int(time.time() * 1000)
        perp_vol_24h = float(t24.get("quote_volume_24h", radar_st.get("quote_volume_24h", 0.0)) or 0.0)
        spot_obj = deriv.get("spot") or {}
        spot_vol_24h = float(spot_obj.get("spot_volume_24h_usd", 0.0) or 0.0)
        combined_vol_24h = round(perp_vol_24h + spot_vol_24h, 2)
        oi_coins = float(deriv.get("open_interest_coins", 0.0) or 0.0)
        oi_usdt = round(oi_coins * current_price, 2) if oi_coins > 0 else float(deriv.get("open_interest_usdt", 0.0) or 0.0)
        # Keep derivatives.open_interest_usdt strictly synced with live oi_coins * current_price (eliminates 30s header OI flicker!)
        deriv["open_interest_usdt"] = oi_usdt
        fund_pct = float(prem.get("funding_rate_pct", 0.0) or 0.0)
        funding_apr_pct = round(fund_pct * (24.0 / fund_hrs) * 365.0, 2)

        # Deterministic Dollar-Denominated Net Taker Capital Inflow/Outflow ($) from 15m & 1H bars
        k15_1h = k15[-4:] if k15 else []
        k15_24h = k15[-96:] if k15 else []
        k1h_7d = k1h[-168:] if k1h else []
        net_taker_1h_usd = round(sum(2.0 * float(c.get("taker_buy_quote", 0.0)) - float(c.get("quote_volume", 0.0)) for c in k15_1h), 2)
        net_taker_24h_usd = round(sum(2.0 * float(c.get("taker_buy_quote", 0.0)) - float(c.get("quote_volume", 0.0)) for c in k15_24h), 2)
        net_taker_7d_usd = round(sum(2.0 * float(c.get("taker_buy_quote", 0.0)) - float(c.get("quote_volume", 0.0)) for c in k1h_7d), 2)
        q_24h_sum = sum(float(c.get("quote_volume", 0.0)) for c in k15_24h)
        tb_24h_sum = sum(float(c.get("taker_buy_quote", 0.0)) for c in k15_24h)
        taker_buy_24h_pct = round((tb_24h_sum / q_24h_sum * 100.0) if q_24h_sum > 0 else 50.0, 1)

        onboard_ms = int(meta.get("onboardDate", 0) or 0)
        onboard_days_ago = int(max(0, (now_ms - onboard_ms) // 86_400_000)) if onboard_ms > 0 else 0

        coin_intel = {
            "symbol": sym,
            "base_asset": meta.get("baseAsset", sym.replace("USDT", "")),
            "onboard_days_ago": onboard_days_ago,
            # 1. Overall Capital Invested (Live Open Interest + Multi-Horizon Capital Flows)
            "open_interest_usdt": oi_usdt,
            "open_interest_coins": round(oi_coins, 4),
            "oi_delta_1h_pct": float(deriv.get("oi_delta_1h_pct", 0.0) or 0.0),
            "oi_delta_1h_usd": float(deriv.get("oi_delta_1h_usd", 0.0) or 0.0),
            "oi_delta_24h_pct": float(deriv.get("oi_delta_24h_pct", 0.0) or 0.0),
            "oi_delta_24h_usd": float(deriv.get("oi_delta_24h_usd", 0.0) or 0.0),
            "oi_delta_7d_pct": float(deriv.get("oi_delta_7d_pct", 0.0) or 0.0),
            "oi_delta_7d_usd": float(deriv.get("oi_delta_7d_usd", 0.0) or 0.0),
            "oi_delta_30d_pct": float(deriv.get("oi_delta_30d_pct", 0.0) or 0.0),
            "oi_30d_percentile": float(deriv.get("oi_30d_percentile", 50.0) or 50.0),
            "oi_30d_low_usd": float(deriv.get("oi_30d_low_usd", 0.0) or 0.0),
            "oi_30d_high_usd": float(deriv.get("oi_30d_high_usd", 0.0) or 0.0),
            "oi_to_vol_ratio_pct": round((oi_usdt / perp_vol_24h * 100.0) if perp_vol_24h > 0 else 0.0, 1),
            # 2. Real-Time Traded Capital Turnover (Perp + Spot) & Net Buyer/Seller Dollar Flow
            "perp_vol_24h_usd": round(perp_vol_24h, 2),
            "spot_vol_24h_usd": round(spot_vol_24h, 2),
            "has_spot": bool(spot_obj.get("has_spot", False)),
            "spot_price": float(spot_obj.get("spot_price", 0.0) or 0.0),
            "combined_vol_24h_usd": combined_vol_24h,
            "perp_share_pct": round((perp_vol_24h / combined_vol_24h * 100.0) if combined_vol_24h > 0 else 100.0, 1),
            "trades_24h": int(t24.get("trades_24h", 0) or 0),
            "spot_trades_24h": int(spot_obj.get("spot_trades_24h", 0) or 0),
            "avg_trade_usd": round(float(t24.get("avg_trade_usd", 0.0) or 0.0), 2),
            "vwap_24h": float(t24.get("vwap_24h", 0.0) or 0.0),
            "net_taker_1h_usd": net_taker_1h_usd,
            "net_taker_24h_usd": net_taker_24h_usd,
            "net_taker_7d_usd": net_taker_7d_usd,
            "taker_buy_24h_pct": taker_buy_24h_pct,
            "taker_buy_sell_ratio": float(deriv.get("taker_buy_sell_ratio", 1.0) or 1.0),
            # 3. Whales (Top Traders) vs Retail Crowd + Live Top-20 Book Walls + Funding Carry
            "whale_long_pct": float(deriv.get("whale_long_pct", 50.0) or 50.0),
            "whale_short_pct": float(deriv.get("whale_short_pct", 50.0) or 50.0),
            "whale_ls_ratio": float(deriv.get("whale_ls_ratio", 1.0) or 1.0),
            "crowd_long_pct": float(deriv.get("crowd_long_pct", 50.0) or 50.0),
            "crowd_short_pct": float(deriv.get("crowd_short_pct", 50.0) or 50.0),
            "crowd_ls_ratio": float(deriv.get("crowd_ls_ratio", 1.0) or 1.0),
            "whale_vs_crowd_diff_pct": float(deriv.get("whale_vs_crowd_diff_pct", 0.0) or 0.0),
            "smart_money_bias": str(deriv.get("smart_money_bias", "NEUTRAL")),
            "bid_depth_20_usd": float(deriv.get("bid_depth_20_usd", 0.0) or 0.0),
            "ask_depth_20_usd": float(deriv.get("ask_depth_20_usd", 0.0) or 0.0),
            "book_bid_share_pct": float(deriv.get("book_bid_share_pct", 50.0) or 50.0),
            "largest_bid_wall": deriv.get("largest_bid_wall"),
            "largest_ask_wall": deriv.get("largest_ask_wall"),
            "funding_rate_pct": fund_pct,
            "funding_interval_hours": fund_hrs,
            "funding_apr_pct": funding_apr_pct,
            "short_liq_15m_usd": float(radar_st.get("short_liq_15m_usd", 0.0) or 0.0),
            "long_liq_15m_usd": float(radar_st.get("long_liq_15m_usd", 0.0) or 0.0),
            # 4. 90-Day (3-Month) Cycle & Bottom Reversal Intelligence + 4-Exchange Global Consensus
            "cycle_90d": macro.get("cycle_90d") or {},
            "multi_exchange": mex_snap,
        }

        snapshot = {
            "symbol": sym,
            "timestamp_ms": now_ms,
            "meta": meta,
            "pinned": sym in self.radar.pinned_symbols,
            "squeeze_intel": squeeze_intel,
            "coin_intel": coin_intel,
            "orderbook_walls": {
                "bid_walls": (ob_snap.get("significant_bid_walls") or [])[:4],
                "ask_walls": (ob_snap.get("significant_ask_walls") or [])[:4],
            },
            "ticker": {
                "last_price": current_price,
                "change_24h_pct": float(t24.get("change_24h_pct", radar_st.get("change_24h_pct", 0.0))),
                "quote_volume_24h": perp_vol_24h,
                "high_24h": float(t24.get("high_24h", 0.0)),
                "low_24h": float(t24.get("low_24h", 0.0)),
                "vwap_24h": float(t24.get("vwap_24h", 0.0)),
                "trades_24h": int(t24.get("trades_24h", 0) or 0),
                "avg_trade_usd": round(float(t24.get("avg_trade_usd", 0.0) or 0.0), 2),
                "mark_price": float(prem.get("mark_price", current_price)),
                "index_price": float(prem.get("index_price", current_price)),
                "basis_pct": float(traps["basis_pct"]),
                "funding_rate_pct": fund_pct,
                "funding_apr_pct": funding_apr_pct,
                "funding_interval_hours": fund_hrs,
                "next_funding_ms": int(prem.get("next_funding_ms", 0)),
                "short_liq_15m_usd": float(radar_st.get("short_liq_15m_usd", 0.0)),
                "long_liq_15m_usd": float(radar_st.get("long_liq_15m_usd", 0.0)),
                "price_change_1h_pct": float(pkg.get("price_change_1h_pct", 0.0)),
            },
            "derivatives": deriv,
            "traps": traps,
            "macro": macro,  # Compact badges & nearest 4H/1D zones + 90D cycle summary
            "tf_15m": tf_15m,
            "tf_1h": tf_1h,
            "verdict": verdict,
            "verdict_1h": verdict_1h,
            "ai_enabled": bool(config.GEMINI_API_KEY),
        }

        if sym == self.active_symbol:
            self._active_snapshot = snapshot
        return snapshot

    def is_scalp_tab_active(self) -> bool:
        return any(tab == "scalp" for tab in self.ws_client_tabs.values())

    async def sync_scalp_stream_state(self) -> None:
        if self.is_scalp_tab_active():
            await self.scalp_stream.activate(self.active_symbol)
        else:
            await self.scalp_stream.deactivate()

    async def build_scalp_snapshot(self, symbol: str) -> Dict[str, Any]:
        """Build complete Tab 2 (3m/5m + CVD + Silent 15m/1H/4H Guardrails + Top-10 OBI/Spread) package."""
        sym = symbol.upper()
        meta_map = await self.binance.get_exchange_info()
        if sym not in meta_map:
            raise ValueError(f"Unsupported or non-trading USDT perpetual symbol: {sym}")

        meta = meta_map[sym]
        k3m_task = self.binance.get_klines(sym, "3m", limit=270)
        k5m_task = self.binance.get_klines(sym, "5m", limit=160)
        k15m_task = self.binance.get_klines(sym, "15m", limit=120)
        k1h_task = self.binance.get_klines(sym, "1h", limit=100)
        macro_task = self.binance.get_macro_klines_cached(sym)
        ob_task = self.binance.get_orderbook_snapshot(sym, limit=500)

        k3m, k5m, k15m, k1h, (k4h, _), ob_raw = await asyncio.gather(
            k3m_task, k5m_task, k15m_task, k1h_task, macro_task, ob_task
        )

        # Seed initial Top-10 order book into stream manager ONLY when building for the active symbol
        if sym == self.active_symbol and (self.scalp_stream.symbol != sym or not self.scalp_stream.bids_10):
            self.scalp_stream.best_bid = ob_raw["best_bid"]
            self.scalp_stream.best_ask = ob_raw["best_ask"]
            self.scalp_stream.bids_10 = (ob_raw.get("bids") or [])[:10]
            self.scalp_stream.asks_10 = (ob_raw.get("asks") or [])[:10]

        use_stream_ob = (self.scalp_stream.symbol == sym and self.scalp_stream.is_running and bool(self.scalp_stream.bids_10))
        ob_metrics = evaluate_orderbook_and_spread(
            best_bid=(self.scalp_stream.best_bid if use_stream_ob else 0.0) or ob_raw["best_bid"],
            best_ask=(self.scalp_stream.best_ask if use_stream_ob else 0.0) or ob_raw["best_ask"],
            bids=(self.scalp_stream.bids_10 if use_stream_ob else None) or (ob_raw.get("bids") or [])[:10],
            asks=(self.scalp_stream.asks_10 if use_stream_ob else None) or (ob_raw.get("asks") or [])[:10],
        )
        ob_metrics["significant_bid_walls"] = ob_raw.get("significant_bid_walls", [])
        ob_metrics["significant_ask_walls"] = ob_raw.get("significant_ask_walls", [])

        if use_stream_ob:
            live_sc_mc = self.scalp_stream.get_live_microstructure()
            ob_metrics["wall_event"] = live_sc_mc.get("wall_event", "NONE")
            ob_metrics["whale_tape_bias"] = live_sc_mc.get("whale_tape_bias", "BALANCED")
            ob_metrics["whale_net_flow_60s_usd"] = live_sc_mc.get("whale_net_flow_60s_usd", 0.0)

        current_price = float(k3m[-1]["close"] if k3m else (ob_metrics["best_bid"] or 0.0))
        radar_st = dict(self.radar.market_state.get(sym, {}))
        mex_scalp = self.multi_ex.get_symbol_consensus(sym, radar_st)
        fund_iv_sc = max(1, int(radar_st.get("funding_interval_hours", self.binance.get_symbol_funding_interval(sym) or 8) or 8))
        fund_8h_sc = float(radar_st.get("funding_rate_pct", 0.0) or 0.0) * (8.0 / float(fund_iv_sc))

        def _compute_scalp_pkg() -> Dict[str, Any]:
            tf_3m_loc = analyze_scalp_timeframe(k3m, "3m")
            tf_5m_loc = analyze_scalp_timeframe(k5m, "5m")
            cvd_s3_loc, cvd_m3_loc = compute_cvd_from_klines(k3m)
            cvd_s5_loc, cvd_m5_loc = compute_cvd_from_klines(k5m)
            guard_loc = analyze_silent_scalp_guardrails(k15m, k1h, k4h, current_price)
            verdict_3m_loc = generate_scalp_verdict(
                symbol=sym,
                tf_3m=tf_3m_loc,
                tf_5m=tf_5m_loc,
                cvd_meta=cvd_m3_loc,
                guardrails=guard_loc,
                ob_metrics=ob_metrics,
                tick_size=float(meta.get("tickSize", 0.01)),
                funding_rate_pct=fund_8h_sc,
                primary_tf="3m",
            )
            verdict_5m_loc = generate_scalp_verdict(
                symbol=sym,
                tf_3m=tf_3m_loc,
                tf_5m=tf_5m_loc,
                cvd_meta=cvd_m5_loc,
                guardrails=guard_loc,
                ob_metrics=ob_metrics,
                tick_size=float(meta.get("tickSize", 0.01)),
                funding_rate_pct=fund_8h_sc,
                primary_tf="5m",
            )
            return {
                "tf_3m": tf_3m_loc,
                "tf_5m": tf_5m_loc,
                "cvd_3m_series": cvd_s3_loc,
                "cvd_3m_meta": cvd_m3_loc,
                "cvd_5m_series": cvd_s5_loc,
                "cvd_5m_meta": cvd_m5_loc,
                "guardrails": guard_loc,
                "verdict_3m": verdict_3m_loc,
                "verdict_5m": verdict_5m_loc,
            }

        sc_pkg = await asyncio.to_thread(_compute_scalp_pkg)
        tf_3m = sc_pkg["tf_3m"]
        tf_5m = sc_pkg["tf_5m"]
        cvd_series = sc_pkg["cvd_3m_series"]
        cvd_meta = sc_pkg["cvd_3m_meta"]
        guardrails = sc_pkg["guardrails"]
        verdict = sc_pkg["verdict_3m"]
        verdict_5m = sc_pkg["verdict_5m"]
        if sym == self.active_symbol and (
            not self.scalp_stream.is_running
            or self.scalp_stream.symbol != sym
            or self.scalp_stream.current_bar_open_sec == 0
        ):
            self.scalp_stream.seed_cvd_baseline(cvd_series, symbol=sym)

        scalp_snap = {
            "symbol": sym,
            "timestamp_ms": int(time.time() * 1000),
            "meta": meta,
            "tf_3m": tf_3m,
            "tf_5m": tf_5m,
            "cvd": {
                "series": cvd_series,
                "meta": cvd_meta,
            },
            "cvd_5m": {
                "series": sc_pkg["cvd_5m_series"],
                "meta": sc_pkg["cvd_5m_meta"],
            },
            "guardrails": guardrails,  # Silent 15m/1H/4H badges & nearest zones ONLY
            "orderbook": ob_metrics,
            "multi_exchange": mex_scalp,
            "verdict": verdict,
            "verdict_3m": verdict,
            "verdict_5m": verdict_5m,
        }
        if sym == self.active_symbol:
            self._active_scalp_snapshot = scalp_snap
        return scalp_snap

    async def _on_scalp_stream_event(self, event_type: str, data: Dict[str, Any]) -> None:
        if not self.is_scalp_tab_active() or data.get("symbol") != self.active_symbol:
            return
        await self._broadcast_to_tab("scalp", {"type": event_type, "data": data})
        if event_type == "scalp_kline" and data.get("candle", {}).get("is_closed"):
            asyncio.create_task(self._refresh_and_push_scalp())

    async def _refresh_and_push_scalp(self) -> None:
        try:
            if self.is_scalp_tab_active():
                ep = self._switch_epoch
                sym = self.active_symbol
                s_snap = await self.build_scalp_snapshot(sym)
                if ep == self._switch_epoch and sym == self.active_symbol and self.is_scalp_tab_active():
                    await self._broadcast_to_tab("scalp", {"type": "scalp_snapshot", "data": s_snap})
        except Exception as exc:
            logger.debug("Scalp refresh failed: %s", exc)

    async def switch_active_symbol(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.upper()
        meta_map = await self.binance.get_exchange_info()
        if sym not in meta_map:
            raise ValueError(f"Unsupported or non-trading USDT perpetual symbol: {sym}")
        self._switch_epoch += 1
        ep = self._switch_epoch
        self.active_symbol = sym
        await self.exec_stream.switch_symbol(sym)
        snap = await self.build_symbol_snapshot(sym)
        if ep == self._switch_epoch and sym == self.active_symbol:
            await self._broadcast({"type": "snapshot", "data": snap})
            if self.is_scalp_tab_active():
                await self.scalp_stream.activate(sym)
                s_snap = await self.build_scalp_snapshot(sym)
                if ep == self._switch_epoch and sym == self.active_symbol:
                    await self._broadcast_to_tab("scalp", {"type": "scalp_snapshot", "data": s_snap})
        return snap

    async def _on_exec_stream_event(self, event_type: str, data: Dict[str, Any]) -> None:
        if data.get("symbol") != self.active_symbol:
            return
        if event_type == "kline":
            interval = data["interval"]
            candle = data["candle"]
            # Update cached candle array & trigger full structure recompute when a bar closes
            snap = self._active_snapshot
            if snap and snap.get("symbol") == self.active_symbol:
                tf_key = "tf_15m" if interval == "15m" else "tf_1h"
                candles = snap.get(tf_key, {}).get("candles", [])
                if candles:
                    if candles[-1]["time"] == candle["time"]:
                        candles[-1] = candle
                    elif candle["time"] > candles[-1]["time"]:
                        candles.append(candle)
                snap["ticker"]["last_price"] = candle["close"]
                ci = snap.get("coin_intel")
                if isinstance(ci, dict):
                    live_px_tick = float(candle["close"])
                    if float(ci.get("open_interest_coins", 0.0) or 0.0) > 0:
                        live_oi_tick = round(float(ci["open_interest_coins"]) * live_px_tick, 2)
                        ci["open_interest_usdt"] = live_oi_tick
                        if isinstance(snap.get("derivatives"), dict):
                            snap["derivatives"]["open_interest_usdt"] = live_oi_tick
                    c90 = ci.get("cycle_90d")
                    if isinstance(c90, dict) and c90.get("high_90d", 0) > c90.get("low_90d", 0):
                        lo90 = float(c90["low_90d"])
                        hi90 = float(c90["high_90d"])
                        c90["cycle_pos_90d_pct"] = round(max(0.0, min(100.0, (live_px_tick - lo90) / (hi90 - lo90) * 100.0)), 1)
                        c90["gain_from_90d_low_pct"] = round((live_px_tick - lo90) / max(lo90, 1e-12) * 100.0, 2)
                        c90["drawdown_from_90d_high_pct"] = round((live_px_tick - hi90) / max(hi90, 1e-12) * 100.0, 2)
            await self._broadcast({"type": "kline_tick", "data": data})
            if candle.get("is_closed"):
                asyncio.create_task(self._refresh_and_push_active())

        elif event_type == "mark_price":
            snap = self._active_snapshot
            traps_payload = None
            live_oi_usdt = None
            live_apr_pct = None
            if snap and snap.get("symbol") == self.active_symbol:
                snap["ticker"]["mark_price"] = data["mark_price"]
                snap["ticker"]["index_price"] = data["index_price"]
                snap["ticker"]["basis_pct"] = round(data["basis_pct"], 4)
                snap["ticker"]["funding_rate_pct"] = round(data["funding_rate_pct"], 4)
                snap["ticker"]["next_funding_ms"] = data["next_funding_ms"]
                snap["ticker"]["funding_interval_hours"] = data["funding_interval_hours"]
                hrs = max(1, int(data.get("funding_interval_hours", 8) or 8))
                live_apr_pct = round(float(data["funding_rate_pct"]) * (24.0 / hrs) * 365.0, 2)
                snap["ticker"]["funding_apr_pct"] = live_apr_pct
                ci = snap.get("coin_intel")
                if isinstance(ci, dict):
                    ci["funding_rate_pct"] = round(float(data["funding_rate_pct"]), 4)
                    ci["funding_apr_pct"] = live_apr_pct
                    if float(ci.get("open_interest_coins", 0.0) or 0.0) > 0:
                        live_oi_usdt = round(float(ci["open_interest_coins"]) * float(data["mark_price"]), 2)
                        ci["open_interest_usdt"] = live_oi_usdt
                        if isinstance(snap.get("derivatives"), dict):
                            snap["derivatives"]["open_interest_usdt"] = live_oi_usdt
                f_iv_h = int(snap.get("ticker", {}).get("funding_interval_hours", 8) or 8)
                k15_cached = snap.get("tf_15m", {}).get("candles", [])
                if len(k15_cached) >= 5 and float(k15_cached[-5].get("open", 0.0) or 0.0) > 0:
                    rolling_1h_chg = ((float(data["mark_price"]) - float(k15_cached[-5]["open"])) / float(k15_cached[-5]["open"])) * 100.0
                else:
                    rolling_1h_chg = float(snap.get("ticker", {}).get("price_change_1h_pct", snap.get("tf_1h", {}).get("summary", {}).get("bar_change_pct", 0.0)) or 0.0)
                traps_payload = evaluate_derivatives_traps(
                    mark_price=data["mark_price"],
                    index_price=data["index_price"],
                    funding_rate_pct=data["funding_rate_pct"],
                    next_funding_ms=data["next_funding_ms"],
                    oi_delta_1h_pct=float(snap.get("derivatives", {}).get("oi_delta_1h_pct", 0.0)),
                    price_change_1h_pct=rolling_1h_chg,
                    stretch_4h_ma25_pct=float(snap.get("macro", {}).get("stretch_4h_ma25_pct", 0.0)),
                    stretch_4h_ma99_pct=float(snap.get("macro", {}).get("stretch_4h_ma99_pct", 0.0)),
                    funding_interval_hours=f_iv_h,
                )
                snap["traps"] = traps_payload
            await self._broadcast(
                {
                    "type": "mark_tick",
                    "data": {
                        **data,
                        "basis_pct": float(traps_payload.get("basis_pct", 0.0)) if isinstance(traps_payload, dict) else None,
                        "funding_interval_hours": int(snap.get("ticker", {}).get("funding_interval_hours", 8) or 8) if snap else 8,
                        "live_oi_usdt": live_oi_usdt,
                        "funding_apr_pct": live_apr_pct,
                        "traps": traps_payload,
                    },
                }
            )

    async def _refresh_and_push_active(self) -> None:
        try:
            ep = self._switch_epoch
            sym = self.active_symbol
            snap = await self.build_symbol_snapshot(sym)
            if ep == self._switch_epoch and sym == self.active_symbol:
                await self._broadcast({"type": "snapshot", "data": snap})
        except Exception as exc:
            logger.debug("Active refresh failed: %s", exc)

    async def _active_periodic_refresh(self) -> None:
        """Refresh active symbol structure, OI, 4H/1D silent zones, and active Tab 2 scalp state every 25s."""
        while not self._stop_evt.is_set():
            await asyncio.sleep(25.0)
            if self.ws_clients:
                await self._refresh_and_push_active()
                if self.is_scalp_tab_active():
                    await self._refresh_and_push_scalp()

    async def _on_movers_event(self, message: Dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == "radar_alert":
            await self._broadcast(message)
        elif mtype == "movers_update":
            await self._broadcast_to_tab("movers", message)
            tot = message.get("data", {}).get("summary", {}).get("total_movers", 0)
            await self._broadcast({"type": "nav_counts", "data": {"movers_count": tot}})
        elif mtype == "majors_update":
            await self._broadcast_to_tab("majors", message)
            mtot = message.get("data", {}).get("summary", {}).get("total_movers", 0)
            await self._broadcast({"type": "nav_counts", "data": {"majors_count": mtot}})
        else:
            await self._broadcast(message)

    async def _radar_broadcast_loop(self) -> None:
        while not self._stop_evt.is_set():
            await asyncio.sleep(3.5)
            if self.ws_clients:
                active_tabs = set(self.ws_client_tabs.values())
                await self._broadcast({"type": "radar_update", "data": self.radar.get_drawer_snapshot()})
                pure_mov_snap = self.movers.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)
                maj_snap = self.movers.get_majors_session_snapshot()
                mv_cnt = pure_mov_snap.get("summary", {}).get("total_movers", 0)
                maj_cnt = maj_snap.get("summary", {}).get("total_movers", 0)
                if "squeezes" in active_tabs:
                    sq_snap = self.radar.get_squeeze_page_snapshot()
                    sq_cnt = sq_snap.get("summary", {}).get("total_squeezes", 0)
                    await self._broadcast_to_tab("squeezes", {"type": "squeezes_update", "data": sq_snap})
                else:
                    sq_cnt = sum(
                        1
                        for st in self.radar.market_state.values()
                        if st.get("squeeze_intel", {}).get("phase", "NEUTRAL") != "NEUTRAL"
                        and float(st.get("quote_volume_24h", 0.0) or 0.0) >= max(5_000_000.0, self.radar.min_volume_usdt * 0.25)
                    )
                await self._broadcast(
                    {
                        "type": "nav_counts",
                        "data": {"squeezes_count": sq_cnt, "movers_count": mv_cnt, "majors_count": maj_cnt},
                    }
                )
                if "movers" in active_tabs:
                    await self._broadcast_to_tab("movers", {"type": "movers_update", "data": pure_mov_snap})
                if "majors" in active_tabs:
                    await self._broadcast_to_tab("majors", {"type": "majors_update", "data": maj_snap})
                if (self.autobot.is_running or self.autobot.open_trades) and "autobot" in active_tabs:
                    await self._broadcast_to_tab("autobot", {"type": "autobot_update", "data": self.autobot.get_status_payload()})

    async def _broadcast_radar_alert(self, alert: Dict[str, Any]) -> None:
        await self._broadcast({"type": "radar_alert", "data": alert})

    async def _send_ws_safe(self, ws: web.WebSocketResponse, raw: str) -> None:
        try:
            await asyncio.wait_for(ws.send_str(raw), timeout=2.5)
        except Exception:
            self.ws_clients.discard(ws)
            self.ws_client_tabs.pop(ws, None)

    async def _broadcast_to_tab(self, tab_name: str, message: Dict[str, Any]) -> None:
        targets = [ws for ws, t in list(self.ws_client_tabs.items()) if t == tab_name]
        if not targets:
            return
        raw = json.dumps(message)
        await asyncio.gather(*(self._send_ws_safe(ws, raw) for ws in targets), return_exceptions=True)

    async def _broadcast(self, message: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        raw = json.dumps(message)
        await asyncio.gather(*(self._send_ws_safe(ws, raw) for ws in list(self.ws_clients)), return_exceptions=True)


def create_app() -> web.Application:
    app = web.Application()
    hub = PerpPulseHub()
    app["hub"] = hub
    app.on_startup.append(hub.startup)
    app.on_cleanup.append(hub.cleanup)

    async def handle_index(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(config.FRONTEND_DIR / "index.html")

    async def handle_manifest(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(
            config.FRONTEND_DIR / "manifest.webmanifest",
            headers={"Content-Type": "application/manifest+json", "Cache-Control": "no-cache"},
        )

    async def handle_sw(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(
            config.FRONTEND_DIR / "sw.js",
            headers={
                "Content-Type": "application/javascript",
                "Service-Worker-Allowed": "/",
                "Cache-Control": "no-cache",
            },
        )

    async def handle_squeezes_page(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(config.FRONTEND_DIR / "squeezes.html")

    async def handle_squeezes_api(request: web.Request) -> web.Response:
        mv = request.query.get("min_vol")
        min_vol = float(mv) if mv not in (None, "") else 0.0
        return web.json_response(hub.radar.get_squeeze_page_snapshot(min_vol_override=min_vol))

    async def handle_movers_page(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(config.FRONTEND_DIR / "movers.html")

    async def handle_movers_api(request: web.Request) -> web.Response:
        raw_mv = request.query.get("min_vol")
        raw_pure = str(request.query.get("pure", "1")).strip().lower()
        pure_only = raw_pure not in ("0", "false", "no")
        mv = float(raw_mv) if raw_mv not in (None, "") else (2_000_000.0 if pure_only else 0.0)
        return web.json_response(hub.movers.get_session_snapshot(min_vol_usdt=mv, pure_only=pure_only))

    async def handle_movers_scan(request: web.Request) -> web.Response:
        raw_mv = request.query.get("min_vol")
        raw_pure = str(request.query.get("pure", "1")).strip().lower()
        pure_only = raw_pure not in ("0", "false", "no")
        mv = float(raw_mv) if raw_mv not in (None, "") else (2_000_000.0 if pure_only else 0.0)
        await hub.movers.refresh_top_candidates_once(max_fetch=28)
        return web.json_response(hub.movers.get_session_snapshot(min_vol_usdt=mv, pure_only=pure_only))

    async def handle_majors_api(request: web.Request) -> web.Response:
        mv = float(request.query.get("min_vol", "30000000") or 30_000_000.0)
        return web.json_response(hub.movers.get_majors_session_snapshot(min_vol_usdt=mv))

    async def handle_majors_scan(request: web.Request) -> web.Response:
        mv = float(request.query.get("min_vol", "30000000") or 30_000_000.0)
        await hub.movers.refresh_top_candidates_once(max_fetch=24)
        return web.json_response(hub.movers.get_majors_session_snapshot(min_vol_usdt=mv))

    async def handle_spot_page(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(config.FRONTEND_DIR / "spot.html")

    async def handle_spot_overview(request: web.Request) -> web.Response:
        mv = float(request.query.get("min_vol", "5000000") or 5_000_000.0)
        try:
            data = await hub.spot.get_spot_market_overview(min_vol_usdt=mv)
            return web.json_response(data)
        except Exception as exc:
            logger.exception("Spot overview error")
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_spot_snapshot(request: web.Request) -> web.Response:
        sym = str(request.query.get("symbol", "BTCUSDT")).upper()
        try:
            snap = await hub.spot.build_spot_symbol_snapshot(sym)
            return web.json_response(snap)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Spot snapshot error for %s", sym)
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_spot_calc(request: web.Request) -> web.Response:
        body = await request.json()
        sym = str(body.get("symbol", "BTCUSDT")).upper()
        meta = hub.spot.spot_meta.get(sym, {})
        res = calculate_spot_allocation(
            portfolio_usdt=float(body.get("portfolio_usdt", 1000.0)),
            allocation_pct=float(body.get("allocation_pct", 15.0)),
            entry_price=float(body.get("entry_price", 0.0)),
            stop_loss=float(body.get("stop_loss", 0.0)),
            tp1=float(body.get("tp1", 0.0)),
            tp2=float(body.get("tp2", 0.0)),
            bnb_discount=bool(body.get("bnb_discount", True)),
            step_size=float(body.get("step_size", meta.get("stepSize", 0.0001))),
        )
        return web.json_response(res)

    async def handle_spot_paper_buy(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            res = await hub.spot.buy_spot_paper(
                symbol=str(body.get("symbol", "")),
                usdt_amount=float(body.get("usdt_amount", 100.0)),
                bnb_discount=bool(body.get("bnb_discount", True)),
                tp1=float(body.get("tp1", 0.0) or 0.0),
                tp2=float(body.get("tp2", 0.0) or 0.0),
                stop_loss=float(body.get("stop_loss", 0.0) or 0.0),
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_spot_paper_sell(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            res = await hub.spot.sell_spot_paper(
                symbol=str(body.get("symbol", "")),
                sell_pct=float(body.get("sell_pct", 100.0)),
                bnb_discount=bool(body.get("bnb_discount", True)),
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_spot_paper_reset(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        res = await hub.spot.reset_spot_paper(float(body.get("starting_cash", 1000.0) or 1000.0))
        return web.json_response(res)

    async def handle_health(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "active_symbol": hub.active_symbol,
                "used_weight_1m": hub.binance.used_weight_1m,
                "ai_enabled": bool(config.GEMINI_API_KEY),
                "radar": {
                    "whitelisted_usdt_perps": len(hub.radar.valid_symbols),
                    "tracked_market_symbols": len(hub.radar.market_state),
                    "active_roster_count": len(hub.radar.active_roster),
                    "subscribed_15m_count": len(hub.radar.subscribed_15m),
                    "movers_5m_buffers_count": len(hub.movers.kline_5m_buffers),
                    "movers_oi_rings_count": len(hub.movers.oi_rings),
                    "frame_counts": hub.radar.frame_counts,
                    "tier1_url": hub.radar.tier1_connected_url,
                    "tier2_url": hub.radar.tier2_connected_url,
                },
                "scalp": {
                    "is_running": hub.scalp_stream.is_running,
                    "symbol": hub.scalp_stream.symbol,
                    "active_scalp_clients": sum(1 for t in hub.ws_client_tabs.values() if t == "scalp"),
                    "market_url": hub.scalp_stream.market_url,
                    "public_url": hub.scalp_stream.public_url,
                    "frame_counts": hub.scalp_stream.frame_counts,
                },
                "predictions": hub.predictor.get_dashboard_payload()["stats"],
                "ml_model": {
                    "model_version": hub.learner.model_version,
                    "total_samples": len(hub.learner.samples_by_id),
                    "promoted_linear": hub.learner.promoted_linear,
                    "quarantined_symbols_count": len(hub.learner.quarantined_symbols),
                },
            }
        )

    async def handle_symbols(request: web.Request) -> web.Response:
        meta = await hub.binance.get_exchange_info()
        symbols_sorted = sorted(meta.values(), key=lambda x: x["symbol"])
        return web.json_response(
            {
                "pinned": hub.radar.pinned_symbols,
                "symbols": symbols_sorted,
            }
        )

    async def handle_snapshot(request: web.Request) -> web.Response:
        sym = request.query.get("symbol", hub.active_symbol).upper()
        switch = request.query.get("switch", "true").lower() != "false"
        try:
            if switch:
                snap = await hub.switch_active_symbol(sym)
            else:
                snap = await hub.build_symbol_snapshot(sym)
            return web.json_response(snap)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Snapshot error for %s", sym)
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_radar(request: web.Request) -> web.Response:
        return web.json_response(hub.radar.get_drawer_snapshot())

    async def handle_pin(request: web.Request) -> web.Response:
        body = await request.json()
        sym = str(body.get("symbol", "")).upper()
        if not sym:
            return web.json_response({"error": "Missing symbol"}, status=400)
        pinned_arg = body.get("pinned")
        now_pinned = hub.radar.set_pinned(sym, pinned=pinned_arg)
        return web.json_response(
            {
                "symbol": sym,
                "pinned": now_pinned,
                "pinned_symbols": hub.radar.pinned_symbols,
                "radar": hub.radar.get_drawer_snapshot(),
            }
        )

    async def handle_radar_settings(request: web.Request) -> web.Response:
        body = await request.json()
        if "min_volume_usdt" in body:
            hub.radar.set_min_volume(float(body["min_volume_usdt"]))
        return web.json_response(hub.radar.get_drawer_snapshot())

    async def handle_risk_calc(request: web.Request) -> web.Response:
        body = await request.json()
        sym = str(body.get("symbol", hub.active_symbol)).upper()
        meta = hub.binance.symbols_meta.get(sym, {})
        snap = hub._active_snapshot if hub._active_snapshot.get("symbol") == sym else {}
        tf_req = str(body.get("timeframe", "15m")).lower()
        tf_key_rc = "tf_1h" if tf_req in ("1h", "tf1h") else "tf_15m"
        res = calculate_position_size(
            account_balance=float(body.get("account_balance", 1000.0)),
            risk_pct=float(body.get("risk_pct", config.DEFAULT_RISK_PCT)),
            entry_price=float(body.get("entry_price", 0.0)),
            stop_loss=float(body.get("stop_loss", 0.0)),
            step_size=float(body.get("step_size", meta.get("stepSize", 0.001))),
            atr_15m_pct=float(body.get("atr_pct", snap.get(tf_key_rc, {}).get("summary", {}).get("atr_pct", 1.0))),
            funding_rate_pct=float(snap.get("ticker", {}).get("funding_rate_pct", 0.01)),
            funding_interval_hours=int(snap.get("ticker", {}).get("funding_interval_hours", 8)),
            trap_codes=snap.get("traps", {}).get("flag_codes", []),
            leverage_override=body.get("leverage"),
            min_qty=float(body.get("min_qty", meta.get("minQty", 0.0)) or 0.0),
            min_notional=float(body.get("min_notional", meta.get("minNotional", 0.0)) or 0.0),
        )
        return web.json_response(res)

    async def handle_ai_synthesis(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        sym = str(body.get("symbol", hub.active_symbol)).upper()
        snap = hub._active_snapshot if hub._active_snapshot.get("symbol") == sym else await hub.build_symbol_snapshot(sym, force_macro=False)
        compact_payload = {
            "symbol": snap["symbol"],
            "ticker": snap["ticker"],
            "derivatives": snap["derivatives"],
            "traps": snap["traps"],
            "macro": snap["macro"],
            "tf_15m_summary": snap["tf_15m"]["summary"],
            "tf_15m_structure": {
                "sweeps": snap["tf_15m"]["structure"]["sweeps"][-3:],
                "bos_choch": snap["tf_15m"]["structure"]["bos_choch"][-3:],
                "fvgs": snap["tf_15m"]["structure"]["fvgs"][-3:],
                "rsi_divergence": snap["tf_15m"]["structure"]["rsi_divergence"],
                "liquidity_map": snap["tf_15m"]["structure"].get("liquidity_map", {}),
            },
            "tf_1h_summary": snap["tf_1h"]["summary"],
            "verdict": snap["verdict"],
        }
        result = await generate_ai_tactical_synthesis(compact_payload)
        return web.json_response(result)

    async def handle_scalp_snapshot(request: web.Request) -> web.Response:
        sym = request.query.get("symbol", hub.active_symbol).upper()
        try:
            s_snap = await hub.build_scalp_snapshot(sym)
            return web.json_response(s_snap)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Scalp snapshot error for %s", sym)
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_scalp_calc(request: web.Request) -> web.Response:
        body = await request.json()
        sym = str(body.get("symbol", hub.active_symbol)).upper()
        meta = hub.binance.symbols_meta.get(sym, {})
        sc_snap = hub._active_scalp_snapshot if hub._active_scalp_snapshot.get("symbol") == sym else {}
        tf_sc = str(body.get("timeframe", "3m")).lower()
        tf_sc_key = "tf_5m" if tf_sc == "5m" else "tf_3m"
        res = calculate_fee_adjusted_scalp_size(
            account_balance=float(body.get("account_balance", 1000.0)),
            risk_pct=float(body.get("risk_pct", config.SCALP_DEFAULT_RISK_PCT)),
            entry_price=float(body.get("entry_price", 0.0)),
            stop_loss=float(body.get("stop_loss", 0.0)),
            take_profit=float(body.get("take_profit", 0.0)),
            entry_mode=str(body.get("entry_mode", "MAKER")),
            exit_mode=str(body.get("exit_mode", "TAKER")),
            bnb_discount=bool(body.get("bnb_discount", False)),
            step_size=float(body.get("step_size", meta.get("stepSize", 0.001))),
            atr_3m_pct=float(body.get("atr_pct", sc_snap.get(tf_sc_key, {}).get("summary", {}).get("atr_pct", 0.4)) or 0.4),
            spread_pct=float(body.get("spread_pct", sc_snap.get("orderbook", {}).get("spread_pct", 0.01)) or 0.01),
            min_qty=float(body.get("min_qty", meta.get("minQty", 0.0)) or 0.0),
            min_notional=float(body.get("min_notional", meta.get("minNotional", 0.0)) or 0.0),
        )
        return web.json_response(res)

    async def handle_predictions(request: web.Request) -> web.Response:
        return web.json_response(hub.predictor.get_dashboard_payload())

    async def handle_predictions_scan(request: web.Request) -> web.Response:
        payload = await hub.predictor.scan_market_once(max_symbols=24)
        return web.json_response(payload)

    async def handle_manual_track(request: web.Request) -> web.Response:
        body = await request.json()
        sig_id = str(body.get("signal_id", "")).strip()
        if not sig_id:
            return web.json_response({"error": "Missing signal_id"}, status=400)
        tracked = body.get("tracked")
        payload = hub.predictor.set_signal_tracked(sig_id, None if tracked is None else bool(tracked))
        await hub._broadcast({"type": "predictions_update", "data": payload})
        return web.json_response(payload)

    async def handle_manual_settings(request: web.Request) -> web.Response:
        body = await request.json()
        payload = hub.predictor.update_manual_settings(body)
        await hub._broadcast({"type": "predictions_update", "data": payload})
        return web.json_response(payload)

    async def handle_manual_test_alert(request: web.Request) -> web.Response:
        test_al = {
            "id": f"MA_TEST_{int(time.time() * 1000)}",
            "signal_id": "TEST",
            "symbol": hub.active_symbol,
            "side": "LONG",
            "timeframe": "15m",
            "title": f"🔔 PerpPulse Manual Alert Test ({hub.active_symbol})",
            "message": "Audio + Toast + Webhook alerts are active for your tracked manual trades!",
            "severity": "clear",
            "timestamp_ms": int(time.time() * 1000),
        }
        await hub._broadcast({"type": "manual_trade_alert", "data": test_al})
        await hub.predictor._send_external_webhook_alert(test_al)
        return web.json_response({"ok": True, "alert": test_al})

    async def handle_ml_status(request: web.Request) -> web.Response:
        return web.json_response(hub.learner.get_status_payload())

    async def handle_ml_train(request: web.Request) -> web.Response:
        hub.predictor._save_persisted()
        hub.autobot._save_state()
        status = hub.learner.bootstrap_from_disk_files()
        status = hub.learner.train_and_validate()
        pred_payload = hub.predictor.get_dashboard_payload()
        bot_payload = hub.autobot.get_status_payload()
        await hub._broadcast({"type": "predictions_update", "data": pred_payload})
        await hub._broadcast({"type": "autobot_update", "data": bot_payload})
        return web.json_response(
            {
                "ml_model": status,
                "predictions": pred_payload,
                "autobot": bot_payload,
            }
        )

    async def handle_autobot_status(request: web.Request) -> web.Response:
        return web.json_response(hub.autobot.get_status_payload())

    async def handle_autobot_toggle(request: web.Request) -> web.Response:
        body = await request.json()
        try:
            res = await hub.autobot.set_running(
                enabled=bool(body.get("enabled", False)),
                mode=body.get("mode"),
            )
            return web.json_response(res)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_autobot_settings(request: web.Request) -> web.Response:
        body = await request.json()
        return web.json_response(hub.autobot.update_settings(body))

    async def handle_autobot_kill(request: web.Request) -> web.Response:
        res = await hub.autobot.panic_flatten()
        return web.json_response(res)

    async def handle_autobot_reset_paper(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        bal = body.get("starting_balance")
        res = hub.autobot.reset_paper_wallet(float(bal) if bal else None)
        await hub._broadcast({"type": "autobot_update", "data": res})
        return web.json_response(res)

    async def handle_autobot_close_slot(request: web.Request) -> web.Response:
        body = await request.json()
        sym = str(body.get("symbol", "")).upper()
        if not sym:
            return web.json_response({"error": "Missing symbol"}, status=400)
        res = await hub.autobot.close_single_slot(sym)
        return web.json_response(res)

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        hub.ws_clients.add(ws)
        hub.ws_client_tabs[ws] = "swing"
        try:
            # Push initial radar, squeezes, movers, majors, predictions, autobot, and active symbol snapshot immediately
            await ws.send_json({"type": "radar_update", "data": hub.radar.get_drawer_snapshot()})
            await ws.send_json({"type": "squeezes_update", "data": hub.radar.get_squeeze_page_snapshot()})
            await ws.send_json({"type": "movers_update", "data": hub.movers.get_session_snapshot(min_vol_usdt=2_000_000.0, pure_only=True)})
            await ws.send_json({"type": "majors_update", "data": hub.movers.get_majors_session_snapshot()})
            await ws.send_json({"type": "predictions_update", "data": hub.predictor.get_dashboard_payload()})
            await ws.send_json({"type": "autobot_update", "data": hub.autobot.get_status_payload()})
            if hub._active_snapshot:
                await ws.send_json({"type": "snapshot", "data": hub._active_snapshot})
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except Exception:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    action = payload.get("action")
                    if action == "switch_symbol" and payload.get("symbol"):
                        try:
                            await hub.switch_active_symbol(str(payload["symbol"]))
                        except Exception as exc:
                            await ws.send_json({"type": "error", "error": str(exc)})
                    elif action == "set_active_tab":
                        tab = str(payload.get("tab", "swing")).lower()
                        hub.ws_client_tabs[ws] = (
                            tab if tab in ("swing", "scalp", "predictions", "majors", "movers", "squeezes", "autobot") else "swing"
                        )
                        await hub.sync_scalp_stream_state()
                        await ws.send_json(
                            {
                                "type": "scalp_stream_status",
                                "data": {
                                    "tab": hub.ws_client_tabs[ws],
                                    "is_running": hub.scalp_stream.is_running,
                                    "symbol": hub.active_symbol,
                                },
                            }
                        )
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            hub.ws_clients.discard(ws)
            hub.ws_client_tabs.pop(ws, None)
            await hub.sync_scalp_stream_state()
        return ws

    async def handle_multi_exchange(request: web.Request) -> web.Response:
        sym = str(request.query.get("symbol", "")).strip().upper()
        health = hub.multi_ex.get_health_summary()
        if sym:
            return web.json_response({**health, "symbol": sym, "consensus": hub.multi_ex.get_symbol_consensus(sym)})
        return web.json_response(health)

    app.router.add_get("/", handle_index)
    app.router.add_get("/api/multi-exchange", handle_multi_exchange)
    app.router.add_get("/manifest.webmanifest", handle_manifest)
    app.router.add_get("/sw.js", handle_sw)
    app.router.add_get("/squeezes", handle_squeezes_page)
    app.router.add_get("/api/squeezes", handle_squeezes_api)
    app.router.add_get("/movers", handle_movers_page)
    app.router.add_get("/api/movers", handle_movers_api)
    app.router.add_post("/api/movers/scan", handle_movers_scan)
    app.router.add_get("/api/majors", handle_majors_api)
    app.router.add_post("/api/majors/scan", handle_majors_scan)
    app.router.add_get("/spot", handle_spot_page)
    app.router.add_get("/api/spot/overview", handle_spot_overview)
    app.router.add_get("/api/spot/snapshot", handle_spot_snapshot)
    app.router.add_post("/api/spot/calc", handle_spot_calc)
    app.router.add_post("/api/spot/paper/buy", handle_spot_paper_buy)
    app.router.add_post("/api/spot/paper/sell", handle_spot_paper_sell)
    app.router.add_post("/api/spot/paper/reset", handle_spot_paper_reset)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/symbols", handle_symbols)
    app.router.add_get("/api/snapshot", handle_snapshot)
    app.router.add_get("/api/scalp/snapshot", handle_scalp_snapshot)
    app.router.add_post("/api/scalp/calc", handle_scalp_calc)
    app.router.add_get("/api/predictions", handle_predictions)
    app.router.add_post("/api/predictions/scan", handle_predictions_scan)
    app.router.add_post("/api/manual/track", handle_manual_track)
    app.router.add_post("/api/manual/settings", handle_manual_settings)
    app.router.add_post("/api/manual/test-alert", handle_manual_test_alert)
    app.router.add_get("/api/ml/status", handle_ml_status)
    app.router.add_post("/api/ml/train", handle_ml_train)
    app.router.add_get("/api/autobot", handle_autobot_status)
    app.router.add_post("/api/autobot/toggle", handle_autobot_toggle)
    app.router.add_post("/api/autobot/settings", handle_autobot_settings)
    app.router.add_post("/api/autobot/kill", handle_autobot_kill)
    app.router.add_post("/api/autobot/close-slot", handle_autobot_close_slot)
    app.router.add_post("/api/autobot/reset-paper", handle_autobot_reset_paper)
    app.router.add_get("/api/radar", handle_radar)
    app.router.add_post("/api/watchlist/pin", handle_pin)
    app.router.add_post("/api/radar/settings", handle_radar_settings)
    app.router.add_post("/api/risk-calc", handle_risk_calc)
    app.router.add_post("/api/ai-synthesis", handle_ai_synthesis)
    app.router.add_get("/ws", handle_ws)
    app.router.add_static("/css", config.FRONTEND_DIR / "css")
    app.router.add_static("/js", config.FRONTEND_DIR / "js")
    if (config.FRONTEND_DIR / "icons").exists():
        app.router.add_static("/icons", config.FRONTEND_DIR / "icons")
    return app


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    app = create_app()
    logger.info("Starting PerpPulse 15M/1H Cockpit on http://%s:%d", config.HOST, config.PORT)
    web.run_app(app, host=config.HOST, port=config.PORT, print=None)


if __name__ == "__main__":
    main()
