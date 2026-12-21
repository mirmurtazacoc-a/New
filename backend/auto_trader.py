"""
Autonomous Multi-Slot ($10/Trade) GPU-Accelerated Scalp Bot Engine (backend/auto_trader.py)

Features:
1. Multi-Slot Isolated $10 Allocation: Runs up to N concurrent bot trades (default 5 slots x $10 = $50 pool),
   sizing EVERY individual trade strictly as an isolated $10 micro-slot on <=$6 MIN_NOTIONAL Binance Futures pairs.
2. RTX 4060 CUDA Tensor Whole-Market Scanner (RTX4060TensorScanner):
   Pre-filters all 516+ eligible USDT perps and scores 36-48 hot movers simultaneously on GPU in ~1-3ms.
3. 3-Stage Fast Profit-Taking Engine per $10 Slot:
   - +0.80R: Auto-moves Stop-Loss to Breakeven + Round-Trip Fees
   - +1.25R: Activates Dynamic Trailing Profit Lock (locks 60% of peak profit)
   - ~1.95R Target (or Trail touch): Takes profit & recycles the $10 slot into the next mover.
4. Dual Mode: Realistic Live Paper Simulation + Signed HMAC-SHA256 Binance Futures API + Kill Switch.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import aiohttp
from dotenv import load_dotenv

from backend import config
from backend.binance_client import BinanceFuturesClient
from backend.gpu_accelerator import RTX4060TensorScanner
from backend.market_radar import MarketRadar
from backend.online_learner import get_online_learner
from backend.signal_predictor import MarketSignalPredictor, walk_forward_backtest

logger = logging.getLogger("perppulse.autobot")

AUTOBOT_STATE_FILE = config.DATA_DIR / "auto_bot_state.json"


def format_step(value: float, step: float, precision: int, round_down: bool = True) -> str:
    """Format price or quantity strictly to Binance PRICE_FILTER / LOT_SIZE decimals."""
    if step > 0:
        units = math.floor((value + 1e-12) / step) if round_down else round(value / step)
        val = units * step
    else:
        val = value
    return f"{val:.{max(0, int(precision))}f}"


def size_micro_account_trade(
    equity_usdt: float,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    meta: Dict[str, Any],
    risk_pct: float = 2.0,
    max_leverage: int = 3,
    max_min_notional: float = 6.0,
    bnb_discount: bool = False,
) -> Dict[str, Any]:
    """
    Compute exact $10-slot position sizing enforcing Binance MIN_NOTIONAL & LOT_SIZE.
    """
    symbol = str(meta.get("symbol", ""))
    min_notional = float(meta.get("minNotional", 5.0) or 5.0)
    step_size = float(meta.get("stepSize", 0.001) or 0.001)
    min_qty = float(meta.get("minQty", step_size) or step_size)
    qty_prec = int(meta.get("quantityPrecision", 3))
    price_prec = int(meta.get("pricePrecision", 4))
    tick_size = float(meta.get("tickSize", 10 ** (-price_prec)) or 0.0001)

    allowed_min_notional = max(max_min_notional, equity_usdt * 0.60)
    if min_notional > allowed_min_notional:
        return {
            "eligible": False,
            "reason": f"Skipped {symbol}: Binance MIN_NOTIONAL ${min_notional:.0f} exceeds ${equity_usdt:.0f}-slot cap (${allowed_min_notional:.0f})",
        }

    if equity_usdt < 2.5 or entry_price <= 0 or stop_loss <= 0 or entry_price == stop_loss:
        return {"eligible": False, "reason": "Insufficient slot equity or invalid entry/stop prices."}

    side = "LONG" if entry_price > stop_loss else "SHORT"
    stop_dist = abs(entry_price - stop_loss)
    _mega_auto = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"}
    min_stop_pct_auto = 0.0044 if symbol.upper() in _mega_auto else 0.0080
    min_safe_stop = max(entry_price * min_stop_pct_auto, 20.0 * tick_size)
    if stop_dist < min_safe_stop:
        return {
            "eligible": False,
            "reason": f"Skipped {symbol}: Stop distance ({stop_dist / entry_price * 100:.2f}%) too tight vs fees & noise ({min_stop_pct_auto * 100:.2f}% floor).",
        }
    tp_dist = (take_profit - entry_price) if side == "LONG" else (entry_price - take_profit)
    if tp_dist <= 0:
        return {"eligible": False, "reason": "Take-profit must be in profit direction."}

    maker_pct = 0.018 if bnb_discount else 0.020
    taker_pct = 0.045 if bnb_discount else 0.050
    rt_stop_fee_pct = maker_pct + taker_pct
    fee_per_coin = entry_price * (rt_stop_fee_pct / 100.0)
    loss_per_coin = stop_dist + fee_per_coin

    target_risk_usd = equity_usdt * (max(0.25, min(risk_pct, 5.0)) / 100.0)
    lev = max(1, min(int(max_leverage), 5))
    max_notional = equity_usdt * lev * 0.88
    safe_min_notional = max(min_notional * 1.10, 5.50)

    if max_notional < safe_min_notional:
        return {
            "eligible": False,
            "reason": f"Max slot notional ${max_notional:.2f} ({lev}x) is below Binance ${safe_min_notional:.2f} floor.",
        }

    raw_qty = target_risk_usd / max(loss_per_coin, 1e-12)
    if raw_qty * entry_price > max_notional:
        raw_qty = max_notional / entry_price

    if raw_qty * entry_price < safe_min_notional:
        needed_qty = math.ceil((safe_min_notional / entry_price) / step_size) * step_size
        needed_risk = needed_qty * loss_per_coin
        max_tolerable_risk = equity_usdt * (max(risk_pct * 1.85, 3.8) / 100.0)
        if needed_qty * entry_price <= max_notional and needed_risk <= max_tolerable_risk:
            raw_qty = needed_qty
        else:
            return {
                "eligible": False,
                "reason": f"Meeting ${min_notional:.0f} min notional on {symbol} would risk ${needed_risk:.2f} (> ${max_tolerable_risk:.2f} cap).",
            }

    steps = math.floor((raw_qty + 1e-12) / step_size)
    qty = steps * step_size
    if qty < min_qty or qty * entry_price < min_notional * 1.02:
        qty = math.ceil(max(min_qty, (min_notional * 1.05) / entry_price) / step_size) * step_size
        max_tolerable_risk = equity_usdt * (max(risk_pct * 1.85, 3.8) / 100.0)
        if qty * entry_price > max_notional:
            return {"eligible": False, "reason": f"Lot rounding exceeded {lev}x notional cap on {symbol}."}
        if qty * loss_per_coin > max_tolerable_risk:
            return {"eligible": False, "reason": f"Lot rounding exceeded ${max_tolerable_risk:.2f} risk cap on {symbol}."}

    notional_usd = qty * entry_price
    margin_usd = notional_usd / float(lev)
    est_stop_loss_usd = qty * loss_per_coin
    est_tp_fee_per_coin = entry_price * ((maker_pct + taker_pct) / 100.0)
    est_net_tp_usd = qty * max(0.0, tp_dist - est_tp_fee_per_coin)
    net_rr = est_net_tp_usd / max(est_stop_loss_usd, 1e-9)

    if net_rr < 1.35:
        return {
            "eligible": False,
            "reason": f"Net R:R after fees ({net_rr:.2f}) is below 1.35 minimum.",
        }

    be_buffer_pct = (rt_stop_fee_pct + 0.04) / 100.0
    be_price = entry_price * (1.0 + be_buffer_pct) if side == "LONG" else entry_price * (1.0 - be_buffer_pct)

    return {
        "eligible": True,
        "symbol": symbol,
        "side": side,
        "qty": round(qty, qty_prec),
        "qty_str": format_step(qty, step_size, qty_prec, round_down=True),
        "entry_price": float(format_step(entry_price, tick_size, price_prec, round_down=(side == "LONG"))),
        "stop_loss": float(format_step(stop_loss, tick_size, price_prec, round_down=(side == "LONG"))),
        "take_profit": float(format_step(take_profit, tick_size, price_prec, round_down=(side != "LONG"))),
        "breakeven_price": float(format_step(be_price, tick_size, price_prec, round_down=(side != "LONG"))),
        "price_precision": price_prec,
        "qty_precision": qty_prec,
        "tick_size": tick_size,
        "step_size": step_size,
        "leverage": lev,
        "notional_usd": round(notional_usd, 2),
        "margin_usd": round(margin_usd, 2),
        "risk_usd": round(est_stop_loss_usd, 3),
        "target_profit_usd": round(est_net_tp_usd, 3),
        "net_rr": round(net_rr, 2),
        "maker_fee_pct": maker_pct,
        "taker_fee_pct": taker_pct,
    }


class BinanceSignedExecutor:
    """Signed HMAC-SHA256 execution bridge for Binance USD-M Futures (LIVE or Testnet)."""

    def __init__(self, session_getter: Callable[[], Awaitable[aiohttp.ClientSession]]) -> None:
        self._get_session = session_getter

    @staticmethod
    def get_credentials() -> Tuple[str, str, str]:
        load_dotenv(config.ROOT_DIR / ".env", override=True)
        key = os.getenv("BINANCE_API_KEY", "").strip()
        secret = os.getenv("BINANCE_API_SECRET", "").strip()
        testnet = os.getenv("BINANCE_TESTNET", "false").strip().lower() == "true"
        base = "https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com"
        return key, secret, base

    def has_keys(self) -> bool:
        k, s, _ = self.get_credentials()
        return bool(k and s)

    async def _signed_request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        key, secret, base = self.get_credentials()
        if not key or not secret:
            raise RuntimeError("BINANCE_API_KEY / BINANCE_API_SECRET missing in .env")

        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000)
        p["recvWindow"] = 5000
        query = urlencode(p)
        sig = hmac.new(secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{base}{path}?{query}&signature={sig}"
        headers = {"X-MBX-APIKEY": key}

        session = await self._get_session()
        async with session.request(method.upper(), url, headers=headers) as resp:
            txt = await resp.text()
            try:
                data = json.loads(txt) if txt else {}
            except Exception:
                data = {"raw": txt}
            if resp.status >= 400:
                code = data.get("code") if isinstance(data, dict) else None
                if code == -4046:
                    return {"code": -4046, "msg": "Already ISOLATED"}
                raise RuntimeError(f"Binance API {resp.status}: {data}")
            return data

    async def fetch_usdt_balance(self) -> float:
        rows = await self._signed_request("GET", "/fapi/v2/balance")
        if isinstance(rows, list):
            for r in rows:
                if r.get("asset") == "USDT":
                    return float(r.get("availableBalance", r.get("balance", 0.0)) or 0.0)
        return 0.0

    async def configure_isolated_leverage(self, symbol: str, leverage: int) -> None:
        await self._signed_request("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": "ISOLATED"})
        await self._signed_request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(leverage)})

    async def place_maker_limit_entry(
        self,
        symbol: str,
        side: str,
        price_str: str,
        qty_str: str,
        tick_size: float = 0.0,
        price_precision: int = 4,
        best_bid: float = 0.0,
        best_ask: float = 0.0,
    ) -> Dict[str, Any]:
        order_side = "BUY" if side == "LONG" else "SELL"
        try:
            return await self._signed_request(
                "POST",
                "/fapi/v1/order",
                {
                    "symbol": symbol,
                    "side": order_side,
                    "type": "LIMIT",
                    "timeInForce": "GTX",
                    "price": price_str,
                    "quantity": qty_str,
                },
            )
        except RuntimeError as exc:
            if "-5022" in str(exc):
                # v5.2: Re-quote 1 tick passive as GTX post-only first (never silently pay 2.5x Taker fee!)
                if tick_size > 0 and best_bid > 0 and best_ask > 0:
                    passive_px = (best_bid - tick_size) if side == "LONG" else (best_ask + tick_size)
                    passive_str = format_step(passive_px, tick_size, price_precision, round_down=(side == "LONG"))
                    return await self._signed_request(
                        "POST",
                        "/fapi/v1/order",
                        {
                            "symbol": symbol,
                            "side": order_side,
                            "type": "LIMIT",
                            "timeInForce": "GTX",
                            "price": passive_str,
                            "quantity": qty_str,
                        },
                    )
                raise
            raise

    async def place_protective_brackets(
        self,
        symbol: str,
        side: str,
        sl_price_str: str,
        tp_price_str: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        exit_side = "SELL" if side == "LONG" else "BUY"
        sl_order = await self._signed_request(
            "POST",
            "/fapi/v1/order",
            {
                "symbol": symbol,
                "side": exit_side,
                "type": "STOP_MARKET",
                "stopPrice": sl_price_str,
                "closePosition": "true",
                "workingType": "MARK_PRICE",
            },
        )
        tp_order = await self._signed_request(
            "POST",
            "/fapi/v1/order",
            {
                "symbol": symbol,
                "side": exit_side,
                "type": "TAKE_PROFIT_MARKET",
                "stopPrice": tp_price_str,
                "closePosition": "true",
                "workingType": "MARK_PRICE",
            },
        )
        return sl_order, tp_order

    async def move_stop_order(
        self,
        symbol: str,
        side: str,
        old_sl_order_id: Optional[int],
        new_sl_str: str,
    ) -> Dict[str, Any]:
        # Place replacement STOP_MARKET FIRST so live position is never left naked if placement fails
        exit_side = "SELL" if side == "LONG" else "BUY"
        new_ord = await self._signed_request(
            "POST",
            "/fapi/v1/order",
            {
                "symbol": symbol,
                "side": exit_side,
                "type": "STOP_MARKET",
                "stopPrice": new_sl_str,
                "closePosition": "true",
                "workingType": "MARK_PRICE",
            },
        )
        if old_sl_order_id:
            try:
                await self._signed_request("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": old_sl_order_id})
            except Exception:
                pass
        return new_ord

    async def query_order(self, symbol: str, order_id: int) -> Dict[str, Any]:
        return await self._signed_request("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id})

    async def query_position_amt(self, symbol: str) -> float:
        rows = await self._signed_request("GET", "/fapi/v2/positionRisk", {"symbol": symbol})
        if isinstance(rows, list):
            for r in rows:
                if r.get("symbol") == symbol:
                    return float(r.get("positionAmt", 0.0) or 0.0)
        return 0.0

    async def cancel_all_and_flatten(self, symbol: str) -> None:
        try:
            await self._signed_request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol})
        except Exception as exc:
            logger.warning("Cancel open orders warning (%s): %s", symbol, exc)
        amt = await self.query_position_amt(symbol)
        if abs(amt) > 0:
            close_side = "SELL" if amt > 0 else "BUY"
            await self._signed_request(
                "POST",
                "/fapi/v1/order",
                {
                    "symbol": symbol,
                    "side": close_side,
                    "type": "MARKET",
                    "quantity": str(abs(amt)),
                    "reduceOnly": "true",
                },
            )


class MicroAutoScalpBot:
    """
    Multi-Slot ($10 per trade) GPU-Accelerated Autonomous Scalp Bot.
    Scans all $5-eligible Binance Futures contracts on RTX 4060 CUDA tensors,
    opens up to max_concurrent_slots ($10 each) simultaneously, trails profit locks, and banks TP.
    """

    def __init__(
        self,
        client: BinanceFuturesClient,
        radar: MarketRadar,
        predictor: MarketSignalPredictor,
        on_bot_update: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        persist: bool = True,
    ) -> None:
        self.client = client
        self.radar = radar
        self.predictor = predictor
        self.on_bot_update = on_bot_update
        self.persist = persist
        self.executor = BinanceSignedExecutor(client.ensure_session)
        self.gpu_scanner = RTX4060TensorScanner()
        self.learner = get_online_learner()

        self.mode: str = "PAPER"
        self.is_running: bool = False

        # Multi-Slot ($10 per trade!) executing Walk-Forward Predicted Trades (A+ & A, TP1 50% bank -> TP2)
        self.settings: Dict[str, Any] = {
            "slot_size_usd": 10.0,         # $10.00 isolated allocation per trade!
            "max_concurrent_slots": 12,    # Up to 12 concurrent $10 Predicted Trades ($120 demo pool)
            "risk_pct": 1.8,               # ~$0.18 risk per $10 slot
            "max_leverage": 3,             # 3x Isolated (~$22-$26 notional per $10 slot)
            "min_grade": "A",              # Strictly A+ & A Walk-Forward setups (no Grade B noise!)
            "daily_loss_limit_usd": 6.00,  # Hard daily circuit breaker across 12 slots
            "max_min_notional": 6.0,       # Strictly <=$6 min-notional pairs
            "max_spread_pct": 0.045,       # Liquid top-of-book spread filter
            "bnb_discount": False,
        }

        default_pool = float(self.settings["slot_size_usd"]) * int(self.settings["max_concurrent_slots"])
        self.starting_equity: float = default_pool
        self.paper_equity: float = default_pool
        self.live_equity: float = 0.0

        # Active concurrent trades keyed by symbol (each sized at slot_size_usd = $10!)
        self.open_trades: Dict[str, Dict[str, Any]] = {}
        self.symbol_cooldowns: Dict[str, int] = {}
        self._kline_3m_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self.latest_gpu_signals: List[Dict[str, Any]] = []

        self.trade_history: List[Dict[str, Any]] = []
        self.equity_curve: List[Dict[str, Any]] = [{"time": int(time.time()), "value": default_pool}]
        self.decision_log: List[Dict[str, Any]] = []
        self.consecutive_losses: int = 0
        self.cooldown_until_ms: int = 0
        self.halt_reason: str = ""

        self._stop_evt = asyncio.Event()
        self._hunt_lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        if self.persist:
            self._load_state()

    @property
    def open_trade(self) -> Optional[Dict[str, Any]]:
        """Backward-compatible helper returning the first open trade if any."""
        return next(iter(self.open_trades.values()), None)

    @open_trade.setter
    def open_trade(self, val: Optional[Dict[str, Any]]) -> None:
        if val is None:
            self.open_trades.clear()
        elif isinstance(val, dict) and val.get("symbol"):
            self.open_trades = {val["symbol"]: val}

    # ------------------------------------------------------------------
    # Persistence & Logging
    # ------------------------------------------------------------------
    def _log(self, level: str, msg: str) -> None:
        entry = {"ts_ms": int(time.time() * 1000), "level": level, "message": msg}
        self.decision_log.insert(0, entry)
        if len(self.decision_log) > 80:
            del self.decision_log[80:]

    def _load_state(self) -> None:
        try:
            if AUTOBOT_STATE_FILE.exists():
                raw = json.loads(AUTOBOT_STATE_FILE.read_text(encoding="utf-8"))
                saved_settings = raw.get("settings", {})
                # Upgrade old single-slot $10 wallet cleanly to multi-slot pool if newly migrated
                was_single_slot = "max_concurrent_slots" not in saved_settings
                self.settings.update(saved_settings)
                # Upgrade legacy persisted Grade B setting to Grade A unless explicitly locked by user
                if self.settings.get("min_grade") == "B" and not saved_settings.get("min_grade_user_locked"):
                    self.settings["min_grade"] = "A"
                self.trade_history = raw.get("trade_history", [])[:100]
                self.decision_log = raw.get("decision_log", [])[:60]

                target_pool = float(self.settings["slot_size_usd"]) * int(self.settings["max_concurrent_slots"])
                if was_single_slot and not self.trade_history:
                    self.starting_equity = target_pool
                    self.paper_equity = target_pool
                    self.equity_curve = [{"time": int(time.time()), "value": target_pool}]
                else:
                    self.starting_equity = float(raw.get("starting_equity", target_pool))
                    self.paper_equity = float(raw.get("paper_equity", target_pool))
                    self.equity_curve = raw.get("equity_curve", self.equity_curve)[-200:]

                ots = raw.get("open_trades", {})
                if isinstance(ots, dict):
                    self.open_trades = {
                        k: v for k, v in ots.items() if isinstance(v, dict) and v.get("mode") in ("PAPER", "LIVE")
                    }
        except Exception as exc:
            logger.debug("AutoBot state load skipped: %s", exc)

    def _save_state(self) -> None:
        if not self.persist:
            return
        try:
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            persisted_ots = {
                k: v for k, v in self.open_trades.items() if v.get("mode") in ("PAPER", "LIVE")
            }
            payload = {
                "starting_equity": self.starting_equity,
                "paper_equity": round(self.paper_equity, 4),
                "settings": self.settings,
                "open_trades": persisted_ots,
                "trade_history": self.trade_history[:100],
                "equity_curve": self.equity_curve[-200:],
                "decision_log": self.decision_log[:60],
            }
            tmp_file = AUTOBOT_STATE_FILE.with_suffix(".json.tmp")
            tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_file.replace(AUTOBOT_STATE_FILE)
        except Exception as exc:
            logger.debug("AutoBot state save failed: %s", exc)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------
    async def start_background_loop(self) -> None:
        self._stop_evt.clear()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._bot_loop(), name="gpu-multi-autobot-loop")

    async def shutdown(self) -> None:
        self._stop_evt.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def set_running(self, enabled: bool, mode: Optional[str] = None) -> Dict[str, Any]:
        if mode in ("PAPER", "LIVE"):
            if mode == "LIVE" and not self.executor.has_keys():
                raise ValueError(
                    "Cannot arm LIVE mode: BINANCE_API_KEY and BINANCE_API_SECRET are not configured in .env yet."
                )
            self.mode = mode

        if enabled and self.mode == "LIVE":
            self.live_equity = await self.executor.fetch_usdt_balance()
            if self.live_equity < 5.0:
                raise ValueError(f"Binance USDT Futures available balance (${self.live_equity:.2f}) is below $5.00.")
            if not hasattr(self, "live_starting_equity") or self.live_starting_equity <= 0:
                self.live_starting_equity = self.live_equity

        self.is_running = bool(enabled)
        slots = int(self.settings.get("max_concurrent_slots", 5))
        slot_usd = float(self.settings.get("slot_size_usd", 10.0))
        if enabled:
            self.halt_reason = ""
            self._log(
                "INFO",
                f"GPU Multi-Bot ARMED ({self.mode}) | {slots} Slots x ${slot_usd:.0f} each | Device: {self.gpu_scanner.device_name}",
            )
            # Trigger immediate first GPU scan & entry evaluation without waiting!
            asyncio.create_task(self._try_find_and_enter_setups())
        else:
            self._log("WARN", "Multi-Slot Auto-Scalp Bot PAUSED by user.")
        self._save_state()
        await self._emit_state()
        return self.get_status_payload()

    def reset_paper_wallet(self, starting_balance: Optional[float] = None) -> Dict[str, Any]:
        slots = int(self.settings.get("max_concurrent_slots", 5))
        slot_usd = float(self.settings.get("slot_size_usd", 10.0))
        bal = float(starting_balance) if starting_balance and starting_balance >= 10.0 else (slots * slot_usd)
        self.starting_equity = bal
        self.paper_equity = bal
        for sym in list(self.open_trades.keys()):
            if self.open_trades[sym].get("mode") == "PAPER":
                self.open_trades.pop(sym, None)
        self.trade_history.clear()
        self.consecutive_losses = 0
        self.cooldown_until_ms = 0
        self.halt_reason = ""
        self.equity_curve = [{"time": int(time.time()), "value": round(bal, 4)}]
        self._log("INFO", f"Paper pool reset to ${bal:.2f} USDT ({slots} x ${slot_usd:.0f} slots).")
        self._save_state()
        return self.get_status_payload()

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        prev_slots = int(self.settings.get("max_concurrent_slots", 5))
        prev_slot_usd = float(self.settings.get("slot_size_usd", 10.0))
        allowed = (
            "slot_size_usd",
            "max_concurrent_slots",
            "risk_pct",
            "max_leverage",
            "min_grade",
            "daily_loss_limit_usd",
            "max_min_notional",
            "max_spread_pct",
            "bnb_discount",
        )
        for k in allowed:
            if k in patch:
                self.settings[k] = patch[k]
        if "min_grade" in patch:
            self.settings["min_grade_user_locked"] = (patch["min_grade"] == "B")

        new_slots = max(1, min(20, int(self.settings.get("max_concurrent_slots", 14))))
        new_slot_usd = max(5.0, float(self.settings.get("slot_size_usd", 10.0)))
        self.settings["max_concurrent_slots"] = new_slots
        self.settings["slot_size_usd"] = new_slot_usd

        # If Paper wallet has no closed trades yet and slot count changed, scale initial Paper pool automatically
        if (new_slots != prev_slots or new_slot_usd != prev_slot_usd) and not self.trade_history and not self.open_trades:
            pool = new_slots * new_slot_usd
            self.starting_equity = pool
            self.paper_equity = pool
            self.equity_curve = [{"time": int(time.time()), "value": round(pool, 4)}]

        self._save_state()
        return self.get_status_payload()

    async def close_single_slot(self, symbol: str) -> Dict[str, Any]:
        """Manually take profit / flatten a single $10 slot while leaving other slots active."""
        sym = symbol.upper()
        ot = self.open_trades.get(sym)
        if not ot:
            return self.get_status_payload()
        if ot.get("mode") == "LIVE":
            await self.executor.cancel_all_and_flatten(sym)
            self.open_trades.pop(sym, None)
            self._log("INFO", f"[LIVE] Manually closed slot {sym}.")
        else:
            px = self._get_live_price(sym) or float(ot.get("live_price") or ot["entry_price"])
            self._close_paper_trade(sym, px, reason="MANUAL_TAKE_PROFIT", is_taker_exit=True)
        self._save_state()
        await self._emit_state()
        return self.get_status_payload()

    async def panic_flatten(self) -> Dict[str, Any]:
        """Emergency Kill Switch: halts bot and immediately closes ALL open Paper or Live slots."""
        self.is_running = False
        self.halt_reason = "EMERGENCY KILL SWITCH ACTIVATED"
        async with self._hunt_lock:
            for sym, ot in list(self.open_trades.items()):
                if ot.get("mode") == "LIVE":
                    await self.executor.cancel_all_and_flatten(sym)
                    self.open_trades.pop(sym, None)
                    self._log("DANGER", f"KILL SWITCH: Flattened live {sym} slot.")
                else:
                    px = self._get_live_price(sym) or float(ot.get("live_price") or ot["entry_price"])
                    self._close_paper_trade(sym, px, reason="KILL_SWITCH_FLATTEN", is_taker_exit=True)
            if not self.decision_log or "KILL SWITCH" not in self.decision_log[0]["message"]:
                self._log("DANGER", "KILL SWITCH: Bot halted immediately.")
            self._save_state()
        await self._emit_state()
        return self.get_status_payload()

    def current_equity(self) -> float:
        return self.live_equity if self.mode == "LIVE" else self.paper_equity

    def today_realized_pnl_usd(self) -> float:
        day_start_ms = (int(time.time()) // 86400) * 86400 * 1000
        return round(
            sum(
                float(t.get("net_pnl_usd", 0.0))
                for t in self.trade_history
                if int(t.get("closed_ms", 0)) >= day_start_ms and t.get("mode") == self.mode
            ),
            4,
        )

    def _get_live_price(self, symbol: str) -> float:
        st = self.radar.market_state.get(symbol, {})
        return float(st.get("last_price") or st.get("mark_price") or 0.0)

    # ------------------------------------------------------------------
    # High-Velocity 1-Second Position Manager & 5-Second RTX 4060 Market Hunter
    # ------------------------------------------------------------------
    async def _bot_loop(self) -> None:
        last_gpu_hunt = 0.0
        while not self._stop_evt.is_set():
            try:
                await asyncio.sleep(1.0)
                if self.open_trades:
                    await self._manage_all_open_trades()

                now = time.time()
                max_slots = int(self.settings.get("max_concurrent_slots", 14))
                if self.is_running and len(self.open_trades) < max_slots and (now - last_gpu_hunt) >= 3.0:
                    last_gpu_hunt = now
                    await self._try_find_and_enter_setups()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Multi-AutoBot loop error: %s", exc)

    async def _fetch_3m_cached(self, symbol: str) -> List[Dict[str, Any]]:
        now = time.time()
        cached = self._kline_3m_cache.get(symbol)
        if cached and (now - cached[0]) < 16.0:
            return cached[1]
        klines = await self.client.get_klines(symbol, "3m", limit=90)
        if klines:
            self._kline_3m_cache[symbol] = (now, klines)
        return klines

    async def _run_gpu_market_scan(self) -> List[Dict[str, Any]]:
        """Rank top 52 liquid $5-min-notional movers and score them in one RTX 4060 CUDA tensor batch."""
        max_mn = float(self.settings.get("max_min_notional", 6.0))
        top_syms = self.gpu_scanner.rank_whole_market_candidates(
            market_state=self.radar.market_state,
            symbols_meta=self.client.symbols_meta,
            max_min_notional=max_mn,
            min_quote_vol_24h=2_000_000.0,
            top_k=52,
        )
        if not top_syms:
            return []

        # Fetch missing 3m klines concurrently (respecting Binance semaphore)
        to_fetch = [s for s in top_syms if s not in self._kline_3m_cache or (time.time() - self._kline_3m_cache[s][0]) >= 16.0]
        if to_fetch and not self.client.is_weight_high():
            await asyncio.gather(*(self._fetch_3m_cached(s) for s in to_fetch[:28]), return_exceptions=True)

        batch_klines = {s: self._kline_3m_cache[s][1] for s in top_syms if s in self._kline_3m_cache}
        gpu_sigs = self.gpu_scanner.score_kline_batch(batch_klines, self.radar.market_state, seq_len=84)
        self.latest_gpu_signals = gpu_sigs[:18]
        return gpu_sigs

    async def _try_find_and_enter_setups(self) -> None:
        if self._hunt_lock.locked():
            return
        async with self._hunt_lock:
            await self._try_find_and_enter_setups_locked()

    async def _try_find_and_enter_setups_locked(self) -> None:
        now_ms = int(time.time() * 1000)

        # 1. Daily Loss Circuit Breaker
        daily_pnl = self.today_realized_pnl_usd()
        loss_cap = -abs(float(self.settings.get("daily_loss_limit_usd", 3.50)))
        if daily_pnl <= loss_cap:
            self.is_running = False
            self.halt_reason = f"DAILY LOSS GUARD HIT (${daily_pnl:+.2f} <= ${loss_cap:.2f})"
            self._log("DANGER", self.halt_reason)
            await self._emit_state()
            return

        if self.cooldown_until_ms > now_ms:
            return

        max_slots = int(self.settings.get("max_concurrent_slots", 5))
        free_slots = max_slots - len(self.open_trades)
        if free_slots <= 0:
            return

        slot_usd = float(self.settings.get("slot_size_usd", 10.0))
        # Ensure sufficient remaining equity for at least 1 $10 slot
        used_margin = sum(float(t.get("margin_usd", 0.0)) for t in self.open_trades.values())
        if self.mode == "LIVE":
            avail = await self.executor.fetch_usdt_balance()
            self.live_equity = avail + used_margin
            if avail < min(slot_usd * 0.5, 4.0):
                return
        else:
            if (self.paper_equity - used_margin) < min(slot_usd * 0.4, 3.5):
                return

        # 2. PRIMARY ENGINE: Pull fresh unfilled A+ & A resting setups from `⚡ Predicted Trades` (never chase stale IN_TRADE fills!)
        pred_sigs = self.predictor.get_dashboard_payload().get("active_signals", [])
        max_mn = float(self.settings.get("max_min_notional", 6.0))
        eligible_pred = [
            ps for ps in pred_sigs
            if float((self.client.symbols_meta.get(ps["symbol"]) or {}).get("minNotional", 100.0)) <= max_mn
            and ps.get("lifecycle") in ("ENTER_NOW", "ARMED")
        ]
        if len(eligible_pred) < 6 and (time.time() * 1000 - self.predictor.last_scan_ms) > 12_000:
            await self.predictor.scan_market_once(max_symbols=32)
            pred_sigs = self.predictor.get_dashboard_payload().get("active_signals", [])

        # Refresh GPU telemetry board; v4.4 gates off raw 3m GPU TENSOR SCALP execution by default (-$1.88 / 42% WR bleed)
        open_gpu_count = sum(1 for t in self.open_trades.values() if t.get("archetype") == "GPU TENSOR SCALP")
        gpu_candidates = await self._run_gpu_market_scan()
        verified_gpu: List[Dict[str, Any]] = []
        if bool(self.settings.get("enable_gpu_fallback_trades", False)) and open_gpu_count < 1:
            for gc in gpu_candidates:
                if gc.get("grade") not in ("A+", "A") or float(gc.get("rvol", 1.0) or 1.0) < 2.2:
                    continue
                cached_k = self._kline_3m_cache.get(gc["symbol"])
                if cached_k and len(cached_k[1]) >= 60:
                    wf_chk = walk_forward_backtest(cached_k[1], side=gc["side"], horizon_bars=16)
                    if (
                        float(wf_chk.get("posterior_win_prob", 0.0)) >= 0.575
                        and float(wf_chk.get("avg_r", 0.0)) >= 0.36
                        and float(wf_chk.get("profit_factor", 1.0)) >= 1.25
                    ):
                        gc_copy = dict(gc)
                        gc_copy["walk_forward"] = wf_chk
                        verified_gpu.append(gc_copy)

        # Score & rank candidate setups via OnlineTradingModelLearner (fresh Predicted Trades + optional GPU override)
        raw_pool: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for ps in pred_sigs:
            if ps.get("lifecycle") in ("ENTER_NOW", "ARMED") and ps["symbol"] not in seen:
                raw_pool.append(ps)
                seen.add(ps["symbol"])
        for vg in verified_gpu:
            if vg["symbol"] not in seen:
                raw_pool.append(vg)
                seen.add(vg["symbol"])

        merged: List[Dict[str, Any]] = []
        for cand in raw_pool:
            c_sym = cand["symbol"]
            c_side = str(cand.get("side", "LONG")).upper()
            c_arch = str(cand.get("archetype", ""))
            # v5.2: Block 0%-WR Auto-Bot bleed archetypes & high two-sided conflict (counter_score >= 48)
            if c_arch in (
                "🥀 EXHAUSTED TOP REVERSAL SHORT",
                "💎 90D BOTTOM REVERSAL LONG",
                "BOS STRUCTURE CONTINUATION",
                "MULTI-TF CONFLUENCE PULLBACK",
            ):
                continue
            if float(cand.get("counter_score", 30.0) or 30.0) >= 48.0:
                continue
            radar_sq = (self.radar.market_state.get(c_sym, {}).get("squeeze_intel") or {})
            sq_ph = str(radar_sq.get("phase", "NEUTRAL"))
            # Block counter-squeeze suicide entries
            if c_side == "LONG" and sq_ph in ("FIRING_LONG_SQUEEZE", "EXHAUSTED_UP_SHORT_NEXT"):
                continue
            if c_side == "SHORT" and sq_ph in ("FIRING_SHORT_SQUEEZE", "EXHAUSTED_DOWN_LONG_NEXT"):
                continue

            lc_cand = cand.get("liquidity_context") or {}
            cap_cand = cand.get("capital_context") or {}
            alpha_cand = cand.get("alpha_context") if isinstance(cand.get("alpha_context"), dict) else {
                "archetype": c_arch,
                "adx14": cap_cand.get("adx14"),
                "chop14": cap_cand.get("chop14"),
                "market_regime": cap_cand.get("market_regime", ""),
                "rs_regime": cap_cand.get("rs_regime", "IN_LINE"),
                "rs_vs_btc_pct": cap_cand.get("rs_vs_btc_pct", 0.0),
                "rs_zscore": cap_cand.get("rs_zscore", 0.0),
                "trapped_oi_regime": cap_cand.get("trapped_oi_regime", "NONE"),
                "spot_perp_regime": cap_cand.get("spot_perp_regime", "NEUTRAL"),
                "basis_pct": cap_cand.get("basis_pct", 0.0),
                "cross_ex_regime": cap_cand.get("cross_ex_regime", "NEUTRAL"),
            }
            ml_eval = self.learner.score_setup(
                symbol=c_sym,
                side=c_side,
                timeframe=str(cand.get("timeframe", "5m")),
                heuristic_prob=float(cand.get("heuristic_win_prob_pct", cand.get("win_prob_pct", 64.0))) / 100.0,
                heuristic_expected_r=float(cand.get("expected_r", 0.50)),
                archetype=str(cand.get("archetype", "GPU TENSOR SCALP")),
                confluence_score=float(cand.get("confluence_score", cand.get("score", 68.0))),
                counter_score=float(cand.get("counter_score", 45.0)),
                rr_ratio=float(cand.get("rr_ratio", 2.0)),
                entry_distance_atr=float(cand.get("entry_distance_atr", 0.30)),
                wf_stats=cand.get("walk_forward"),
                liquidity_context=lc_cand,
                funding_rate_pct=float(lc_cand.get("funding_rate_pct", 0.0) or 0.0),
                obi=lc_cand.get("obi"),
                squeeze_intel=lc_cand.get("squeeze_intel") or radar_sq,
                alpha_context=alpha_cand,
            )
            if ml_eval["quarantined"]:
                continue
            cand_grade = str(cand.get("grade", "A"))
            is_gpu_cand = str(cand.get("archetype", "")) == "GPU TENSOR SCALP"
            is_15m_cand = str(cand.get("timeframe", "5m")) == "15m"
            min_req_r = 0.45 if is_15m_cand else (0.44 if is_gpu_cand else (0.42 if cand_grade == "A+" else 0.36))
            min_req_prob = 65.5 if (is_gpu_cand or is_15m_cand) else (64.5 if cand_grade == "A+" else 62.5)
            qvol_cand = float(cap_cand.get("quote_volume_24h", 0.0) or 0.0)
            if is_15m_cand and 0.0 < qvol_cand < 15_000_000.0:
                continue
            if float(ml_eval["calibrated_expected_r"]) < min_req_r or float(ml_eval["calibrated_win_prob_pct"]) < min_req_prob:
                continue

            enriched = dict(cand)
            enriched["ml_calibration"] = ml_eval
            enriched["win_prob_pct"] = ml_eval["calibrated_win_prob_pct"]
            enriched["expected_r"] = ml_eval["calibrated_expected_r"]
            merged.append(enriched)

        merged.sort(
            key=lambda s: (
                1 if str(s.get("archetype", "")) != "GPU TENSOR SCALP" else 0,
                1 if s.get("grade") == "A+" else 0,
                float(s.get("expected_r", 0.0)),
                float(s.get("win_prob_pct", 0.0)),
            ),
            reverse=True,
        )

        min_grade = str(self.settings.get("min_grade", "A"))
        allowed_grades = {"A+"} if min_grade == "A+" else ({"A+", "A"} if min_grade == "A" else {"A+", "A", "B"})

        # Strict Beta-Correlation Cap & BTC 5m/15m Regime Filter:
        # Never open 8 correlated altcoin shorts/longs on one BTC wiggle! Cap correlated same-side slots at 3 (+1 only for RVOL >= 2.2x movers).
        max_corr_same_side = min(3, max(2, int(math.ceil(max_slots * 0.35))))
        btc_st = self.radar.market_state.get("BTCUSDT", {})
        btc_chg_5m = float(btc_st.get("change_5m_pct", 0.0) or 0.0)
        btc_chg_15m = float(btc_st.get("change_15m_pct", 0.0) or 0.0)

        opened_this_cycle = 0
        for sig in merged:
            if opened_this_cycle >= free_slots or len(self.open_trades) >= max_slots:
                break
            sym = sig["symbol"]
            if sym in self.open_trades:
                continue
            if self.symbol_cooldowns.get(sym, 0) > now_ms:
                continue
            if sig.get("grade") not in allowed_grades:
                continue

            # Enforce max 1 concurrent GPU TENSOR SCALP fallback slot (matches scan gate above)
            if sig.get("archetype") == "GPU TENSOR SCALP":
                cur_gpu_open = sum(1 for t in self.open_trades.values() if t.get("archetype") == "GPU TENSOR SCALP")
                if cur_gpu_open >= 1:
                    continue

            sym_st = self.radar.market_state.get(sym, {})
            vol_mult = max(float(sig.get("rvol", 1.0) or 1.0), float(sym_st.get("vol_pace_5m_mult", 1.0) or 1.0))
            is_decoupled_mover = vol_mult >= 2.2
            sig_wr = sig.get("whale_reversal") or {}
            has_whale_top_rev = sig_wr.get("signal") == "TOP_REVERSAL" and int(sig_wr.get("score", 0) or 0) >= 78
            # v5.2 Auto-Bot Whale Spring Guard (both 5m AND 15m): require A+ & walk-forward PF >= 1.25
            wf_pf_bot = float((sig.get("walk_forward") or {}).get("profit_factor", 1.0) or 1.0)
            if "WHALE BOTTOM SPRING" in str(sig.get("archetype", "")).upper() and (
                sig.get("grade") != "A+" or wf_pf_bot < 1.25
            ):
                continue
            if (
                "WHALE" in str(sig.get("archetype", "")).upper()
                and (vol_mult < 1.55 or float(sig.get("win_prob_pct", 0.0) or 0.0) < 65.0)
            ):
                continue

            # BTC Market-Regime Guard: block fighting active BTC uptrend/impulse on correlated beta altcoins unless confirmed Whale Top Reversal
            sig_side = str(sig.get("side", "LONG")).upper()
            btc_chg_24h = float(btc_st.get("change_24h_pct", 0.0) or 0.0)
            if not is_decoupled_mover and sym != "BTCUSDT":
                if sig_side == "SHORT" and not has_whale_top_rev and (btc_chg_5m >= 0.25 or btc_chg_15m >= 0.45 or btc_chg_24h >= 1.5):
                    continue
                if sig_side == "LONG" and (btc_chg_5m <= -0.35 or btc_chg_15m <= -0.65):
                    continue

            # Adverse Funding Settlement Guard: block entering within 6 minutes of paying heavy funding (>= 0.045%)
            next_f_ms = int(sym_st.get("next_funding_ms", 0) or 0)
            fund_pct = float(sym_st.get("funding_rate_pct", 0.0) or 0.0)
            if 0 < (next_f_ms - now_ms) <= 6 * 60 * 1000:
                if (sig_side == "LONG" and fund_pct >= 0.045) or (sig_side == "SHORT" and fund_pct <= -0.045):
                    continue

            if sig.get("velocity_brake_active"):
                continue

            side_cnt = sum(1 for t in self.open_trades.values() if t.get("side") == sig_side)
            eff_side_cap = (max_corr_same_side + 1) if is_decoupled_mover else max_corr_same_side
            if side_cnt >= eff_side_cap:
                continue

            # v5.0 Narrative / Sector Anti-Correlation Cap on Auto-Bot Slots (max 2 same-side per correlated alt sector)
            from backend.mover_radar import classify_coin_sector

            bot_sec = classify_coin_sector(sym)
            if bot_sec not in ("BTC_ETH", "OTHER"):
                sec_bot_cap = 3 if bot_sec == "L1_MAJOR" else 2
                sec_open_cnt = sum(
                    1
                    for t in self.open_trades.values()
                    if t.get("side") == sig_side
                    and not t.get("be_locked")
                    and classify_coin_sector(str(t.get("symbol", ""))) == bot_sec
                )
                if sec_open_cnt >= sec_bot_cap:
                    continue

            meta = self.client.symbols_meta.get(sym)
            if not meta:
                continue

            # Risk Sizing: remove 1.22x A+ inflation; keep risk disciplined at 1.0x (A+) and 0.80x (A)
            base_risk_pct = float(self.settings.get("risk_pct", 1.5))
            eff_risk_pct = min(2.2, base_risk_pct) if sig.get("grade") == "A+" else max(0.75, base_risk_pct * 0.80)

            # Cap scalp leverage to 3x max to prevent $105 notional fee/slippage bleed on $30 slots
            eff_max_lev = min(int(self.settings.get("max_leverage", 3)), 3)
            sized = size_micro_account_trade(
                equity_usdt=slot_usd,
                entry_price=float(sig["entry_price"]),
                stop_loss=float(sig["stop_loss"]),
                take_profit=float(sig["tp2"]),
                meta=meta,
                risk_pct=eff_risk_pct,
                max_leverage=eff_max_lev,
                max_min_notional=max_mn,
                bnb_discount=bool(self.settings.get("bnb_discount", False)),
            )
            if not sized["eligible"]:
                continue

            # Verify live Top-20 orderbook spread & block heavy opposing walls or extreme spoof OBI
            ob = await self.client.get_orderbook_snapshot(sym, limit=20)
            bid = float(ob.get("best_bid", 0.0) or 0.0)
            ask = float(ob.get("best_ask", 0.0) or 0.0)
            if bid <= 0 or ask <= 0:
                continue
            bids_l = ob.get("bids", [])
            asks_l = ob.get("asks", [])
            if bids_l and asks_l:
                b_notional = sum(float(px) * float(q) for px, q in bids_l)
                a_notional = sum(float(px) * float(q) for px, q in asks_l)
                tot_notional = b_notional + a_notional
                if tot_notional > 0:
                    live_obi = (b_notional - a_notional) / tot_notional
                    if sized["side"] == "LONG" and (live_obi <= -0.22 or live_obi >= 0.65):
                        continue
                    if sized["side"] == "SHORT" and (live_obi >= 0.22 or live_obi <= -0.65):
                        continue
            mid = (bid + ask) / 2.0
            spread_pct = ((ask - bid) / mid) * 100.0
            tick = sized["tick_size"]
            spread_ticks = (ask - bid) / max(tick, 1e-12)
            if spread_ticks > 2.5 and spread_pct > float(self.settings.get("max_spread_pct", 0.045)):
                continue
            if spread_pct > 0.16:
                continue

            # Respect structural entry price & protected SL/TP2 (never chase worse than sig_entry or detach SL from liquidity guard!)
            sig_entry = float(sig["entry_price"])
            ez = sig.get("entry_zone", [sig_entry, sig_entry])
            orig_stop_dist = abs(sig_entry - float(sig["stop_loss"]))
            in_entry_zone = (min(ez[0], sig_entry) - 0.15 * orig_stop_dist) <= mid <= (max(ez[1], sig_entry) + 0.15 * orig_stop_dist)
            if not in_entry_zone and abs(mid - sig_entry) > 1.6 * orig_stop_dist:
                continue

            if in_entry_zone:
                entry_target = min(bid, sig_entry) if sized["side"] == "LONG" else max(ask, sig_entry)
            else:
                entry_target = sig_entry
            new_sl = float(sig["stop_loss"])
            new_tp2 = float(sig["tp2"])
            eff_r_dist = max(abs(entry_target - new_sl), tick)
            raw_tp1 = float(sig.get("tp1") or (entry_target + 0.56 * (new_tp2 - entry_target)))
            # v4.4: Ensure TP1 sits >= 1.35R away so partial scale + fees never yield a tiny 0.42R choke!
            if sized["side"] == "LONG":
                new_tp1 = min(max(entry_target + tick, new_tp2 - 0.35 * eff_r_dist), max(raw_tp1, entry_target + 1.35 * eff_r_dist))
            else:
                new_tp1 = max(min(entry_target - tick, new_tp2 + 0.35 * eff_r_dist), min(raw_tp1, entry_target - 1.35 * eff_r_dist))

            sized = size_micro_account_trade(
                equity_usdt=slot_usd,
                entry_price=entry_target,
                stop_loss=new_sl,
                take_profit=new_tp2,
                meta=meta,
                risk_pct=eff_risk_pct,
                max_leverage=eff_max_lev,
                max_min_notional=max_mn,
                bnb_discount=bool(self.settings.get("bnb_discount", False)),
            )
            if not sized["eligible"]:
                continue

            if not self.is_running:
                break
            sig_with_tp1 = dict(sig)
            sig_with_tp1["tp1"] = float(format_step(new_tp1, tick, sized["price_precision"], round_down=(sized["side"] != "LONG")))
            await self._open_position_order(sig_with_tp1, sized, bid, ask, slot_usd)
            opened_this_cycle += 1

    async def _open_position_order(
        self,
        sig: Dict[str, Any],
        sized: Dict[str, Any],
        best_bid: float,
        best_ask: float,
        slot_usd: float = 10.0,
    ) -> None:
        now_ms = int(time.time() * 1000)
        sym = sized["symbol"]
        side = sized["side"]
        p_prec = sized["price_precision"]
        tick = sized["tick_size"]
        entry_str = format_step(sized["entry_price"], tick, p_prec, round_down=(side == "LONG"))

        if self.mode == "LIVE":
            await self.executor.configure_isolated_leverage(sym, sized["leverage"])
            order_resp = await self.executor.place_maker_limit_entry(
                sym, side, entry_str, sized["qty_str"],
                tick_size=tick, price_precision=p_prec, best_bid=best_bid, best_ask=best_ask,
            )
            order_id = int(order_resp.get("orderId", 0))
            self.open_trades[sym] = {
                "id": f"LIVE_{sym}_{now_ms}",
                "mode": "LIVE",
                "slot_usd": slot_usd,
                "symbol": sym,
                "side": side,
                "timeframe": sig.get("timeframe", "3m"),
                "grade": sig.get("grade", "A"),
                "score": sig.get("score", 70.0),
                "archetype": sig.get("archetype", "GPU TENSOR SCALP"),
                "status": "RESTING_MAKER",
                "order_id": order_id,
                "sl_order_id": None,
                "tp_order_id": None,
                "qty": sized["qty"],
                "qty_str": sized["qty_str"],
                "leverage": sized["leverage"],
                "notional_usd": sized["notional_usd"],
                "margin_usd": sized["margin_usd"],
                "entry_price": float(entry_str),
                "fill_price": None,
                "live_price": (best_bid + best_ask) / 2.0,
                "peak_r": 0.0,
                "stop_loss": sized["stop_loss"],
                "initial_stop_loss": sized["stop_loss"],
                "tp1": float(sig["tp1"]) if sig.get("tp1") else None,
                "tp1_banked": False,
                "take_profit": sized["take_profit"],
                "breakeven_price": sized["breakeven_price"],
                "be_locked": False,
                "trailing_active": False,
                "price_precision": p_prec,
                "tick_size": tick,
                "maker_fee_pct": sized["maker_fee_pct"],
                "taker_fee_pct": sized["taker_fee_pct"],
                "opened_ms": now_ms,
                "filled_ms": None,
                "expires_ms": now_ms + 8 * 60 * 1000,
                "unrealized_pnl_usd": 0.0,
                "unrealized_r": 0.0,
                "initial_risk_usd": sized["risk_usd"],
                "tp1_realized_pnl_usd": 0.0,
                "heuristic_prob": round(float(sig.get("heuristic_win_prob_pct", sig.get("win_prob_pct", 64.0))) / 100.0, 4),
                "ml_win_prob_pct": sig.get("win_prob_pct", 64.0),
                "ml_expected_r": sig.get("expected_r", 0.50),
                "ml_features": (sig.get("ml_calibration") or {}).get("features"),
            }
            self._log(
                "EXEC",
                f"[LIVE ${slot_usd:.0f} SLOT] GTX {side} {sym} @ {entry_str} | Notional ${sized['notional_usd']} ({sized['leverage']}x Iso)",
            )
        else:
            # PAPER mode (v5.2): realistic GTX maker immediate-fill check (must actually touch/cross passive price!)
            if best_bid > 0 and best_ask > 0:
                immediate_fill = (side == "LONG" and best_ask <= float(entry_str)) or (
                    side == "SHORT" and best_bid >= float(entry_str)
                )
            else:
                immediate_fill = False
            fill_px = float(entry_str)
            self.open_trades[sym] = {
                "id": f"PAPER_{sym}_{now_ms}",
                "mode": "PAPER",
                "slot_usd": slot_usd,
                "symbol": sym,
                "side": side,
                "timeframe": sig.get("timeframe", "3m"),
                "grade": sig.get("grade", "A"),
                "score": sig.get("score", 70.0),
                "archetype": sig.get("archetype", "GPU TENSOR SCALP"),
                "status": "IN_POSITION" if immediate_fill else "RESTING_MAKER",
                "qty": sized["qty"],
                "qty_str": sized["qty_str"],
                "leverage": sized["leverage"],
                "notional_usd": sized["notional_usd"],
                "margin_usd": sized["margin_usd"],
                "entry_price": fill_px,
                "fill_price": fill_px if immediate_fill else None,
                "live_price": (best_bid + best_ask) / 2.0,
                "peak_r": 0.0,
                "stop_loss": sized["stop_loss"],
                "initial_stop_loss": sized["stop_loss"],
                "tp1": float(sig["tp1"]) if sig.get("tp1") else None,
                "tp1_banked": False,
                "take_profit": sized["take_profit"],
                "breakeven_price": sized["breakeven_price"],
                "be_locked": False,
                "trailing_active": False,
                "price_precision": p_prec,
                "tick_size": tick,
                "maker_fee_pct": sized["maker_fee_pct"],
                "taker_fee_pct": sized["taker_fee_pct"],
                "opened_ms": now_ms,
                "filled_ms": now_ms if immediate_fill else None,
                "expires_ms": now_ms + 8 * 60 * 1000,
                "unrealized_pnl_usd": 0.0,
                "unrealized_r": 0.0,
                "initial_risk_usd": sized["risk_usd"],
                "tp1_realized_pnl_usd": 0.0,
                "heuristic_prob": round(float(sig.get("heuristic_win_prob_pct", sig.get("win_prob_pct", 64.0))) / 100.0, 4),
                "ml_win_prob_pct": sig.get("win_prob_pct", 64.0),
                "ml_expected_r": sig.get("expected_r", 0.50),
                "ml_features": (sig.get("ml_calibration") or {}).get("features"),
            }
            st_lbl = "OPENED" if immediate_fill else "RESTING"
            self._log(
                "EXEC",
                f"[${slot_usd:.0f} SLOT #{len(self.open_trades)}] {st_lbl} {side} {sym} ({sig.get('grade','A')}) @ {entry_str} | ${sized['notional_usd']} ({sized['leverage']}x) | TP {sized['take_profit']}",
            )

        self._save_state()
        await self._emit_state()

    async def _manage_open_trade(self) -> None:
        """Backward-compatible alias evaluating all active slots."""
        await self._manage_all_open_trades()

    async def _manage_all_open_trades(self) -> None:
        changed = False
        now_ms = int(time.time() * 1000)
        for sym, ot in list(self.open_trades.items()):
            live_px = self._get_live_price(sym)
            if live_px <= 0:
                continue
            ot["live_price"] = live_px
            if ot["mode"] == "PAPER":
                if self._step_paper_slot(sym, ot, live_px, now_ms):
                    changed = True
            else:
                await self._manage_live_binance_slot(sym, ot, live_px, now_ms)
                changed = True

        if changed:
            self._save_state()
            await self._emit_state()

    def _step_paper_slot(self, sym: str, ot: Dict[str, Any], live_px: float, now_ms: int) -> bool:
        side = ot["side"]
        if ot["status"] == "RESTING_MAKER":
            entry = float(ot["entry_price"])
            env_m = (
                self.radar.get_price_envelope_since(sym, int(ot.get("opened_ms") or now_ms), live_px, exclusive=True)
                if hasattr(self.radar, "get_price_envelope_since")
                else {"low": live_px, "high": live_px}
            )
            touched_maker = (side == "LONG" and env_m["low"] <= entry) or (side == "SHORT" and env_m["high"] >= entry)
            if touched_maker:
                if self.predictor is not None and hasattr(self.predictor, "_is_velocity_brake_triggered"):
                    braked_b, _ = self.predictor._is_velocity_brake_triggered({"symbol": sym, "side": side}, now_ms)
                    if braked_b:
                        return False
                ot["status"] = "IN_POSITION"
                ot["fill_price"] = entry
                ot["filled_ms"] = now_ms
                self._log("FILL", f"[PAPER] {side} {sym} Maker FILLED @ {entry}!")
                return True
            if now_ms > int(ot["expires_ms"]):
                self.open_trades.pop(sym, None)
                self._log("INFO", f"[PAPER] Expired unfilled Maker order on {sym}.")
                return True
            return False

        fill = float(ot["fill_price"] or ot["entry_price"])
        qty = float(ot["qty"])
        init_sl = float(ot["initial_stop_loss"])
        cur_sl = float(ot["stop_loss"])
        tp = float(ot["take_profit"])
        init_risk_px = max(abs(fill - init_sl), 1e-12)

        gross_diff = (live_px - fill) if side == "LONG" else (fill - live_px)
        est_fees = (qty * fill * float(ot["maker_fee_pct"]) / 100.0) + (
            qty * live_px * float(ot["taker_fee_pct"]) / 100.0
        )
        ot["unrealized_pnl_usd"] = round(qty * gross_diff - est_fees, 4)
        cur_r = gross_diff / init_risk_px
        ot["unrealized_r"] = round(cur_r, 2)
        ot["peak_r"] = max(float(ot.get("peak_r", 0.0)), cur_r)

        # 1. Stop-Loss or Trailing Profit-Lock hit
        if (side == "LONG" and live_px <= cur_sl) or (side == "SHORT" and live_px >= cur_sl):
            reason = "TRAILING_PROFIT_LOCK" if ot.get("trailing_active") else ("BREAKEVEN_STOP" if ot.get("be_locked") else "STOP_LOSS")
            self._close_paper_trade(sym, cur_sl, reason=reason, is_taker_exit=True)
            return True

        # 2. Full Take-Profit hit
        if (side == "LONG" and live_px >= tp) or (side == "SHORT" and live_px <= tp):
            self._close_paper_trade(sym, tp, reason="TAKE_PROFIT", is_taker_exit=False)
            return True

        # 2a-0. v5.0 Smart In-Trade Early Thesis Invalidation Abort (cuts broken trades at -0.25R..-0.80R before full -1R SL)
        filled_ms = int(ot.get("filled_ms") or ot.get("opened_ms") or now_ms)
        held_ms = now_ms - filled_ms
        if (
            not ot.get("tp1_banked")
            and not ot.get("be_locked")
            and self.predictor is not None
            and hasattr(self.predictor, "_check_in_trade_thesis_abort")
        ):
            abort_bot_msg = self.predictor._check_in_trade_thesis_abort(
                {
                    "symbol": sym,
                    "side": side,
                    "timeframe": ot.get("timeframe", "5m"),
                    "filled_ms": filled_ms,
                    "mfe_r": ot.get("peak_r", 0.0),
                },
                cur_r,
                now_ms,
            )
            if abort_bot_msg:
                self._log("PROTECT", f"[{sym}] {abort_bot_msg} (@ {cur_r:+.2f}R)")
                self._close_paper_trade(sym, live_px, reason="THESIS_ABORT", is_taker_exit=True)
                return True

        # 2a. 45-Minute Stale-Scalp Scratch Guard (was 18m, which prematurely scratched 7/7 resting 5m setups!)
        if (
            str(ot.get("timeframe", "5m")) in ("3m", "5m")
            and not ot.get("tp1_banked")
            and not ot.get("be_locked")
            and held_ms >= 45 * 60 * 1000
            and float(ot.get("peak_r", 0.0)) < 0.30
            and -0.45 <= cur_r <= -0.08
        ):
            self._close_paper_trade(sym, live_px, reason="STALE_SCALP_SCRATCH", is_taker_exit=True)
            return True

        slot_changed = False

        # 2b. v5.2 Pre-TP1 +0.85R Defensive Breakeven+Fees Lock (prevents +0.85R..+1.30R winners turning into -1R losses!)
        tp1_px = ot.get("tp1")
        if not ot.get("tp1_banked") and not ot.get("be_locked") and cur_r >= 0.85:
            ot["stop_loss"] = float(ot["breakeven_price"])
            ot["be_locked"] = True
            ot["status"] = "BE_LOCKED"
            self._log("PROTECT", f"[{sym}] Hit +{cur_r:.2f}R -> Defensive BE+Fees lock ({ot['stop_loss']})!")
            slot_changed = True

        # 2c. TP1 Stage (v5.2): Bank 50% realized cash at Maker fee & keep 50% runner at BE+Fees (guarantees >=+0.68R!)
        if tp1_px and not ot.get("tp1_banked"):
            hit_tp1 = (side == "LONG" and live_px >= float(tp1_px)) or (side == "SHORT" and live_px <= float(tp1_px))
            if hit_tp1:
                scale_qty = round(qty * 0.50, 8)
                rem_qty = max(0.0, round(qty - scale_qty, 8))
                if scale_qty > 0 and rem_qty > 0:
                    tp1_f = float(tp1_px)
                    gross_part = scale_qty * ((tp1_f - fill) if side == "LONG" else (fill - tp1_f))
                    fee_part = scale_qty * (fill + tp1_f) * (float(ot["maker_fee_pct"]) / 100.0)
                    net_part = round(gross_part - fee_part, 4)
                    self.paper_equity = round(max(0.0, self.paper_equity + net_part), 4)
                    self.equity_curve.append({"time": int(time.time()), "value": self.paper_equity})
                    ot["qty"] = rem_qty
                    ot["notional_usd"] = round(rem_qty * live_px, 2)
                    ot["margin_usd"] = round(float(ot.get("margin_usd", 0.0)) * (rem_qty / max(qty, 1e-12)), 2)
                    ot["tp1_banked"] = True
                    ot["tp1_realized_pnl_usd"] = round(float(ot.get("tp1_realized_pnl_usd", 0.0)) + net_part, 4)
                    ot["stop_loss"] = float(ot["breakeven_price"])
                    ot["be_locked"] = True
                    ot["status"] = "TP1_LOCKED"
                    self.trade_history.insert(
                        0,
                        {
                            "id": f"{ot['id']}_TP1",
                            "mode": "PAPER",
                            "symbol": sym,
                            "side": side,
                            "timeframe": ot.get("timeframe", "5m"),
                            "archetype": ot.get("archetype", "PREDICTED_SETUP"),
                            "is_partial_tp1": True,
                            "slot_usd": round(float(ot.get("slot_usd", 10.0)) * 0.50, 2),
                            "grade": ot.get("grade", "A"),
                            "qty": scale_qty,
                            "leverage": ot["leverage"],
                            "entry_price": fill,
                            "exit_price": tp1_f,
                            "fees_usd": round(fee_part, 4),
                            "net_pnl_usd": net_part,
                            "reason": "TP1_50PCT_BANKED",
                            "closed_ms": now_ms,
                        },
                    )
                    self._log(
                        "WIN",
                        f"[TP1 BANKED 50%] {side} {sym} @ {tp1_f} | Banked +${net_part:.3f} | 50% Runner SL->BE+Fees ({ot['stop_loss']})",
                    )
                    slot_changed = True

        # 3. Stage-1 Protection fallback (already covered at +0.85R above)
        be_trig_r = 1.35 if tp1_px else 1.25
        if not ot.get("be_locked") and cur_r >= be_trig_r:
            p_prec = ot["price_precision"]
            tick = ot["tick_size"]
            lock_025 = (
                float(format_step(fill + 0.22 * init_risk_px, tick, p_prec, round_down=True))
                if side == "LONG"
                else float(format_step(fill - 0.22 * init_risk_px, tick, p_prec, round_down=False))
            )
            ot["stop_loss"] = max(float(ot["breakeven_price"]), lock_025) if side == "LONG" else min(float(ot["breakeven_price"]), lock_025)
            ot["be_locked"] = True
            ot["status"] = "BE_LOCKED"
            self._log("PROTECT", f"[{sym}] Hit +{cur_r:.2f}R -> Stop locked at +0.22R Profit ({ot['stop_loss']})!")
            slot_changed = True

        # 4. Stage-2 Trailing Profit Lock: lock +0.45R at +1.80R and trail 55% of peak above +1.95R
        trail_trig_r = 1.80 if tp1_px else 1.40
        if cur_r >= trail_trig_r:
            lock_r = max(0.45, float(ot["peak_r"]) * 0.55) if cur_r >= 1.95 else 0.45
            p_prec = ot["price_precision"]
            tick = ot["tick_size"]
            if side == "LONG":
                trail_sl = float(format_step(fill + lock_r * init_risk_px, tick, p_prec, round_down=True))
                if trail_sl > float(ot["stop_loss"]):
                    ot["stop_loss"] = trail_sl
                    ot["trailing_active"] = True
                    ot["status"] = "PROFIT_TRAILING"
                    slot_changed = True
            else:
                trail_sl = float(format_step(fill - lock_r * init_risk_px, tick, p_prec, round_down=False))
                if trail_sl < float(ot["stop_loss"]):
                    ot["stop_loss"] = trail_sl
                    ot["trailing_active"] = True
                    ot["status"] = "PROFIT_TRAILING"
                    slot_changed = True

        return slot_changed

    async def _manage_live_binance_slot(self, sym: str, ot: Dict[str, Any], live_px: float, now_ms: int) -> None:
        side = ot["side"]
        p_prec = ot["price_precision"]
        tick = ot["tick_size"]

        if ot["status"] == "RESTING_MAKER":
            ord_info = await self.executor.query_order(sym, int(ot["order_id"]))
            st_str = str(ord_info.get("status", ""))
            if st_str == "FILLED":
                avg_px = float(ord_info.get("avgPrice", ot["entry_price"]) or ot["entry_price"])
                ot["fill_price"] = avg_px
                ot["filled_ms"] = now_ms
                sl_str = format_step(ot["stop_loss"], tick, p_prec, round_down=(side == "LONG"))
                tp_str = format_step(ot["take_profit"], tick, p_prec, round_down=(side != "LONG"))
                sl_ord, tp_ord = await self.executor.place_protective_brackets(sym, side, sl_str, tp_str)
                ot["sl_order_id"] = sl_ord.get("orderId")
                ot["tp_order_id"] = tp_ord.get("orderId")
                ot["status"] = "IN_POSITION"
                self._log("FILL", f"[LIVE] {sym} FILLED @ {avg_px}! Server SL ({sl_str}) & TP ({tp_str}) placed.")
            elif st_str in ("CANCELED", "EXPIRED", "REJECTED") or now_ms > int(ot["expires_ms"]):
                await self.executor.cancel_all_and_flatten(sym)
                self.open_trades.pop(sym, None)
            return

        pos_amt = await self.executor.query_position_amt(sym)
        if abs(pos_amt) == 0:
            await self.executor.cancel_all_and_flatten(sym)
            # v5.2: Query real /fapi/v1/userTrades for exact realized PnL + commission when available
            fill_live = float(ot.get("fill_price") or ot["entry_price"])
            qty_live = float(ot.get("qty", 0.0) or 0.0)
            est_fee_live = qty_live * (fill_live + live_px) * (float(ot.get("taker_fee_pct", 0.05)) / 100.0)
            gross_live = qty_live * ((live_px - fill_live) if side == "LONG" else (fill_live - live_px))
            pnl = round(gross_live - est_fee_live, 4)
            actual_exit_px = live_px
            try:
                trades_raw = await self.executor._signed_request(
                    "GET",
                    "/fapi/v1/userTrades",
                    {"symbol": sym, "startTime": max(0, int(ot.get("opened_ms") or now_ms) - 5000), "limit": 20},
                )
                if isinstance(trades_raw, list) and trades_raw:
                    real_rpnl = sum(float(tr.get("realizedPnl", 0.0) or 0.0) for tr in trades_raw)
                    real_comm = sum(float(tr.get("commission", 0.0) or 0.0) for tr in trades_raw)
                    pnl = round(real_rpnl - real_comm, 4)
                    est_fee_live = round(real_comm, 4)
                    actual_exit_px = float(trades_raw[-1].get("price", live_px) or live_px)
            except Exception:
                pass
            avail_bal = await self.executor.fetch_usdt_balance()
            other_margin = sum(float(x.get("margin_usd", 0.0)) for k, x in self.open_trades.items() if k != sym and x.get("mode") == "LIVE")
            self.live_equity = round(avail_bal + other_margin, 4)
            self._record_closed_trade(ot, actual_exit_px, pnl, round(est_fee_live, 4), "SERVER_BRACKET_EXIT")
            self.open_trades.pop(sym, None)
            return

        fill = float(ot["fill_price"] or ot["entry_price"])
        init_risk_px = max(abs(fill - float(ot["initial_stop_loss"])), 1e-12)
        gross_diff = (live_px - fill) if side == "LONG" else (fill - live_px)
        cur_r_live = gross_diff / init_risk_px
        ot["unrealized_pnl_usd"] = round(abs(pos_amt) * gross_diff, 4)
        ot["unrealized_r"] = round(cur_r_live, 2)
        ot["peak_r"] = max(float(ot.get("peak_r", 0.0)), cur_r_live)
        filled_ms_l = int(ot.get("filled_ms") or ot.get("opened_ms") or now_ms)

        # v5.2 LIVE Parity: Early Thesis Abort & 45m Stale-Scalp Scratch
        if (
            not ot.get("tp1_banked")
            and not ot.get("be_locked")
            and self.predictor is not None
            and hasattr(self.predictor, "_check_in_trade_thesis_abort")
        ):
            abort_live = self.predictor._check_in_trade_thesis_abort(
                {"symbol": sym, "side": side, "timeframe": ot.get("timeframe", "5m"), "filled_ms": filled_ms_l, "mfe_r": ot["peak_r"]},
                cur_r_live,
                now_ms,
            )
            if abort_live:
                await self.executor.cancel_all_and_flatten(sym)
                self._log("PROTECT", f"[LIVE {sym}] {abort_live} (@ {cur_r_live:+.2f}R)")
                self.open_trades.pop(sym, None)
                return
        if (
            str(ot.get("timeframe", "5m")) in ("3m", "5m")
            and not ot.get("tp1_banked")
            and not ot.get("be_locked")
            and (now_ms - filled_ms_l) >= 45 * 60 * 1000
            and float(ot.get("peak_r", 0.0)) < 0.30
            and -0.45 <= cur_r_live <= -0.08
        ):
            await self.executor.cancel_all_and_flatten(sym)
            self._log("INFO", f"[LIVE {sym}] 45m STALE_SCALP_SCRATCH @ {cur_r_live:+.2f}R")
            self.open_trades.pop(sym, None)
            return

        # v5.2 LIVE Parity: +0.85R Defensive Breakeven+Fees Lock
        if not ot.get("be_locked") and cur_r_live >= 0.85:
            be_str = format_step(ot["breakeven_price"], tick, p_prec, round_down=(side != "LONG"))
            new_sl = await self.executor.move_stop_order(sym, side, ot.get("sl_order_id"), be_str)
            ot["sl_order_id"] = new_sl.get("orderId")
            ot["stop_loss"] = float(be_str)
            ot["be_locked"] = True
            ot["status"] = "BE_LOCKED"
            self._log("PROTECT", f"[LIVE] {sym} Hit +{cur_r_live:.2f}R -> Server SL moved to BE+Fees ({be_str}).")

        # v5.2 LIVE Parity: Reduce-Only 50% TP1 partial exit
        tp1_live = ot.get("tp1")
        if tp1_live and not ot.get("tp1_banked"):
            hit_tp1_l = (side == "LONG" and live_px >= float(tp1_live)) or (side == "SHORT" and live_px <= float(tp1_live))
            if hit_tp1_l:
                meta_l = self.client.symbols_meta.get(sym, {})
                step_l = float(meta_l.get("stepSize", 0.001) or 0.001)
                q_prec_l = int(meta_l.get("quantityPrecision", 3))
                half_qty_s = format_step(abs(pos_amt) * 0.50, step_l, q_prec_l, round_down=True)
                if float(half_qty_s) > 0:
                    try:
                        await self.executor._signed_request(
                            "POST",
                            "/fapi/v1/order",
                            {
                                "symbol": sym,
                                "side": "SELL" if side == "LONG" else "BUY",
                                "type": "MARKET",
                                "quantity": half_qty_s,
                                "reduceOnly": "true",
                            },
                        )
                        ot["qty"] = max(0.0, round(abs(pos_amt) - float(half_qty_s), 8))
                        ot["tp1_banked"] = True
                        ot["status"] = "TP1_LOCKED"
                        self._log("WIN", f"[LIVE TP1 50%] Reduced {half_qty_s} {sym} @ ~{live_px}.")
                    except Exception as exc:
                        self._log("WARN", f"[LIVE TP1] Partial close skipped on {sym}: {exc}")

        # v5.2 LIVE Parity: +1.85R trailing server stop
        if cur_r_live >= 1.85:
            lock_r_l = max(0.45, float(ot["peak_r"]) * 0.55) if cur_r_live >= 1.95 else 0.45
            cand_sl_l = (fill + lock_r_l * init_risk_px) if side == "LONG" else (fill - lock_r_l * init_risk_px)
            better_l = (side == "LONG" and cand_sl_l > float(ot["stop_loss"]) + tick) or (
                side == "SHORT" and cand_sl_l < float(ot["stop_loss"]) - tick
            )
            if better_l:
                tr_str = format_step(cand_sl_l, tick, p_prec, round_down=(side == "LONG"))
                new_sl_t = await self.executor.move_stop_order(sym, side, ot.get("sl_order_id"), tr_str)
                ot["sl_order_id"] = new_sl_t.get("orderId")
                ot["stop_loss"] = float(tr_str)
                ot["trailing_active"] = True
                ot["status"] = "PROFIT_TRAILING"

    def _close_paper_trade(self, sym: str, exit_price: float, reason: str, is_taker_exit: bool) -> None:
        ot = self.open_trades.pop(sym, None)
        if not ot:
            return
        fill = float(ot.get("fill_price") or ot["entry_price"])
        qty = float(ot["qty"])
        side = ot["side"]
        tick = float(ot.get("tick_size", 0.0) or 0.0)
        # Apply realistic 1-tick adverse taker slippage on market/stop exits so Paper mode matches Live fills
        if is_taker_exit and tick > 0 and reason in ("STOP_LOSS", "STALE_SCALP_SCRATCH"):
            eff_exit = (exit_price - tick) if side == "LONG" else (exit_price + tick)
        else:
            eff_exit = exit_price
        gross_pnl = qty * ((eff_exit - fill) if side == "LONG" else (fill - eff_exit))
        entry_fee = qty * fill * (float(ot["maker_fee_pct"]) / 100.0)
        exit_rate = float(ot["taker_fee_pct"]) if is_taker_exit else float(ot["maker_fee_pct"])
        exit_fee = qty * eff_exit * (exit_rate / 100.0)
        total_fee = entry_fee + exit_fee
        net_pnl = round(gross_pnl - total_fee, 4)

        self.paper_equity = round(max(0.0, self.paper_equity + net_pnl), 4)
        self.equity_curve.append({"time": int(time.time()), "value": self.paper_equity})
        # 45-minute anti-revenge per-coin cooldown after STOP_LOSS (vs 90s on profitable exits)
        cd_ms = (45 * 60 * 1000) if (reason in ("STOP_LOSS", "STALE_SCALP_SCRATCH") or net_pnl < -0.01) else 90_000
        self.symbol_cooldowns[sym] = int(time.time() * 1000) + cd_ms
        self._record_closed_trade(ot, round(eff_exit, int(ot.get("price_precision", 4)) + 1), net_pnl, total_fee, reason)

    def _record_closed_trade(
        self,
        ot: Dict[str, Any],
        exit_price: float,
        net_pnl: float,
        fees_usd: float,
        reason: str,
    ) -> None:
        now_ms = int(time.time() * 1000)
        tot_slot_pnl = net_pnl + float(ot.get("tp1_realized_pnl_usd", 0.0) or 0.0)
        init_r_usd = max(0.05, float(ot.get("initial_risk_usd", 0.18) or 0.18))
        if tot_slot_pnl < -0.01:
            self.consecutive_losses += 1
            if self.consecutive_losses >= 4:
                self.cooldown_until_ms = now_ms + 15 * 60 * 1000
                self._log("WARN", "4 consecutive losses — 15-minute cooldown activated.")
        elif tot_slot_pnl > 0.15 * init_r_usd:
            self.consecutive_losses = 0

        rec = {
            "id": ot["id"],
            "mode": ot["mode"],
            "symbol": ot["symbol"],
            "side": ot["side"],
            "timeframe": ot.get("timeframe", "5m"),
            "archetype": ot.get("archetype", "BOT_SCALP_EXEC"),
            "slot_usd": ot.get("slot_usd", 10.0),
            "initial_risk_usd": ot.get("initial_risk_usd", 0.18),
            "grade": ot.get("grade", "A"),
            "qty": ot["qty"],
            "leverage": ot["leverage"],
            "entry_price": ot.get("fill_price") or ot["entry_price"],
            "exit_price": exit_price,
            "fees_usd": round(fees_usd, 4),
            "net_pnl_usd": round(net_pnl, 4),
            "heuristic_prob": ot.get("heuristic_prob", 0.64),
            "ml_features": ot.get("ml_features"),
            "reason": reason,
            "closed_ms": now_ms,
        }
        self.trade_history.insert(0, rec)
        # Keep $10 3m/5m bot exits isolated from the 15m/5m Predicted Trades ML calibration ledger unless explicitly enabled
        if reason != "KILL_SWITCH_FLATTEN" and bool(self.settings.get("feed_shared_ml_ledger", False)):
            try:
                self.learner.record_bot_trade(ot, final_leg_net_pnl_usd=net_pnl, closed_ms=now_ms, auto_retrain=True)
            except Exception as exc:
                logger.debug("Learner record_bot_trade warning: %s", exc)
        self._log(
            "WIN" if net_pnl >= 0 else "LOSS",
            f"[{ot['mode']}] {reason}: {ot['side']} {ot['symbol']} @ {exit_price} | Net: ${net_pnl:+.3f} | Pool: ${self.current_equity():.2f}",
        )

    async def _emit_state(self) -> None:
        if self.on_bot_update:
            await self.on_bot_update({"type": "autobot_update", "data": self.get_status_payload()})

    def get_status_payload(self) -> Dict[str, Any]:
        eq = self.current_equity()
        base = max(getattr(self, "live_starting_equity", self.starting_equity) if self.mode == "LIVE" else self.starting_equity, 10.0)
        mode_trades = [t for t in self.trade_history if t.get("mode") == self.mode]
        # Aggregate TP1 partial legs with their parent trade ID so win_rate_pct never double-counts 1 trade as 2 wins!
        grouped_pnl: Dict[str, float] = {}
        for t in mode_trades:
            tid = str(t.get("id", ""))
            base_tid = tid[:-4] if tid.endswith("_TP1") else tid
            grouped_pnl[base_tid] = grouped_pnl.get(base_tid, 0.0) + float(t.get("net_pnl_usd", 0.0))
        wins = sum(1 for v in grouped_pnl.values() if v > 0)
        losses = sum(1 for v in grouped_pnl.values() if v < 0)
        total_closed = len(grouped_pnl)
        total_fees = round(sum(float(t.get("fees_usd", 0.0)) for t in mode_trades), 4)
        realized_pnl = round(eq - self.starting_equity, 4) if self.mode == "PAPER" else round(sum(float(t.get("net_pnl_usd", 0.0)) for t in mode_trades), 4)
        open_list = sorted(self.open_trades.values(), key=lambda x: int(x.get("opened_ms", 0)), reverse=True)
        open_unreal_pnl = round(sum(float(t.get("unrealized_pnl_usd", 0.0)) for t in open_list), 4)
        live_total_eq = round(eq + open_unreal_pnl, 4)
        net_pct = round(((realized_pnl + open_unreal_pnl) / base) * 100.0, 2)

        max_mn = float(self.settings.get("max_min_notional", 6.0))
        eligible_pairs = sum(
            1 for m in self.client.symbols_meta.values() if float(m.get("minNotional", 5.0)) <= max_mn
        )

        return {
            "mode": self.mode,
            "is_running": self.is_running,
            "api_keys_configured": self.executor.has_keys(),
            "testnet": config.BINANCE_TESTNET,
            "gpu": self.gpu_scanner.get_telemetry(),
            "halt_reason": self.halt_reason,
            "starting_equity": round(self.starting_equity, 2),
            "current_equity": round(eq, 4),
            "live_total_equity": live_total_eq,
            "open_unrealized_pnl_usd": open_unreal_pnl,
            "net_pnl_usd": realized_pnl,
            "net_pnl_pct": net_pct,
            "today_pnl_usd": self.today_realized_pnl_usd(),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round((wins / total_closed) * 100.0, 1) if total_closed else None,
            "total_fees_usd": total_fees,
            "eligible_micro_pairs": eligible_pairs,
            "active_slots_count": len(open_list),
            "max_slots": int(self.settings.get("max_concurrent_slots", 5)),
            "slot_size_usd": float(self.settings.get("slot_size_usd", 10.0)),
            "settings": dict(self.settings),
            "ml_model": self.learner.get_status_payload(),
            "open_trade": open_list[0] if open_list else None,
            "open_trades": open_list,
            "latest_gpu_candidates": self.latest_gpu_signals[:8],
            "trade_history": mode_trades[:40],
            "equity_curve": self.equity_curve[-150:],
            "decision_log": self.decision_log[:35],
        }
