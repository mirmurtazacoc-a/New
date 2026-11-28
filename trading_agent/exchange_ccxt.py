"""CCXT Exchange Adapter (Binance USDⓈ-M Perps): Persistent Paper Ledger, Testnet/Live Sync & Brackets."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Optional

import ccxt.async_support as ccxt

from trading_agent.risk_engine import OrderIntent
from trading_agent.schemas import PolicyConfig

logger = logging.getLogger("trading_agent.ccxt")


class LiveGateLockedError(PermissionError):
    """Raised if code attempts live order execution without explicit LIVE_GATE_APPROVED=true & keys."""


class CCXTBinancePerpAdapter:
    """
    Production CCXT wrapper around `binanceusdm`.
    - `mode='paper'`: Fetches real market data via CCXT public endpoints and persists simulated
      positions, cash, peak equity, and UTC daily baseline to `state_path` with SL/TP monitoring.
    - `mode='testnet'`: Routes orders + protective SL/TP brackets to Binance Futures Testnet.
    - `mode='live'`: Locked behind BOTH `LIVE_GATE_APPROVED=true` AND valid trading-only keys.
    """

    def __init__(
        self,
        *,
        mode: str = "paper",
        initial_paper_balance_usd: float = 100.0,
        policy: Optional[PolicyConfig] = None,
        state_path: Optional[Path] = None,
    ) -> None:
        self.mode = mode.lower().strip()
        if self.mode not in ("paper", "testnet", "live"):
            raise ValueError(f"Unsupported exchange mode: {mode}")

        self.policy = policy or PolicyConfig()
        self.state_path = state_path
        self.cash_usd: float = float(initial_paper_balance_usd)
        self.peak_equity_usd: float = float(initial_paper_balance_usd)
        self.day_start_equity_usd: float = float(initial_paper_balance_usd)
        self.day_utc_ordinal: int = datetime.now(timezone.utc).toordinal()
        self.positions: dict[str, dict[str, Any]] = {}
        self.closed_trades: list[dict[str, Any]] = []
        self.order_log: list[dict[str, Any]] = []

        api_key = os.getenv("BINANCE_API_KEY", "").strip()
        api_secret = os.getenv("BINANCE_API_SECRET", "").strip()
        self.has_credentials: bool = bool(api_key and api_secret)
        self.live_gate_approved: bool = os.getenv("LIVE_GATE_APPROVED", "false").strip().lower() == "true"

        if self.mode == "live":
            if not self.live_gate_approved:
                raise LiveGateLockedError("LIVE mode blocked: LIVE_GATE_APPROVED is not 'true'.")
            if not self.has_credentials:
                raise LiveGateLockedError("LIVE mode blocked: BINANCE_API_KEY / BINANCE_API_SECRET missing.")

        cfg: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": 12000,
            "options": {"defaultType": "future", "adjustForTimeDifference": True},
        }
        if self.mode in ("testnet", "live") and self.has_credentials:
            cfg["apiKey"] = api_key
            cfg["secret"] = api_secret

        self.exchange = ccxt.binanceusdm(cfg)
        if self.mode == "testnet":
            self.exchange.set_sandbox_mode(True)

        self._markets_loaded = False
        if self.mode == "paper" and self.state_path and self.state_path.exists():
            self._load_paper_state()

    @property
    def paper_positions(self) -> dict[str, dict[str, Any]]:
        return self.positions

    @property
    def paper_cash_usd(self) -> float:
        return self.cash_usd

    def _load_paper_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.cash_usd = float(raw.get("cash_usd", self.cash_usd))
            self.peak_equity_usd = float(raw.get("peak_equity_usd", self.peak_equity_usd))
            self.day_start_equity_usd = float(raw.get("day_start_equity_usd", self.day_start_equity_usd))
            self.day_utc_ordinal = int(raw.get("day_utc_ordinal", self.day_utc_ordinal))
            pos = raw.get("positions", {})
            if isinstance(pos, dict):
                self.positions = pos
            ct = raw.get("closed_trades", [])
            if isinstance(ct, list):
                self.closed_trades = ct[:120]
        except Exception as exc:
            logger.warning("Could not load paper portfolio state: %s", type(exc).__name__)

    def save_paper_state(self) -> None:
        if self.mode != "paper" or not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cash_usd": round(self.cash_usd, 6),
            "peak_equity_usd": round(self.peak_equity_usd, 6),
            "day_start_equity_usd": round(self.day_start_equity_usd, 6),
            "day_utc_ordinal": self.day_utc_ordinal,
            "positions": self.positions,
            "closed_trades": self.closed_trades[:120],
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    async def close(self) -> None:
        try:
            await self.exchange.close()
        except Exception:
            pass

    async def ensure_markets(self) -> dict[str, Any]:
        if not self._markets_loaded:
            await self.exchange.load_markets()
            self._markets_loaded = True
        return self.exchange.markets or {}

    def get_symbol_step_and_min_qty(self, symbol: str) -> tuple[float, float]:
        mkt = (self.exchange.markets or {}).get(symbol, {})
        prec_amt = mkt.get("precision", {}).get("amount")
        step_sz = 0.001
        if prec_amt is not None:
            if self.exchange.precisionMode == ccxt.DECIMAL_PLACES and isinstance(prec_amt, int):
                step_sz = 10.0 ** (-prec_amt)
            else:
                step_sz = float(prec_amt)
        min_qty = float(mkt.get("limits", {}).get("amount", {}).get("min") or step_sz or 0.001)
        return max(step_sz, 1e-8), max(min_qty, 1e-8)

    async def fetch_server_time_ms(self) -> int:
        ts = await self.exchange.fetch_time()
        return int(ts) if ts else int(time.time() * 1000)

    async def fetch_closed_ohlcv(self, symbol: str, timeframe: str = "1h", limit: int = 80) -> list[list[float]]:
        """Fetch OHLCV via CCXT and drop any unclosed bar (`open_ts + tf_ms > server_now_ms`)."""
        bars = await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit + 2)
        if not bars or len(bars) < 2:
            return bars or []
        now_ms = int(time.time() * 1000)
        tf_ms = int(self.exchange.parse_timeframe(timeframe) * 1000)
        closed = [b for b in bars if (int(b[0]) + tf_ms) <= now_ms]
        return closed[-limit:] if closed else bars[:-1]

    async def fetch_orderbook_top10(self, symbol: str) -> dict[str, Any]:
        ob = await self.exchange.fetch_order_book(symbol, limit=10)
        if ob.get("timestamp") is None:
            ob["timestamp"] = int(time.time() * 1000)
        return ob

    async def fetch_funding_and_vol(self, symbol: str) -> tuple[float, float]:
        funding_rate = 0.0
        quote_vol = 0.0
        try:
            fr = await self.exchange.fetch_funding_rate(symbol)
            funding_rate = float(fr.get("fundingRate") or 0.0)
        except Exception:
            pass
        try:
            tk = await self.exchange.fetch_ticker(symbol)
            quote_vol = float(tk.get("quoteVolume") or 0.0)
        except Exception:
            pass
        return funding_rate, quote_vol

    def mark_to_market_equity(self, mid_prices: dict[str, float]) -> float:
        """Compute total equity (cash + unrealized PnL) and roll UTC day baseline at 00:00 UTC."""
        unreal = 0.0
        for sym, pos in self.positions.items():
            px = float(mid_prices[sym]) if sym in mid_prices else float(pos.get("last_mark_price") or pos["entry_price"])
            pos["last_mark_price"] = px
            q = float(pos["qty"])
            if pos["side"] == "long":
                gross_u = q * (px - float(pos["entry_price"]))
            else:
                gross_u = q * (float(pos["entry_price"]) - px)
            unreal += gross_u
            est_exit_fee = q * px * (self.policy.taker_fee_rate + 0.0002)
            net_u = gross_u - float(pos.get("entry_fee_usd", 0.0)) - est_exit_fee
            pos["unrealized_net_usd"] = round(net_u, 4)
            pos["peak_net_usd"] = round(max(float(pos.get("peak_net_usd", -999.0)), net_u), 4)
            pos["notional_usd"] = round(q * px, 4)

        eq = round(self.cash_usd + unreal, 4)
        if eq > self.peak_equity_usd:
            self.peak_equity_usd = eq

        cur_ord = datetime.now(timezone.utc).toordinal()
        if cur_ord != self.day_utc_ordinal:
            self.day_utc_ordinal = cur_ord
            self.day_start_equity_usd = eq
            self.save_paper_state()

        return eq

    def check_paper_protective_brackets(
        self,
        symbol: str,
        mid_price: float,
        *,
        fast_scrape: bool = False,
        tp1_tp2_split: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Evaluate SL / TP + TP1(50% bank + SL->BE)->TP2 split (or legacy fast_scrape) on open paper position."""
        if self.mode != "paper" or symbol not in self.positions:
            return None
        pos = self.positions[symbol]
        sl = float(pos["stop_loss_price"])
        tp = float(pos["take_profit_price"])
        entry = float(pos["entry_price"])
        qty = float(pos["qty"])
        side = pos["side"]
        now_ms = int(time.time() * 1000)
        held_ms = max(0, now_ms - int(pos.get("opened_ts_ms") or now_ms))

        gross_u = qty * ((mid_price - entry) if side == "long" else (entry - mid_price))
        est_exit_cost = qty * mid_price * (self.policy.taker_fee_rate + 0.0002)
        net_u = gross_u - float(pos.get("entry_fee_usd", 0.0)) - est_exit_cost
        peak_net = max(float(pos.get("peak_net_usd", -999.0)), net_u)
        pos["unrealized_net_usd"] = round(net_u, 4)
        pos["peak_net_usd"] = round(peak_net, 4)

        hit_sl = (side == "long" and mid_price <= sl) or (side == "short" and mid_price >= sl)
        hit_tp = (side == "long" and mid_price >= tp) or (side == "short" and mid_price <= tp)

        if tp1_tp2_split and not hit_sl and not hit_tp:
            tp_dist = abs(tp - entry)
            tp1_px = (entry + 0.62 * tp_dist) if side == "long" else (entry - 0.62 * tp_dist)
            hit_tp1 = (side == "long" and mid_price >= tp1_px) or (side == "short" and mid_price <= tp1_px)
            if hit_tp1 and not pos.get("tp1_banked"):
                half_q = round(qty * 0.50, 6)
                rem_q = max(0.0, round(qty - half_q, 6))
                if half_q > 0 and rem_q > 0:
                    gross_half = half_q * ((tp1_px - entry) if side == "long" else (entry - tp1_px))
                    maker_fee_half = half_q * (entry + tp1_px) * self.policy.maker_fee_rate
                    net_half = gross_half - maker_fee_half
                    self.cash_usd += gross_half - (half_q * tp1_px * self.policy.maker_fee_rate)
                    pos["qty"] = rem_q
                    pos["entry_fee_usd"] = round(float(pos.get("entry_fee_usd", 0.0)) * 0.50, 6)
                    pos["notional_usd"] = round(rem_q * mid_price, 4)
                    fee_buf = entry * (2.0 * self.policy.taker_fee_rate + 0.0004)
                    pos["stop_loss_price"] = round(entry + fee_buf if side == "long" else entry - fee_buf, 6)
                    pos["be_locked"] = True
                    pos["tp1_banked"] = True
                    self.closed_trades.insert(
                        0,
                        {
                            "closed_ts_ms": now_ms,
                            "symbol": symbol,
                            "side": side,
                            "qty": half_q,
                            "entry_price": entry,
                            "exit_price": round(tp1_px, 6),
                            "fees_usd": round(maker_fee_half, 5),
                            "net_pnl_usd": round(net_half, 5),
                            "held_sec": max(1, int(held_ms / 1000)),
                            "reason": "TP1_50PCT_BANKED",
                        },
                    )
                    self.save_paper_state()
                    return None
            # Trail 65% of gains once runner pushes past 78% of TP2 distance
            prog = ((mid_price - entry) if side == "long" else (entry - mid_price)) / max(tp_dist, 1e-12)
            if pos.get("tp1_banked") and prog >= 0.78:
                lock_dist = 0.65 * prog * tp_dist
                new_sl = round((entry + lock_dist) if side == "long" else (entry - lock_dist), 6)
                if (side == "long" and new_sl > float(pos["stop_loss_price"])) or (
                    side == "short" and new_sl < float(pos["stop_loss_price"])
                ):
                    pos["stop_loss_price"] = new_sl
                    self.save_paper_state()

        reason: Optional[str] = None
        if hit_sl:
            reason = "TP1_RUNNER_BE_WIN" if pos.get("tp1_banked") else ("BREAKEVEN_LOCK" if pos.get("be_locked") else "STOP_LOSS")
        elif hit_tp:
            reason = "TP2_FULL_WIN" if pos.get("tp1_banked") else "TAKE_PROFIT"
        elif fast_scrape:
            # 1) Lock breakeven + fees + $0.01 once net profit hits +$0.025
            if not pos.get("be_locked") and net_u >= 0.025:
                fee_buf = entry * (2.0 * self.policy.taker_fee_rate + 0.0006)
                pos["stop_loss_price"] = round(entry + fee_buf if side == "long" else entry - fee_buf, 6)
                pos["be_locked"] = True
                self.save_paper_state()

            # 2) Fast 70% Peak-Profit Ratchet: once peak net >= $0.04, bank immediately on 30% pullback!
            if peak_net >= 0.04 and net_u >= 0.018 and net_u <= peak_net * 0.70:
                reason = "FAST_TRAIL_PROFIT"
            # 3) Quick Green Harvester: bank >= $0.055 net immediately after 20s, or >= $0.020 net after 60s!
            elif held_ms >= 20_000 and net_u >= 0.055:
                reason = "FAST_PROFIT_TARGET"
            elif held_ms >= 60_000 and net_u >= 0.020:
                reason = "FAST_GREEN_SCRAPE"

        if reason is None:
            return None

        close_intent = OrderIntent(
            symbol=symbol,
            side="sell" if side == "long" else "buy",
            position_side=side,
            reduce_only=True,
            qty=qty,
            notional_usd=round(qty * mid_price, 2),
            entry_ref_price=mid_price,
            stop_loss_price=sl,
            take_profit_price=tp,
            risk_usd=0.0,
            risk_pct_of_equity=0.0,
            kelly_full_fraction=0.0,
            kelly_applied_fraction=0.0,
            est_slippage_bps=3.0 if "STOP" in reason else 1.5,
            est_roundtrip_fees_usd=0.0,
            leverage=3 if fast_scrape else 2,
        )
        rec = self._execute_paper_fill(close_intent, now_ms, close_reason=reason)
        rec["bracket_reason"] = reason
        return rec

    def harvest_all_green_paper_positions(self, mid_prices: dict[str, float]) -> list[dict[str, Any]]:
        """Immediately close every paper position that is net-profitable after exit fees."""
        harvested: list[dict[str, Any]] = []
        now_ms = int(time.time() * 1000)
        for sym, pos in list(self.positions.items()):
            px = float(mid_prices.get(sym) or pos.get("last_mark_price") or pos["entry_price"])
            q = float(pos["qty"])
            entry = float(pos["entry_price"])
            gross_u = q * ((px - entry) if pos["side"] == "long" else (entry - px))
            est_exit_cost = q * px * (self.policy.taker_fee_rate + 0.0002)
            if (gross_u - float(pos.get("entry_fee_usd", 0.0)) - est_exit_cost) > 0.005:
                intent = OrderIntent(
                    symbol=sym,
                    side="sell" if pos["side"] == "long" else "buy",
                    position_side=pos["side"],
                    reduce_only=True,
                    qty=q,
                    notional_usd=round(q * px, 2),
                    entry_ref_price=px,
                    stop_loss_price=px,
                    take_profit_price=px,
                    risk_usd=0.0,
                    risk_pct_of_equity=0.0,
                    kelly_full_fraction=0.0,
                    kelly_applied_fraction=0.0,
                    est_slippage_bps=1.5,
                    est_roundtrip_fees_usd=0.0,
                    leverage=3,
                )
                harvested.append(self._execute_paper_fill(intent, now_ms, close_reason="MANUAL_GREEN_HARVEST"))
        return harvested

    async def sync_testnet_or_live_account(self) -> dict[str, dict[str, Any]]:
        """Fetch authoritative balance and open positions from Binance on Testnet/Live."""
        bal = await self.exchange.fetch_balance()
        usdt_total = float((bal.get("USDT") or {}).get("total") or (bal.get("total") or {}).get("USDT") or self.cash_usd)
        self.cash_usd = usdt_total
        if usdt_total > self.peak_equity_usd:
            self.peak_equity_usd = usdt_total
        cur_ord = datetime.now(timezone.utc).toordinal()
        if cur_ord != self.day_utc_ordinal:
            self.day_utc_ordinal = cur_ord
            self.day_start_equity_usd = usdt_total
        return await self.fetch_exchange_positions_for_reconcile()

    async def fetch_exchange_positions_for_reconcile(self) -> dict[str, dict[str, Any]]:
        if self.mode == "paper":
            return {k: dict(v) for k, v in self.positions.items()}
        raw_positions = await self.exchange.fetch_positions()
        out: dict[str, dict[str, Any]] = {}
        for p in raw_positions:
            info_amt = float((p.get("info") or {}).get("positionAmt") or p.get("contracts") or 0.0)
            contracts = abs(float(p.get("contracts") or info_amt))
            if contracts > 0:
                sym = str(p["symbol"])
                raw_side = p.get("side")
                side = str(raw_side).lower() if raw_side in ("long", "short") else ("long" if info_amt > 0 else "short")
                out[sym] = {
                    "symbol": sym,
                    "side": side,
                    "qty": contracts,
                    "entry_price": float(p.get("entryPrice") or 0.0),
                    "notional_usd": abs(float(p.get("notional") or 0.0)),
                }
        return out

    async def flatten_all_positions(self, mid_prices: dict[str, float]) -> list[dict[str, Any]]:
        """Emergency flatten across all open positions (used by 15% drawdown kill switch)."""
        closed: list[dict[str, Any]] = []
        for sym, pos in list(self.positions.items()):
            px = float(mid_prices.get(sym) or pos.get("last_mark_price") or pos["entry_price"])
            close_side = "sell" if pos["side"] == "long" else "buy"
            intent = OrderIntent(
                symbol=sym,
                side=close_side,
                position_side=pos["side"],
                reduce_only=True,
                qty=float(pos["qty"]),
                notional_usd=round(float(pos["qty"]) * px, 2),
                entry_ref_price=px,
                stop_loss_price=px,
                take_profit_price=px,
                risk_usd=0.0,
                risk_pct_of_equity=0.0,
                kelly_full_fraction=0.0,
                kelly_applied_fraction=0.0,
                est_slippage_bps=6.0,
                est_roundtrip_fees_usd=0.0,
                leverage=2,
            )
            closed.append(await self.execute_validated_order(intent))
        return closed

    async def execute_validated_order(self, intent: OrderIntent) -> dict[str, Any]:
        """Execute an OrderIntent strictly AFTER HardRiskEngine approval."""
        now_ms = int(time.time() * 1000)
        if self.mode == "paper":
            return self._execute_paper_fill(intent, now_ms)

        if self.mode == "live" and not (self.live_gate_approved and self.has_credentials):
            raise LiveGateLockedError("Blocked live order: gate or credentials missing.")

        try:
            await self.exchange.set_margin_mode("isolated", intent.symbol)
        except Exception:
            pass
        try:
            await self.exchange.set_leverage(intent.leverage, intent.symbol)
        except Exception:
            pass

        amt = float(self.exchange.amount_to_precision(intent.symbol, intent.qty))
        params: dict[str, Any] = {"reduceOnly": True} if intent.reduce_only else {}
        resp = await self.exchange.create_order(
            symbol=intent.symbol,
            type="market",
            side=intent.side,
            amount=amt,
            params=params,
        )
        fill_px = float(resp.get("average") or resp.get("price") or intent.entry_ref_price)
        filled_qty = float(resp.get("filled") or amt)

        # Place server-side protective STOP_MARKET and TAKE_PROFIT_MARKET on new positions
        if not intent.reduce_only and filled_qty > 0:
            opp_side = "sell" if intent.side == "buy" else "buy"
            sl_p = float(self.exchange.price_to_precision(intent.symbol, intent.stop_loss_price))
            tp_p = float(self.exchange.price_to_precision(intent.symbol, intent.take_profit_price))
            await self.exchange.create_order(
                intent.symbol,
                "STOP_MARKET",
                opp_side,
                filled_qty,
                None,
                {"stopPrice": sl_p, "closePosition": True, "workingType": "MARK_PRICE"},
            )
            await self.exchange.create_order(
                intent.symbol,
                "TAKE_PROFIT_MARKET",
                opp_side,
                filled_qty,
                None,
                {"stopPrice": tp_p, "closePosition": True, "workingType": "MARK_PRICE"},
            )
            self.positions[intent.symbol] = {
                "symbol": intent.symbol,
                "side": intent.position_side,
                "qty": filled_qty,
                "entry_price": fill_px,
                "stop_loss_price": sl_p,
                "take_profit_price": tp_p,
                "notional_usd": round(filled_qty * fill_px, 2),
                "opened_ts_ms": now_ms,
            }
        elif intent.reduce_only:
            self.positions.pop(intent.symbol, None)

        rec = {
            "ts_ms": now_ms,
            "mode": self.mode,
            "status": str(resp.get("status") or "filled"),
            "order_id": str(resp.get("id") or ""),
            "symbol": intent.symbol,
            "side": intent.side,
            "reduce_only": intent.reduce_only,
            "qty": filled_qty,
            "fill_price": fill_px,
        }
        self.order_log.append(rec)
        return rec

    def _execute_paper_fill(
        self, intent: OrderIntent, now_ms: int, close_reason: str = "SIGNAL_EXIT"
    ) -> dict[str, Any]:
        slip_frac = intent.est_slippage_bps / 10_000.0
        fill_px = (
            intent.entry_ref_price * (1.0 + slip_frac)
            if intent.side == "buy"
            else intent.entry_ref_price * (1.0 - slip_frac)
        )
        notional = intent.qty * fill_px
        fee_usd = notional * self.policy.taker_fee_rate
        self.cash_usd -= fee_usd
        net_trade_pnl: Optional[float] = None

        if intent.reduce_only and intent.symbol in self.positions:
            pos = self.positions.pop(intent.symbol)
            q = min(float(pos["qty"]), intent.qty)
            gross = (
                q * (fill_px - float(pos["entry_price"]))
                if pos["side"] == "long"
                else q * (float(pos["entry_price"]) - fill_px)
            )
            self.cash_usd += gross
            total_fees = fee_usd + float(pos.get("entry_fee_usd", 0.0))
            net_trade_pnl = gross - total_fees
            held_sec = max(1, int((now_ms - int(pos.get("opened_ts_ms") or now_ms)) / 1000))
            self.closed_trades.insert(
                0,
                {
                    "closed_ts_ms": now_ms,
                    "symbol": intent.symbol,
                    "side": pos["side"],
                    "qty": q,
                    "entry_price": pos["entry_price"],
                    "exit_price": round(fill_px, 6),
                    "fees_usd": round(total_fees, 5),
                    "net_pnl_usd": round(net_trade_pnl, 5),
                    "held_sec": held_sec,
                    "reason": close_reason,
                },
            )
            del self.closed_trades[120:]
        else:
            self.positions[intent.symbol] = {
                "symbol": intent.symbol,
                "side": intent.position_side,
                "qty": intent.qty,
                "entry_price": round(fill_px, 6),
                "last_mark_price": round(fill_px, 6),
                "stop_loss_price": intent.stop_loss_price,
                "take_profit_price": intent.take_profit_price,
                "notional_usd": round(notional, 2),
                "entry_fee_usd": round(fee_usd, 6),
                "unrealized_net_usd": round(-2.0 * fee_usd, 4),
                "peak_net_usd": round(-2.0 * fee_usd, 4),
                "be_locked": False,
                "opened_ts_ms": now_ms,
            }

        self.save_paper_state()
        rec = {
            "ts_ms": now_ms,
            "mode": "paper",
            "status": "filled",
            "order_id": f"paper_{now_ms}_{intent.symbol.split('/')[0]}",
            "symbol": intent.symbol,
            "side": intent.side,
            "position_side": intent.position_side,
            "reduce_only": intent.reduce_only,
            "qty": intent.qty,
            "fill_price": round(fill_px, 6),
            "fee_usd": round(fee_usd, 5),
            "net_trade_pnl_usd": round(net_trade_pnl, 5) if net_trade_pnl is not None else None,
        }
        self.order_log.append(rec)
        return rec
