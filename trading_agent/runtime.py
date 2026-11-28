"""24/7 Autonomous Runtime Daemon with Fast 14-Slot Profit Scraper, Durable Halt Lockfile & Live UI."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from aiohttp import web
from dotenv import load_dotenv

from trading_agent.alerts import AlertDispatcher
from backend.signal_predictor import walk_forward_backtest as predictor_walk_forward_check
from trading_agent.backtest import run_walk_forward_backtest
from trading_agent.exchange_ccxt import CCXTBinancePerpAdapter
from trading_agent.finalists import (
    MARKET_REGIME_SUMMARY,
    discover_scalp_scraper_setups,
    get_compiled_finalists,
)
from trading_agent.reflex import ReflexRunner
from trading_agent.risk_engine import HardRiskEngine, SCALP_SCRAPER_MAX_POSITIONS, reconcile_positions
from trading_agent.self_improvement import PolicyRegistry, run_nightly_self_improvement
from trading_agent.state_engine import StateEngineError, build_market_state_snapshot

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_AGENT_DIR = ROOT_DIR / "data" / "agent"
JOURNAL_FILE = DATA_AGENT_DIR / "journal.jsonl"
POLICY_DIR = DATA_AGENT_DIR / "policies"
PAPER_STATE_FILE = DATA_AGENT_DIR / "paper_portfolio.json"
HALT_LOCK_FILE = DATA_AGENT_DIR / "halt_lock.json"
PROGRESS_FILE = ROOT_DIR / "PROGRESS.md"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("trading_agent.runtime")


class AutonomousTradingRuntime:
    """Production 24/7 runtime orchestrating State -> REFLEX -> Hard Risk -> CCXT + Fast Profit Scraper."""

    def __init__(
        self,
        *,
        mode: str = "paper",
        paper_balance_usd: float = 100.0,
        timeframe: str = "1h",
        poll_seconds: float = 60.0,
        health_port: int = 8090,
        paper_explore: bool = False,
        scalp_scraper: bool = False,
    ) -> None:
        if (paper_explore or scalp_scraper) and mode != "paper":
            raise ValueError("--paper-explore and --scalp-scraper are strictly allowed in paper mode only.")
        self.paper_explore = bool(paper_explore)
        self.scalp_scraper = bool(scalp_scraper)
        load_dotenv(ROOT_DIR / ".env")
        DATA_AGENT_DIR.mkdir(parents=True, exist_ok=True)

        self.progress_loaded = PROGRESS_FILE.exists()
        self.registry = PolicyRegistry(POLICY_DIR)
        self.policy = self.registry.load_active()
        self.setups = get_compiled_finalists()
        self._last_universe_refresh_s: float = 0.0
        self._cycle_lock = asyncio.Lock()
        self.alerts = AlertDispatcher()
        self.reflex = ReflexRunner()
        self.risk = HardRiskEngine()
        self.exchange = CCXTBinancePerpAdapter(
            mode=mode,
            initial_paper_balance_usd=paper_balance_usd,
            policy=self.policy,
            state_path=PAPER_STATE_FILE if mode == "paper" else None,
        )

        self.timeframe = timeframe
        self.poll_seconds = poll_seconds
        self.health_port = health_port
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self.last_cycle_utc: str | None = None
        self.cycles_completed = 0
        self.pause_until_ts_ms: int = 0
        self.halted = False
        self.halt_reason: str | None = None
        self.last_decisions: dict[str, dict[str, Any]] = {}
        self.last_mid_prices: dict[str, float] = {}
        self.pending_entry_conf: dict[str, float] = {}
        self._last_nightly_day: int = -1

        if HALT_LOCK_FILE.exists():
            try:
                lock_data = json.loads(HALT_LOCK_FILE.read_text(encoding="utf-8"))
                self.halted = True
                self.halt_reason = str(lock_data.get("reason") or "DURABLE_HALT_LOCK_ACTIVE")
            except Exception:
                self.halted = True
                self.halt_reason = "DURABLE_HALT_LOCK_ACTIVE"

    def _persist_halt(self, reason: str) -> None:
        self.halted = True
        self.halt_reason = reason
        HALT_LOCK_FILE.write_text(
            json.dumps({"halted_at_utc": datetime.now(timezone.utc).isoformat(), "reason": reason}, indent=2),
            encoding="utf-8",
        )

    def _append_journal(self, event: dict[str, Any]) -> None:
        with JOURNAL_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")

    async def run_single_cycle(self) -> dict[str, Any]:
        if self._cycle_lock.locked():
            return self.health_payload(self.last_mid_prices)
        async with self._cycle_lock:
            return await self._run_single_cycle_locked()

    async def _run_single_cycle_locked(self) -> dict[str, Any]:
        """Execute reconciliation + parallel universe fetch + fast profit harvest + REFLEX + Hard Risk."""
        if self.halted:
            return self.health_payload()

        self.policy = self.registry.load_active()
        self.exchange.policy = self.policy

        try:
            await self.exchange.ensure_markets()
            server_ts_ms = await self.exchange.fetch_server_time_ms()
            local_ts_ms = int(time.time() * 1000)
            clock_offset_ms = server_ts_ms - local_ts_ms

            if self.scalp_scraper and (time.time() - self._last_universe_refresh_s) >= 180.0:
                self.setups = await discover_scalp_scraper_setups(self.exchange.exchange, top_n=32)
                self._last_universe_refresh_s = time.time()

            if self.exchange.mode in ("testnet", "live"):
                ex_pos = await self.exchange.sync_testnet_or_live_account()
            else:
                ex_pos = await self.exchange.fetch_exchange_positions_for_reconcile()
        except Exception as exc:
            logger.warning("Exchange pre-cycle connectivity warning (%s) — skipping cycle", type(exc).__name__)
            return self.health_payload()

        recon = reconcile_positions(self.exchange.positions, ex_pos)
        if recon.halt_trading:
            self._persist_halt(f"RECONCILIATION_MISMATCH: {recon.discrepancies}")
            await self.alerts.send("CRITICAL", self.halt_reason or "")
            return self.health_payload()

        tf_ms = int(self.exchange.exchange.parse_timeframe(self.timeframe) * 1000)

        btc_ret_24h = 0.0
        try:
            btc_bars = await self.exchange.fetch_closed_ohlcv("BTC/USDT:USDT", timeframe="1h", limit=30)
            if len(btc_bars) >= 25:
                btc_ret_24h = ((float(btc_bars[-1][4]) / float(btc_bars[-25][4])) - 1.0) * 100.0
        except Exception as exc:
            logger.warning("BTC regime anchor fetch warning: %s", type(exc).__name__)

        # Parallel bounded CCXT fetch across all candidate setups + any open positions outside active top-32
        sem = asyncio.Semaphore(8)
        symbol_feeds: dict[str, tuple[list[list[float]], dict[str, Any], float, float]] = {}
        mid_prices: dict[str, float] = {}

        setup_syms = {s.symbol for s in self.setups}
        extra_open_syms = [sym for sym in self.exchange.positions if sym not in setup_syms]

        async def _fetch_sym(sym: str, full_candles: bool) -> None:
            async with sem:
                try:
                    if full_candles:
                        ohlcv, ob, (funding_rate, qvol_24h) = await asyncio.gather(
                            self.exchange.fetch_closed_ohlcv(sym, timeframe=self.timeframe, limit=95),
                            self.exchange.fetch_orderbook_top10(sym),
                            self.exchange.fetch_funding_and_vol(sym),
                        )
                        symbol_feeds[sym] = (ohlcv, ob, funding_rate, qvol_24h)
                    else:
                        ob = await self.exchange.fetch_orderbook_top10(sym)
                    bids, asks = ob.get("bids") or [], ob.get("asks") or []
                    if bids and asks:
                        mid_prices[sym] = 0.5 * (float(bids[0][0]) + float(asks[0][0]))
                except Exception as exc:
                    logger.debug("Feed fetch skipped for %s (%s)", sym, type(exc).__name__)

        await asyncio.gather(
            *(_fetch_sym(s.symbol, True) for s in self.setups),
            *(_fetch_sym(osym, False) for osym in extra_open_syms),
        )
        self.last_mid_prices = dict(mid_prices)

        # 1. Evaluate SL / TP1(50% Bank + SL->BE) / TP2 across ALL open positions first!
        for sym in list(self.exchange.positions.keys()):
            m_px = mid_prices.get(sym)
            if m_px is None:
                continue
            br_fill = self.exchange.check_paper_protective_brackets(
                sym,
                m_px,
                fast_scrape=False,
                tp1_tp2_split=(self.scalp_scraper and self.exchange.mode == "paper"),
            )
            if br_fill is not None:
                won = 1.0 if float(br_fill.get("net_trade_pnl_usd") or 0.0) > 0 else 0.0
                conf_in = self.pending_entry_conf.pop(sym, 0.72)
                self._append_journal(
                    {
                        "ts_ms": br_fill["ts_ms"],
                        "event_type": "fill",
                        "symbol": sym,
                        "bracket_exit": br_fill["bracket_reason"],
                        "predicted_prob": conf_in,
                        "realized_outcome": won,
                    }
                )

        # 2. Evaluate REFLEX & Hard Risk Engine across active movers to fill up to 14 concurrent slots!
        cycle_decisions: dict[str, Any] = {}
        for setup in self.setups:
            if self.halted:
                break
            sym = setup.symbol
            if sym not in symbol_feeds:
                cycle_decisions[sym] = {"skipped": "feed_unavailable"}
                continue

            ohlcv, ob, funding_rate, qvol_24h = symbol_feeds[sym]
            try:
                raw_now_ms = int(time.time() * 1000)
                now_ms = max(raw_now_ms, raw_now_ms + clock_offset_ms)
                if ob.get("timestamp") is not None and 0 < (int(ob["timestamp"]) - now_ms) <= 500:
                    now_ms = int(ob["timestamp"])

                eq = self.exchange.mark_to_market_equity(mid_prices)
                daily_pnl_usd = eq - self.exchange.day_start_equity_usd
                step_sz, min_qty = self.exchange.get_symbol_step_and_min_qty(sym)

                snap = build_market_state_snapshot(
                    symbol=sym,
                    decision_ts_ms=now_ms,
                    local_clock_ts_ms=local_ts_ms,
                    exchange_server_ts_ms=server_ts_ms,
                    ohlcv_closed=ohlcv,
                    orderbook=ob,
                    funding_rate=funding_rate,
                    oi_change_pct=0.0,
                    btc_regime_ret_24h_pct=btc_ret_24h,
                    account_equity_usd=eq,
                    peak_equity_usd=self.exchange.peak_equity_usd,
                    daily_pnl_usd=daily_pnl_usd,
                    open_positions=self.exchange.positions,
                    setup=setup,
                    policy=self.policy,
                    candle_interval_ms=tf_ms,
                    day_start_equity_usd=self.exchange.day_start_equity_usd,
                )

                decision = await self.reflex.evaluate_candle(snap, setup, self.policy)

                # In scalp_scraper mode, apply the exact Predicted Trades Walk-Forward + Quality>=1 + Side-Balance filter
                # and disable premature SIGNAL_EXIT fee churn (let TP1->BE->TP2 brackets manage open trades!)
                wf_rejected: str | None = None
                if self.scalp_scraper and self.exchange.mode == "paper":
                    if snap.inv_side != 0:
                        decision = decision.model_copy(update={"action": "hold"})
                    elif decision.direction in ("long", "short"):
                        if decision.setup_quality < 1 or decision.direction_confidence < 0.66:
                            wf_rejected = f"PREDICTOR_QUALITY_GATE (q={decision.setup_quality}, c={decision.direction_confidence:.2f})"
                        else:
                            same_side_cnt = sum(
                                1 for p in self.exchange.positions.values() if p.get("side") == decision.direction
                            )
                            if same_side_cnt >= 6:
                                wf_rejected = f"SIDE_CORRELATION_CAP ({same_side_cnt}/6 {decision.direction}s)"
                            else:
                                candle_dicts = [
                                    {"open": b[1], "high": b[2], "low": b[3], "close": b[4], "volume": b[5]}
                                    for b in ohlcv
                                ]
                                wf_stats = predictor_walk_forward_check(
                                    candle_dicts, side=decision.direction.upper(), horizon_bars=16
                                )
                                if (
                                    float(wf_stats.get("posterior_win_prob", 0.0)) < 0.55
                                    or float(wf_stats.get("avg_r", 0.0)) < 0.20
                                ):
                                    wf_rejected = (
                                        f"WALK_FORWARD_FILTER (wr={wf_stats.get('win_rate_pct')}%, avgR={wf_stats.get('avg_r')})"
                                    )

                if wf_rejected:
                    decision = decision.model_copy(update={"action": "hold", "direction": "neutral"})

                gate = self.risk.evaluate(
                    state=snap,
                    decision=decision,
                    setup=setup,
                    policy=self.policy,
                    account_equity_usd=eq,
                    quote_volume_24h_usd=qvol_24h,
                    step_size=step_sz,
                    min_qty=min_qty,
                    exploration=self.paper_explore and self.exchange.mode == "paper",
                    scalp_scraper=self.scalp_scraper and self.exchange.mode == "paper",
                )
                if wf_rejected and not gate.approved:
                    gate = gate.__class__(
                        approved=False,
                        order=None,
                        reject_reason=wf_rejected,
                    )

                if gate.kill_switch_triggered:
                    await self.exchange.flatten_all_positions(mid_prices)
                    self._persist_halt(gate.reject_reason or "KILL_SWITCH_DRAWDOWN")
                    await self.alerts.send("CRITICAL", f"Kill switch flattened all positions & locked halt: {self.halt_reason}")
                    break

                if gate.escalate_to_brain:
                    # Only pause the whole portfolio if BTC macro crashes (<-8%) or daily loss hits;
                    # single-altcoin high volatility skips only that altcoin without freezing other slots!
                    is_global_crisis = (
                        gate.escalation_reason == "daily_loss_limit_reached"
                        or btc_ret_24h <= -8.0
                        or not self.scalp_scraper
                    )
                    if is_global_crisis:
                        self.pause_until_ts_ms = max(self.pause_until_ts_ms, now_ms + 30 * 60 * 1000)
                        await self.alerts.send("WARN", f"Escalation on {sym}: {gate.escalation_reason}")

                is_paused = now_ms < self.pause_until_ts_ms
                fill_rec = None
                if gate.approved and gate.order is not None and (not is_paused or gate.order.reduce_only):
                    fill_rec = await self.exchange.execute_validated_order(gate.order)
                    if gate.order.reduce_only:
                        net_res = float(fill_rec.get("net_trade_pnl_usd") or 0.0)
                        conf_in = self.pending_entry_conf.pop(sym, decision.direction_confidence)
                        self._append_journal(
                            {
                                "ts_ms": now_ms,
                                "event_type": "fill",
                                "symbol": sym,
                                "order": fill_rec,
                                "predicted_prob": conf_in,
                                "realized_outcome": 1.0 if net_res > 0 else 0.0,
                            }
                        )
                    else:
                        self.pending_entry_conf[sym] = decision.direction_confidence
                        self._append_journal(
                            {
                                "ts_ms": now_ms,
                                "event_type": "fill",
                                "symbol": sym,
                                "decision": decision.model_dump(mode="json"),
                                "order": fill_rec,
                                "predicted_prob": decision.direction_confidence,
                                "realized_outcome": None,
                            }
                        )
                else:
                    self._append_journal(
                        {
                            "ts_ms": now_ms,
                            "event_type": "miss",
                            "symbol": sym,
                            "reject_reason": "RISK_PAUSED_COOLDOWN" if (is_paused and gate.approved) else gate.reject_reason,
                            "predicted_prob": decision.direction_confidence,
                            "realized_outcome": None,
                        }
                    )

                cycle_decisions[sym] = {
                    "mid": round(snap.mid, 6),
                    "spread_bps": round(snap.spread_bps, 2),
                    "regime": decision.regime,
                    "direction": decision.direction,
                    "confidence": decision.direction_confidence,
                    "quality": decision.setup_quality,
                    "action": decision.action,
                    "latency_ms": decision.latency_ms,
                    "gate_approved": gate.approved and not is_paused,
                    "gate_reason": "RISK_PAUSED_COOLDOWN" if (is_paused and gate.approved) else gate.reject_reason,
                    "fill": fill_rec,
                }
            except StateEngineError as se:
                cycle_decisions[sym] = {"blocked_by_state_engine": str(se)}
            except Exception as exc:
                cycle_decisions[sym] = {"error": type(exc).__name__}

        utc_now = datetime.now(timezone.utc)
        day_ordinal = utc_now.toordinal()
        if utc_now.hour == 0 and self._last_nightly_day != day_ordinal:
            self._last_nightly_day = day_ordinal
            wf_ok = True
            try:
                core_setups = get_compiled_finalists()[:3]
                btc_bars_4h = await self.exchange.fetch_closed_ohlcv("BTC/USDT:USDT", timeframe="4h", limit=180)
                sym_4h = {
                    s.symbol: await self.exchange.fetch_closed_ohlcv(s.symbol, timeframe="4h", limit=180)
                    for s in core_setups
                }
                wf_res = await run_walk_forward_backtest(
                    symbol_ohlcv=sym_4h,
                    btc_ohlcv=btc_bars_4h,
                    setups=core_setups,
                    policy=self.policy,
                    warmup_bars=35,
                )
                wf_ok = wf_res.max_drawdown_pct < 15.0
            except Exception:
                wf_ok = False
            rep = run_nightly_self_improvement(
                journal_path=JOURNAL_FILE, registry=self.registry, walk_forward_passed=wf_ok
            )
            await self.alerts.send(
                "NIGHTLY",
                f"Brier={rep.brier_score:.4f} | v{rep.current_version}->v{rep.proposed_policy.version} | {'; '.join(rep.notes)}",
            )

        self.cycles_completed += 1
        self.last_cycle_utc = utc_now.isoformat()
        self.last_decisions = cycle_decisions
        return self.health_payload(mid_prices)

    def health_payload(self, mid_prices: dict[str, float] | None = None) -> dict[str, Any]:
        eq = self.exchange.mark_to_market_equity(mid_prices or self.last_mid_prices or {})
        now_ms = int(time.time() * 1000)
        closed = self.exchange.closed_trades
        wins = sum(1 for t in closed if float(t.get("net_pnl_usd", 0.0)) > 0)
        losses = sum(1 for t in closed if float(t.get("net_pnl_usd", 0.0)) <= 0)
        realized_net = round(sum(float(t.get("net_pnl_usd", 0.0)) for t in closed), 4)
        max_pos = SCALP_SCRAPER_MAX_POSITIONS if self.scalp_scraper else self.policy.max_open_positions
        return {
            "ok": not self.halted,
            "mode": self.exchange.mode,
            "paper_explore": self.paper_explore,
            "scalp_scraper": self.scalp_scraper,
            "timeframe": self.timeframe,
            "poll_seconds": self.poll_seconds,
            "live_gate_approved": self.exchange.live_gate_approved,
            "reflex_provider": self.reflex.provider.name,
            "progress_md_loaded": self.progress_loaded,
            "policy_version": self.policy.version,
            "started_at_utc": self.started_at_utc,
            "last_cycle_utc": self.last_cycle_utc,
            "cycles_completed": self.cycles_completed,
            "equity_usd": eq,
            "cash_usd": round(self.exchange.cash_usd, 4),
            "peak_equity_usd": self.exchange.peak_equity_usd,
            "day_start_equity_usd": self.exchange.day_start_equity_usd,
            "open_positions_count": len(self.exchange.positions),
            "max_open_positions": max_pos,
            "open_positions": self.exchange.positions,
            "closed_trades_count": len(closed),
            "wins": wins,
            "losses": losses,
            "realized_net_pnl_usd": realized_net,
            "closed_trades": closed[:35],
            "paused_new_risk": now_ms < self.pause_until_ts_ms,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "market_regime_anchor": MARKET_REGIME_SUMMARY["macro_regime"],
            "universe_size": len(self.setups),
            "last_decisions": self.last_decisions,
        }

    async def serve_forever(self) -> None:
        app = web.Application()
        app.router.add_get("/", self._handle_dashboard_html)
        app.router.add_get("/healthz", self._handle_healthz)
        app.router.add_get("/status", self._handle_healthz)
        app.router.add_post("/scan-now", self._handle_scan_now)
        app.router.add_post("/harvest-green", self._handle_harvest_green)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", self.health_port)
        await site.start()
        logger.info(
            "24/7 Trading Agent Runtime started (%s mode, scalp_scraper=%s, $%.2f equity) — UI on http://127.0.0.1:%d",
            self.exchange.mode,
            self.scalp_scraper,
            self.exchange.cash_usd,
            self.health_port,
        )
        try:
            while True:
                if not self.halted:
                    await self.run_single_cycle()
                await asyncio.sleep(self.poll_seconds)
        finally:
            await self.exchange.close()
            await runner.cleanup()

    async def _handle_healthz(self, _req: web.Request) -> web.Response:
        payload = self.health_payload()
        code = 200 if payload["ok"] else 503
        return web.json_response(payload, status=code)

    async def _handle_scan_now(self, _req: web.Request) -> web.Response:
        payload = await self.run_single_cycle()
        return web.json_response(payload)

    async def _handle_harvest_green(self, _req: web.Request) -> web.Response:
        closed = self.exchange.harvest_all_green_paper_positions(self.last_mid_prices)
        payload = self.health_payload()
        payload["harvested_count"] = len(closed)
        return web.json_response(payload)

    async def _handle_dashboard_html(self, _req: web.Request) -> web.Response:
        html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>24/7 Fast Mini-Scalp Profit Scraper — Live Runtime (:8090)</title>
  <style>
    :root { --bg:#0b0e11; --panel:#151922; --border:#262e3d; --txt:#eaecef; --muted:#848e9c; --bull:#0ecb81; --bear:#f6465d; --acc:#f0b90b; }
    * { box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',system-ui,sans-serif; }
    body { background:var(--bg); color:var(--txt); padding:18px 24px; }
    .mono { font-family:'JetBrains Mono',Consolas,monospace; }
    header { display:flex; justify-content:space-between; align-items:center; padding-bottom:12px; border-bottom:1px solid var(--border); margin-bottom:14px; gap:12px; flex-wrap:wrap; }
    h1 { font-size:17px; font-weight:700; display:flex; align-items:center; gap:9px; flex-wrap:wrap; }
    .pill { font-size:11px; padding:4px 8px; border-radius:4px; font-weight:600; background:#1e2433; border:1px solid var(--border); }
    .pill.ok { color:var(--bull); border-color:rgba(14,203,129,.4); }
    .pill.warn { color:var(--acc); border-color:rgba(240,185,11,.4); }
    .pill.bad { color:var(--bear); border-color:rgba(246,70,93,.4); }
    .btn { background:var(--acc); color:#111; border:none; padding:7px 12px; border-radius:5px; font-weight:700; cursor:pointer; font-size:12px; text-decoration:none; }
    .btn.green { background:var(--bull); color:#08140e; }
    .btn.sec { background:#1e2433; color:var(--txt); border:1px solid var(--border); }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:9px; margin-bottom:14px; }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:7px; padding:11px 13px; }
    .lbl { font-size:10.5px; color:var(--muted); text-transform:uppercase; margin-bottom:4px; }
    .val { font-size:18px; font-weight:700; }
    .split { display:grid; grid-template-columns:1.15fr 0.85fr; gap:12px; margin-bottom:14px; }
    @media (max-width:1100px) { .split { grid-template-columns:1fr; } }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th, td { padding:7px 8px; text-align:left; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-size:10.5px; text-transform:uppercase; }
    .bull { color:var(--bull); } .bear { color:var(--bear); } .muted { color:var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>⚡ 24/7 Fast Mini-Scalp Scraper <span id="st-badge" class="pill ok mono">PAPER SCRAPER</span> <span id="gate-badge" class="pill warn mono">LIVE GATE: LOCKED</span></h1>
      <div class="muted mono" style="font-size:11px;margin-top:4px" id="sub-hdr">Connecting to :8090/status...</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <button class="btn green" id="btn-harvest">💰 Harvest All Green Now</button>
      <button class="btn" id="btn-scan">↻ Scan &amp; Scrape Now</button>
      <a class="btn sec mono" href="/status" target="_blank">{ } Raw JSON</a>
      <a class="btn sec" href="http://127.0.0.1:8000" target="_blank">Open PerpPulse RTX 4060 GUI (:8000) →</a>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="lbl">Live Demo Equity</div><div class="val mono" id="k-eq">$100.00</div></div>
    <div class="card"><div class="lbl">Realized Scraped Profit</div><div class="val mono" id="k-real">$0.000</div></div>
    <div class="card"><div class="lbl">Closed Mini-Scalps</div><div class="val mono" id="k-wl">0W - 0L</div></div>
    <div class="card"><div class="lbl">Active Mini-Trades</div><div class="val mono bull" id="k-pos">0 / 14</div></div>
    <div class="card"><div class="lbl">Speed &amp; Universe</div><div class="val mono" style="font-size:13.5px" id="k-spd">5m • 10s Tick</div></div>
    <div class="card"><div class="lbl">Cycles Run</div><div class="val mono" id="k-cyc">0</div></div>
  </section>

  <div class="split">
    <div class="card">
      <div class="lbl" style="margin-bottom:8px">Active Concurrent Mini-Trades (Auto-Harvests Green on 70% Trail or &ge;60s Net Profit)</div>
      <table>
        <thead>
          <tr><th>Pair</th><th>Side</th><th>Notional</th><th>Entry → Live</th><th>SL / TP</th><th>Net PnL (After Fees)</th></tr>
        </thead>
        <tbody id="pos-tbody"><tr><td colspan="6" class="muted">Opening mini-scalps...</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <div class="lbl" style="margin-bottom:8px">Closed Profit-Scrape Ledger (Net After Fees)</div>
      <table>
        <thead>
          <tr><th>Pair</th><th>Side</th><th>Hold</th><th>Net PnL</th><th>Exit Reason</th></tr>
        </thead>
        <tbody id="closed-tbody"><tr><td colspan="5" class="muted">Waiting for first closed mini-scalp...</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="lbl" style="margin-bottom:8px">Live 32-Mover Market Scanner — Per-Tick REFLEX &amp; Gate Status</div>
    <table>
      <thead>
        <tr><th>Symbol</th><th>Mid</th><th>Spread</th><th>Regime</th><th>Direction</th><th>Conf</th><th>Gate Status</th><th>Latency</th></tr>
      </thead>
      <tbody id="dec-tbody"><tr><td colspan="8" class="muted">Scanning Binance USDⓈ-M movers...</td></tr></tbody>
    </table>
  </div>

  <script>
    async function refresh() {
      try {
        const r = await fetch('/status');
        const d = await r.json();
        const modeTag = d.scalp_scraper ? 'FAST 14-SLOT SCRAPER' : (d.paper_explore ? 'EXPLORATION' : d.mode.toUpperCase());
        document.getElementById('st-badge').textContent = d.halted ? 'HALTED (' + d.halt_reason + ')' : ('PAPER • ' + modeTag);
        document.getElementById('st-badge').className = 'pill mono ' + (d.halted ? 'bad' : 'ok');
        document.getElementById('gate-badge').textContent = d.live_gate_approved ? 'LIVE GATE: APPROVED' : 'LIVE GATE: LOCKED';
        document.getElementById('sub-hdr').textContent = `Scanning ${d.universe_size || 0} Liquid Binance Movers | Poll: every ${d.poll_seconds}s on ${d.timeframe} candles | Last Tick: ${d.last_cycle_utc || 'running...'}`;
        document.getElementById('k-eq').textContent = '$' + Number(d.equity_usd || 0).toFixed(3);
        const rNet = Number(d.realized_net_pnl_usd || 0);
        const rEl = document.getElementById('k-real');
        rEl.textContent = (rNet >= 0 ? '+$' : '-$') + Math.abs(rNet).toFixed(3);
        rEl.className = 'val mono ' + (rNet >= 0 ? 'bull' : 'bear');
        document.getElementById('k-wl').textContent = `${d.wins || 0}W - ${d.losses || 0}L (${d.closed_trades_count || 0})`;
        document.getElementById('k-pos').textContent = `${d.open_positions_count || 0} / ${d.max_open_positions || 14}`;
        document.getElementById('k-spd').textContent = `${d.timeframe} • ${d.poll_seconds}s (${d.universe_size || 0}c)`;
        document.getElementById('k-cyc').textContent = String(d.cycles_completed || 0);

        const posEntries = Object.values(d.open_positions || {});
        const ptb = document.getElementById('pos-tbody');
        if (posEntries.length) {
          ptb.innerHTML = posEntries.map(p => {
            const netU = Number(p.unrealized_net_usd || 0);
            const cls = netU >= 0 ? 'bull' : 'bear';
            const sh = p.be_locked ? ' 🛡️BE+' : '';
            return `<tr class="mono">
              <td><strong>${p.symbol.split('/')[0]}</strong>${sh}</td>
              <td class="${p.side === 'long' ? 'bull' : 'bear'}"><strong>${(p.side||'').toUpperCase()}</strong></td>
              <td>$${Number(p.notional_usd || 0).toFixed(1)}</td>
              <td>${p.entry_price} → ${p.last_mark_price || p.entry_price}</td>
              <td class="muted">${p.stop_loss_price} / ${p.take_profit_price}</td>
              <td class="${cls}"><strong>${netU >= 0 ? '+$' : '-$'}${Math.abs(netU).toFixed(4)}</strong></td>
            </tr>`;
          }).join('');
        } else {
          ptb.innerHTML = '<tr><td colspan="6" class="muted">Scanning movers to deploy next mini-trades...</td></tr>';
        }

        const closed = d.closed_trades || [];
        const ctb = document.getElementById('closed-tbody');
        if (closed.length) {
          ctb.innerHTML = closed.slice(0, 14).map(t => {
            const np = Number(t.net_pnl_usd || 0);
            return `<tr class="mono">
              <td><strong>${(t.symbol||'').split('/')[0]}</strong></td>
              <td class="${t.side === 'long' ? 'bull' : 'bear'}">${(t.side||'').toUpperCase()}</td>
              <td>${t.held_sec}s</td>
              <td class="${np >= 0 ? 'bull' : 'bear'}"><strong>${np >= 0 ? '+$' : '-$'}${Math.abs(np).toFixed(4)}</strong></td>
              <td class="muted">${t.reason}</td>
            </tr>`;
          }).join('');
        }

        const entries = Object.entries(d.last_decisions || {});
        const dtb = document.getElementById('dec-tbody');
        if (entries.length) {
          dtb.innerHTML = entries.map(([sym, x]) => {
            if (x.error || x.blocked_by_state_engine || x.skipped) {
              return `<tr><td class="mono"><strong>${sym}</strong></td><td colspan="7" class="muted mono">${x.blocked_by_state_engine || x.error || x.skipped}</td></tr>`;
            }
            const dirCls = x.direction === 'long' ? 'bull' : (x.direction === 'short' ? 'bear' : 'muted');
            return `<tr class="mono">
              <td><strong>${sym.split('/')[0]}</strong></td>
              <td>$${x.mid}</td>
              <td>${x.spread_bps} bps</td>
              <td>${x.regime}</td>
              <td class="${dirCls}"><strong>${(x.direction || '').toUpperCase()}</strong></td>
              <td>${(Number(x.confidence || 0) * 100).toFixed(1)}%</td>
              <td class="${x.gate_approved ? 'bull' : 'muted'}">${x.gate_approved ? 'OPENED SLOT' : (x.gate_reason || 'HOLD')}</td>
              <td>${x.latency_ms} ms</td>
            </tr>`;
          }).join('');
        }
      } catch (e) { console.error(e); }
    }
    document.getElementById('btn-scan').addEventListener('click', async () => {
      const b = document.getElementById('btn-scan');
      b.textContent = 'Scanning...';
      await fetch('/scan-now', { method: 'POST' });
      b.textContent = '↻ Scan & Scrape Now';
      refresh();
    });
    document.getElementById('btn-harvest').addEventListener('click', async () => {
      await fetch('/harvest-green', { method: 'POST' });
      refresh();
    });
    refresh();
    setInterval(refresh, 3000);
  </script>
</body>
</html>"""
        return web.Response(text=html, content_type="text/html")


async def _main_async(args: argparse.Namespace) -> None:
    rt = AutonomousTradingRuntime(
        mode=args.mode,
        paper_balance_usd=args.balance,
        timeframe=args.timeframe,
        poll_seconds=args.poll_seconds,
        health_port=args.health_port,
        paper_explore=args.paper_explore,
        scalp_scraper=args.scalp_scraper,
    )
    if args.once:
        try:
            summary = await rt.run_single_cycle()
            print(json.dumps(summary, indent=2))
        finally:
            await rt.exchange.close()
    else:
        await rt.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="24/7 Autonomous Crypto Trading Agent Runtime")
    parser.add_argument("--mode", default=os.getenv("AGENT_MODE", "paper"), choices=["paper", "testnet", "live"])
    parser.add_argument("--balance", type=float, default=float(os.getenv("PAPER_BALANCE_USD", "100.0")))
    parser.add_argument("--timeframe", default=os.getenv("AGENT_TIMEFRAME", "5m"))
    parser.add_argument("--poll-seconds", type=float, default=float(os.getenv("AGENT_POLL_SECONDS", "10.0")))
    parser.add_argument("--health-port", type=int, default=int(os.getenv("AGENT_HEALTH_PORT", "8090")))
    parser.add_argument("--once", action="store_true", help="Run one live cycle and print JSON status")
    parser.add_argument(
        "--paper-explore",
        action="store_true",
        default=os.getenv("PAPER_EXPLORE", "false").strip().lower() == "true",
        help="PAPER ONLY: relaxed entry gate (quality>=1, conf>0.65) at half risk",
    )
    parser.add_argument(
        "--scalp-scraper",
        action="store_true",
        default=os.getenv("SCALP_SCRAPER", "false").strip().lower() == "true",
        help="PAPER ONLY: 14 concurrent 5m mini-scalps across top 32 movers with fast green profit scraping",
    )
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
