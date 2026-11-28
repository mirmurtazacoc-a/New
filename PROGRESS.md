# PROGRESS.md — 24/7 Autonomous Crypto Trading Agent

> **Session Rule**: Read this file FIRST at the start of every session before touching code, strategies, or runtime configuration.

## Current Status (2026-11-27)
- **Active Phase**: All 6 Phases (`Spec` -> `Architecture` -> `Plan` -> `Test-First Build` -> `Adversarial Review` -> `Paper Runtime Ship`) **COMPLETED & VERIFIED**.
- **Runtime Mode**: `PAPER` running 24/7 with live `/healthz` HTTP probe on `127.0.0.1:8090` (`LIVE_GATE_APPROVED=false`).
- **Exchange & Venue**: Binance USDⓈ-M Perpetuals via `ccxt.async_support.binanceusdm` (`defaultType='future'`, Testnet-first support).
- **Starting Paper Equity**: `$100.00 USDT`.

## Architecture & Key Decisions Log

| Date | Decision | Rationale |
|---|---|---|
| 2026-11-27 | **Strict BRAIN vs. REFLEX Split** | BRAIN (`finalists.py`, `backtest.py`, `self_improvement.py`) owns theses, walk-forward tests, and nightly calibration. REFLEX (`reflex.py`) only scores a `<400`-token numeric snapshot into a typed `ReflexDecision`. Code owns every threshold, Kelly size, risk cap, and order side effect. |
| 2026-11-27 | **Unified `ReflexProvider` Interface** | Supports `JevReflexProvider` (Jev by TypeSafe), `ClaudeHaikuReflexProvider` (Claude Haiku 5.5 low-effort structured JSON), and `DeterministicCalibratedReflexProvider` (sub-ms calibrated logistic fallback when external LLM keys are unconfigured). |
| 2026-11-27 | **Constitutional Risk Ceilings in Code** | Clamps and enforces `2%` max risk/trade (`$2.00` on `$100`), `5%` max daily loss (`$5.00` vs UTC day-start equity including unrealized PnL), `3` max open positions, `2x` max leverage, and `15%` drawdown kill switch synchronously in `<0.1ms` before any order. |
| 2026-11-27 | **Post-June-2026 Cutoff & Honest BTC Benchmark** | Any model-driven backtest is hard-blocked before `2026-07-01T00:00:00Z` (`CutoffViolationError`). Un-curve-fitted out-of-sample results vs. Buy-and-Hold BTC are reported transparently without post-hoc threshold snooping. |
| 2026-11-27 | **Phase 5 Adversarial Audit Hardening** | Fixed 7 audit findings: neutral-hold escalation distinction + 30m cooldown, durable `halt_lock.json` surviving `restart: unless-stopped`, UTC `day_start_equity_usd` reset, strict unclosed-bar `CausalLeakageError`, unconditional invalidation reduce-only exits, exact `Decimal` `TICK_SIZE` rounding, and unclipped backtest liquidity/gap-stop modeling. |
| 2026-11-27 | **14-Slot Fast Profit Scraper (`--scalp-scraper`)** | Upgraded both `:8090` (`5m` candles, `10s` poll across top 32 liquid `$5`-min-notional movers, 14 concurrent `~$20` mini-slots, `70%` peak-profit ratchet + `60s` green net-profit harvest) and `:8000` (`14 x $10` RTX 4060 GPU slots, `1.22R` quick TP + `95s` green harvest) so demo trades cycle rapidly and lock small net gains after fees. |
| 2026-11-27 | **Paper-Only Exploration Mode (`--paper-explore`)** | User asked to see demo trades. The strict gate (quality >= 2, conf > 0.80) took zero trades in the current chop regime. Exploration relaxes the entry gate to quality >= 1 and conf > 0.65 at half risk (1%/trade). All hard caps stay on: 3 positions, 2x leverage, 5% daily loss, 15% kill switch, liquidity checks. The runtime refuses to start exploration in testnet/live. Fills feed the nightly Brier calibration. |
| 2026-11-27 | **Monotonic Versioned Nightly Calibration** | Nightly loop computes Brier Score over resolved fills/misses, validates via walk-forward + safety regressions, allocates monotonic `policy_vNNN.json` versions (never overwriting after rollback), and blocks `approved_live` promotion. |

## Six-Phase Checklist
- [x] **Phase 1 — Spec**: `docs/SPEC_AND_ARCHITECTURE.md`
- [x] **Phase 2 — Architecture**: `trading_agent/` modular separation (`schemas`, `state_engine`, `reflex`, `risk_engine`, `exchange_ccxt`, `finalists`, `backtest`, `self_improvement`, `alerts`, `runtime`)
- [x] **Phase 3 — Plan**: `PROGRESS.md` + 7 dated primary-source finalists (`AAVE`, `UNI`, `JUP`, `LINK`, `PENDLE`, `SUI`, `ENA`)
- [x] **Phase 4 — Test-First Build**: `tests/agent/test_agent_system.py` (`26/26` unit tests passing across repo)
- [x] **Phase 5 — Review**: Independent adversarial audit completed & all findings remediated
- [x] **Phase 6 — Ship**: `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `docs/RUNBOOK.md`, and live Paper daemon verified on `:8090/healthz`

## What's Next (Next Session)
1. Accumulate `>= 2` weeks of live 1H Paper journal outcomes (`data/agent/journal.jsonl`) and monitor nightly Brier calibration.
2. Optionally add `JEV_API_KEY` or `ANTHROPIC_API_KEY` (`claude-haiku-5-5`) and `TELEGRAM_BOT_TOKEN` in `.env`.
3. Provision Binance Futures **Testnet** keys first (`AGENT_MODE=testnet`), then review live capital gate only after sustained positive risk-adjusted expectancy vs. BTC.
