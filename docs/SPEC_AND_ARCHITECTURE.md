# Phase 1 & 2: System Specification & Architecture (`trading_agent`)

## 1. System Specification
- **Objective**: 24/7 autonomous crypto trading runtime on **Binance USDⓈ-M Perpetuals** via **CCXT** (`$100.00` initial Paper equity, `2x` max isolated leverage).
- **Live Gate Policy**: Starts strictly in `PAPER` mode (`LIVE_GATE_APPROVED=false`). Live order routing requires explicit user sign-off AND trading-only, withdrawal-disabled, IP-whitelisted API credentials stored outside git (`.env`).
- **Two-Layer Separation**:
  1. **BRAIN (Offline / Nightly / Orchestrator)**: Performs macro regime synthesis, fundamental/catalyst screening (`5–10` asymmetric finalists), walk-forward benchmarking against holding BTC, and nightly Brier-score policy calibration with versioned rollback.
  2. **REFLEX (Per-Candle Judge)**: Consumes a single strict-causal numeric `MarketStateSnapshot` (`< 400` tokens) and returns a typed `ReflexDecision` (`buy` / `sell` / `hold`, `regime`, `direction`, `direction_confidence`, `toxic_flow`, `setup_quality`, `risk_state`).
     - Primary adapter: **Jev by TypeSafe** (`JevReflexProvider`).
     - Fallback LLM adapter: **Claude Haiku 5.5** (`ClaudeHaikuReflexProvider`, low effort, JSON schema structured output).
     - Deterministic zero-key adapter: **Calibrated Linear-Logistic Judge** (`DeterministicCalibratedReflexProvider`) behind the identical `ReflexProvider` protocol.
     - **Latency Rule**: Measured via monotonic clock (`time.perf_counter()`); any decision exceeding `max_latency_ms` marks the candle `SKIPPED_LATE` and forces `hold`.

## 2. Architecture & Data Flow

```
Binance USDⓈ-M (CCXT Public / Testnet / Live)
       │  (Order Book Top-10, 1H/4H OHLCV, Funding, OI, Server Time)
       ▼
┌──────────────────────────────────────────────────────────┐
│ STATE ENGINE (trading_agent/state_engine.py)             │
│ • Causal timestamp gate (feed_ts <= decision_ts)         │
│ • Staleness, NaN/Inf, and clock-skew (>2500ms) guards    │
│ • Computes mid, spread_bps, obi_10, vol, exposure, DD    │
│ • Serializes compact numeric snapshot (< 400 tokens)     │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ REFLEX JUDGE (trading_agent/reflex.py)                   │
│ • Evaluates snapshot + FinalistSetupSchema               │
│ • Enforces latency budget; skips candle on miss          │
│ • Outputs typed ReflexDecision (no sizes, no orders)     │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ HARD RISK & SIZING ENGINE (trading_agent/risk_engine.py) │
│ • Escalates & pauses risk if conf < 0.60 or 'crisis'     │
│ • Entry gate: quality >= 2, conf > 0.80, risk == 'safe'  │
│ • Quarter-Kelly sizer capped at 2% account risk/trade    │
│ • Hard caps: 5% daily loss, 3 positions, 2x lev, 15% DD  │
│ • Liquidity, slippage, MIN_NOTIONAL & reconciliation     │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ CCXT EXECUTION & JOURNAL (trading_agent/exchange_ccxt.py)│
│ • Paper fill simulator (book slippage + fees) / Testnet  │
│ • Logs fills & misses to journal.jsonl -> Nightly Brier  │
└──────────────────────────────────────────────────────────┘
```

## 3. Approval Gates
1. **Spec & Intake Gate**: Completed (Binance USDⓈ-M Perps, `$100` Paper balance, Paper/Testnet start).
2. **Test & Benchmark Gate**: All unit/integration tests pass; walk-forward results vs. Buy-and-Hold BTC reported transparently after fees and slippage.
3. **Nightly Policy Promotion Gate**: Any parameter update from `self_improvement.py` is staged as `policy_vNNN.json` with rollback and requires walk-forward + regression pass before Paper deployment, and explicit human approval before Live.
4. **Live Capital Gate**: Locked (`LIVE_GATE_APPROVED=false`).
