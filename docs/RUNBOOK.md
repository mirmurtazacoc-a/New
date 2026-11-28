# Phase 6: 24/7 Operations Runbook (`trading_agent`)

## 1. Boot & Health Verification

### Option A — Docker Compose (Recommended Production 24/7 Host)
Requires Docker Engine + Compose v2 (`restart: unless-stopped` survives host reboots):
```bash
docker compose up -d --build
curl http://127.0.0.1:8090/healthz
docker compose logs -f crypto-trading-agent
```

### Option B — Local Python Supervisor (Windows / Linux Without Docker)
```powershell
.\.venv\Scripts\python.exe -m trading_agent.runtime --mode paper --balance 100 --timeframe 1h --poll-seconds 60 --health-port 8090
# Probe live healthcheck:
Invoke-RestMethod http://127.0.0.1:8090/healthz
```

## 2. Environment Variables (`.env` — Outside Git, Never Printed)
- `AGENT_MODE`: `paper` (default), `testnet`, or `live`.
- `PAPER_BALANCE_USD`: `100.0`
- `LIVE_GATE_APPROVED`: `false` (keep `false` until explicit human sign-off).
- `BINANCE_API_KEY` / `BINANCE_API_SECRET`: Trading-only, **Withdrawals OFF**, IP-whitelisted.
- `JEV_API_KEY` / `JEV_API_URL`: Optional Jev by TypeSafe REFLEX provider.
- `ANTHROPIC_API_KEY`: Optional Claude Haiku 5.5 structured-output REFLEX provider.
- `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`: Optional real-time fill, escalation, and kill-switch alerts.

## 3. Incident Recovery Procedures

### A. 15% Drawdown Kill Switch (`KILL_SWITCH_DRAWDOWN`)
- `/healthz` returns HTTP `503` with `"halted": true`.
- Inspect `data/agent/journal.jsonl` and exchange positions.
- Do **not** restart blindly; diagnose regime/slippage drift, run walk-forward check, and reset peak/paper state deliberately.

### B. Reconciliation Mismatch (`RECONCILIATION_MISMATCH`)
- Triggered when local `open_positions` diverges from `exchange.fetch_positions()` by side or `>1%` quantity.
- Flatten or sync stray orders manually on Binance Testnet/Live before clearing halt.

### C. Rolling Back a Nightly Policy Update
Nightly Brier calibration writes `data/agent/policies/policy_vNNN.json` and `active_paper_policy.json` (never auto-promoting to `approved_live`). To roll back immediately:
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from trading_agent.self_improvement import PolicyRegistry; r = PolicyRegistry(Path('data/agent/policies')); print(r.rollback_to_parent())"
```

## 4. Unlocking Testnet -> Live Gate
1. Verify `>= 2` weeks of clean `paper` / `testnet` execution with Brier score `<= 0.20` and zero reconciliation mismatches.
2. Provision a dedicated Binance Futures API key (**Enable Futures ONLY**, **Enable Withdrawals OFF**, strict IP whitelist).
3. Test order lifecycle in `--mode testnet` first.
4. Only after explicit owner approval, set `LIVE_GATE_APPROVED=true` and `AGENT_MODE=live` in `.env`.
