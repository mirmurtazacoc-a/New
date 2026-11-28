# PerpPulse 15M/1H Execution Cockpit & Auto-Discovery Market Radar

Local institutional-grade Binance USDⓈ-M Perpetual Futures trading analysis terminal built on **Python 3.12 (`aiohttp` + `asyncio`)** and **TradingView Lightweight Charts**.

## Architectural Rules
- **Dual-Tab Workspace with Shared Header & Scanner Drawer**:
  - **Tab 1 (`15m / 1H Analysis` — Default)**: Synced **15m** & **1H** charts (`MA7/25/99` + `Session VWAP`), silent **4H/1D** background S/R projection, Sweeps/BOS/FVGs, Play A/B (`>= 1:2` R:R), and `1%` Isolated Position Sizer.
  - **Tab 2 (`3m / 5m Scalping` — Extra Tab)**: Synced **3m** & **5m** charts + live **CVD** sub-pane, silent **15m/1H/4H** guardrails, `EMA(9/21) + VWAP`, Top-10 Order Book Imbalance (`OBI`), Spread Guard (`> 0.04%`), Fee-Adjusted Scalp Sizer (`0.5%` risk, Maker `0.02%` / Taker `0.05%` + BNB `10%` discount), and Stale-Trade / 3-Loss Tilt Cooldown Guard.
  - **On-Demand High-Frequency Streams**: `wss://fstream.binance.com/market/stream` (`kline_3m`, `kline_5m`, `aggTrade`) and `wss://fstream.binance.com/public/stream` (`bookTicker`, `depth10@100ms`) stream **only** while Tab 2 is active and unsubscribe immediately when switching back to Tab 1.
- **Two-Tier Auto-Discovery Market Radar (`backend/market_radar.py`)**:
  - **Tier 1 (Zero REST Weight)**: Single routed `/market/stream` WebSocket consuming `!ticker@arr`, `!markPrice@arr@1s`, and `!forceOrder@arr` across all active `USDT` `PERPETUAL` contracts (`COIN-M` and non-trading pairs excluded).
  - **Tier 2 (Dynamic 30-Coin Pool)**: Promotes Pinned Watchlist + Live Squeezes + Top Gainers/Losers + Volume Leaders into dynamic `<symbol>@kline_15m` streams and staggered 4H/1D S/R + OI deep scans.

## Quickstart

```powershell
# 1. Start the local PerpPulse server (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m backend.server

# 2. Run the automated unit + live Binance verification suites
.\.venv\Scripts\pytest.exe -v
```

## Optional Gemini AI Tactical Note
Copy `.env.example` to `.env` and add `GEMINI_API_KEY=...` to enable live Gemini synthesis on the deterministic `analyzer.py` JSON snapshot.
