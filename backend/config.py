"""Centralized configuration and institutional thresholds for PerpPulse."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
WATCHLIST_PATH = DATA_DIR / "watchlist.json"
FRONTEND_DIR = ROOT_DIR / "frontend"

HOST = os.getenv("HOST", "0.0.0.0" if os.getenv("RENDER") else "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "").strip()
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "").strip()
BINANCE_TESTNET = os.getenv("BINANCE_TESTNET", "false").strip().lower() == "true"
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
BINANCE_LIVE_TRADING_BASE = (
    "https://testnet.binancefuture.com" if BINANCE_TESTNET else "https://fapi.binance.com"
)

# Binance Public USD-M Futures Endpoints (Read-Only, Zero API Keys)
BINANCE_REST_BASE = "https://fapi.binance.com"
# Binance 2026 Routed Market & Public WebSocket Endpoints (primary) + Combined fallback
BINANCE_WS_MARKET_ROUTED = "wss://fstream.binance.com/market/stream"
BINANCE_WS_PUBLIC_ROUTED = "wss://fstream.binance.com/public/stream"
BINANCE_WS_COMBINED_FALLBACK = "wss://fstream.binance.com/stream"

DEFAULT_PINNED_WATCHLIST = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BIGTIMEUSDT",
]

# Rate-Limit & Caching Guardrails
MAX_WEIGHT_PER_MIN = 1800  # Soft ceiling below Binance 2400/min IP cap
MAX_CONCURRENT_REST = 8
EXCHANGE_INFO_TTL_SEC = 6 * 3600  # Refresh every 6 hours
FUNDING_INFO_TTL_SEC = 3600       # Refresh every 1 hour
MACRO_SCAN_TTL_SEC = 180          # Refresh 90-120D 4H/1D history every 3m (live price applied every tick)
OI_HIST_TTL_SEC = 45

# Default Risk & Scanner Floors
DEFAULT_RISK_PCT = 1.0
MIN_RR_RATIO = 2.0
DEFAULT_MIN_VOL_USDT = 5_000_000.0
ACTIVE_ROSTER_MAX = 60
ROSTER_REFRESH_SEC = 45

# Derivatives Trap & Squeeze Guard Thresholds (in percentage points, e.g. 0.10 = 0.10%)
EXTREME_FUNDING_PCT = 0.10
SQUEEZE_FUNDING_NEG_PCT = -0.05
SQUEEZE_FUNDING_POS_PCT = 0.05
FUNDING_WHIPSAW_MINUTES = 15.0
BASIS_TRAP_PCT = 1.50
SQUEEZE_NEG_BASIS_PCT = -0.80
OVEREXTENDED_4H_MA25_PCT = 8.0
OVEREXTENDED_4H_MA99_PCT = 15.0

# Market Radar Anomaly Thresholds (USD & % moves)
SHORT_SQUEEZE_24H_PCT = 10.0
SHORT_SQUEEZE_15M_PCT = 3.0
SHORT_SQUEEZE_LIQ_15M_USD = 100_000.0

LONG_SQUEEZE_24H_PCT = -10.0
LONG_SQUEEZE_15M_PCT = -3.0
LONG_SQUEEZE_LIQ_15M_USD = 150_000.0

LIQ_CASCADE_5M_USD = 250_000.0
VOL_BREAKOUT_MULT = 3.0

# Tab 2: 3m / 5m Scalping Module Thresholds & Fee Schedule
SCALP_DEFAULT_RISK_PCT = 0.5
SCALP_SPREAD_WARN_PCT = 0.04
MAKER_FEE_PCT = 0.02   # 0.020% standard Binance USD-M Maker
TAKER_FEE_PCT = 0.05   # 0.050% standard Binance USD-M Taker
BNB_DISCOUNT_MULT = 0.90  # 10% fee discount when using BNB
SCALP_STALE_MINUTES = 15
SCALP_MAX_CONSECUTIVE_LOSSES = 3
SCALP_COOLDOWN_MINUTES = 15

