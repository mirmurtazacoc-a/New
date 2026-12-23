"""
Regression & Precision Suite for PerpPulse v5.4 Pure Tradeable Futures Next Long & Next Short Overhaul:
1. Zero Fake / Zero Padding Sniper Mode (`pure_only=True`):
   - Hard-blocks blind unseeded coins (`micro is None`), non-ASCII meme tickers (`哈基米USDT`),
     sub-$5M illiquid micro-caps, sub-$1.5M thin-OI traps, <12-tick stop traps (`TACUSDT` 5-tick stop),
     and 90m / 0W-2L repeat losers (`BANKUSDT`), returning `[]` when 0 pure setups exist (zero board padding!).
   - Emits genuine liquid multi-factor futures setups (`SOLUSDT` $850M vol, 15m TRENDING, OI + Taker + RS confirmed)
     with `is_pure_tradeable=True`, `pure_grade` A+/A, and 1.30R TP1.
2. Zero-Cost Synthetic 15m ADX/CHOP & 4H Range-Box Trap + Passive BTC Beta Clone Veto:
   - Blocks `CONTINUOUS_TREND_LONG` inside the top of a flat 4-hour sideways chop box (`box_4h_ceiling_trap`)
     and blocks passive BTC beta altcoin clones (`passive_beta_long`).
3. Anti-Adverse-Selection Lifecycle Execution:
   - Cancels (`EXPIRED`) unfilled `ARMED` limits once price runs >= +0.75R away without filling (eliminating post-pump crash fills).
   - Protects `IN_TRADE` movers reaching >= +1.05R MFE with a -0.35R downside cushion (`cushion_locked=True`).
"""
from __future__ import annotations

from collections import deque
import math
import time
from typing import Any, Dict, List

from backend.binance_client import BinanceFuturesClient
from backend.market_radar import MarketRadar
from backend.mover_radar import MarketDirectionalMoverEngine, evaluate_directional_mover


def _build_64_smooth_5m_trend_klines(start_px: float = 150.0, step_pct: float = 0.0020) -> List[Dict[str, Any]]:
    kl: List[Dict[str, Any]] = []
    px = start_px
    base_ms = 1_780_000_000_000
    for i in range(64):
        o = px
        d = step_pct * (-0.75 if (i % 4 == 1) else 1.0)
        c = o * (1.0 + d)
        hi = max(o, c) * 1.0009
        lo = min(o, c) * 0.9991
        qv = 950_000.0
        kl.append(
            {
                "time": (base_ms + i * 300_000) // 1000,
                "open_ms": base_ms + i * 300_000,
                "open": round(o, 4),
                "high": round(hi, 4),
                "low": round(lo, 4),
                "close": round(c, 4),
                "volume": round(qv / c, 2),
                "quote_volume": qv,
                "taker_buy_quote": qv * 0.565,
                "trades": 1400,
                "is_closed": i < 63,
            }
        )
        px = c
    return kl


def _build_60_4h_range_box_top_trap_klines() -> List[Dict[str, Any]]:
    """52 bars oscillating inside a flat 100..102 4h chop box, followed by an 8-bar mini-push to 101.85 (92% of box, no breakout)."""
    kl: List[Dict[str, Any]] = []
    base_ms = 1_780_000_000_000
    for i in range(52):
        mid = 101.0 + 0.85 * math.sin(i * 0.65)
        o = mid - 0.15 if (i % 2 == 0) else mid + 0.15
        c = mid + 0.15 if (i % 2 == 0) else mid - 0.15
        kl.append(
            {
                "time": (base_ms + i * 300_000) // 1000,
                "open_ms": base_ms + i * 300_000,
                "open": round(o, 4),
                "high": round(min(102.0, max(o, c) + 0.18), 4),
                "low": round(max(100.0, min(o, c) - 0.18), 4),
                "close": round(c, 4),
                "volume": 2000.0,
                "quote_volume": 200_000.0,
                "taker_buy_quote": 102_000.0,
                "trades": 300,
                "is_closed": True,
            }
        )
    px = 100.55
    for j in range(8):
        idx = 52 + j
        o = px
        c = px + 0.16  # Climbs to ~101.83 inside 100..102 box without breaking 102.0!
        kl.append(
            {
                "time": (base_ms + idx * 300_000) // 1000,
                "open_ms": base_ms + idx * 300_000,
                "open": round(o, 4),
                "high": round(min(101.95, c + 0.05), 4),
                "low": round(o - 0.04, 4),
                "close": round(c, 4),
                "volume": 2100.0,
                "quote_volume": 210_000.0,
                "taker_buy_quote": 115_000.0,
                "trades": 320,
                "is_closed": j < 7,
            }
        )
        px = c
    return kl


def test_v54_pure_only_blocks_fake_unseeded_lowtick_meme_cooldown_and_emits_only_real_futures() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    syms = {"UNSEEDEDUSDT", "哈基米USDT", "TACUSDT", "BANKUSDT", "SOLUSDT"}
    radar.set_valid_symbols(syms)
    eng = MarketDirectionalMoverEngine(client, radar)
    now_s = time.time()
    now_ms = int(now_s * 1000)

    # 1) Unseeded coin with wild ticker-only spike (`micro` missing!) -> MUST BE BLOCKED (zero fake guesses!)
    radar.market_state["UNSEEDEDUSDT"] = {
        "symbol": "UNSEEDEDUSDT",
        "last_price": 1.25,
        "high_24h": 1.26,
        "low_24h": 1.10,
        "vwap_24h": 1.18,
        "change_1m_pct": 0.9,
        "change_5m_pct": 2.4,
        "change_15m_pct": 3.1,
        "change_24h_pct": 9.5,
        "quote_volume_24h": 40_000_000.0,
        "vol_pace_5m_mult": 3.5,
    }

    # 2) Non-ASCII thin novelty meme contract -> MUST BE BLOCKED in pure futures mode!
    kl_sol = _build_64_smooth_5m_trend_klines(150.0, 0.0018)
    eng._update_micro_from_klines("哈基米USDT", kl_sol, now_s=now_s)
    radar.market_state["哈基米USDT"] = {
        "symbol": "哈基米USDT",
        "last_price": float(kl_sol[-1]["close"]),
        "high_24h": float(kl_sol[-1]["close"]) * 1.01,
        "low_24h": 148.0,
        "vwap_24h": 155.0,
        "change_24h_pct": 8.0,
        "quote_volume_24h": 25_000_000.0,
        "open_interest_usdt": 5_000_000.0,
        "oi_delta_1h_pct": 2.0,
    }

    # 3) Tiny-tick 5-tick stop trap (`TACUSDT` at $0.000511 with tickSize=0.000001 -> ~5 ticks risk!) -> MUST BE BLOCKED!
    client.symbols_meta["TACUSDT"] = {"pricePrecision": 6, "tickSize": 0.000001}
    kl_tac = _build_64_smooth_5m_trend_klines(0.000460, 0.0016)
    eng._update_micro_from_klines("TACUSDT", kl_tac, now_s=now_s)
    radar.market_state["TACUSDT"] = {
        "symbol": "TACUSDT",
        "last_price": float(kl_tac[-1]["close"]),
        "high_24h": float(kl_tac[-1]["close"]) * 1.01,
        "low_24h": 0.000450,
        "vwap_24h": 0.000485,
        "change_24h_pct": 7.5,
        "quote_volume_24h": 18_000_000.0,
        "open_interest_usdt": 4_000_000.0,
        "oi_delta_1h_pct": 2.1,
    }

    # 4) Repeat loser / 90m loss cooldown (`BANKUSDT` stopped 25m ago) -> MUST BE BLOCKED!
    client.symbols_meta["BANKUSDT"] = {"pricePrecision": 4, "tickSize": 0.0001}
    eng._update_micro_from_klines("BANKUSDT", kl_sol, now_s=now_s)
    radar.market_state["BANKUSDT"] = {
        "symbol": "BANKUSDT",
        "last_price": float(kl_sol[-1]["close"]),
        "high_24h": float(kl_sol[-1]["close"]) * 1.01,
        "low_24h": 148.0,
        "vwap_24h": 155.0,
        "change_24h_pct": 8.0,
        "quote_volume_24h": 35_000_000.0,
        "open_interest_usdt": 8_000_000.0,
        "oi_delta_1h_pct": 2.2,
    }
    eng.tracked_outcomes["MOV_BANK_OLD"] = {
        "id": "MOV_BANK_OLD",
        "symbol": "BANKUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "STOPPED",
        "realized_r": -1.08,
        "created_ms": now_ms - 40 * 60 * 1000,
        "resolved_ms": now_ms - 25 * 60 * 1000,
    }

    # Before adding SOLUSDT, verify zero padding: 0 pure setups -> empty board `[]`, NOT fake fillers!
    empty_snap = eng.get_session_snapshot(min_vol_usdt=5_000_000.0, pure_only=True)
    assert empty_snap["going_long"] == []
    assert empty_snap["going_short"] == []

    # 5) Genuine Institutional Pure Futures setup (`SOLUSDT`: $850M vol, $320M OI, 64x5m 15m-TRENDING, OI +1.9%, Buyers 56.5%, RS +0.8%)
    client.symbols_meta["SOLUSDT"] = {"pricePrecision": 2, "tickSize": 0.01}
    eng._update_micro_from_klines("SOLUSDT", kl_sol, now_s=now_s)
    px_sol = float(kl_sol[-1]["close"])
    radar.market_state["SOLUSDT"] = {
        "symbol": "SOLUSDT",
        "last_price": px_sol,
        "high_24h": px_sol * 1.004,
        "low_24h": 148.0,
        "vwap_24h": 154.5,
        "change_5m_pct": 0.22,
        "change_15m_pct": 0.65,
        "change_24h_pct": 7.8,
        "quote_volume_24h": 850_000_000.0,
        "open_interest_usdt": 320_000_000.0,
        "oi_delta_15m_pct": 0.85,
        "oi_delta_1h_pct": 1.90,
        "vol_pace_5m_mult": 1.35,
        "funding_rate_pct": -0.008,
    }
    eng._snap_cache.clear()
    pure_snap = eng.get_session_snapshot(min_vol_usdt=5_000_000.0, pure_only=True)
    assert [r["symbol"] for r in pure_snap["going_long"]] == ["SOLUSDT"]
    sol_row = pure_snap["going_long"][0]
    assert sol_row["is_pure_tradeable"] is True
    assert sol_row["pure_grade"] in ("A+", "A")
    assert sol_row["risk_ticks"] >= 50
    # Verify 1.35R TP1 geometry
    risk_sol = sol_row["entry_price"] - sol_row["stop_loss"]
    assert abs((sol_row["tp1"] - sol_row["entry_price"]) / risk_sol - 1.35) < 0.06


def test_v54_4h_range_box_ceiling_trap_and_passive_btc_beta_clones_blocked() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    eng = MarketDirectionalMoverEngine(client, radar)

    # 1) 4H range-box ceiling trap: last 8 5m bars drifted up to 92% of a flat 4-hour chop box without breakout!
    kl_box = _build_60_4h_range_box_top_trap_klines()
    eng._update_micro_from_klines("BOXTRAPUSDT", kl_box)
    mc_box = eng.micro_cache["BOXTRAPUSDT"][1]
    assert mc_box["box_4h_ceiling_trap"] is True

    px_b = float(kl_box[-1]["close"])
    st_box = {
        "symbol": "BOXTRAPUSDT",
        "last_price": px_b,
        "high_24h": 102.1,
        "low_24h": 99.8,
        "vwap_24h": 101.0,
        "change_5m_pct": mc_box["k_chg_5m_cur"],
        "change_15m_pct": mc_box["k_chg_15m"],
        "change_24h_pct": 1.2,
        "quote_volume_24h": 30_000_000.0,
        "vol_pace_5m_mult": 1.1,
        "oi_delta_1h_pct": 1.1,
    }
    res_box = evaluate_directional_mover(st_box, micro=mc_box)
    assert res_box["setup_type"] != "CONTINUOUS_TREND_LONG"

    # 2) Passive BTC beta clone (BTC +0.60% 5m, coin +0.58% 5m -> RS -0.02%, 1.05x vol, +0.1% OI) -> BLOCKED from CONTINUOUS_TREND!
    kl_beta = _build_64_smooth_5m_trend_klines(50.0, 0.0016)[:36]
    eng._update_micro_from_klines("BETACLONEUSDT", kl_beta)
    mc_beta = eng.micro_cache["BETACLONEUSDT"][1]
    px_bt = float(kl_beta[-1]["close"])
    st_beta = {
        "symbol": "BETACLONEUSDT",
        "last_price": px_bt,
        "high_24h": px_bt * 1.005,
        "low_24h": 49.2,
        "vwap_24h": 50.8,
        "change_5m_pct": 0.58,
        "change_15m_pct": 0.90,
        "btc_change_5m_pct": 0.60,
        "btc_change_15m_pct": 0.92,
        "rs_5m_vs_btc": -0.02,
        "rs_15m_vs_btc": -0.02,
        "change_24h_pct": 4.5,
        "quote_volume_24h": 22_000_000.0,
        "vol_pace_5m_mult": 1.02,
        "oi_delta_15m_pct": 0.10,
        "oi_delta_1h_pct": 0.20,
    }
    mc_beta_lowvol = {**mc_beta, "rvol_5m": 1.05}
    res_beta = evaluate_directional_mover(st_beta, micro=mc_beta_lowvol)
    assert res_beta["setup_type"] != "CONTINUOUS_TREND_LONG"


def test_v54_runaway_unfilled_armed_cancelled_and_105r_cushion_prevents_full_stop() -> None:
    client = BinanceFuturesClient()
    radar = MarketRadar(client)
    movers = MarketDirectionalMoverEngine(client, radar)
    base_ms = 5_000_000

    # 1) ARMED LONG at 10.00 (SL 9.80, risk=0.20) runs straight from 10.04 to 10.17 (+0.85R >= 0.75R) without touching 10.00
    movers.tracked_outcomes["MOV_RUNAWAY"] = {
        "id": "MOV_RUNAWAY",
        "engine_version": "5.4",
        "symbol": "SUIUSDT",
        "direction": "LONG",
        "setup_type": "CONTINUOUS_TREND_LONG",
        "status": "ARMED",
        "entry_price": 10.00,
        "stop_loss": 9.80,
        "tp1": 10.26,
        "tp2": 10.46,
        "created_ms": base_ms,
    }
    radar.market_state["SUIUSDT"] = {"last_price": 10.17}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 30_000)
    # Must expire immediately instead of waiting around to catch the post-pump crash!
    assert movers.tracked_outcomes["MOV_RUNAWAY"]["status"] == "EXPIRED"

    # 2) IN_TRADE LONG at 20.00 (SL 19.60, risk=0.40, TP1 20.52) reaches +1.10R (20.44), then fades to 20.04 (+0.10R)
    movers.tracked_outcomes["MOV_CUSHION"] = {
        "id": "MOV_CUSHION",
        "engine_version": "5.4",
        "symbol": "AVAXUSDT",
        "direction": "LONG",
        "setup_type": "PRE_BREAKOUT_COIL_LONG",
        "status": "IN_TRADE",
        "entry_price": 20.00,
        "stop_loss": 19.60,
        "tp1": 20.52,
        "tp2": 20.92,
        "created_ms": base_ms,
        "filled_ms": base_ms + 5_000,
    }
    radar.market_state["AVAXUSDT"] = {"last_price": 20.44}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 25_000)
    assert movers.tracked_outcomes["MOV_CUSHION"]["status"] == "IN_TRADE"

    radar.market_state["AVAXUSDT"] = {"last_price": 20.04}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 45_000)
    assert movers.tracked_outcomes["MOV_CUSHION"]["cushion_locked"] is True
    assert abs(float(movers.tracked_outcomes["MOV_CUSHION"]["active_sl"]) - 19.86) < 1e-6

    # Dips to 19.84 -> stopped at -0.35R cushion (~ -0.39R net), NOT -1.08R full loss!
    radar.market_state["AVAXUSDT"] = {"last_price": 19.84}
    movers.step_and_register_mover_outcomes([], now_ms=base_ms + 65_000)
    assert movers.tracked_outcomes["MOV_CUSHION"]["status"] == "STOPPED"
    assert float(movers.tracked_outcomes["MOV_CUSHION"]["realized_r"]) >= -0.45
