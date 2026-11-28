"""
Unit Tests for Continuous Leak-Free Online Self-Learning Engine (`tests/test_online_learner.py`)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.online_learner import (
    FEATURE_NAMES,
    OnlineTradingModelLearner,
    extract_causal_features,
)


def _make_synthetic_signal(
    idx: int,
    symbol: str,
    side: str,
    confluence: float,
    obi: float,
    liq_draw: str,
    realized_r: float,
    lifecycle: str = "TP2_WON",
) -> dict:
    return {
        "id": f"{symbol}_5m_{side}_{1795000000 + idx}",
        "symbol": symbol,
        "timeframe": "5m",
        "side": side,
        "archetype": "🚀 SHORT SQUEEZE FIRING" if realized_r > 0 else "COUNTER_TREND_FADE",
        "grade": "A+" if confluence >= 72 else "A",
        "win_prob_pct": 66.0,
        "expected_r": 0.65,
        "confluence_score": confluence,
        "rr_ratio": 2.35,
        "entry_price": 100.0,
        "stop_loss": 99.0 if side == "LONG" else 101.0,
        "tp1": 101.5 if side == "LONG" else 98.5,
        "tp2": 102.35 if side == "LONG" else 97.65,
        "walk_forward": {
            "sample_trades": 10,
            "wins": 7 if realized_r > 0 else 3,
            "losses": 3 if realized_r > 0 else 7,
            "win_rate_pct": 70.0 if realized_r > 0 else 30.0,
            "profit_factor": 2.1 if realized_r > 0 else 0.65,
            "posterior_win_prob": 0.65 if realized_r > 0 else 0.38,
        },
        "liquidity_context": {
            "sl_protected": realized_r > 0,
            "liquidity_draw": liq_draw,
            "funding_rate_pct": -0.06 if (side == "LONG" and realized_r > 0) else 0.01,
            "obi": obi,
            "squeeze_intel": {
                "phase": "FIRING_SHORT_SQUEEZE" if (side == "LONG" and realized_r > 0) else "NEUTRAL",
                "action_side": side if realized_r > 0 else "WAIT",
            },
        },
        "lifecycle": lifecycle,
        "realized_r": realized_r if lifecycle in ("TP2_WON", "TP1_BE_WIN", "STOPPED") else None,
        "resolved_ms": 1795000000000 + idx * 60_000,
    }


def test_missing_value_imputation_and_indicators():
    # Minimal legacy execution record without confluence, walk_forward, or OBI
    feats_sparse = extract_causal_features(side="SHORT", timeframe="5m")
    assert set(feats_sparse.keys()) == set(FEATURE_NAMES)
    assert feats_sparse["has_full_context"] == 0.0
    assert feats_sparse["has_walk_forward"] == 0.0
    assert feats_sparse["has_obi"] == 0.0
    assert feats_sparse["is_long"] == 0.0

    # Full context record sets explicit presence indicators
    feats_full = extract_causal_features(
        side="LONG",
        timeframe="15m",
        confluence_score=78,
        counter_score=38,
        rr_ratio=2.5,
        entry_distance_atr=0.2,
        wf_stats={"sample_trades": 12, "posterior_win_prob": 0.68, "profit_factor": 2.2},
        liquidity_context={"liquidity_draw": "SHORT_LIQ_MAGNET_UP", "sl_protected": True, "obi": 0.35},
    )
    assert feats_full["has_full_context"] == 1.0
    assert feats_full["has_walk_forward"] == 1.0
    assert feats_full["has_obi"] == 1.0
    assert feats_full["liq_magnet_aligned"] == 1.0
    assert feats_full["obi_aligned"] == pytest.approx(0.35)


def test_chronological_training_group_aggregation_and_quarantine(tmp_path: Path):
    ledger_p = tmp_path / "ledger.jsonl"
    model_p = tmp_path / "model.json"
    pred_p = tmp_path / "predicted_trades.json"
    bot_p = tmp_path / "auto_bot_state.json"
    ag_p = tmp_path / "none_agent.json"

    signals = []
    # 3 unfilled MISSED_RUN rows (must be dropped from target training & counted in diagnostics)
    for k in range(3):
        signals.append(_make_synthetic_signal(k, "BTCUSDT", "LONG", 70, 0.2, "SHORT_LIQ_MAGNET_UP", 0.0, lifecycle="MISSED_RUN"))

    # 30 chronological resolved trades where aligned confluence + liq magnet wins, and BADCOIN loses 4x
    for idx in range(3, 33):
        if idx in (6, 12, 18, 24):
            signals.append(_make_synthetic_signal(idx, "BADCOINUSDT", "LONG", 54, -0.35, "LONG_LIQ_MAGNET_DOWN", -1.0, lifecycle="STOPPED"))
        elif idx % 3 == 0:
            signals.append(_make_synthetic_signal(idx, "CHOPUSDT", "SHORT", 55, 0.30, "SHORT_LIQ_MAGNET_UP", -1.0, lifecycle="STOPPED"))
        else:
            signals.append(_make_synthetic_signal(idx, "FETUSDT", "LONG", 79, 0.42, "SHORT_LIQ_MAGNET_UP", 1.85, lifecycle="TP2_WON"))

    pred_p.write_text(json.dumps({"signals": signals}), encoding="utf-8")

    # Auto-bot state with a two-leg TP1 + Trailing exit sharing base ID `PAPER_FETUSDT_100`
    bot_state = {
        "open_trades": {},
        "trade_history": [
            {
                "id": "PAPER_FETUSDT_100_TP1",
                "symbol": "FETUSDT",
                "side": "LONG",
                "slot_usd": 5.0,
                "grade": "A+",
                "net_pnl_usd": 0.14,
                "reason": "TP1_50PCT_BANKED",
                "closed_ms": 1795005000000,
            },
            {
                "id": "PAPER_FETUSDT_100",
                "symbol": "FETUSDT",
                "side": "LONG",
                "slot_usd": 5.0,
                "grade": "A+",
                "net_pnl_usd": 0.22,
                "reason": "TRAILING_PROFIT_LOCK",
                "closed_ms": 1795005500000,
            },
        ],
    }
    bot_p.write_text(json.dumps(bot_state), encoding="utf-8")

    learner = OnlineTradingModelLearner(ledger_path=ledger_p, model_path=model_p, auto_bootstrap=False)
    status = learner.bootstrap_from_disk_files(predictions_file=pred_p, autobot_file=bot_p, agent_portfolio_file=ag_p)

    # 30 resolved predicted signals + 1 aggregated bot trade = 31 samples (NOT 32, proving zero TP1 group leakage!)
    assert status["total_samples"] == 31
    assert status["schema_diagnostics"]["dropped_unfilled_signals"] == 3
    assert status["schema_diagnostics"]["aggregated_partial_tp1_legs"] == 1
    assert status["promoted_linear"] is True
    assert status["metrics"]["val_brier_score"] <= status["metrics"]["naive_baseline_brier"]

    # BADCOINUSDT went 0W-4L (-4.0R) -> must be auto-quarantined!
    assert "BADCOINUSDT" in status["quarantined_symbols"]

    # Score a strong aligned FETUSDT setup vs a weak quarantined BADCOINUSDT setup
    good_eval = learner.score_setup(
        symbol="FETUSDT",
        side="LONG",
        timeframe="5m",
        heuristic_prob=0.68,
        heuristic_expected_r=0.75,
        archetype="🚀 SHORT SQUEEZE FIRING",
        confluence_score=80,
        counter_score=35,
        rr_ratio=2.4,
        entry_distance_atr=0.2,
        wf_stats={"sample_trades": 12, "posterior_win_prob": 0.68, "profit_factor": 2.2},
        liquidity_context={"liquidity_draw": "SHORT_LIQ_MAGNET_UP", "sl_protected": True, "obi": 0.40},
    )
    bad_eval = learner.score_setup(
        symbol="BADCOINUSDT",
        side="LONG",
        timeframe="5m",
        heuristic_prob=0.64,
        heuristic_expected_r=0.45,
        archetype="COUNTER_TREND_FADE",
        confluence_score=55,
        counter_score=50,
        rr_ratio=1.9,
        entry_distance_atr=0.9,
        wf_stats={"sample_trades": 10, "posterior_win_prob": 0.40, "profit_factor": 0.70},
        liquidity_context={"liquidity_draw": "LONG_LIQ_MAGNET_DOWN", "sl_protected": False, "obi": -0.35},
    )

    assert bad_eval["quarantined"] is True
    assert good_eval["quarantined"] is False
    assert good_eval["calibrated_win_prob"] > bad_eval["calibrated_win_prob"] + 0.15
    assert good_eval["calibrated_expected_r"] > bad_eval["calibrated_expected_r"] + 0.40


def test_agent_8090_isolation_and_bleeding_archetype_quarantine(tmp_path: Path):
    ledger_p = tmp_path / "ledger2.jsonl"
    model_p = tmp_path / "model2.json"
    learner = OnlineTradingModelLearner(ledger_path=ledger_p, model_path=model_p, auto_bootstrap=False)

    # Inject 40 noisy AGENT_8090 rows without structural context
    for i in range(40):
        sid = f"AGENT_CHOPUSDT_LONG_{1000 + i}"
        learner.samples_by_id[sid] = {
            "sample_id": sid,
            "source": "AGENT_8090",
            "symbol": "CHOPUSDT",
            "timeframe": "5m",
            "side": "LONG",
            "archetype": "SCALP_SCRAPER_EXEC",
            "grade": "A",
            "heuristic_prob": 0.56,
            "realized_r": -0.8 if i % 2 == 0 else 0.4,
            "win": 0 if i % 2 == 0 else 1,
            "net_pnl_usd": -0.15 if i % 2 == 0 else 0.08,
            "resolved_ms": 1795000000000 + i * 1000,
            "features": extract_causal_features(side="LONG", timeframe="5m"),
        }

    # Inject 22 full-context Predicted Trades (6 losing TREND FVG RETEST + 16 winning SHORT SQUEEZE FIRING)
    for j in range(22):
        is_fvg_bleed = j < 6
        sig = _make_synthetic_signal(
            idx=100 + j,
            symbol="SOLUSDT" if not is_fvg_bleed else "XRPUSDT",
            side="LONG",
            confluence=56.0 if is_fvg_bleed else 81.0,
            obi=-0.05 if is_fvg_bleed else 0.35,
            liq_draw="BALANCED_LIQ_RANGE" if is_fvg_bleed else "SHORT_LIQ_MAGNET_UP",
            realized_r=-1.0 if is_fvg_bleed else 1.85,
            lifecycle="STOPPED" if is_fvg_bleed else "TP2_WON",
        )
        if is_fvg_bleed:
            sig["archetype"] = "TREND FVG RETEST"
        learner.record_predicted_trade(sig, auto_retrain=False)

    st = learner.train_and_validate()
    # Linear model trained strictly on the 22 rich full-context trades, NOT the 40 AGENT_8090 rows!
    assert st["metrics"]["rich_context_samples"] == 22
    assert st["metrics"]["train_samples"] + st["metrics"]["val_samples"] == 22
    assert "TREND FVG RETEST" in st["quarantined_archetypes"]


def test_per_slice_decay_prevents_quarantine_amnesia_after_many_other_trades(tmp_path: Path):
    """Ensure a 0W-4L coin and 1W-7L archetype stay quarantined even after 200 later trades on other coins."""
    learner = OnlineTradingModelLearner(
        ledger_path=tmp_path / "l3.jsonl",
        model_path=tmp_path / "m3.json",
        auto_bootstrap=False,
    )
    # Early 0W-4L on LISTAUSDT + 1W-7L on TREND FVG RETEST
    for i in range(4):
        s = _make_synthetic_signal(i, "LISTAUSDT", "LONG", 58.0, 0.0, "BALANCED_LIQ_RANGE", -1.0, lifecycle="STOPPED")
        s["archetype"] = "TREND FVG RETEST"
        learner.record_predicted_trade(s, auto_retrain=False)
    for i in range(4, 8):
        won = i == 4
        s = _make_synthetic_signal(
            i, "CFGUSDT", "SHORT", 60.0, 0.0, "BALANCED_LIQ_RANGE", 1.2 if won else -1.0, lifecycle="TP2_WON" if won else "STOPPED"
        )
        s["archetype"] = "TREND FVG RETEST"
        learner.record_predicted_trade(s, auto_retrain=False)

    # Now append 180 later trades on completely different symbols/archetypes
    for k in range(8, 188):
        s = _make_synthetic_signal(
            k, "SOLUSDT", "LONG", 78.0, 0.35, "SHORT_LIQ_MAGNET_UP", 1.85 if k % 3 != 0 else -1.0, lifecycle="TP2_WON" if k % 3 != 0 else "STOPPED"
        )
        learner.record_predicted_trade(s, auto_retrain=False)

    st = learner.train_and_validate()
    assert "LISTAUSDT" in st["quarantined_symbols"]
    assert "TREND FVG RETEST" in st["quarantined_archetypes"]


