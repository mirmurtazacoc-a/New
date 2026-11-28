"""Phase 4 Test-First Verification Suite for `trading_agent` (State, REFLEX, Hard Risk, CCXT Gate, Backtest & Brier)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import pytest

from trading_agent.backtest import (
    MODEL_TRAINING_CUTOFF_MS,
    CutoffViolationError,
    run_walk_forward_backtest,
)
from trading_agent.exchange_ccxt import CCXTBinancePerpAdapter, LiveGateLockedError
from trading_agent.finalists import get_compiled_finalists
from trading_agent.reflex import DeterministicCalibratedReflexProvider, ReflexRunner
from trading_agent.risk_engine import HardRiskEngine, estimate_slippage_bps, floor_to_step, reconcile_positions
from trading_agent.schemas import FinalistSetupSchema, MarketStateSnapshot, PolicyConfig, ReflexDecision
from trading_agent.self_improvement import PolicyRegistry, compute_brier_and_calibration, run_nightly_self_improvement
from trading_agent.state_engine import (
    CausalLeakageError,
    ClockSkewError,
    FeedIntegrityError,
    StaleFeedError,
    build_market_state_snapshot,
)


def _sample_setup(bias: str = "long", min_notional: float = 5.0) -> FinalistSetupSchema:
    return FinalistSetupSchema(
        symbol="AAVE/USDT:USDT",
        binance_symbol="AAVEUSDT",
        bias=bias,  # type: ignore[arg-type]
        allowed_regimes=["trending", "mean_reverting", "high_vol"],
        thesis_summary="Test revenue-accruing DeFi setup",
        confirmed_catalysts=["V4 live TVL growth"],
        speculative_catalysts=["RWA expansion"],
        value_accrual_mechanism="Buyback & stkAAVE rewards",
        supply_unlock_note="96.5% circulating",
        bear_case="Deleveraging",
        invalidation_price=75.0 if bias == "long" else 130.0,
        invalidation_condition="Close below $75",
        min_24h_volume_usd=25_000_000.0,
        min_notional_usd=min_notional,
        stop_atr_mult=1.5,
        target_rr=2.4,
    )


def _sample_ohlcv(end_ts_ms: int, n: int = 50, interval_ms: int = 3_600_000, drift: float = 0.25) -> list[list[float]]:
    bars: list[list[float]] = []
    start_open = end_ts_ms - n * interval_ms
    px = 90.0
    for i in range(n):
        ts = start_open + i * interval_ms
        o = px
        c = max(1.0, px + drift)
        h = max(o, c) + 0.45
        l = min(o, c) - 0.35
        v = 12_000.0 + (4_000.0 if i >= n - 3 else 0.0)
        bars.append([ts, o, h, l, c, v])
        px = c
    return bars


def _sample_book(mid: float, ts_ms: int, spread_bps: float = 4.0, depth_usd: float = 80_000.0) -> dict[str, Any]:
    half = mid * (spread_bps / 20_000.0)
    return {
        "timestamp": ts_ms,
        "bids": [[mid - half, depth_usd / mid]],
        "asks": [[mid + half, depth_usd / mid]],
    }


def test_state_engine_compact_under_400_tokens_and_guards() -> None:
    policy = PolicyConfig()
    setup = _sample_setup("long")
    now_ms = 1_790_000_000_000
    ohlcv = _sample_ohlcv(now_ms)
    last_c = ohlcv[-1][4]
    ob = _sample_book(last_c, now_ms - 500)

    snap = build_market_state_snapshot(
        symbol=setup.symbol,
        decision_ts_ms=now_ms,
        local_clock_ts_ms=now_ms,
        exchange_server_ts_ms=now_ms - 120,
        ohlcv_closed=ohlcv,
        orderbook=ob,
        funding_rate=-0.0002,
        oi_change_pct=2.1,
        btc_regime_ret_24h_pct=1.4,
        account_equity_usd=100.0,
        peak_equity_usd=100.0,
        daily_pnl_usd=0.0,
        open_positions={},
        setup=setup,
        policy=policy,
    )
    compact = snap.to_compact_prompt_json()
    assert len(compact) < 900  # well under 400 tokens
    parsed = json.loads(compact)
    assert parsed["symbol"] == "AAVE/USDT:USDT"

    # 1. Future orderbook timestamp -> CausalLeakageError
    future_ob = _sample_book(last_c, now_ms + 5_000)
    with pytest.raises(CausalLeakageError):
        build_market_state_snapshot(
            symbol=setup.symbol,
            decision_ts_ms=now_ms,
            local_clock_ts_ms=now_ms,
            exchange_server_ts_ms=now_ms,
            ohlcv_closed=ohlcv,
            orderbook=future_ob,
            funding_rate=0.0,
            oi_change_pct=0.0,
            btc_regime_ret_24h_pct=0.0,
            account_equity_usd=100.0,
            peak_equity_usd=100.0,
            daily_pnl_usd=0.0,
            open_positions={},
            setup=setup,
            policy=policy,
        )

    # 2. Stale orderbook -> StaleFeedError
    stale_ob = _sample_book(last_c, now_ms - (policy.max_feed_staleness_ms + 5_000))
    with pytest.raises(StaleFeedError):
        build_market_state_snapshot(
            symbol=setup.symbol,
            decision_ts_ms=now_ms,
            local_clock_ts_ms=now_ms,
            exchange_server_ts_ms=now_ms,
            ohlcv_closed=ohlcv,
            orderbook=stale_ob,
            funding_rate=0.0,
            oi_change_pct=0.0,
            btc_regime_ret_24h_pct=0.0,
            account_equity_usd=100.0,
            peak_equity_usd=100.0,
            daily_pnl_usd=0.0,
            open_positions={},
            setup=setup,
            policy=policy,
        )

    # 3. Excessive clock skew -> ClockSkewError
    with pytest.raises(ClockSkewError):
        build_market_state_snapshot(
            symbol=setup.symbol,
            decision_ts_ms=now_ms,
            local_clock_ts_ms=now_ms,
            exchange_server_ts_ms=now_ms - 9_000,
            ohlcv_closed=ohlcv,
            orderbook=ob,
            funding_rate=0.0,
            oi_change_pct=0.0,
            btc_regime_ret_24h_pct=0.0,
            account_equity_usd=100.0,
            peak_equity_usd=100.0,
            daily_pnl_usd=0.0,
            open_positions={},
            setup=setup,
            policy=policy,
        )

    # 4. Crossed book -> FeedIntegrityError
    crossed_ob = {"timestamp": now_ms, "bids": [[101.0, 5.0]], "asks": [[100.0, 5.0]]}
    with pytest.raises(FeedIntegrityError):
        build_market_state_snapshot(
            symbol=setup.symbol,
            decision_ts_ms=now_ms,
            local_clock_ts_ms=now_ms,
            exchange_server_ts_ms=now_ms,
            ohlcv_closed=ohlcv,
            orderbook=crossed_ob,
            funding_rate=0.0,
            oi_change_pct=0.0,
            btc_regime_ret_24h_pct=0.0,
            account_equity_usd=100.0,
            peak_equity_usd=100.0,
            daily_pnl_usd=0.0,
            open_positions={},
            setup=setup,
            policy=policy,
        )


@pytest.mark.asyncio
async def test_reflex_latency_skip_on_slow_provider() -> None:
    class SlowMockProvider:
        name = "slow-mock"
        is_llm_model = True

        async def judge(self, compact_json: str, state: MarketStateSnapshot, setup: FinalistSetupSchema) -> ReflexDecision:
            await asyncio.sleep(0.08)
            return ReflexDecision(
                action="buy",
                regime="trending",
                direction="long",
                direction_confidence=0.91,
                toxic_flow=None,
                setup_quality=3,
                risk_state="safe",
            )

    policy = PolicyConfig(max_reflex_latency_ms=25.0)
    setup = _sample_setup("long")
    now_ms = 1_790_000_000_000
    ohlcv = _sample_ohlcv(now_ms)
    snap = build_market_state_snapshot(
        symbol=setup.symbol,
        decision_ts_ms=now_ms,
        local_clock_ts_ms=now_ms,
        exchange_server_ts_ms=now_ms,
        ohlcv_closed=ohlcv,
        orderbook=_sample_book(ohlcv[-1][4], now_ms),
        funding_rate=0.0,
        oi_change_pct=0.0,
        btc_regime_ret_24h_pct=0.0,
        account_equity_usd=100.0,
        peak_equity_usd=100.0,
        daily_pnl_usd=0.0,
        open_positions={},
        setup=setup,
        policy=policy,
    )
    runner = ReflexRunner(provider=SlowMockProvider())
    dec = await runner.evaluate_candle(snap, setup, policy)
    assert dec.skipped_late is True
    assert dec.action == "hold"


def test_hard_risk_layer_quarter_kelly_caps_and_circuit_breakers() -> None:
    policy = PolicyConfig()
    setup = _sample_setup("long")
    risk = HardRiskEngine()
    now_ms = 1_790_000_000_000
    ohlcv = _sample_ohlcv(now_ms)
    mid = ohlcv[-1][4]

    base_snap = build_market_state_snapshot(
        symbol=setup.symbol,
        decision_ts_ms=now_ms,
        local_clock_ts_ms=now_ms,
        exchange_server_ts_ms=now_ms,
        ohlcv_closed=ohlcv,
        orderbook=_sample_book(mid, now_ms, spread_bps=3.0, depth_usd=120_000.0),
        funding_rate=-0.0002,
        oi_change_pct=1.0,
        btc_regime_ret_24h_pct=1.2,
        account_equity_usd=100.0,
        peak_equity_usd=100.0,
        daily_pnl_usd=0.0,
        open_positions={},
        setup=setup,
        policy=policy,
    )

    valid_dec = ReflexDecision(
        action="buy",
        regime="trending",
        direction="long",
        direction_confidence=0.86,
        toxic_flow=None,
        setup_quality=3,
        risk_state="safe",
    )

    res = risk.evaluate(
        state=base_snap,
        decision=valid_dec,
        setup=setup,
        policy=policy,
        account_equity_usd=100.0,
        quote_volume_24h_usd=80_000_000.0,
        step_size=0.01,
        min_qty=0.01,
    )
    assert res.approved is True
    assert res.order is not None
    # Quarter-Kelly AND <= 2% account risk ($2.00 on $100) AND <= 2x leverage ($200 notional)
    assert res.order.kelly_applied_fraction <= 0.25 * res.order.kelly_full_fraction + 1e-6
    assert res.order.risk_usd <= 2.0001
    assert res.order.notional_usd <= 200.0
    assert res.order.leverage <= 2

    # Gate blocks confidence <= 0.80
    low_c = valid_dec.model_copy(update={"direction_confidence": 0.79})
    r_low = risk.evaluate(
        state=base_snap, decision=low_c, setup=setup, policy=policy, account_equity_usd=100.0, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_low.approved and "CONFIDENCE_BELOW_GATE" in (r_low.reject_reason or "")

    # Neutral hold at 0.52 confidence does NOT escalate/pause; active directional <0.60 DOES escalate
    neutral_hold = ReflexDecision(
        action="hold",
        regime="mean_reverting",
        direction="neutral",
        direction_confidence=0.52,
        toxic_flow=None,
        setup_quality=0,
        risk_state="safe",
    )
    r_neut = risk.evaluate(
        state=base_snap, decision=neutral_hold, setup=setup, policy=policy, account_equity_usd=100.0, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_neut.approved and r_neut.pause_new_risk is False and r_neut.escalate_to_brain is False

    esc_c = valid_dec.model_copy(update={"direction_confidence": 0.54})
    r_esc = risk.evaluate(
        state=base_snap, decision=esc_c, setup=setup, policy=policy, account_equity_usd=100.0, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_esc.approved and r_esc.pause_new_risk is True and r_esc.escalate_to_brain is True

    # Unconditional thesis invalidation forces reduce_only close even when REFLEX emits 'hold'
    inv_open_snap = base_snap.model_copy(update={"mid": 74.0, "inv_side": 1, "inv_notional_usd": 37.0})
    r_inv_exit = risk.evaluate(
        state=inv_open_snap, decision=neutral_hold, setup=setup, policy=policy, account_equity_usd=95.0, quote_volume_24h_usd=80_000_000.0, step_size=0.05
    )
    assert r_inv_exit.approved is True and r_inv_exit.order is not None and r_inv_exit.order.reduce_only is True
    assert floor_to_step(1.239, 0.05) == 1.20

    # Crisis regime pauses new risk immediately
    crisis_dec = valid_dec.model_copy(update={"regime": "crisis"})
    r_crisis = risk.evaluate(
        state=base_snap, decision=crisis_dec, setup=setup, policy=policy, account_equity_usd=100.0, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_crisis.approved and r_crisis.pause_new_risk is True

    # 5% Daily loss limit blocks
    daily_snap = base_snap.model_copy(update={"daily_pnl_pct": -5.1})
    r_dl = risk.evaluate(
        state=daily_snap, decision=valid_dec, setup=setup, policy=policy, account_equity_usd=94.9, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_dl.approved and "MAX_DAILY_LOSS_HIT" in (r_dl.reject_reason or "")

    # 3 open positions limit blocks
    pos3_snap = base_snap.model_copy(update={"open_positions_count": 3})
    r_p3 = risk.evaluate(
        state=pos3_snap, decision=valid_dec, setup=setup, policy=policy, account_equity_usd=100.0, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_p3.approved and "MAX_OPEN_POSITIONS_REACHED" in (r_p3.reject_reason or "")

    # 15% Drawdown triggers hard Kill Switch
    dd_snap = base_snap.model_copy(update={"drawdown_pct": 15.2})
    r_kill = risk.evaluate(
        state=dd_snap, decision=valid_dec, setup=setup, policy=policy, account_equity_usd=84.8, quote_volume_24h_usd=80_000_000.0
    )
    assert not r_kill.approved and r_kill.kill_switch_triggered is True


def test_reconciliation_and_execution_gate_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    rep_ok = reconcile_positions(
        {"AAVE/USDT:USDT": {"side": "long", "qty": 0.5}},
        {"AAVE/USDT:USDT": {"side": "long", "qty": 0.5}},
    )
    assert rep_ok.clean is True and rep_ok.halt_trading is False

    rep_bad = reconcile_positions(
        {"AAVE/USDT:USDT": {"side": "long", "qty": 0.5}},
        {"AAVE/USDT:USDT": {"side": "long", "qty": 0.8}},
    )
    assert rep_bad.clean is False and rep_bad.halt_trading is True

    monkeypatch.setenv("LIVE_GATE_APPROVED", "false")
    with pytest.raises(LiveGateLockedError):
        CCXTBinancePerpAdapter(mode="live", initial_paper_balance_usd=100.0)


@pytest.mark.asyncio
async def test_walk_forward_june_2026_cutoff_and_btc_comparison() -> None:
    policy = PolicyConfig()
    setup = _sample_setup("long")

    # 1. Pre-July-2026 timestamps MUST block LLM providers (CutoffViolationError)
    pre_cutoff_start = int(datetime(2026, 3, 1, tzinfo=timezone.utc).timestamp() * 1000)
    pre_bars = _sample_ohlcv(pre_cutoff_start + 80 * 14_400_000, n=80, interval_ms=14_400_000, drift=0.3)

    class MockLLMProvider(DeterministicCalibratedReflexProvider):
        name = "mock-haiku-5.5"
        is_llm_model = True

    with pytest.raises(CutoffViolationError):
        await run_walk_forward_backtest(
            symbol_ohlcv={setup.symbol: pre_bars},
            btc_ohlcv=pre_bars,
            setups=[setup],
            policy=policy,
            provider=MockLLMProvider(),
            warmup_bars=35,
        )

    # 2. Post-July-2026 timestamps run cleanly and benchmark against holding BTC
    post_start = MODEL_TRAINING_CUTOFF_MS + 90 * 14_400_000
    post_bars = _sample_ohlcv(post_start, n=80, interval_ms=14_400_000, drift=0.35)
    btc_flat = _sample_ohlcv(post_start, n=80, interval_ms=14_400_000, drift=0.01)

    wf = await run_walk_forward_backtest(
        symbol_ohlcv={setup.symbol: post_bars},
        btc_ohlcv=btc_flat,
        setups=[setup],
        policy=policy,
        provider=DeterministicCalibratedReflexProvider(),
        warmup_bars=35,
    )
    assert "HOLDING BTC AFTER COSTS" in wf.headline_verdict
    assert isinstance(wf.beats_btc_hold, bool)


def test_nightly_brier_calibration_versioning_and_rollback(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    reg = PolicyRegistry(tmp_path / "policies")

    # Write 12 overconfident losing predictions (pred=0.88, outcome=0)
    events = [
        {"event_type": "fill", "predicted_prob": 0.88, "realized_outcome": 0.0}
        for _ in range(10)
    ] + [
        {"event_type": "miss", "predicted_prob": 0.85, "realized_outcome": 1.0}
        for _ in range(2)
    ]
    journal.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")

    brier, gap = compute_brier_and_calibration(events)
    assert brier > 0.50 and gap > 0.40

    rep = run_nightly_self_improvement(journal_path=journal, registry=reg, walk_forward_passed=True)
    assert rep.regression_passed is True
    assert rep.proposed_policy.version == 2
    assert rep.proposed_policy.min_direction_confidence > 0.80
    assert rep.proposed_policy.status != "approved_live"

    # Never allow silent live promotion
    with pytest.raises(PermissionError):
        reg.save_version(rep.proposed_policy.model_copy(update={"status": "approved_live"}))

    # Instant rollback restores v1
    restored = reg.rollback_to_parent()
    assert restored.version == 1
    assert restored.min_direction_confidence == 0.80


def test_compiled_finalists_schema_validity() -> None:
    finalists = get_compiled_finalists()
    assert 5 <= len(finalists) <= 10
    for f in finalists:
        assert f.invalidation_price > 0
        assert len(f.confirmed_catalysts) >= 1
        assert len(f.bear_case) >= 15


def test_paper_exploration_opens_on_lean_but_keeps_hard_caps() -> None:
    from trading_agent.runtime import AutonomousTradingRuntime

    policy = PolicyConfig()
    setup = _sample_setup("long")
    risk = HardRiskEngine()
    now_ms = 1_790_000_000_000
    ohlcv = _sample_ohlcv(now_ms)
    snap = build_market_state_snapshot(
        symbol=setup.symbol,
        decision_ts_ms=now_ms,
        local_clock_ts_ms=now_ms,
        exchange_server_ts_ms=now_ms,
        ohlcv_closed=ohlcv,
        orderbook=_sample_book(ohlcv[-1][4], now_ms, spread_bps=3.0, depth_usd=120_000.0),
        funding_rate=0.0,
        oi_change_pct=0.0,
        btc_regime_ret_24h_pct=0.5,
        account_equity_usd=100.0,
        peak_equity_usd=100.0,
        daily_pnl_usd=0.0,
        open_positions={},
        setup=setup,
        policy=policy,
    )
    lean = ReflexDecision(
        action="hold",
        regime="mean_reverting",
        direction="long",
        direction_confidence=0.69,
        toxic_flow=None,
        setup_quality=1,
        risk_state="safe",
    )
    kwargs = dict(state=snap, decision=lean, setup=setup, policy=policy, account_equity_usd=100.0,
                  quote_volume_24h_usd=80_000_000.0, step_size=0.01, min_qty=0.01)

    strict = risk.evaluate(**kwargs)
    assert strict.approved is False and strict.reject_reason == "REFLEX_HOLD"

    explore = risk.evaluate(**kwargs, exploration=True)
    assert explore.approved is True and explore.order is not None
    assert explore.order.side == "buy"
    assert explore.order.risk_usd <= 1.0001  # half of the 2% cap on $100
    assert explore.order.leverage <= 2

    full = risk.evaluate(**{**kwargs, "state": snap.model_copy(update={"open_positions_count": 3})}, exploration=True)
    assert full.approved is False and "MAX_OPEN_POSITIONS_REACHED" in (full.reject_reason or "")

    with pytest.raises(ValueError):
        AutonomousTradingRuntime(mode="testnet", paper_explore=True)


def test_scalp_scraper_14_slots_and_fast_green_harvest(tmp_path: Path) -> None:
    from trading_agent.runtime import AutonomousTradingRuntime

    policy = PolicyConfig()
    setup = _sample_setup("neutral")
    risk = HardRiskEngine()
    now_ms = 1_790_000_000_000
    ohlcv = _sample_ohlcv(now_ms)
    # Verify slot #11 (when 10 positions are already open!) is APPROVED in scalp_scraper mode
    snap10 = build_market_state_snapshot(
        symbol=setup.symbol,
        decision_ts_ms=now_ms,
        local_clock_ts_ms=now_ms,
        exchange_server_ts_ms=now_ms,
        ohlcv_closed=ohlcv,
        orderbook=_sample_book(ohlcv[-1][4], now_ms, spread_bps=3.0, depth_usd=120_000.0),
        funding_rate=0.0,
        oi_change_pct=0.0,
        btc_regime_ret_24h_pct=0.4,
        account_equity_usd=100.0,
        peak_equity_usd=100.0,
        daily_pnl_usd=0.0,
        open_positions={f"SYM{i}/USDT:USDT": {"side": "long", "qty": 1.0, "notional_usd": 19.0} for i in range(10)},
        setup=setup,
        policy=policy,
    )
    dec = ReflexDecision(
        action="hold",
        regime="mean_reverting",
        direction="long",
        direction_confidence=0.61,
        toxic_flow=None,
        setup_quality=0,
        risk_state="safe",
    )
    res = risk.evaluate(
        state=snap10,
        decision=dec,
        setup=setup,
        policy=policy,
        account_equity_usd=100.0,
        quote_volume_24h_usd=50_000_000.0,
        step_size=0.01,
        min_qty=0.01,
        scalp_scraper=True,
    )
    assert res.approved is True and res.order is not None

    # Verify fast_scrape banks positive net profit automatically once held >= 60s
    adapter = CCXTBinancePerpAdapter(mode="paper", initial_paper_balance_usd=100.0, policy=policy, state_path=tmp_path / "p.json")
    adapter._execute_paper_fill(res.order, now_ms - 70_000)
    assert setup.symbol in adapter.positions
    adapter.positions[setup.symbol]["opened_ts_ms"] = int(time.time() * 1000) - 70_000
    rallied_mid = float(res.order.entry_ref_price) * 1.0032
    closed_rec = adapter.check_paper_protective_brackets(setup.symbol, rallied_mid, fast_scrape=True)
    assert closed_rec is not None
    assert closed_rec["bracket_reason"] in ("FAST_GREEN_SCRAPE", "FAST_PROFIT_TARGET", "TAKE_PROFIT")
    assert float(closed_rec["net_trade_pnl_usd"]) > 0.0
    assert len(adapter.closed_trades) == 1

    with pytest.raises(ValueError):
        AutonomousTradingRuntime(mode="live", scalp_scraper=True)
