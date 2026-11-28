"""Causal Walk-Forward Backtester (Fees & Slippage ON, Mandatory BTC Hold Benchmark & June 2026 Cutoff)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Sequence

from trading_agent.reflex import DeterministicCalibratedReflexProvider, ReflexProvider, ReflexRunner
from trading_agent.risk_engine import HardRiskEngine
from trading_agent.schemas import FinalistSetupSchema, PolicyConfig
from trading_agent.state_engine import build_market_state_snapshot

# Post-June-2026 strict cutoff: 2026-07-01T00:00:00Z
MODEL_TRAINING_CUTOFF_MS = int(datetime(2026, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


class CutoffViolationError(RuntimeError):
    """Raised when attempting to backtest an LLM/model REFLEX on pre-July-2026 memorized data."""


@dataclass(frozen=True)
class WalkForwardResult:
    window_label: str
    start_utc: str
    end_utc: str
    code_rules_only: bool
    initial_equity_usd: float
    final_equity_usd: float
    strategy_net_return_pct: float
    btc_hold_net_return_pct: float
    excess_vs_btc_pct: float
    beats_btc_hold: bool
    headline_verdict: str
    max_drawdown_pct: float
    sharpe_annualized: float
    trades_count: int
    win_rate_pct: float
    total_fees_and_slippage_usd: float
    brier_score: float


def _dedup_sort_bars(bars: Sequence[Sequence[float]]) -> list[list[float]]:
    by_ts = {int(b[0]): [float(x) for x in b[:6]] for b in bars}
    return [by_ts[k] for k in sorted(by_ts.keys())]


def compute_btc_buy_and_hold_return_pct(
    btc_ohlcv: Sequence[Sequence[float]],
    start_ts_ms: int,
    end_ts_ms: int,
    taker_fee_rate: float = 0.0005,
    slippage_bps: float = 4.0,
) -> float:
    """Compute net 1x Buy-and-Hold BTC return over [start_ts_ms, end_ts_ms] including entry & exit costs."""
    sorted_btc = _dedup_sort_bars(btc_ohlcv)
    bars = [b for b in sorted_btc if start_ts_ms <= int(b[0]) <= end_ts_ms]
    if len(bars) < 2:
        return 0.0
    cost = taker_fee_rate + (slippage_bps / 10_000.0)
    entry_px = float(bars[0][1]) * (1.0 + cost)
    exit_px = float(bars[-1][4]) * (1.0 - cost)
    return round(((exit_px - entry_px) / entry_px) * 100.0, 3)


async def run_walk_forward_backtest(
    *,
    symbol_ohlcv: dict[str, Sequence[Sequence[float]]],
    btc_ohlcv: Sequence[Sequence[float]],
    setups: Sequence[FinalistSetupSchema],
    policy: PolicyConfig,
    provider: ReflexProvider | None = None,
    initial_equity_usd: float = 100.0,
    warmup_bars: int = 45,
    candle_interval_ms: int = 14_400_000,
    window_label: str = "post_cutoff_2026H2",
) -> WalkForwardResult:
    """
    Chronological bar-by-bar walk-forward simulation across finalist universe:
    - Enforces post-June-2026 cutoff whenever `provider.is_llm_model` is True.
    - Uses ONLY closed candles (`open_ts + candle_interval_ms <= decision_ts`).
    - Gap-aware SL/TP fills + unclipped spread/depth/volume gates + fees & slippage ON.
    - Benchmarks directly against holding BTC over the exact same test window.
    """
    active_provider = provider or DeterministicCalibratedReflexProvider()
    runner = ReflexRunner(provider=active_provider)
    risk_engine = HardRiskEngine()

    setup_map = {s.symbol: s for s in setups if s.symbol in symbol_ohlcv}
    if not setup_map:
        raise ValueError("No matching symbols between setups and symbol_ohlcv")

    btc_sorted = _dedup_sort_bars(btc_ohlcv)
    all_ts = [int(b[0]) for b in btc_sorted]
    ts_to_btc_idx = {int(b[0]): idx for idx, b in enumerate(btc_sorted)}
    if len(all_ts) <= warmup_bars + 5:
        raise ValueError(f"Insufficient timeline bars ({len(all_ts)}) for warmup={warmup_bars}")

    eval_timestamps = all_ts[warmup_bars:]
    first_eval_ts = eval_timestamps[0]
    last_eval_ts = eval_timestamps[-1]

    if active_provider.is_llm_model and first_eval_ts < MODEL_TRAINING_CUTOFF_MS:
        raise CutoffViolationError(
            f"Model '{active_provider.name}' cannot be backtested before 2026-07-01T00:00:00Z "
            f"(got bar {first_eval_ts} < {MODEL_TRAINING_CUTOFF_MS}). Earlier data tests code rules only."
        )

    cash = float(initial_equity_usd)
    peak_eq = float(initial_equity_usd)
    max_dd_pct = 0.0
    open_positions: dict[str, dict[str, Any]] = {}
    closed_pnls: list[float] = []
    total_costs_usd = 0.0
    eq_series: list[float] = [cash]
    brier_pairs: list[tuple[float, float]] = []

    day_bucket = -1
    day_start_eq = cash

    sym_bars_sorted = {sym: _dedup_sort_bars(symbol_ohlcv[sym]) for sym in setup_map}
    sym_ptr = {sym: 0 for sym in setup_map}
    halted_by_kill = False

    for ts in eval_timestamps:
        if halted_by_kill:
            break
        decision_ts = ts + candle_interval_ms
        cur_day = decision_ts // 86_400_000

        for sym, bars in sym_bars_sorted.items():
            while sym_ptr[sym] < len(bars) and int(bars[sym_ptr[sym]][0]) <= ts:
                sym_ptr[sym] += 1

        # 1. Resolve intra-bar SL / TP on existing positions using current bar [ts] (gap-aware, conservative SL-first)
        for sym in list(open_positions.keys()):
            idx = sym_ptr[sym] - 1
            if idx < 0:
                continue
            bar = sym_bars_sorted[sym][idx]
            b_open, b_high, b_low = float(bar[1]), float(bar[2]), float(bar[3])
            pos = open_positions[sym]
            sl = float(pos["stop_loss_price"])
            tp = float(pos["take_profit_price"])
            qty = float(pos["qty"])
            entry = float(pos["entry_price"])

            exit_px = None
            ref_trigger = sl
            if pos["side"] == "long":
                if b_low <= sl:
                    ref_trigger = min(b_open, sl)
                    exit_px = ref_trigger * (1.0 - 0.0005)
                elif b_high >= tp:
                    ref_trigger = max(b_open, tp) if b_open > tp else tp
                    exit_px = ref_trigger * (1.0 - 0.0003)
            else:
                if b_high >= sl:
                    ref_trigger = max(b_open, sl)
                    exit_px = ref_trigger * (1.0 + 0.0005)
                elif b_low <= tp:
                    ref_trigger = min(b_open, tp) if b_open < tp else tp
                    exit_px = ref_trigger * (1.0 + 0.0003)

            if exit_px is not None:
                open_positions.pop(sym)
                exit_notional = qty * exit_px
                exit_fee = exit_notional * policy.taker_fee_rate
                slip_usd = abs(qty * (exit_px - ref_trigger))
                gross = qty * ((exit_px - entry) if pos["side"] == "long" else (entry - exit_px))
                net_pnl = gross - exit_fee
                cash += net_pnl
                total_costs_usd += exit_fee + slip_usd
                tot_trade_net = net_pnl - float(pos["entry_fee_usd"])
                closed_pnls.append(tot_trade_net)
                brier_pairs.append((float(pos["entry_conf"]), 1.0 if tot_trade_net > 0 else 0.0))

        # Mark-to-market equity across all open positions
        unreal = 0.0
        for sym, pos in open_positions.items():
            idx = sym_ptr[sym] - 1
            px = float(sym_bars_sorted[sym][idx][4])
            q = float(pos["qty"])
            unreal += q * ((px - float(pos["entry_price"])) if pos["side"] == "long" else (float(pos["entry_price"]) - px))
            pos["notional_usd"] = q * px

        equity = max(0.01, cash + unreal)
        peak_eq = max(peak_eq, equity)
        dd_pct = ((peak_eq - equity) / peak_eq) * 100.0
        max_dd_pct = max(max_dd_pct, dd_pct)
        eq_series.append(equity)

        if cur_day != day_bucket:
            day_bucket = cur_day
            day_start_eq = equity
        daily_pnl_usd = equity - day_start_eq

        bars_per_24h = max(1, 86_400_000 // candle_interval_ms)
        btc_idx = ts_to_btc_idx[ts]
        btc_now = float(btc_sorted[btc_idx][4])
        btc_prev = float(btc_sorted[max(0, btc_idx - bars_per_24h)][4])
        btc_ret_24h = ((btc_now / btc_prev) - 1.0) * 100.0

        # 2. Evaluate each finalist on strictly closed history
        for sym, setup in setup_map.items():
            end_i = sym_ptr[sym]
            if end_i < 30:
                continue
            hist = sym_bars_sorted[sym][max(0, end_i - 65) : end_i]
            last_bar = hist[-1]
            c_px = float(last_bar[4])
            # Real trailing 24h quote volume from closed bars (unforced!)
            recent_24h = hist[-bars_per_24h:]
            bar_qvol_24h = sum(float(b[4]) * float(b[5]) for b in recent_24h)

            # Unclipped volatility- & liquidity-scaled spread and top-10 depth
            bar_range_pct = ((float(last_bar[2]) - float(last_bar[3])) / max(c_px, 1e-9)) * 100.0
            synth_spread_bps = max(2.5, 2.2 + bar_range_pct * 0.95)
            half_sp = c_px * (synth_spread_bps / 20_000.0)
            depth_side_usd = max(500.0, bar_qvol_24h * 0.0012)
            hl_span = max(float(last_bar[2]) - float(last_bar[3]), 1e-9)
            clv = ((c_px - float(last_bar[3])) / hl_span) * 2.0 - 1.0
            bid_mult = 1.0 + 0.22 * clv
            ask_mult = 1.0 - 0.22 * clv
            ob = {
                "timestamp": decision_ts - 500,
                "bids": [[c_px - half_sp, (depth_side_usd * bid_mult) / c_px]],
                "asks": [[c_px + half_sp, (depth_side_usd * ask_mult) / c_px]],
            }

            snap = build_market_state_snapshot(
                symbol=sym,
                decision_ts_ms=decision_ts,
                local_clock_ts_ms=decision_ts,
                exchange_server_ts_ms=decision_ts,
                ohlcv_closed=hist,
                orderbook=ob,
                funding_rate=0.0001 if setup.bias == "short" else -0.00005,
                oi_change_pct=0.0,
                btc_regime_ret_24h_pct=btc_ret_24h,
                account_equity_usd=equity,
                peak_equity_usd=peak_eq,
                daily_pnl_usd=daily_pnl_usd,
                open_positions=open_positions,
                setup=setup,
                policy=policy,
                candle_interval_ms=candle_interval_ms,
                day_start_equity_usd=day_start_eq,
            )

            decision = await runner.evaluate_candle(snap, setup, policy)
            gate = risk_engine.evaluate(
                state=snap,
                decision=decision,
                setup=setup,
                policy=policy,
                account_equity_usd=equity,
                quote_volume_24h_usd=bar_qvol_24h,
                step_size=0.001,
                min_qty=0.001,
            )

            if gate.kill_switch_triggered:
                for osym, opos in list(open_positions.items()):
                    oidx = sym_ptr[osym] - 1
                    opx = float(sym_bars_sorted[osym][oidx][4]) * (0.9994 if opos["side"] == "long" else 1.0006)
                    oq = float(opos["qty"])
                    ofee = oq * opx * policy.taker_fee_rate
                    ogross = oq * ((opx - float(opos["entry_price"])) if opos["side"] == "long" else (float(opos["entry_price"]) - opx))
                    onet = ogross - ofee
                    cash += onet
                    total_costs_usd += ofee
                    tot_kill_net = onet - float(opos["entry_fee_usd"])
                    closed_pnls.append(tot_kill_net)
                    brier_pairs.append((float(opos["entry_conf"]), 1.0 if tot_kill_net > 0 else 0.0))
                    open_positions.pop(osym)
                halted_by_kill = True
                break

            if gate.approved and gate.order is not None:
                ord_i = gate.order
                slip_rate = ord_i.est_slippage_bps / 10_000.0
                if ord_i.reduce_only and sym in open_positions:
                    pos = open_positions.pop(sym)
                    f_px = c_px * (1.0 - slip_rate if ord_i.side == "sell" else 1.0 + slip_rate)
                    q = float(pos["qty"])
                    fee = q * f_px * policy.taker_fee_rate
                    gross = q * ((f_px - float(pos["entry_price"])) if pos["side"] == "long" else (float(pos["entry_price"]) - f_px))
                    net = gross - fee
                    cash += net
                    total_costs_usd += fee + abs(q * (f_px - c_px))
                    tot_trade_net = net - float(pos["entry_fee_usd"])
                    closed_pnls.append(tot_trade_net)
                    brier_pairs.append((float(pos["entry_conf"]), 1.0 if tot_trade_net > 0 else 0.0))
                elif not ord_i.reduce_only:
                    f_px = c_px * (1.0 + slip_rate if ord_i.side == "buy" else 1.0 - slip_rate)
                    fee = ord_i.qty * f_px * policy.taker_fee_rate
                    cash -= fee
                    total_costs_usd += fee + abs(ord_i.qty * (f_px - c_px))
                    open_positions[sym] = {
                        "symbol": sym,
                        "side": ord_i.position_side,
                        "qty": ord_i.qty,
                        "entry_price": f_px,
                        "stop_loss_price": ord_i.stop_loss_price,
                        "take_profit_price": ord_i.take_profit_price,
                        "notional_usd": ord_i.qty * f_px,
                        "entry_fee_usd": fee,
                        "entry_conf": decision.direction_confidence,
                    }

    # Final mark-to-market liquidation at end of test window
    for sym, pos in list(open_positions.items()):
        idx = sym_ptr[sym] - 1
        px = float(sym_bars_sorted[sym][idx][4])
        q = float(pos["qty"])
        fee = q * px * policy.taker_fee_rate
        gross = q * ((px - float(pos["entry_price"])) if pos["side"] == "long" else (float(pos["entry_price"]) - px))
        net = gross - fee
        cash += net
        total_costs_usd += fee
        tot_trade_net = net - float(pos["entry_fee_usd"])
        closed_pnls.append(tot_trade_net)
        brier_pairs.append((float(pos["entry_conf"]), 1.0 if tot_trade_net > 0 else 0.0))
        open_positions.pop(sym)

    final_eq = round(cash, 4)
    strat_ret_pct = round(((final_eq - initial_equity_usd) / initial_equity_usd) * 100.0, 3)
    btc_ret_pct = compute_btc_buy_and_hold_return_pct(
        btc_sorted, first_eval_ts, last_eval_ts, taker_fee_rate=policy.taker_fee_rate
    )
    excess_pct = round(strat_ret_pct - btc_ret_pct, 3)
    beats_btc = strat_ret_pct > btc_ret_pct

    if beats_btc:
        verdict = (
            f"BEATS HOLDING BTC AFTER COSTS: Strategy {strat_ret_pct:+.2f}% vs Hold BTC {btc_ret_pct:+.2f}% "
            f"(Excess {excess_pct:+.2f}%, MaxDD {max_dd_pct:.2f}%)"
        )
    else:
        verdict = (
            f"DOES NOT BEAT HOLDING BTC AFTER COSTS: Strategy {strat_ret_pct:+.2f}% vs Hold BTC {btc_ret_pct:+.2f}% "
            f"(Lag {excess_pct:+.2f}%, MaxDD {max_dd_pct:.2f}%)"
        )

    rets = [
        (eq_series[i] - eq_series[i - 1]) / max(eq_series[i - 1], 1e-9)
        for i in range(1, len(eq_series))
    ]
    mean_r = sum(rets) / max(len(rets), 1)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(len(rets) - 1, 1))
    bars_per_year = (365.25 * 86_400_000) / candle_interval_ms
    sharpe = (mean_r / std_r * math.sqrt(bars_per_year)) if std_r > 1e-12 else 0.0

    wins = sum(1 for p in closed_pnls if p > 0)
    wr_pct = (wins / len(closed_pnls) * 100.0) if closed_pnls else 0.0
    brier = sum((p - y) ** 2 for p, y in brier_pairs) / len(brier_pairs) if brier_pairs else 0.25

    start_iso = datetime.fromtimestamp(first_eval_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    end_iso = datetime.fromtimestamp(last_eval_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    return WalkForwardResult(
        window_label=window_label,
        start_utc=start_iso,
        end_utc=end_iso,
        code_rules_only=not active_provider.is_llm_model,
        initial_equity_usd=initial_equity_usd,
        final_equity_usd=final_eq,
        strategy_net_return_pct=strat_ret_pct,
        btc_hold_net_return_pct=btc_ret_pct,
        excess_vs_btc_pct=excess_pct,
        beats_btc_hold=beats_btc,
        headline_verdict=verdict,
        max_drawdown_pct=round(max_dd_pct, 3),
        sharpe_annualized=round(sharpe, 3),
        trades_count=len(closed_pnls),
        win_rate_pct=round(wr_pct, 2),
        total_fees_and_slippage_usd=round(total_costs_usd, 4),
        brier_score=round(brier, 4),
    )
