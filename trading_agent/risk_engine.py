"""Hard Code-Owned Risk Engine, Quarter-Kelly Sizer, Slippage Estimator & Reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import math
from typing import Any, Optional

from trading_agent.schemas import FinalistSetupSchema, MarketStateSnapshot, PolicyConfig, ReflexDecision

# Constitutional hard limits that no PolicyConfig JSON or model output can ever exceed
CONSTITUTIONAL_MAX_RISK_PER_TRADE = 0.02
CONSTITUTIONAL_MAX_DAILY_LOSS = 0.05
CONSTITUTIONAL_MAX_OPEN_POSITIONS = 3
CONSTITUTIONAL_MAX_LEVERAGE = 2.0
CONSTITUTIONAL_KILL_DRAWDOWN = 0.15
CONSTITUTIONAL_MAX_KELLY_FRACTION = 0.25

# Paper-only exploration gate (data collection for Brier calibration); never usable in testnet/live
EXPLORE_MIN_QUALITY = 1
EXPLORE_MIN_CONFIDENCE = 0.65
EXPLORE_RISK_MULTIPLIER = 0.5

# Paper-only high-turnover 10-15 mini-scalp scraper constants (strictly blocked outside paper mode)
SCALP_SCRAPER_MAX_POSITIONS = 14
SCALP_SCRAPER_MAX_LEVERAGE = 3.0
SCALP_SCRAPER_MIN_QUALITY = 0
SCALP_SCRAPER_MIN_CONFIDENCE = 0.56
SCALP_SCRAPER_SLOT_NOTIONAL_USD = 20.0


@dataclass(frozen=True)
class OrderIntent:
    """Validated, code-sized execution order approved by the Hard Risk Engine."""

    symbol: str
    side: str  # 'buy' or 'sell'
    position_side: str  # 'long' or 'short'
    reduce_only: bool
    qty: float
    notional_usd: float
    entry_ref_price: float
    stop_loss_price: float
    take_profit_price: float
    risk_usd: float
    risk_pct_of_equity: float
    kelly_full_fraction: float
    kelly_applied_fraction: float
    est_slippage_bps: float
    est_roundtrip_fees_usd: float
    leverage: int


@dataclass(frozen=True)
class RiskEvaluationResult:
    approved: bool
    order: Optional[OrderIntent]
    reject_reason: Optional[str]
    kill_switch_triggered: bool = False
    pause_new_risk: bool = False
    escalate_to_brain: bool = False
    escalation_reason: Optional[str] = None


@dataclass(frozen=True)
class ReconciliationReport:
    clean: bool
    discrepancies: list[str]
    halt_trading: bool


def floor_to_step(raw_qty: float, step_size: float) -> float:
    """Exact Decimal step flooring supporting any exchange TICK_SIZE (e.g. 1, 0.1, 0.05, 0.001)."""
    if raw_qty <= 0:
        return 0.0
    if step_size <= 0:
        return float(Decimal(str(raw_qty)).quantize(Decimal("0.000001"), rounding=ROUND_DOWN))
    d_qty = Decimal(str(raw_qty))
    d_step = Decimal(str(step_size))
    steps = (d_qty / d_step).to_integral_value(rounding=ROUND_DOWN)
    return float(steps * d_step)


def estimate_slippage_bps(
    order_notional_usd: float,
    side: str,
    top10_bid_usd: float,
    top10_ask_usd: float,
    spread_bps: float,
) -> float:
    """Conservative linear + square-root market impact model over visible Top-10 depth."""
    avail_depth = top10_ask_usd if side == "buy" else top10_bid_usd
    if avail_depth <= 0:
        return 999.0
    half_spread = 0.5 * spread_bps
    participation = order_notional_usd / avail_depth
    impact_bps = 18.0 * participation + 6.0 * math.sqrt(max(0.0, participation))
    return round(half_spread + impact_bps, 3)


def reconcile_positions(
    local_positions: dict[str, dict[str, Any]],
    exchange_positions: dict[str, dict[str, Any]],
    qty_rel_tol: float = 0.01,
) -> ReconciliationReport:
    """Compare local portfolio state against exchange-reported positions before trading."""
    discrepancies: list[str] = []
    all_syms = sorted(set(local_positions.keys()) | set(exchange_positions.keys()))
    for sym in all_syms:
        loc = local_positions.get(sym)
        ex = exchange_positions.get(sym)
        loc_q = float(loc.get("qty", 0.0)) if loc else 0.0
        ex_q = float(ex.get("qty", 0.0)) if ex else 0.0
        loc_side = str(loc.get("side", "")) if loc and abs(loc_q) > 0 else "flat"
        ex_side = str(ex.get("side", "")) if ex and abs(ex_q) > 0 else "flat"

        if loc_side != ex_side:
            discrepancies.append(f"{sym}: side mismatch local={loc_side}({loc_q}) vs exchange={ex_side}({ex_q})")
            continue
        if abs(loc_q) > 0 or abs(ex_q) > 0:
            denom = max(abs(loc_q), abs(ex_q), 1e-12)
            if abs(loc_q - ex_q) / denom > qty_rel_tol:
                discrepancies.append(f"{sym}: qty drift local={loc_q} vs exchange={ex_q}")

    return ReconciliationReport(
        clean=len(discrepancies) == 0,
        discrepancies=discrepancies,
        halt_trading=len(discrepancies) > 0,
    )


class HardRiskEngine:
    """
    Synchronous (<0.1ms) hard risk & fractional Kelly engine.
    No model output or policy file can override the constitutional ceilings enforced here.
    """

    def evaluate(
        self,
        *,
        state: MarketStateSnapshot,
        decision: ReflexDecision,
        setup: FinalistSetupSchema,
        policy: PolicyConfig,
        account_equity_usd: float,
        quote_volume_24h_usd: float,
        step_size: float = 0.001,
        min_qty: float = 0.001,
        exploration: bool = False,
        scalp_scraper: bool = False,
    ) -> RiskEvaluationResult:
        # exploration / scalp_scraper are PAPER-ONLY modes (enforced by runtime).
        # Clamp policy values to constitutional ceilings unconditionally (unless paper scalp_scraper slots are enabled)
        max_risk_pct = min(CONSTITUTIONAL_MAX_RISK_PER_TRADE, policy.max_risk_per_trade_pct)
        max_daily_loss_pct = min(CONSTITUTIONAL_MAX_DAILY_LOSS, policy.max_daily_loss_pct)
        max_open_pos = SCALP_SCRAPER_MAX_POSITIONS if scalp_scraper else min(CONSTITUTIONAL_MAX_OPEN_POSITIONS, policy.max_open_positions)
        max_lev = SCALP_SCRAPER_MAX_LEVERAGE if scalp_scraper else min(CONSTITUTIONAL_MAX_LEVERAGE, policy.max_leverage)
        kill_dd_pct = min(CONSTITUTIONAL_KILL_DRAWDOWN, policy.kill_switch_drawdown_pct)
        kelly_cap = min(CONSTITUTIONAL_MAX_KELLY_FRACTION, policy.kelly_fraction_cap)

        # 1. Hard 15% Drawdown Kill Switch (checked FIRST, zero model dependency)
        if state.drawdown_pct >= (kill_dd_pct * 100.0 - 1e-9):
            return RiskEvaluationResult(
                approved=False,
                order=None,
                reject_reason=f"KILL_SWITCH_DRAWDOWN ({state.drawdown_pct:.2f}% >= {kill_dd_pct*100:.1f}%)",
                kill_switch_triggered=True,
                pause_new_risk=True,
                escalate_to_brain=True,
                escalation_reason="kill_switch_15pct_drawdown_breached",
            )

        # 2. Open position exits: directional thesis invalidation OR REFLEX reversal exit
        if state.inv_side != 0:
            invalidated_long = setup.bias == "long" and state.inv_side == 1 and state.mid <= setup.invalidation_price
            invalidated_short = setup.bias == "short" and state.inv_side == -1 and state.mid >= setup.invalidation_price
            want_close_long = invalidated_long or (state.inv_side == 1 and decision.action == "sell" and not decision.skipped_late)
            want_close_short = invalidated_short or (state.inv_side == -1 and decision.action == "buy" and not decision.skipped_late)
            if want_close_long or want_close_short:
                close_side = "sell" if state.inv_side == 1 else "buy"
                raw_close_q = state.inv_notional_usd / max(state.mid, 1e-12)
                close_qty = floor_to_step(raw_close_q, step_size) or round(raw_close_q, 6)
                return RiskEvaluationResult(
                    approved=True,
                    order=OrderIntent(
                        symbol=state.symbol,
                        side=close_side,
                        position_side="long" if state.inv_side == 1 else "short",
                        reduce_only=True,
                        qty=close_qty,
                        notional_usd=round(close_qty * state.mid, 2),
                        entry_ref_price=state.mid,
                        stop_loss_price=state.mid,
                        take_profit_price=state.mid,
                        risk_usd=0.0,
                        risk_pct_of_equity=0.0,
                        kelly_full_fraction=0.0,
                        kelly_applied_fraction=0.0,
                        est_slippage_bps=round(0.5 * state.spread_bps, 2),
                        est_roundtrip_fees_usd=round(close_qty * state.mid * policy.taker_fee_rate, 4),
                        leverage=max(1, int(math.ceil(max_lev))),
                    ),
                    reject_reason=None,
                )

        # 3. Hard 5% Max Daily Loss Circuit Breaker
        if state.daily_pnl_pct <= -(max_daily_loss_pct * 100.0 - 1e-9):
            return RiskEvaluationResult(
                approved=False,
                order=None,
                reject_reason=f"MAX_DAILY_LOSS_HIT ({state.daily_pnl_pct:.2f}% <= -{max_daily_loss_pct*100:.1f}%)",
                pause_new_risk=True,
                escalate_to_brain=True,
                escalation_reason="daily_loss_limit_reached",
            )

        # 4. Crisis Regime Escalation (pauses new risk immediately)
        if decision.regime == "crisis":
            return RiskEvaluationResult(
                approved=False,
                order=None,
                reject_reason="CRISIS_REGIME_PAUSE",
                pause_new_risk=True,
                escalate_to_brain=True,
                escalation_reason=f"regime_crisis_on_{state.symbol}",
            )

        # 5. Latency skip & normal Neutral/Hold check BEFORE low-confidence escalation!
        if decision.skipped_late:
            return RiskEvaluationResult(False, None, "CANDLE_SKIPPED_LATE")

        # Escalate if an active directional call (non-neutral / non-hold) has confidence < 0.60
        if (
            decision.direction != "neutral"
            and decision.action in ("buy", "sell")
            and decision.direction_confidence < policy.escalation_confidence_floor
        ):
            return RiskEvaluationResult(
                approved=False,
                order=None,
                reject_reason=f"LOW_CONFIDENCE_ESCALATION ({decision.direction_confidence:.2f} < {policy.escalation_confidence_floor:.2f})",
                pause_new_risk=True,
                escalate_to_brain=True,
                escalation_reason=f"reflex_confidence_below_{policy.escalation_confidence_floor:.2f}",
            )

        if decision.direction == "neutral":
            return RiskEvaluationResult(False, None, "REFLEX_HOLD")
        if decision.action == "hold":
            if not (exploration or scalp_scraper):
                return RiskEvaluationResult(False, None, "REFLEX_HOLD")
            # Paper exploration / scalp_scraper: convert directional lean into entry candidate; code gates below decide
            decision = decision.model_copy(update={"action": "buy" if decision.direction == "long" else "sell"})
        if state.inv_side != 0:
            return RiskEvaluationResult(False, None, "POSITION_ALREADY_OPEN_ON_SYMBOL")

        # 6. Code-Owned REFLEX Gate
        if scalp_scraper:
            min_quality = SCALP_SCRAPER_MIN_QUALITY
            min_conf = SCALP_SCRAPER_MIN_CONFIDENCE
        elif exploration:
            min_quality = EXPLORE_MIN_QUALITY
            min_conf = EXPLORE_MIN_CONFIDENCE
        else:
            min_quality = max(2, policy.min_setup_quality)
            min_conf = max(0.80, policy.min_direction_confidence)
        if decision.setup_quality < min_quality:
            return RiskEvaluationResult(
                False, None, f"SETUP_QUALITY_BELOW_GATE ({decision.setup_quality} < {min_quality})"
            )
        if decision.direction_confidence <= min_conf:
            return RiskEvaluationResult(
                False,
                None,
                f"CONFIDENCE_BELOW_GATE ({decision.direction_confidence:.3f} <= {min_conf:.2f})",
            )
        if decision.risk_state != "safe":
            return RiskEvaluationResult(False, None, f"RISK_STATE_NOT_SAFE ({decision.risk_state})")
        if decision.toxic_flow is not None:
            return RiskEvaluationResult(False, None, f"TOXIC_FLOW_BLOCKED ({decision.toxic_flow})")

        # 7. Thesis Alignment, Allowed Regimes & Invalidation Check
        expected_action = "buy" if decision.direction == "long" else "sell"
        if decision.action != expected_action:
            return RiskEvaluationResult(False, None, "ACTION_DIRECTION_MISMATCH")
        if setup.bias != "neutral" and decision.direction != setup.bias:
            return RiskEvaluationResult(False, None, f"AGAINST_THESIS_BIAS ({decision.direction} != {setup.bias})")
        if decision.regime not in setup.allowed_regimes:
            return RiskEvaluationResult(False, None, f"REGIME_NOT_ALLOWED ({decision.regime})")
        if setup.bias == "long" and decision.direction == "long" and state.mid <= setup.invalidation_price:
            return RiskEvaluationResult(False, None, f"THESIS_INVALIDATED ({state.mid} <= {setup.invalidation_price})")
        if setup.bias == "short" and decision.direction == "short" and state.mid >= setup.invalidation_price:
            return RiskEvaluationResult(False, None, f"THESIS_INVALIDATED ({state.mid} >= {setup.invalidation_price})")

        # 8. Hard Portfolio Position Count & Leverage Caps (3 positions, 2x leverage)
        if state.open_positions_count >= max_open_pos:
            return RiskEvaluationResult(
                False, None, f"MAX_OPEN_POSITIONS_REACHED ({state.open_positions_count}/{max_open_pos})"
            )

        max_portfolio_notional = account_equity_usd * max_lev
        remaining_notional_cap = max_portfolio_notional - state.gross_exposure_usd
        if remaining_notional_cap < setup.min_notional_usd:
            return RiskEvaluationResult(False, None, "MAX_LEVERAGE_EXPOSURE_REACHED")

        # 9. Liquidity & Spread Checks
        if quote_volume_24h_usd < setup.min_24h_volume_usd:
            return RiskEvaluationResult(
                False, None, f"INSUFFICIENT_24H_VOLUME (${quote_volume_24h_usd:,.0f} < ${setup.min_24h_volume_usd:,.0f})"
            )
        eff_max_spread = max(16.0, policy.max_spread_bps) if scalp_scraper else policy.max_spread_bps
        if state.spread_bps > eff_max_spread:
            return RiskEvaluationResult(False, None, f"SPREAD_TOO_WIDE ({state.spread_bps:.1f}bps)")
        side_book_usd = state.top10_ask_usd if decision.action == "buy" else state.top10_bid_usd
        eff_min_book = 800.0 if scalp_scraper else policy.min_top10_book_usd
        if side_book_usd < eff_min_book:
            return RiskEvaluationResult(False, None, f"THIN_ORDERBOOK (${side_book_usd:,.0f})")

        # 10. Fractional Kelly / Mini-Scalp Position Sizing
        min_stop_floor = 0.0032 if scalp_scraper else 0.006
        stop_dist_pct = max((setup.stop_atr_mult * state.atr_pct) / 100.0, min_stop_floor)
        if scalp_scraper:
            stop_dist_pct = min(stop_dist_pct, 0.0065)
        gross_reward_pct = max(stop_dist_pct * setup.target_rr, 0.0038 if scalp_scraper else 0.0)

        per_slot_notional_ceiling = (
            min(remaining_notional_cap, max(SCALP_SCRAPER_SLOT_NOTIONAL_USD, max_portfolio_notional / max_open_pos))
            if scalp_scraper
            else min(remaining_notional_cap, max_portfolio_notional / max(1, max_open_pos) * 1.35)
        )
        prov_slip_bps = estimate_slippage_bps(
            min(per_slot_notional_ceiling, account_equity_usd),
            decision.action,
            state.top10_bid_usd,
            state.top10_ask_usd,
            state.spread_bps,
        )
        if prov_slip_bps > policy.max_slippage_bps:
            return RiskEvaluationResult(False, None, f"SLIPPAGE_TOO_HIGH ({prov_slip_bps:.1f}bps)")

        roundtrip_cost_pct = 2.0 * policy.taker_fee_rate + 2.0 * (prov_slip_bps / 10_000.0)
        net_loss_pct = stop_dist_pct + roundtrip_cost_pct
        net_win_pct = gross_reward_pct - roundtrip_cost_pct
        if not scalp_scraper and net_win_pct <= net_loss_pct:
            return RiskEvaluationResult(False, None, "NEGATIVE_NET_RR_AFTER_COSTS")
        if scalp_scraper and net_win_pct <= 0.0015:
            return RiskEvaluationResult(False, None, "NET_SCALP_TARGET_TOO_SMALL")

        b_ratio = max(0.5, net_win_pct / max(net_loss_pct, 1e-9))
        p_win = decision.direction_confidence
        q_lose = 1.0 - p_win
        kelly_full = max(0.0, (p_win * b_ratio - q_lose) / b_ratio)
        if not scalp_scraper and kelly_full <= 0.0:
            return RiskEvaluationResult(False, None, "NON_POSITIVE_KELLY_EDGE")

        if scalp_scraper:
            # Uniform mini-slot allocation (~$18-$21 notional per trade across 14 slots, risking ~0.12%-0.18% of equity)
            kelly_applied = min(kelly_cap, max(0.0025, kelly_cap * kelly_full))
            raw_notional_usd = min(per_slot_notional_ceiling, remaining_notional_cap)
        else:
            kelly_applied = kelly_cap * kelly_full
            risk_pct = min(kelly_applied, max_risk_pct * (EXPLORE_RISK_MULTIPLIER if exploration else 1.0))
            target_risk_usd = account_equity_usd * risk_pct
            raw_notional_usd = min(target_risk_usd / net_loss_pct, per_slot_notional_ceiling, remaining_notional_cap)
        if raw_notional_usd < setup.min_notional_usd:
            return RiskEvaluationResult(
                False,
                None,
                f"BELOW_EXCHANGE_MIN_NOTIONAL (${raw_notional_usd:.2f} < ${setup.min_notional_usd:.2f})",
            )

        qty = floor_to_step(raw_notional_usd / state.mid, step_size)
        final_notional_usd = qty * state.mid
        if qty < min_qty or final_notional_usd < setup.min_notional_usd:
            return RiskEvaluationResult(
                False,
                None,
                f"LOT_STEP_BELOW_MIN_NOTIONAL (qty={qty}, notional=${final_notional_usd:.2f})",
            )

        final_slip_bps = estimate_slippage_bps(
            final_notional_usd, decision.action, state.top10_bid_usd, state.top10_ask_usd, state.spread_bps
        )
        if final_slip_bps > policy.max_slippage_bps:
            return RiskEvaluationResult(False, None, f"FINAL_SLIPPAGE_EXCEEDED ({final_slip_bps:.1f}bps)")

        final_cost_pct = 2.0 * policy.taker_fee_rate + 2.0 * (final_slip_bps / 10_000.0)
        final_risk_usd = final_notional_usd * (stop_dist_pct + final_cost_pct)
        if final_risk_usd > account_equity_usd * (max_risk_pct + 1e-6):
            return RiskEvaluationResult(False, None, "RISK_CAP_EXCEEDED_POST_ROUNDING")

        if (state.gross_exposure_usd + final_notional_usd) > account_equity_usd * (max_lev + 1e-6):
            return RiskEvaluationResult(False, None, "LEVERAGE_CAP_EXCEEDED_POST_ROUNDING")

        if decision.direction == "long":
            sl_px = state.mid * (1.0 - stop_dist_pct)
            tp_px = state.mid * (1.0 + gross_reward_pct)
        else:
            sl_px = state.mid * (1.0 + stop_dist_pct)
            tp_px = max(state.mid * 0.05, state.mid * (1.0 - gross_reward_pct))

        # Use configured max_lev (2x) for isolated margin efficiency across up to 3 concurrent slots
        eff_lev = max(1, int(math.ceil(max_lev)))

        return RiskEvaluationResult(
            approved=True,
            order=OrderIntent(
                symbol=state.symbol,
                side=decision.action,
                position_side=decision.direction,
                reduce_only=False,
                qty=qty,
                notional_usd=round(final_notional_usd, 2),
                entry_ref_price=round(state.mid, 6),
                stop_loss_price=round(sl_px, 6),
                take_profit_price=round(tp_px, 6),
                risk_usd=round(final_risk_usd, 4),
                risk_pct_of_equity=round((final_risk_usd / account_equity_usd) * 100.0, 3),
                kelly_full_fraction=round(kelly_full, 6),
                kelly_applied_fraction=math.floor(kelly_applied * 1_000_000) / 1_000_000,
                est_slippage_bps=final_slip_bps,
                est_roundtrip_fees_usd=round(final_notional_usd * 2.0 * policy.taker_fee_rate, 4),
                leverage=eff_lev,
            ),
            reject_reason=None,
        )
