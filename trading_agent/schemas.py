"""Typed Pydantic schemas for State Snapshot, Finalist Thesis, REFLEX Output, Risk & Policy."""
from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


RegimeType = Literal["trending", "mean_reverting", "high_vol", "crisis"]
DirectionType = Literal["long", "short", "neutral"]
ActionType = Literal["buy", "sell", "hold"]
RiskStateType = Literal["safe", "near_limit", "reduce"]


class FinalistSetupSchema(BaseModel):
    """Compiled BRAIN research thesis evaluated per candle by REFLEX & gated in code."""

    symbol: str = Field(..., description="CCXT perp symbol, e.g. AAVE/USDT:USDT")
    binance_symbol: str = Field(..., description="Raw Binance symbol, e.g. AAVEUSDT")
    bias: DirectionType
    allowed_regimes: list[RegimeType]
    thesis_summary: str
    confirmed_catalysts: list[str]
    speculative_catalysts: list[str]
    value_accrual_mechanism: str
    supply_unlock_note: str
    bear_case: str
    invalidation_price: float = Field(..., gt=0.0)
    invalidation_condition: str
    min_24h_volume_usd: float = Field(default=25_000_000.0, gt=0.0)
    min_notional_usd: float = Field(default=5.0, gt=0.0)
    stop_atr_mult: float = Field(default=1.5, gt=0.2, le=5.0)
    target_rr: float = Field(default=2.2, ge=1.2, le=6.0)


class MarketStateSnapshot(BaseModel):
    """
    Compact numeric snapshot (<400 tokens) with strict causal timestamps.
    This is the ONLY input the REFLEX sees.
    """

    symbol: str
    decision_ts_ms: int
    candle_close_ts_ms: int
    book_ts_ms: int
    mid: float = Field(..., gt=0.0)
    spread_bps: float = Field(..., ge=0.0)
    obi_top10: float = Field(..., ge=-1.0, le=1.0)
    top10_bid_usd: float = Field(..., ge=0.0)
    top10_ask_usd: float = Field(..., ge=0.0)
    atr_pct: float = Field(..., ge=0.0)
    realized_vol_pct: float = Field(..., ge=0.0)
    ret_1_bar_pct: float
    ret_6_bar_pct: float
    ema_fast_vs_slow_pct: float
    rsi_14: float = Field(..., ge=0.0, le=100.0)
    rvol_20: float = Field(..., ge=0.0)
    funding_bps: float
    oi_change_pct: float
    btc_regime_ret_24h_pct: float
    inv_side: int = Field(..., ge=-1, le=1, description="-1 short, 0 flat, +1 long")
    inv_notional_usd: float = Field(..., ge=0.0)
    gross_exposure_usd: float = Field(..., ge=0.0)
    gross_leverage_x: float = Field(..., ge=0.0)
    open_positions_count: int = Field(..., ge=0)
    daily_pnl_pct: float
    drawdown_pct: float = Field(..., ge=0.0)
    thesis_bias: DirectionType = "long"
    invalidation_dist_pct: float = 0.0

    def to_compact_prompt_json(self) -> str:
        """Serialize compactly and verify strict <400 token ceiling."""
        payload = self.model_dump(mode="json")
        for k, v in list(payload.items()):
            if isinstance(v, float):
                payload[k] = round(v, 5)
        raw = json.dumps(payload, separators=(",", ":"))
        est_tokens = max(len(raw) // 3, raw.count(",") * 4 + 16)
        if est_tokens >= 400:
            raise ValueError(f"MarketStateSnapshot exceeded 400-token ceiling (est={est_tokens} tokens, len={len(raw)})")
        return raw


class ReflexDecision(BaseModel):
    """Typed output produced by REFLEX on every candle. Owns zero order or sizing logic."""

    action: ActionType
    regime: RegimeType
    direction: DirectionType
    direction_confidence: float = Field(..., ge=0.0, le=1.0)
    toxic_flow: Optional[str] = None
    setup_quality: int = Field(..., ge=0, le=3)
    risk_state: RiskStateType
    rationale: str = Field(default="ok", max_length=280)
    provider: str = Field(default="deterministic")
    latency_ms: float = Field(default=0.0, ge=0.0)
    skipped_late: bool = False

    @field_validator("rationale", mode="before")
    @classmethod
    def _truncate_rationale(cls, v: Any) -> str:
        return str(v or "ok")[:280]


class PolicyConfig(BaseModel):
    """Versioned threshold & constitutional risk configuration managed by code & nightly review."""

    version: int = 1
    parent_version: Optional[int] = None
    status: Literal["active_paper", "staged", "approved_live", "rolled_back"] = "active_paper"
    min_setup_quality: int = Field(default=2, ge=2, le=3)
    min_direction_confidence: float = Field(default=0.80, ge=0.80, le=0.98)
    escalation_confidence_floor: float = Field(default=0.60, ge=0.40, le=0.85)
    kelly_fraction_cap: float = Field(default=0.25, gt=0.0, le=0.25)
    # Constitutional hard ceilings enforced in both schema & HardRiskEngine
    max_risk_per_trade_pct: float = Field(default=0.02, gt=0.0, le=0.02)
    max_daily_loss_pct: float = Field(default=0.05, gt=0.0, le=0.05)
    max_open_positions: int = Field(default=3, ge=1, le=3)
    max_leverage: float = Field(default=2.0, gt=0.0, le=2.0)
    kill_switch_drawdown_pct: float = Field(default=0.15, gt=0.0, le=0.15)
    max_reflex_latency_ms: float = Field(default=1500.0, gt=10.0)
    max_feed_staleness_ms: int = Field(default=90_000, gt=1000)
    max_clock_skew_ms: int = Field(default=2_500, gt=100)
    max_spread_bps: float = Field(default=12.0, gt=0.5)
    max_slippage_bps: float = Field(default=15.0, gt=0.5)
    min_top10_book_usd: float = Field(default=5_000.0, gt=100.0)
    maker_fee_rate: float = Field(default=0.0002, ge=0.0)
    taker_fee_rate: float = Field(default=0.0005, ge=0.0)
