"""REFLEX Per-Candle Judge Interface: Jev by TypeSafe, Claude Haiku 5.5, and Calibrated Fallback."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from typing import Any, Optional, Protocol

import aiohttp

from trading_agent.schemas import (
    ActionType,
    DirectionType,
    FinalistSetupSchema,
    MarketStateSnapshot,
    PolicyConfig,
    ReflexDecision,
    RegimeType,
    RiskStateType,
)

logger = logging.getLogger("trading_agent.reflex")

REFLEX_SYSTEM_PROMPT = (
    "You are REFLEX, a low-latency per-candle market state judge. "
    "Given ONLY the compact numeric JSON snapshot (<400 tokens), classify regime "
    "('trending','mean_reverting','high_vol','crisis'), direction ('long','short','neutral'), "
    "calibrated direction_confidence (0.0..1.0), nullable toxic_flow string, setup_quality (0..3), "
    "risk_state ('safe','near_limit','reduce'), and action ('buy','sell','hold'). "
    "Never invent numbers or compute position sizes."
)


class ReflexProvider(Protocol):
    name: str
    is_llm_model: bool

    async def judge(
        self,
        compact_json: str,
        state: MarketStateSnapshot,
        setup: FinalistSetupSchema,
    ) -> ReflexDecision: ...


class JevReflexProvider:
    """Adapter for Jev by TypeSafe structured inference endpoint when JEV_API_KEY is configured."""

    name = "jev-typesafe"
    is_llm_model = True

    def __init__(self, api_key: str, endpoint: str = "https://api.typesafe.ai/v1/jev/decide") -> None:
        self._api_key = api_key
        self._endpoint = endpoint

    async def judge(
        self,
        compact_json: str,
        state: MarketStateSnapshot,
        setup: FinalistSetupSchema,
    ) -> ReflexDecision:
        schema = ReflexDecision.model_json_schema()
        payload = {
            "system": REFLEX_SYSTEM_PROMPT,
            "state": compact_json,
            "schema": schema,
            "effort": "low",
        }
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with aiohttp.ClientSession() as session:
            async with session.post(self._endpoint, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Jev HTTP {resp.status}")
                data = await resp.json()
                raw = data.get("decision", data)
                raw["provider"] = self.name
                return ReflexDecision.model_validate(raw)


class ClaudeHaikuReflexProvider:
    """Adapter for Claude Haiku 5.5 at low effort with strict tool-schema structured output."""

    name = "claude-haiku-5.5"
    is_llm_model = True

    def __init__(self, api_key: str, model: Optional[str] = None) -> None:
        self._api_key = api_key
        self._model = model or os.getenv("ANTHROPIC_REFLEX_MODEL", "claude-haiku-5-5")

    async def judge(
        self,
        compact_json: str,
        state: MarketStateSnapshot,
        setup: FinalistSetupSchema,
    ) -> ReflexDecision:
        tool_schema = {
            "name": "emit_reflex_decision",
            "description": "Emit typed calibrated ReflexDecision from compact state.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["buy", "sell", "hold"]},
                    "regime": {"type": "string", "enum": ["trending", "mean_reverting", "high_vol", "crisis"]},
                    "direction": {"type": "string", "enum": ["long", "short", "neutral"]},
                    "direction_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "toxic_flow": {"type": ["string", "null"]},
                    "setup_quality": {"type": "integer", "minimum": 0, "maximum": 3},
                    "risk_state": {"type": "string", "enum": ["safe", "near_limit", "reduce"]},
                    "rationale": {"type": "string"},
                },
                "required": [
                    "action",
                    "regime",
                    "direction",
                    "direction_confidence",
                    "toxic_flow",
                    "setup_quality",
                    "risk_state",
                ],
            },
        }
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 180,
            "temperature": 0.0,
            "system": REFLEX_SYSTEM_PROMPT,
            "tools": [tool_schema],
            "tool_choice": {"type": "tool", "name": "emit_reflex_decision"},
            "messages": [{"role": "user", "content": compact_json}],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with aiohttp.ClientSession() as session:
            async with session.post("https://api.anthropic.com/v1/messages", json=body, headers=headers) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Claude Haiku HTTP {resp.status}")
                res = await resp.json()
                for block in res.get("content", []):
                    if block.get("type") == "tool_use" and block.get("name") == "emit_reflex_decision":
                        inp = dict(block["input"])
                        inp["provider"] = self.name
                        return ReflexDecision.model_validate(inp)
                raise RuntimeError("Missing structured tool_use block from Claude Haiku")


class DeterministicCalibratedReflexProvider:
    """
    Deterministic calibrated logistic judge behind the exact same ReflexProvider interface.
    Used for code-only historical backtests and when JEV_API_KEY / ANTHROPIC_API_KEY are absent.
    """

    name = "calibrated-logistic-code"
    is_llm_model = False

    def __init__(self, calibration_temp: float = 1.0) -> None:
        self.calibration_temp = max(0.25, float(calibration_temp))

    async def judge(
        self,
        compact_json: str,
        state: MarketStateSnapshot,
        setup: FinalistSetupSchema,
    ) -> ReflexDecision:
        # Touch compact_json to guarantee identical input contract
        if not compact_json:
            raise ValueError("Empty compact_json")

        # 1. Classify Market Regime
        regime: RegimeType
        if (
            state.btc_regime_ret_24h_pct <= -8.5
            or state.atr_pct >= 6.0
            or state.realized_vol_pct >= 4.8
            or state.spread_bps >= 25.0
        ):
            regime = "crisis"
        elif state.atr_pct >= 3.2 or state.realized_vol_pct >= 2.6:
            regime = "high_vol"
        elif abs(state.ema_fast_vs_slow_pct) >= 0.65 and abs(state.ret_6_bar_pct) >= 1.1:
            regime = "trending"
        else:
            regime = "mean_reverting"

        # 2. Assess Portfolio Risk State
        risk_state: RiskStateType
        if state.drawdown_pct >= 10.0 or state.daily_pnl_pct <= -3.5 or state.gross_leverage_x >= 1.85:
            risk_state = "reduce"
        elif state.drawdown_pct >= 6.0 or state.daily_pnl_pct <= -2.0 or state.gross_leverage_x >= 1.45:
            risk_state = "near_limit"
        else:
            risk_state = "safe"

        # 3. Detect Toxic Microstructure Flow (nullable)
        toxic_flow: Optional[str] = None
        if state.spread_bps > 12.0:
            toxic_flow = "wide_spread_vacuum"
        elif setup.bias == "long" and state.obi_top10 < -0.52 and state.ret_1_bar_pct < -0.8:
            toxic_flow = "aggressive_ask_absorption"
        elif setup.bias == "short" and state.obi_top10 > 0.52 and state.ret_1_bar_pct > 0.8:
            toxic_flow = "aggressive_bid_squeeze"

        # 4. Compute Directional Logit & Platt-Calibrated Confidence
        # Combines trend alignment, pullback/breakout structure, orderbook imbalance, RVOL, funding tailwind
        long_logit = -0.15
        short_logit = -0.15

        # Trend & momentum alignment
        if state.ema_fast_vs_slow_pct > 0.35:
            long_logit += min(1.05, state.ema_fast_vs_slow_pct * 0.55)
        elif state.ema_fast_vs_slow_pct < -0.35:
            short_logit += min(1.05, abs(state.ema_fast_vs_slow_pct) * 0.55)

        # Constructive RSI zone (not overextended blowoff)
        if 48.0 <= state.rsi_14 <= 69.0 and state.ret_1_bar_pct > 0.08:
            long_logit += 0.62
        elif 31.0 <= state.rsi_14 <= 52.0 and state.ret_1_bar_pct < -0.08:
            short_logit += 0.62

        # Mean-reversion oversold bounce into bullish fundamental thesis (when thesis_bias == 'long')
        if regime == "mean_reverting" and setup.bias == "long" and state.rsi_14 <= 36.0 and state.ret_1_bar_pct > 0.15:
            long_logit += 0.85

        # Orderbook imbalance + Relative volume confirmation
        if state.obi_top10 >= 0.12:
            long_logit += state.obi_top10 * 0.65
        elif state.obi_top10 <= -0.12:
            short_logit += abs(state.obi_top10) * 0.65

        if state.rvol_20 >= 1.25:
            boost = min(0.55, (state.rvol_20 - 1.0) * 0.35)
            if state.ret_1_bar_pct >= 0:
                long_logit += boost
            else:
                short_logit += boost

        # Funding rate contrarian tailwind (negative funding favors longs; overheated positive favors shorts)
        if state.funding_bps <= -2.0:
            long_logit += 0.35
        elif state.funding_bps >= 4.5:
            short_logit += 0.35

        # Thesis bias alignment & invalidation proximity penalty
        if state.invalidation_dist_pct <= 0.0:
            long_logit -= 2.0
            short_logit -= 2.0
        elif setup.bias == "long":
            long_logit += 0.32
        elif setup.bias == "short":
            short_logit += 0.32

        if regime == "crisis":
            direction: DirectionType = "neutral"
            conf = 0.35
            quality = 0
            action: ActionType = "hold"
            rationale = "crisis_regime_stand_down"
        else:
            raw_logit = max(long_logit, short_logit)
            if abs(long_logit - short_logit) < 0.20:
                direction = "neutral"
                conf = 0.52
                quality = 0
                action = "hold"
                rationale = "neutral_mixed_signals"
            else:
                direction = "long" if long_logit > short_logit else "short"
                # Calibrated sigmoid probability bounded conservatively to [0.35, 0.92]
                prob = 1.0 / (1.0 + math.exp(-raw_logit / self.calibration_temp))
                conf = max(0.35, min(0.92, prob))

                # Discrete setup quality 0..3
                aligned_bias = (direction == setup.bias) or (setup.bias == "neutral")
                regime_ok = regime in setup.allowed_regimes
                if not aligned_bias or toxic_flow is not None or state.invalidation_dist_pct <= 0:
                    quality = 0
                elif conf >= 0.84 and regime_ok and state.rvol_20 >= 1.2:
                    quality = 3
                elif conf > 0.80 and regime_ok:
                    quality = 2
                elif conf >= 0.68:
                    quality = 1
                else:
                    quality = 0

                if quality >= 2 and conf > 0.80 and risk_state == "safe" and toxic_flow is None and state.inv_side == 0:
                    action = "buy" if direction == "long" else "sell"
                    rationale = f"{regime}_{direction}_q{quality}"
                elif state.inv_side == 1 and (direction == "short" and conf >= 0.72 or state.invalidation_dist_pct <= 0):
                    action = "sell"
                    rationale = "exit_long_reversal_or_invalidation"
                elif state.inv_side == -1 and (direction == "long" and conf >= 0.72 or state.invalidation_dist_pct <= 0):
                    action = "buy"
                    rationale = "exit_short_reversal_or_invalidation"
                else:
                    action = "hold"
                    rationale = f"hold_q{quality}_c{conf:.2f}"

        return ReflexDecision(
            action=action,
            regime=regime,
            direction=direction,
            direction_confidence=round(conf, 4),
            toxic_flow=toxic_flow,
            setup_quality=quality,
            risk_state=risk_state,
            rationale=rationale,
            provider=self.name,
        )


def build_default_reflex_provider() -> ReflexProvider:
    """Priority: Jev by TypeSafe -> Claude Haiku 5.5 -> Deterministic Calibrated Logistic."""
    jev_key = os.getenv("JEV_API_KEY", "").strip()
    if jev_key:
        endpoint = os.getenv("JEV_API_URL", "https://api.typesafe.ai/v1/jev/decide").strip()
        return JevReflexProvider(api_key=jev_key, endpoint=endpoint)

    anth_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if anth_key:
        return ClaudeHaikuReflexProvider(api_key=anth_key)

    return DeterministicCalibratedReflexProvider()


class ReflexRunner:
    """Executes REFLEX with strict monotonic latency measurement; skips any candle that misses."""

    def __init__(self, provider: Optional[ReflexProvider] = None) -> None:
        self.provider: ReflexProvider = provider or build_default_reflex_provider()

    async def evaluate_candle(
        self,
        state: MarketStateSnapshot,
        setup: FinalistSetupSchema,
        policy: PolicyConfig,
    ) -> ReflexDecision:
        compact_json = state.to_compact_prompt_json()
        budget_s = policy.max_reflex_latency_ms / 1000.0
        t0 = time.perf_counter()
        try:
            decision = await asyncio.wait_for(
                self.provider.judge(compact_json, state, setup),
                timeout=budget_s,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms > policy.max_reflex_latency_ms:
                logger.warning(
                    "REFLEX exceeded latency budget on %s (%.1fms > %.1fms) — skipping candle",
                    state.symbol,
                    elapsed_ms,
                    policy.max_reflex_latency_ms,
                )
                return decision.model_copy(
                    update={
                        "action": "hold",
                        "latency_ms": round(elapsed_ms, 3),
                        "skipped_late": True,
                        "rationale": "skipped_latency_budget_exceeded",
                    }
                )
            return decision.model_copy(update={"latency_ms": round(elapsed_ms, 3), "skipped_late": False})
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("REFLEX timed out on %s after %.1fms — skipping candle", state.symbol, elapsed_ms)
            return ReflexDecision(
                action="hold",
                regime="high_vol",
                direction="neutral",
                direction_confidence=0.5,
                toxic_flow=None,
                setup_quality=0,
                risk_state="near_limit",
                rationale="skipped_reflex_timeout",
                provider=self.provider.name,
                latency_ms=round(elapsed_ms, 3),
                skipped_late=True,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.error("REFLEX error on %s (%s) — failing closed to hold", state.symbol, exc)
            return ReflexDecision(
                action="hold",
                regime="high_vol",
                direction="neutral",
                direction_confidence=0.5,
                toxic_flow=None,
                setup_quality=0,
                risk_state="near_limit",
                rationale=f"reflex_error:{type(exc).__name__}",
                provider=self.provider.name,
                latency_ms=round(elapsed_ms, 3),
                skipped_late=True,
            )
