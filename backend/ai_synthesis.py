"""Optional modular Gemini API hook consuming ONLY deterministic JSON snapshots."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict

from backend import config

logger = logging.getLogger("perppulse.ai")

SYSTEM_PROMPT = (
    "You are a senior institutional crypto derivatives prop trader analyzing a deterministic JSON "
    "snapshot from PerpPulse (15m/1H execution + silent 4H/1D macro + Binance Futures funding, basis, "
    "OI, and liquidations). NEVER invent or guess price levels—use ONLY the exact numbers provided in "
    "the JSON. Write a concise 4-bullet tactical desk note covering: "
    "(1) Macro & Positioning Regime, (2) Squeeze/Trap Assessment, "
    "(3) Primary Execution Trigger & Invalidation, and (4) Position Sizing / Leverage Discipline."
)


def _sync_call_gemini(compact_snapshot: Dict[str, Any]) -> str:
    from google import genai

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    prompt = (
        "Synthesize an actionable prop-desk tactical briefing strictly from this calculated snapshot:\n"
        f"{json.dumps(compact_snapshot, separators=(',', ':'))}"
    )
    interaction = client.interactions.create(
        model=config.GEMINI_MODEL,
        input=prompt,
        system_instruction=SYSTEM_PROMPT,
        store=False,
    )
    return interaction.output_text or "No tactical output returned."


async def generate_ai_tactical_synthesis(compact_snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Generate plain-English prop-trader synthesis if GEMINI_API_KEY is configured."""
    if not config.GEMINI_API_KEY:
        sym = compact_snapshot.get("symbol", "SYMBOL")
        verdict = compact_snapshot.get("verdict", {})
        macro = compact_snapshot.get("macro", {})
        traps = compact_snapshot.get("traps", {})
        flag_labels = [f["label"] for f in traps.get("flags", [])] or ["None active"]
        fallback = (
            f"[Deterministic Desk Summary — Set GEMINI_API_KEY in .env for live Gemini {config.GEMINI_MODEL} narrative]\n"
            f"• Macro Context ({sym}): 1D Bias is {macro.get('bias_1d')} with 4H {macro.get('trend_4h')} "
            f"(4H MA25 stretch {macro.get('stretch_4h_ma25_pct')}%).\n"
            f"• Derivatives Guard: {', '.join(flag_labels)}.\n"
            f"• Verdict: {verdict.get('verdict')} (Confluence {verdict.get('confluence_score')}/100, "
            f"Max Safe Leverage {verdict.get('recommended_max_leverage')}x).\n"
            f"• Primary Focus: Play A ({verdict.get('play_a', {}).get('status')}) vs "
            f"Play B ({verdict.get('play_b', {}).get('status')})."
        )
        return {
            "enabled": False,
            "model": "deterministic-fallback",
            "note": fallback,
        }

    try:
        text = await asyncio.to_thread(_sync_call_gemini, compact_snapshot)
        return {
            "enabled": True,
            "model": config.GEMINI_MODEL,
            "note": text,
        }
    except Exception as exc:
        logger.warning("Gemini synthesis error: %s", exc)
        return {
            "enabled": False,
            "model": config.GEMINI_MODEL,
            "error": str(exc),
            "note": f"AI synthesis unavailable ({exc}). Rely on the deterministic Play A / Play B cards above.",
        }
