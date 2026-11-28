"""Telegram Alert Dispatcher (scrubs credentials; never logs bot tokens)."""
from __future__ import annotations

import logging
import os

import aiohttp

logger = logging.getLogger("trading_agent.alerts")


class AlertDispatcher:
    """Sends critical risk, escalation, fill, and nightly review alerts to Telegram when configured."""

    def __init__(self) -> None:
        self._bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self._chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    @property
    def telegram_enabled(self) -> bool:
        return bool(self._bot_token and self._chat_id)

    async def send(self, level: str, message: str) -> bool:
        safe_msg = message
        if self._bot_token:
            safe_msg = safe_msg.replace(self._bot_token, "[REDACTED]")
        logger.info("[ALERT:%s] %s", level, safe_msg)
        if not self.telegram_enabled:
            return False
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        payload = {"chat_id": self._chat_id, "text": f"[{level}] {safe_msg[:3800]}"}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=8)) as resp:
                    return resp.status == 200
        except Exception as exc:
            # Never log raw exception strings that could echo the request URL containing the token
            logger.warning("Telegram alert delivery failed (%s)", type(exc).__name__)
            return False
