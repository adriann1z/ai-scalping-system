"""Telegram notifications.

All operations are async and are no-ops when TELEGRAM_ENABLED=false or
credentials missing.

Run as script to send a test message.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx

from config import Settings, async_retry

log = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends Telegram messages."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._enabled = bool(settings.telegram_enabled and settings.telegram_bot_token and settings.telegram_chat_id)
        self._client = httpx.AsyncClient(timeout=10.0)

    async def close(self) -> None:
        """Closes HTTP client."""
        await self._client.aclose()

    async def send(self, text: str) -> None:
        """Sends a message."""
        if not self._enabled:
            return
        url = f"https://api.telegram.org/bot{self._s.telegram_bot_token}/sendMessage"
        payload = {"chat_id": self._s.telegram_chat_id, "text": text}

        async def _op() -> None:
            r = await self._client.post(url, json=payload)
            r.raise_for_status()
            return None

        try:
            await async_retry(_op, logger=log, op_name="telegram_send")
        except Exception:
            log.exception("telegram_send_failed", extra={"event": "telegram_send_failed"})

    async def warn(self, text: str) -> None:
        """Sends a warning message."""
        await self.send(f"⚠️ {text}")

    async def error(self, text: str) -> None:
        """Sends an error message."""
        await self.send(f"❌ {text}")


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        t = TelegramNotifier(s)
        try:
            await t.send("✅ ollama_scalper test message")
        finally:
            await t.close()

    asyncio.run(_main())
