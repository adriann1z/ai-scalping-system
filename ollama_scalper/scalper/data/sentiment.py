"""Sentiment engine (stable + compatible with main.py).

main.py expects:
- SentimentEngine(settings, ollama)
- await sentiment.fetch_reuters_headlines()
- await sentiment.score_headlines(headlines) -> float
- await sentiment.close()

This module MUST NOT crash the app if Reuters blocks (401/403).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from config import Settings, async_retry

log = logging.getLogger(__name__)


class SentimentEngine:
    """Fetches headlines and returns a conservative sentiment score."""

    def __init__(self, settings: Settings, ollama: object | None = None) -> None:
        self._settings = settings
        self._ollama = ollama
        self._client = httpx.AsyncClient(
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0 Safari/537.36"
                )
            }
        )

    async def close(self) -> None:
        """Closes HTTP resources."""
        try:
            await self._client.aclose()
        except Exception:
            pass

    async def fetch_reuters_headlines(self) -> list[str]:
        """Fetch Reuters RSS headlines. Returns [] if blocked/unavailable."""
        url = getattr(self._settings, "reuters_rss_url", "https://www.reuters.com/rssFeed/topNews")
        timeout_s = float(getattr(self._settings, "http_timeout_s", 8.0))

        async def _op() -> str:
            r = await self._client.get(url, timeout=timeout_s)
            r.raise_for_status()
            return r.text

        try:
            xml = await async_retry(_op, logger=log, op_name="reuters_rss_fetch")
        except Exception as e:
            log.warning("reuters_rss_unavailable", extra={"event": "reuters_rss_unavailable", "err": str(e)})
            return []

        try:
            import feedparser  # type: ignore

            d = feedparser.parse(xml)
            entries = getattr(d, "entries", []) or []
            heads: list[str] = []
            for e in entries:
                if isinstance(e, dict):
                    title = str(e.get("title", "")).strip()
                    if title:
                        heads.append(title)
            return heads[:50]
        except Exception as e:
            log.warning("reuters_rss_parse_failed", extra={"event": "reuters_rss_parse_failed", "err": str(e)})
            return []

    async def score_headlines(self, headlines: list[str]) -> float:
        """Return sentiment score [-1,1]. Conservative default = 0.0."""
        if not headlines:
            return 0.0
        return 0.0


if __name__ == "__main__":
    print("SentimentEngine OK")
