"""Ollama AI gate and JSON-only calls.

Implements:
- Hard gate decision for each trade
- Generic JSON call helper for sentiment and weekly review
- Fallback model if primary fails
- Timeout control

If Ollama is unreachable, gate can be bypassed by caller with size reduction.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from config import Settings, async_retry

log = logging.getLogger(__name__)


SYSTEM_PROMPT_TRADE = (
    "You are an expert forex scalp trader. Analyse this market context and decide if this trade should be taken. "
    "Be conservative. Protect capital first. Respond ONLY with valid JSON and nothing else:\n"
    "{approved: true/false, confidence: 0.0-1.0, reason: string}"
)


@dataclass(frozen=True)
class OllamaDecision:
    """Ollama gate response."""
    approved: bool
    confidence: float
    reason: str
    model: str
    raw_json: dict[str, Any]


class OllamaClient:
    """Client for Ollama local server."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._client = httpx.AsyncClient(base_url=settings.ollama_url, timeout=settings.ollama_timeout_seconds)

    async def close(self) -> None:
        """Closes underlying HTTP client."""
        await self._client.aclose()

    async def _chat(self, model: str, system: str, user_payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        url = "/api/chat"
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        }

        async def _op() -> dict[str, Any]:
            r = await self._client.post(url, json=body, timeout=timeout_seconds)
            r.raise_for_status()
            return r.json()

        return await async_retry(_op, logger=log, op_name="ollama_chat")

    def _extract_json(self, resp: dict[str, Any]) -> Optional[dict[str, Any]]:
        msg = (resp or {}).get("message", {})
        content = msg.get("content", "")
        if not content:
            return None
        try:
            return json.loads(content)
        except Exception:
            # Try to find first JSON object.
            try:
                start = content.find("{")
                end = content.rfind("}")
                if start >= 0 and end > start:
                    return json.loads(content[start : end + 1])
            except Exception:
                return None
        return None

    async def json_call(self, payload: dict[str, Any], timeout_seconds: float) -> Optional[dict[str, Any]]:
        """Performs a generic JSON-only call."""
        for model in (self._s.ollama_primary_model, self._s.ollama_fallback_model):
            try:
                resp = await self._chat(model, "Return ONLY JSON.", payload, timeout_seconds=timeout_seconds)
                parsed = self._extract_json(resp)
                if parsed is not None:
                    parsed["_model"] = model
                    return parsed
            except Exception:
                continue
        return None

    async def trade_gate(self, context: dict[str, Any]) -> Optional[OllamaDecision]:
        """Runs the hard gate for a trade context."""
        for model in (self._s.ollama_primary_model, self._s.ollama_fallback_model):
            try:
                resp = await self._chat(model, SYSTEM_PROMPT_TRADE, context, timeout_seconds=self._s.ollama_timeout_seconds)
                parsed = self._extract_json(resp)
                if not parsed:
                    continue
                approved = bool(parsed.get("approved", False))
                conf = float(parsed.get("confidence", 0.0))
                reason = str(parsed.get("reason", "")).strip()[:500]
                return OllamaDecision(approved=approved, confidence=conf, reason=reason, model=model, raw_json=parsed)
            except httpx.TimeoutException:
                return None
            except Exception:
                continue
        return None

    async def ping(self) -> bool:
        """Checks if Ollama server is reachable."""
        try:
            r = await self._client.get("/api/tags", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        o = OllamaClient(s)
        try:
            ok = await o.ping()
            log.info("ollama_ping", extra={"event": "ollama_ping", "ok": ok})
            res = await o.trade_gate({"pair": "EURUSD", "direction": "long", "note": "test"})
            log.info("gate", extra={"event": "ollama_gate", "approved": bool(res and res.approved)})
        finally:
            await o.close()

    asyncio.run(_main())
