"""Weekly review via Ollama.

Sends 7-day performance metrics and receives suggestions JSON:
{suggestions:[str,str,str], risk_flag:bool, risk_reason:str, best_condition:str, worst_condition:str}

Run as script to call weekly review using DB stats.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from config import Settings, utc_now_ms
from scalper.ai.ollama_gate import OllamaClient
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeeklyReviewResult:
    """Weekly review output."""
    suggestions: list[str]
    risk_flag: bool
    risk_reason: str
    best_condition: str
    worst_condition: str
    model: str


class WeeklyReviewer:
    """Runs weekly review and stores suggestions."""

    def __init__(self, settings: Settings, db: TradeLogDB, ollama: OllamaClient) -> None:
        self._s = settings
        self._db = db
        self._ollama = ollama

    async def run(self) -> Optional[WeeklyReviewResult]:
        """Runs weekly review and persists results."""
        stats = await self._db.weekly_stats(days=7)
        payload = {
            "task": "weekly_trade_review",
            "instructions": (
                "You are a conservative risk manager. Review 7-day stats and return ONLY JSON: "
                "{suggestions:[str,str,str], risk_flag:bool, risk_reason:str, best_condition:str, worst_condition:str}"
            ),
            "stats": stats,
        }
        res = await self._ollama.json_call(payload, timeout_seconds=self._s.ollama_timeout_seconds)
        if not res:
            return None
        model = str(res.get("_model", ""))
        out = WeeklyReviewResult(
            suggestions=[str(x) for x in (res.get("suggestions") or [])][:3],
            risk_flag=bool(res.get("risk_flag", False)),
            risk_reason=str(res.get("risk_reason", ""))[:500],
            best_condition=str(res.get("best_condition", ""))[:200],
            worst_condition=str(res.get("worst_condition", ""))[:200],
            model=model,
        )
        await self._db.insert_suggestions(
            suggestions=out.suggestions,
            risk_flag=int(out.risk_flag),
            risk_reason=out.risk_reason,
            best_condition=out.best_condition,
            worst_condition=out.worst_condition,
            model=model,
            created_ms=utc_now_ms(),
        )
        return out


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        db = TradeLogDB(s)
        await db.init()
        o = OllamaClient(s)
        try:
            wr = WeeklyReviewer(s, db, o)
            res = await wr.run()
            log.info("weekly_review", extra={"event": "weekly_review", "ok": bool(res)})
        finally:
            await o.close()
            await db.close()

    asyncio.run(_main())
