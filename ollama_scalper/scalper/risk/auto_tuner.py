"""Weekly risk auto-tuner.

Rules:
- Win rate < 45%: ML threshold +0.02 (max 0.75)
- Win rate > 65%: ML threshold -0.01 (min 0.62)
- Avg excursion > 1.5 pips: spread filter tighten 0.1 pip
- 2 losing weeks: reduce risk to 1.0%
- 4 winning weeks: increase risk +0.1% (max 2.0%)
- Hard bounds: risk 1.0%-2.0%

Persisted in SQLite risk_params table.

Run as script to execute tuning once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from config import Settings, utc_now_ms
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskParams:
    """Tunable risk parameters."""
    base_risk_pct: float
    ml_threshold: float
    spread_max_pips: float


class RiskAutoTuner:
    """Performs weekly tuning based on performance."""

    def __init__(self, settings: Settings, db: TradeLogDB) -> None:
        self._s = settings
        self._db = db

    def _clamp(self, v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    async def run(self) -> RiskParams:
        """Runs weekly tuning and stores updated params."""
        stats = await self._db.weekly_performance_summary()
        cur = await self._db.get_risk_params()
        base_risk = float(cur.get("base_risk_pct", self._s.base_risk_pct))
        ml_thr = float(cur.get("ml_threshold", self._s.ml_confidence_threshold))
        spread = float(cur.get("spread_max_pips", self._s.spread_max_pips))

        win_rate = float(stats.get("win_rate", 0.0))
        avg_mae = float(stats.get("avg_mae_pips", 0.0))
        losing_weeks = int(stats.get("losing_weeks", 0))
        winning_weeks = int(stats.get("winning_weeks", 0))

        if win_rate < 0.45:
            ml_thr = self._clamp(ml_thr + 0.02, self._s.ml_threshold_min, self._s.ml_threshold_max)
        elif win_rate > 0.65:
            ml_thr = self._clamp(ml_thr - 0.01, self._s.ml_threshold_min, self._s.ml_threshold_max)

        if avg_mae > 1.5:
            spread = max(0.1, spread - 0.1)

        if losing_weeks >= 2:
            base_risk = 0.01
        elif winning_weeks >= 4:
            base_risk = self._clamp(base_risk + 0.001, 0.01, 0.02)

        rp = RiskParams(base_risk_pct=float(base_risk), ml_threshold=float(ml_thr), spread_max_pips=float(spread))
        await self._db.set_risk_params(
            base_risk_pct=rp.base_risk_pct,
            ml_threshold=rp.ml_threshold,
            spread_max_pips=rp.spread_max_pips,
            updated_ms=utc_now_ms(),
        )
        return rp


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        db = TradeLogDB(s)
        await db.init()
        try:
            t = RiskAutoTuner(s, db)
            rp = await t.run()
            log.info("risk_tuned", extra={"event": "risk_tuned", "risk": rp.base_risk_pct, "thr": rp.ml_threshold, "spread": rp.spread_max_pips})
        finally:
            await db.close()

    asyncio.run(_main())
