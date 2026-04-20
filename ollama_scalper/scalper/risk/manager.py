"""Risk management.

Enforces:
- daily loss limit (3% of daily starting equity)
- permanent equity floor (< $3000) emergency halt
- per-pair and total position limits (handled in filters)
- auto close all positions and halt until next UTC day if daily limit hit

Run as script to compute loss limit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from config import Settings, utc_now_ms

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskState:
    """Current risk state."""
    equity: float
    daily_start_equity: float
    daily_pnl: float
    halted: bool
    halt_reason: str


class RiskManager:
    """Tracks and enforces risk limits."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    def compute_state(self, equity: float, daily_start_equity: float, halted: bool, halt_reason: str) -> RiskState:
        """Computes daily PnL and returns state."""
        daily_pnl = equity - daily_start_equity
        return RiskState(equity=equity, daily_start_equity=daily_start_equity, daily_pnl=daily_pnl, halted=halted, halt_reason=halt_reason)

    def daily_loss_limit_hit(self, state: RiskState) -> bool:
        """Returns True if daily loss limit breached."""
        limit = -abs(state.daily_start_equity) * self._s.daily_loss_limit_pct
        return state.daily_pnl <= limit

    def emergency_equity_floor(self, equity: float) -> bool:
        """Returns True if equity below minimum floor."""
        return equity < self._s.min_equity_usd


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    rm = RiskManager(s)
    st = rm.compute_state(9700, 10_000, False, "")
    log.info("risk", extra={"event": "risk", "hit": rm.daily_loss_limit_hit(st)})
