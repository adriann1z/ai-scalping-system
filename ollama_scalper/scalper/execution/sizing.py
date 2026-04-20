"""Position sizing.

Units (lots) = (equity * risk_pct) / (stop_pips * pip_value_per_lot)

Uses MT5 symbol properties for pip value estimation via Broker helper.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from config import Settings

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class SizeResult:
    """Computed position size."""
    lots: float
    risk_usd: float
    stop_pips: float
    pip_value_per_lot_usd: float


def compute_lot_size(
    settings: Settings,
    *,
    equity_usd: float,
    risk_pct: float,
    stop_pips: float,
    pip_value_per_lot_usd: float,
    size_mult: float,
) -> SizeResult:
    """Computes lot size and risk.

    Args:
        equity_usd: Current account equity.
        risk_pct: Base risk percentage (0-1).
        stop_pips: Stop distance in pips.
        pip_value_per_lot_usd: USD value per pip per 1.0 lot.
        size_mult: Additional multiplier from regime/sentiment/ollama offline.

    Returns:
        SizeResult with lots rounded to 0.01.
    """
    risk_usd = max(0.0, equity_usd * risk_pct * size_mult)
    denom = max(1e-9, stop_pips * max(1e-9, pip_value_per_lot_usd))
    lots = risk_usd / denom
    # Round down to nearest 0.01 lot
    lots = max(0.0, (int(lots * 100) / 100.0))
    return SizeResult(lots=lots, risk_usd=risk_usd, stop_pips=stop_pips, pip_value_per_lot_usd=pip_value_per_lot_usd)


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    r = compute_lot_size(s, equity_usd=10_000, risk_pct=s.base_risk_pct, stop_pips=2.5, pip_value_per_lot_usd=10.0, size_mult=1.0)
    log.info("size", extra={"event": "size", "lots": r.lots, "risk_usd": r.risk_usd})
