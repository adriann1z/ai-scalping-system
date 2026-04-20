"""Backtest performance metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class TradeResult:
    """Single trade result."""
    direction: Direction
    entry: float
    exit: float
    pnl_pips: float
    pnl_usd: float
    bars_held: int
    reason: str
    mae_pips: float
    mfe_pips: float


@dataclass(frozen=True)
class Metrics:
    """Aggregated metrics."""
    n: int
    win_rate: float
    pnl_usd: float
    avg_pnl_usd: float
    sharpe: float
    avg_mae_pips: float
    avg_mfe_pips: float


def sharpe_ratio(returns: pd.Series, *, annualize_factor: float = 252.0) -> float:
    """Computes Sharpe ratio from returns."""
    r = returns.dropna()
    if r.empty:
        return 0.0
    mean = float(r.mean())
    sd = float(r.std(ddof=0))
    if sd == 0:
        return 0.0
    return (mean / sd) * math.sqrt(annualize_factor)


def compute_trade_metrics(trades: list[TradeResult]) -> Metrics:
    """Computes metrics for a list of trades."""
    if not trades:
        return Metrics(
            n=0,
            win_rate=0.0,
            pnl_usd=0.0,
            avg_pnl_usd=0.0,
            sharpe=0.0,
            avg_mae_pips=0.0,
            avg_mfe_pips=0.0,
        )

    pnl = np.array([t.pnl_usd for t in trades], dtype=float)
    win_rate = float(np.mean(pnl > 0.0))
    returns = pd.Series(pnl)
    sharpe = float(sharpe_ratio(returns, annualize_factor=52.0))  # heuristic

    avg_mae_pips = float(np.mean([t.mae_pips for t in trades]))
    avg_mfe_pips = float(np.mean([t.mfe_pips for t in trades]))

    return Metrics(
        n=len(trades),
        win_rate=win_rate,
        pnl_usd=float(pnl.sum()),
        avg_pnl_usd=float(pnl.mean()),
        sharpe=sharpe,
        avg_mae_pips=avg_mae_pips,
        avg_mfe_pips=avg_mfe_pips,
    )


def metrics_to_dict(m: Metrics) -> dict:
    """JSON-safe metrics dict."""
    return asdict(m)


def trades_to_dict(trades: list[TradeResult]) -> list[dict]:
    """JSON-safe trades list."""
    return [asdict(t) for t in trades]


if __name__ == "__main__":
    t = TradeResult(
        direction="long",
        entry=1.0,
        exit=1.0002,
        pnl_pips=2.0,
        pnl_usd=15.0,
        bars_held=3,
        reason="tp",
        mae_pips=1.1,
        mfe_pips=3.3,
    )
    print(compute_trade_metrics([t]))
