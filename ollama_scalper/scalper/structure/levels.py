"""Support/Resistance and session level tracking.

Computes swing highs/lows from last N bars and returns closest
S/R distance in pips.

Run as script to compute levels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Levels:
    """Computed levels."""
    support: list[float]
    resistance: list[float]
    closest_dist_pips: float


def _find_swings(df: pd.DataFrame, left: int = 2, right: int = 2) -> Tuple[list[float], list[float]]:
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    sup: list[float] = []
    res: list[float] = []
    n = len(df)
    for i in range(left, n - right):
        window_high = highs[i - left : i + right + 1]
        window_low = lows[i - left : i + right + 1]
        if highs[i] == np.max(window_high):
            res.append(float(highs[i]))
        if lows[i] == np.min(window_low):
            sup.append(float(lows[i]))
    return sup, res


def compute_levels(
    df_m1: pd.DataFrame,
    *,
    pip_size: float,
    lookback_swings: int = 50,
    sr_buffer_pips: float = 2.0,
) -> Levels:
    """Computes S/R levels and closest distance to price.

    Args:
        df_m1: M1 bars.
        pip_size: Pip size in price units.
        lookback_swings: Number of swing points to keep.
        sr_buffer_pips: Buffer distance considered "near S/R".

    Returns:
        Levels object.
    """
    df = df_m1.tail(500).reset_index(drop=True)
    sup, res = _find_swings(df)
    sup = sup[-lookback_swings:]
    res = res[-lookback_swings:]
    price = float(df["close"].iloc[-1])
    all_lvls = sup + res
    if not all_lvls:
        return Levels(support=sup, resistance=res, closest_dist_pips=float("inf"))
    dists = [abs(price - lvl) / pip_size for lvl in all_lvls]
    return Levels(support=sup, resistance=res, closest_dist_pips=float(min(dists)))


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs
    from scalper.mt5_connector import MT5Connector
    from scalper.data.fetcher import MarketDataFetcher

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        mt5c = MT5Connector(s)
        await mt5c.connect_with_retry()
        try:
            f = MarketDataFetcher(s, mt5c)
            df = (await f.bars(s.symbols_list[0], "M1", 600)).df
            si = await mt5c.symbol_info(s.symbols_list[0])
            point = float(si.point)
            pip_size = point * (10 if int(si.digits) in (3, 5) else 1)
            lv = compute_levels(df, pip_size=pip_size)
            log.info("levels", extra={"event": "levels", "symbol": s.symbols_list[0], "dist": lv.closest_dist_pips})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
