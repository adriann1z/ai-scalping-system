"""Candlestick pattern scoring.

Per spec: entry requires one of:
- engulfing
- pin bar
- inside bar
- morning/evening star
- hammer
- shooting star

This module outputs a conservative score:
+1 bullish pattern, -1 bearish, 0 none.

Run as script to compute latest pattern score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _candle(df: pd.DataFrame, idx: int) -> dict[str, float]:
    r = df.iloc[idx]
    return {"o": float(r["open"]), "h": float(r["high"]), "l": float(r["low"]), "c": float(r["close"])}


def _body(o: float, c: float) -> float:
    return abs(c - o)


def _range(h: float, l: float) -> float:
    return max(1e-12, h - l)


def engulfing(df: pd.DataFrame) -> int:
    if len(df) < 3:
        return 0
    a = _candle(df, -2)
    b = _candle(df, -1)
    # bullish engulfing
    if b["c"] > b["o"] and a["c"] < a["o"] and b["c"] >= a["o"] and b["o"] <= a["c"]:
        return 1
    # bearish engulfing
    if b["c"] < b["o"] and a["c"] > a["o"] and b["o"] >= a["c"] and b["c"] <= a["o"]:
        return -1
    return 0


def inside_bar(df: pd.DataFrame) -> int:
    if len(df) < 3:
        return 0
    a = _candle(df, -2)
    b = _candle(df, -1)
    if b["h"] <= a["h"] and b["l"] >= a["l"]:
        # direction via close relative to open
        return 1 if b["c"] > b["o"] else (-1 if b["c"] < b["o"] else 0)
    return 0


def pin_bar(df: pd.DataFrame) -> int:
    if len(df) < 2:
        return 0
    b = _candle(df, -1)
    rng = _range(b["h"], b["l"])
    body = _body(b["o"], b["c"])
    upper = b["h"] - max(b["o"], b["c"])
    lower = min(b["o"], b["c"]) - b["l"]
    if body / rng > 0.4:
        return 0
    if lower / rng > 0.55 and upper / rng < 0.2:
        return 1
    if upper / rng > 0.55 and lower / rng < 0.2:
        return -1
    return 0


def hammer_shooting(df: pd.DataFrame) -> int:
    # Alias pin bar with tighter constraints
    if len(df) < 2:
        return 0
    b = _candle(df, -1)
    rng = _range(b["h"], b["l"])
    body = _body(b["o"], b["c"])
    upper = b["h"] - max(b["o"], b["c"])
    lower = min(b["o"], b["c"]) - b["l"]
    if body / rng > 0.35:
        return 0
    if lower / rng > 0.6 and upper / rng < 0.15:
        return 1
    if upper / rng > 0.6 and lower / rng < 0.15:
        return -1
    return 0


def morning_evening_star(df: pd.DataFrame) -> int:
    if len(df) < 4:
        return 0
    a = _candle(df, -3)
    b = _candle(df, -2)
    c = _candle(df, -1)
    # Morning star: big down, small body, big up closing into first body
    if a["c"] < a["o"] and _body(a["o"], a["c"]) / _range(a["h"], a["l"]) > 0.5:
        if _body(b["o"], b["c"]) / _range(b["h"], b["l"]) < 0.3:
            if c["c"] > c["o"] and c["c"] >= (a["o"] + a["c"]) / 2:
                return 1
    # Evening star
    if a["c"] > a["o"] and _body(a["o"], a["c"]) / _range(a["h"], a["l"]) > 0.5:
        if _body(b["o"], b["c"]) / _range(b["h"], b["l"]) < 0.3:
            if c["c"] < c["o"] and c["c"] <= (a["o"] + a["c"]) / 2:
                return -1
    return 0


def pattern_score(df_m1: pd.DataFrame) -> int:
    """Returns +1/-1/0 for latest candle patterns."""
    for fn in (engulfing, hammer_shooting, pin_bar, inside_bar, morning_evening_star):
        s = fn(df_m1)
        if s != 0:
            return int(s)
    return 0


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
            df = (await f.bars(s.symbols_list[0], "M1", 120)).df
            sc = pattern_score(df)
            log.info("pattern", extra={"event": "pattern", "symbol": s.symbols_list[0], "score": sc})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
