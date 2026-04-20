"""Simplified Smart Money Concepts (SMC) detectors.

Implements:
- BOS (break of structure): new swing high/low beyond previous
- Order Block (OB): last opposite candle before BOS, with zone
- Fair Value Gap (FVG): 3-candle gap, track last unmitigated
- Liquidity sweep: break of recent level + close back inside within 2 bars

These implementations are conservative and lookahead-free for live use.

Run as script to compute SMC flags.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class OrderBlock:
    """Order block zone."""
    direction: Direction
    low: float
    high: float
    time_ms: int


@dataclass(frozen=True)
class FVG:
    """Fair value gap."""
    direction: Direction
    low: float
    high: float
    created_ms: int
    mitigated: bool


@dataclass(frozen=True)
class SMCState:
    """SMC state flags."""
    bos: int
    sweep: int
    ob: Optional[OrderBlock]
    fvg: Optional[FVG]


def _is_bull(o: float, c: float) -> bool:
    return c > o


def _is_bear(o: float, c: float) -> bool:
    return c < o


def detect_bos(df: pd.DataFrame, lookback: int = 20) -> int:
    """Returns 1 bullish BOS, -1 bearish BOS, 0 none."""
    sub = df.tail(lookback + 5).reset_index(drop=True)
    if len(sub) < lookback + 5:
        return 0
    prev_high = float(sub["high"].iloc[-2 - lookback : -2].max())
    prev_low = float(sub["low"].iloc[-2 - lookback : -2].min())
    last_high = float(sub["high"].iloc[-2])
    last_low = float(sub["low"].iloc[-2])
    if last_high > prev_high:
        return 1
    if last_low < prev_low:
        return -1
    return 0


def find_order_block(df: pd.DataFrame, bos: int) -> Optional[OrderBlock]:
    """Finds last opposite candle before BOS (conservative)."""
    if bos == 0 or len(df) < 10:
        return None
    # Use last 10 closed candles before the last closed candle.
    sub = df.iloc[:-1].tail(10).reset_index(drop=True)
    # BOS candle assumed last in sub.
    bos_candle = sub.iloc[-1]
    direction: Direction = "long" if bos == 1 else "short"
    # Search backwards for opposite candle.
    for i in range(len(sub) - 2, -1, -1):
        o = float(sub["open"].iloc[i])
        c = float(sub["close"].iloc[i])
        h = float(sub["high"].iloc[i])
        l = float(sub["low"].iloc[i])
        if direction == "long" and _is_bear(o, c):
            return OrderBlock(direction="long", low=l, high=h, time_ms=int(sub["time_ms"].iloc[i]))
        if direction == "short" and _is_bull(o, c):
            return OrderBlock(direction="short", low=l, high=h, time_ms=int(sub["time_ms"].iloc[i]))
    return None


def price_retraced_to_ob(df: pd.DataFrame, ob: OrderBlock) -> bool:
    """Checks if latest close is within OB zone."""
    px = float(df["close"].iloc[-1])
    return ob.low <= px <= ob.high


def detect_fvg(df: pd.DataFrame) -> Optional[FVG]:
    """Detects most recent unmitigated FVG (3-candle pattern)."""
    if len(df) < 6:
        return None
    sub = df.tail(50).reset_index(drop=True)
    # Look for gaps in last 20 patterns
    for i in range(len(sub) - 3, 2, -1):
        c1 = sub.iloc[i - 2]
        c2 = sub.iloc[i - 1]
        c3 = sub.iloc[i]
        # Bullish gap: c1 high < c3 low
        if float(c1["high"]) < float(c3["low"]):
            low = float(c1["high"])
            high = float(c3["low"])
            # Mitigated if current low <= high (entered gap)
            mitigated = float(sub["low"].iloc[-1]) <= high
            return FVG(direction="long", low=low, high=high, created_ms=int(c3["time_ms"]), mitigated=mitigated)
        # Bearish gap: c1 low > c3 high
        if float(c1["low"]) > float(c3["high"]):
            low = float(c3["high"])
            high = float(c1["low"])
            mitigated = float(sub["high"].iloc[-1]) >= low
            return FVG(direction="short", low=low, high=high, created_ms=int(c3["time_ms"]), mitigated=mitigated)
    return None


def detect_liquidity_sweep(df: pd.DataFrame, lookback: int = 20) -> int:
    """Detects liquidity sweep: break level + close back inside within 2 bars."""
    if len(df) < lookback + 5:
        return 0
    sub = df.tail(lookback + 5).reset_index(drop=True)
    level_high = float(sub["high"].iloc[-lookback - 3 : -3].max())
    level_low = float(sub["low"].iloc[-lookback - 3 : -3].min())

    # Sweep high: bar -2 breaks above, bar -1 closes back below level_high
    b2 = sub.iloc[-2]
    b1 = sub.iloc[-1]
    if float(b2["high"]) > level_high and float(b1["close"]) < level_high:
        return 1
    # Sweep low
    if float(b2["low"]) < level_low and float(b1["close"]) > level_low:
        return -1
    return 0


def compute_smc(df_m1: pd.DataFrame) -> SMCState:
    """Computes SMC state for live decision-making."""
    bos = detect_bos(df_m1)
    ob = find_order_block(df_m1, bos)
    fvg = detect_fvg(df_m1)
    sweep = detect_liquidity_sweep(df_m1)
    return SMCState(bos=1 if bos == 1 else (-1 if bos == -1 else 0), sweep=1 if sweep == 1 else (-1 if sweep == -1 else 0), ob=ob, fvg=fvg)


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
            df = (await f.bars(s.symbols_list[0], "M1", 300)).df
            st = compute_smc(df)
            log.info("smc", extra={"event": "smc", "symbol": s.symbols_list[0], "bos": st.bos, "sweep": st.sweep})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
