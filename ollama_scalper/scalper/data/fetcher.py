"""Market data fetching and caching.

Provides convenience methods to fetch M1 and M5 bar history from MT5
ensuring closed bars only. Also tracks daily/weekly highs/lows.

Run as script to fetch sample bars.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List, Tuple

import MetaTrader5 as mt5
import pandas as pd

from config import Settings, ms_to_dt_utc, utc_now_ms
from scalper.mt5_connector import MT5Connector

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BarSeries:
    """Bar series wrapper."""
    symbol: str
    timeframe: str
    df: pd.DataFrame  # columns: time_ms, open, high, low, close, tick_volume, spread, real_volume


class MarketDataFetcher:
    """Fetches bar history and computes session/day/week extrema."""

    def __init__(self, settings: Settings, mt5c: MT5Connector) -> None:
        self._s = settings
        self._mt5 = mt5c

    async def bars(self, symbol: str, timeframe: str, count: int) -> BarSeries:
        """Fetches bars for timeframe ('M1' or 'M5').

        Args:
            symbol: Trading symbol.
            timeframe: 'M1' or 'M5'.
            count: Number of bars.

        Returns:
            BarSeries with a pandas DataFrame.
        """
        tf = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5}[timeframe]
        rates = await self._mt5.copy_rates(symbol, tf, count + 2)
        df = pd.DataFrame(rates)
        df = df.sort_values("time_ms").reset_index(drop=True)

        # Closed bars only: drop the most recent bar if it's still forming.
        now_ms = utc_now_ms()
        last_time = int(df["time_ms"].iloc[-1])
        tf_ms = 60_000 if timeframe == "M1" else 300_000
        if now_ms < last_time + tf_ms:
            df = df.iloc[:-1].copy()

        df = df.tail(count).reset_index(drop=True)
        return BarSeries(symbol=symbol, timeframe=timeframe, df=df)

    def daily_weekly_levels(self, bars_m1: pd.DataFrame) -> Dict[str, float]:
        """Computes current day and week high/low using provided M1 bars.

        Args:
            bars_m1: M1 bars including at least last 7 days if available.

        Returns:
            Dict with keys: day_high, day_low, week_high, week_low.
        """
        if bars_m1.empty:
            return {"day_high": float("nan"), "day_low": float("nan"), "week_high": float("nan"), "week_low": float("nan")}
        dts = pd.to_datetime(bars_m1["time_ms"], unit="ms", utc=True)
        bars_m1 = bars_m1.copy()
        bars_m1["dt"] = dts

        now = datetime.now(tz=UTC)
        day_start = datetime(now.year, now.month, now.day, tzinfo=UTC)
        week_start = day_start - timedelta(days=now.weekday())

        day = bars_m1[bars_m1["dt"] >= day_start]
        week = bars_m1[bars_m1["dt"] >= week_start]
        if day.empty:
            day_high = float("nan")
            day_low = float("nan")
        else:
            day_high = float(day["high"].max())
            day_low = float(day["low"].min())
        if week.empty:
            week_high = float("nan")
            week_low = float("nan")
        else:
            week_high = float(week["high"].max())
            week_low = float(week["low"].min())
        return {"day_high": day_high, "day_low": day_low, "week_high": week_high, "week_low": week_low}


if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        from config import Settings, setup_logging, ensure_dirs
        from scalper.mt5_connector import MT5Connector

        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        mt5c = MT5Connector(s)
        await mt5c.connect_with_retry()
        try:
            f = MarketDataFetcher(s, mt5c)
            bs = await f.bars(s.symbols_list[0], "M1", 50)
            log.info("bars_fetched", extra={"event": "bars", "symbol": bs.symbol})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
