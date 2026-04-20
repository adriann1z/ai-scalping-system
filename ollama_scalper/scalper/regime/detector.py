"""Market regime detection.

Regimes per spec:
- CHOPPY: ADX < 15 -> skip
- RANGING: 15-25 -> half size
- TRENDING: > 25 -> normal
- HIGH_VOL: ATR > 2x 20-period average -> skip
- LOW_VOL: ATR < 0.5x 20-period average -> skip

Run as script to compute regime from fetched M5 bars.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import pandas as pd

from config import Settings

log = logging.getLogger(__name__)

Regime = Literal["CHOPPY", "RANGING", "TRENDING", "HIGH_VOL", "LOW_VOL"]


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    tr = pd.concat([(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx


@dataclass(frozen=True)
class RegimeState:
    """Regime state."""
    regime: Regime
    code: int
    adx: float
    atr: float
    atr_avg: float
    size_mult: float
    reason: str


def detect_regime(settings: Settings, bars_m5: pd.DataFrame) -> RegimeState:
    """Detects market regime from M5 closed bars."""
    df = bars_m5.copy()
    df["atr"] = _atr(df["high"], df["low"], df["close"], settings.atr_period)
    df["adx"] = _adx(df["high"], df["low"], df["close"], settings.adx_period)
    df["atr_avg"] = df["atr"].rolling(settings.atr_avg_period).mean()

    last = df.iloc[-1]
    adx = float(last["adx"])
    atr = float(last["atr"])
    atr_avg = float(last["atr_avg"]) if not np.isnan(last["atr_avg"]) else float(df["atr"].mean())

    if atr_avg > 0:
        if atr > settings.atr_high_vol_mult * atr_avg:
            return RegimeState("HIGH_VOL", 3, adx, atr, atr_avg, 0.0, "atr_high_vol")
        if atr < settings.atr_low_vol_mult * atr_avg:
            return RegimeState("LOW_VOL", 4, adx, atr, atr_avg, 0.0, "atr_low_vol")

    if adx < settings.adx_ranging_low:
        return RegimeState("CHOPPY", 0, adx, atr, atr_avg, 0.0, "adx_choppy")
    if settings.adx_ranging_low <= adx <= settings.adx_trending:
        return RegimeState("RANGING", 1, adx, atr, atr_avg, 0.5, "adx_ranging")
    return RegimeState("TRENDING", 2, adx, atr, atr_avg, 1.0, "adx_trending")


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
            m5 = (await f.bars(s.symbols_list[0], "M5", 300)).df
            rs = detect_regime(s, m5)
            log.info("regime", extra={"event": "regime", "symbol": s.symbols_list[0], "regime": rs.regime, "adx": rs.adx})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
