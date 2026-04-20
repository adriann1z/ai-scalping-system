"""Signal generation (Layers 3-5).

This module computes candidate trade directions before ML and Ollama gates.

Layers:
- M5 trend filter (EMA21 + MACD hist + candle direction majority)
- M1 price action/SMC checks passed in via computed state
- M1 indicator alignment (RSI, EMA8 cross, BB %B midline, ATR, EMA stack)

Run as script to compute candidate signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from config import Settings
from scalper.structure.patterns import pattern_score
from scalper.structure.smc import SMCState

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class CandidateSignal:
    """Candidate signal output."""
    symbol: str
    direction: Direction
    reason: str


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _macd_hist(close: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd = ema_fast - ema_slow
    sig = _ema(macd, signal)
    return macd - sig


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _bb_pct_b(close: pd.Series, period: int, std: float) -> pd.Series:
    ma = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    upper = ma + std * sd
    lower = ma - std * sd
    return (close - lower) / (upper - lower).replace(0, np.nan)


def m5_trend_filter(settings: Settings, df_m5: pd.DataFrame) -> Optional[Direction]:
    """Evaluates Layer 3 and returns allowed direction or None."""
    df = df_m5.copy()
    df["ema21"] = _ema(df["close"], settings.ema_mid)
    df["macd_hist"] = _macd_hist(df["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal)
    last = df.iloc[-1]
    price = float(last["close"])
    ema21 = float(last["ema21"])
    hist = float(last["macd_hist"])
    last3 = df.tail(3)
    bulls = int((last3["close"] > last3["open"]).sum())
    bears = int((last3["close"] < last3["open"]).sum())
    if price > ema21 and hist > 0 and bulls >= 2:
        return "long"
    if price < ema21 and hist < 0 and bears >= 2:
        return "short"
    return None


def m1_indicator_filter(settings: Settings, df_m1: pd.DataFrame, direction: Direction) -> bool:
    """Evaluates Layer 5 indicator conditions."""
    df = df_m1.copy()
    df["ema8"] = _ema(df["close"], settings.ema_fast)
    df["ema21"] = _ema(df["close"], settings.ema_mid)
    df["ema55"] = _ema(df["close"], settings.ema_slow)
    df["rsi14"] = _rsi(df["close"], settings.rsi_period)
    df["atr14"] = _atr(df["high"], df["low"], df["close"], settings.atr_period)
    df["bb_b"] = _bb_pct_b(df["close"], settings.bb_period, settings.bb_std)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    rsi = float(last["rsi14"])
    atr = float(last["atr14"])
    bb_b = float(last["bb_b"])
    bb_prev = float(prev["bb_b"])
    ema8 = float(last["ema8"])
    ema21 = float(last["ema21"])
    ema55 = float(last["ema55"])
    close = float(last["close"])
    close_prev = float(prev["close"])
    atr_ok = atr > 0.00008

    if not (35 <= rsi <= 65):
        return False
    if not atr_ok:
        return False

    if direction == "long":
        cross = close_prev <= float(prev["ema8"]) and close > ema8
        stack = ema8 > ema21 > ema55
        bb_cross = bb_prev <= 0.5 and bb_b > 0.5 and bb_b > bb_prev
        return bool(cross and stack and bb_cross)
    cross = close_prev >= float(prev["ema8"]) and close < ema8
    stack = ema8 < ema21 < ema55
    bb_cross = bb_prev >= 0.5 and bb_b < 0.5 and bb_b < bb_prev
    return bool(cross and stack and bb_cross)


def smc_filter(df_m1: pd.DataFrame, smc: SMCState, direction: Direction) -> bool:
    """Evaluates Layer 4 SMC requirements."""
    if smc.bos == 0:
        return False
    if direction == "long" and smc.bos != 1:
        return False
    if direction == "short" and smc.bos != -1:
        return False
    if smc.ob is None:
        return False
    if direction != smc.ob.direction:
        return False
    # Retrace to OB zone before entry
    px = float(df_m1["close"].iloc[-1])
    if not (smc.ob.low <= px <= smc.ob.high):
        return False
    # Require at least one candle pattern confirmation
    pat = pattern_score(df_m1)
    if direction == "long" and pat < 0:
        return False
    if direction == "short" and pat > 0:
        return False
    return pat != 0


def generate_candidate(settings: Settings, symbol: str, df_m1: pd.DataFrame, df_m5: pd.DataFrame, smc: SMCState) -> Optional[CandidateSignal]:
    """Generates candidate signal if Layers 3-5 pass."""
    trend_dir = m5_trend_filter(settings, df_m5)
    if trend_dir is None:
        return None
    if not smc_filter(df_m1, smc, trend_dir):
        return None
    if not m1_indicator_filter(settings, df_m1, trend_dir):
        return None
    return CandidateSignal(symbol=symbol, direction=trend_dir, reason="layers_3_5_pass")


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs
    from scalper.mt5_connector import MT5Connector
    from scalper.data.fetcher import MarketDataFetcher
    from scalper.structure.smc import compute_smc

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        mt5c = MT5Connector(s)
        await mt5c.connect_with_retry()
        try:
            f = MarketDataFetcher(s, mt5c)
            sym = s.symbols_list[0]
            m1 = (await f.bars(sym, "M1", 200)).df
            m5 = (await f.bars(sym, "M5", 200)).df
            smc = compute_smc(m1)
            cand = generate_candidate(s, sym, m1, m5, smc)
            log.info("candidate", extra={"event": "candidate", "symbol": sym, "exists": bool(cand)})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
