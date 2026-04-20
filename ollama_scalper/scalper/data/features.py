"""Feature engineering for ML inference and training.

All features are strictly lookahead-free and based on closed bars only.

Run as script to compute features from fetched bars.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureFrame:
    """Output features."""
    symbol: str
    X: pd.DataFrame


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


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


def _macd(close: pd.Series, fast: int, slow: int, signal: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd = ema_fast - ema_slow
    sig = _ema(macd, signal)
    hist = macd - sig
    return macd, sig, hist


def _bb(close: pd.Series, period: int, std: float) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    ma = close.rolling(period).mean()
    sd = close.rolling(period).std(ddof=0)
    upper = ma + std * sd
    lower = ma - std * sd
    width = (upper - lower) / ma.replace(0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return upper, lower, width, pct_b


def _slope(series: pd.Series, window: int = 5) -> pd.Series:
    x = np.arange(window)
    def _fit(y: np.ndarray) -> float:
        if np.any(np.isnan(y)):
            return np.nan
        m = np.polyfit(x, y, 1)[0]
        return float(m)
    return series.rolling(window).apply(lambda y: _fit(np.array(y)), raw=False)


def _body_wick_ratios(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    body = (df["close"] - df["open"]).abs()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
    return body / rng, upper_wick / rng, lower_wick / rng


def add_time_cyc(df: pd.DataFrame) -> pd.DataFrame:
    """Adds hour/day cyclical features using bar timestamps."""
    dt = pd.to_datetime(df["time_ms"], unit="ms", utc=True)
    hour = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek.astype(float)
    df = df.copy()
    df["hour_sin"] = np.sin(2 * math.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * math.pi * hour / 24.0)
    df["day_sin"] = np.sin(2 * math.pi * dow / 7.0)
    df["day_cos"] = np.cos(2 * math.pi * dow / 7.0)
    return df


def build_features(
    settings: Settings,
    bars_m1: pd.DataFrame,
    bars_m5: pd.DataFrame,
    *,
    spread_pips: float,
    dist_sr_pips: float,
    dist_session_hilo_pips: float,
    bos_flag: int,
    fvg_flag: int,
    sweep_flag: int,
    ob_flag: int,
    regime_code: int,
    news_block: int,
    twitter_sentiment: float,
    candle_pattern_score: int,
) -> pd.DataFrame:
    """Builds a single-row feature vector for inference using latest closed bars."""
    m1 = bars_m1.copy()
    m5 = bars_m5.copy()

    for df in (m1, m5):
        df["close"] = df["close"].astype(float)

    m1["ema8"] = _ema(m1["close"], settings.ema_fast)
    m1["ema21"] = _ema(m1["close"], settings.ema_mid)
    m1["ema55"] = _ema(m1["close"], settings.ema_slow)

    m1["ema8_slope"] = _slope(m1["ema8"])
    m1["ema21_slope"] = _slope(m1["ema21"])
    m1["ema55_slope"] = _slope(m1["ema55"])

    m5["ema21"] = _ema(m5["close"], settings.ema_mid)
    m5["ema21_slope"] = _slope(m5["ema21"])

    m1["rsi14"] = _rsi(m1["close"], settings.rsi_period)
    m5["rsi14"] = _rsi(m5["close"], settings.rsi_period)

    m1["atr14"] = _atr(m1["high"], m1["low"], m1["close"], settings.atr_period)

    m1_macd, m1_sig, m1_hist = _macd(m1["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal)
    m1["macd"] = m1_macd
    m1["macd_hist"] = m1_hist
    m5_macd, m5_sig, m5_hist = _macd(m5["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal)
    m5["macd"] = m5_macd
    m5["macd_hist"] = m5_hist

    bb_u, bb_l, bb_w, bb_b = _bb(m1["close"], settings.bb_period, settings.bb_std)
    m1["bb_upper"] = bb_u
    m1["bb_lower"] = bb_l
    m1["bb_width"] = bb_w
    m1["bb_pct_b"] = bb_b

    body_r, up_w, lo_w = _body_wick_ratios(m1)
    m1["body_ratio"] = body_r
    m1["upper_wick_ratio"] = up_w
    m1["lower_wick_ratio"] = lo_w

    m1["mom_1"] = m1["close"].diff(1)
    m1["mom_3"] = m1["close"].diff(3)
    m1["mom_5"] = m1["close"].diff(5)

    m1["roll_vol_10"] = m1["close"].pct_change().rolling(10).std(ddof=0)
    m1["roll_vol_20"] = m1["close"].pct_change().rolling(20).std(ddof=0)

    m1 = add_time_cyc(m1)

    last = m1.iloc[-1]
    last5 = m5.iloc[-1]

    row = {
        "ema8": float(last["ema8"]),
        "ema21": float(last["ema21"]),
        "ema55": float(last["ema55"]),
        "ema8_slope": float(last["ema8_slope"]),
        "ema21_slope": float(last["ema21_slope"]),
        "ema55_slope": float(last["ema55_slope"]),
        "ema21_m5": float(last5["ema21"]),
        "ema21_slope_m5": float(last5["ema21_slope"]),
        "rsi14": float(last["rsi14"]),
        "rsi14_m5": float(last5["rsi14"]),
        "atr14": float(last["atr14"]),
        "macd": float(last["macd"]),
        "macd_hist": float(last["macd_hist"]),
        "macd_m5": float(last5["macd"]),
        "macd_hist_m5": float(last5["macd_hist"]),
        "bb_upper": float(last["bb_upper"]),
        "bb_lower": float(last["bb_lower"]),
        "bb_width": float(last["bb_width"]),
        "bb_pct_b": float(last["bb_pct_b"]),
        "body_ratio": float(last["body_ratio"]),
        "upper_wick_ratio": float(last["upper_wick_ratio"]),
        "lower_wick_ratio": float(last["lower_wick_ratio"]),
        "mom_1": float(last["mom_1"]),
        "mom_3": float(last["mom_3"]),
        "mom_5": float(last["mom_5"]),
        "roll_vol_10": float(last["roll_vol_10"]),
        "roll_vol_20": float(last["roll_vol_20"]),
        "hour_sin": float(last["hour_sin"]),
        "hour_cos": float(last["hour_cos"]),
        "day_sin": float(last["day_sin"]),
        "day_cos": float(last["day_cos"]),
        "spread_pips": float(spread_pips),
        "dist_sr_pips": float(dist_sr_pips),
        "dist_session_hilo_pips": float(dist_session_hilo_pips),
        "bos_flag": int(bos_flag),
        "fvg_flag": int(fvg_flag),
        "sweep_flag": int(sweep_flag),
        "ob_flag": int(ob_flag),
        "regime_code": int(regime_code),
        "news_block": int(news_block),
        "twitter_sentiment": float(twitter_sentiment),
        "candle_pattern_score": int(candle_pattern_score),
    }

    return pd.DataFrame([row])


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
            m1 = (await f.bars(s.symbols_list[0], "M1", 200)).df
            m5 = (await f.bars(s.symbols_list[0], "M5", 200)).df
            X = build_features(
                s,
                m1,
                m5,
                spread_pips=0.8,
                dist_sr_pips=10,
                dist_session_hilo_pips=5,
                bos_flag=0,
                fvg_flag=0,
                sweep_flag=0,
                ob_flag=0,
                regime_code=1,
                news_block=0,
                twitter_sentiment=0.0,
                candle_pattern_score=0,
            )
            log.info("features_built", extra={"event": "features", "symbol": s.symbols_list[0]})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
