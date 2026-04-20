"""Model training orchestration.

Trains a LightGBM classifier per symbol using walk-forward validation.
Retrains scheduled Sundays 03:00 UTC.

This module pulls historical M1 data from MT5, builds features/labels,
runs Optuna tuning, and deploys model only if Sharpe improves within
tolerance.

Run as script to train models immediately.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import Settings, async_retry, ensure_dirs, setup_logging, utc_now_ms
from scalper.backtest.metrics import sharpe_ratio
from scalper.data.features import build_features
from scalper.data.labels import label_directional
from scalper.models.registry import ModelRegistry
from scalper.models.tuner import tune_lightgbm
from scalper.mt5_connector import MT5Connector
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """Training result summary."""
    symbol: str
    model_path: str
    sharpe: float
    auc: float
    n_samples: int


def _pip_size(symbol_info: Any) -> float:
    point = float(symbol_info.point)
    digits = int(symbol_info.digits)
    return point * (10 if digits in (3, 5) else 1)


async def _fetch_history_m1(mt5c: MT5Connector, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetches M1 history using MT5 in chunks."""
    import MetaTrader5 as mt5

    tf = mt5.TIMEFRAME_M1
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp())

    async def _op() -> Any:
        return await asyncio.to_thread(mt5.copy_rates_range, symbol, tf, start, end)

    rates = await async_retry(_op, logger=log, op_name="mt5_copy_rates_range")
    if rates is None:
        raise RuntimeError(f"mt5_copy_rates_range_none:{symbol}")
    df = pd.DataFrame(rates)
    df = df.rename(columns={"time": "time_s"})
    df["time_ms"] = (df["time_s"].astype(int) * 1000).astype("int64")
    df = df[["time_ms", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]]
    df = df.sort_values("time_ms").reset_index(drop=True)
    return df


def _engineer_training_features(
    settings: Settings,
    df_m1: pd.DataFrame,
    df_m5: pd.DataFrame,
    *,
    pip_size: float,
) -> pd.DataFrame:
    """Builds features for training in a vectorized and lookahead-free manner."""
    # For training we approximate SMC and distances with conservative proxies.
    # Distances: use rolling swing levels based on past 100 bars.
    m1 = df_m1.copy()
    m5 = df_m5.copy()
    m1["sr_high"] = m1["high"].rolling(100).max().shift(1)
    m1["sr_low"] = m1["low"].rolling(100).min().shift(1)
    m1["dist_sr_pips"] = (
        np.minimum((m1["sr_high"] - m1["close"]).abs(), (m1["close"] - m1["sr_low"]).abs()) / pip_size
    ).replace([np.inf, -np.inf], np.nan)

    # Session hilo distance proxy: rolling 4h range
    m1["sess_high"] = m1["high"].rolling(240).max().shift(1)
    m1["sess_low"] = m1["low"].rolling(240).min().shift(1)
    m1["dist_session_hilo_pips"] = (
        np.minimum((m1["sess_high"] - m1["close"]).abs(), (m1["close"] - m1["sess_low"]).abs()) / pip_size
    ).replace([np.inf, -np.inf], np.nan)

    # BOS proxy: close breaks prior 20-bar high/low.
    m1["prev_high20"] = m1["high"].rolling(20).max().shift(1)
    m1["prev_low20"] = m1["low"].rolling(20).min().shift(1)
    m1["bos_flag"] = np.where(m1["high"] > m1["prev_high20"], 1, np.where(m1["low"] < m1["prev_low20"], 1, 0))

    # FVG proxy: 3-candle gap based on past candles.
    m1["fvg_flag"] = 0
    if len(m1) >= 3:
        c1h = m1["high"].shift(2)
        c1l = m1["low"].shift(2)
        c3h = m1["high"]
        c3l = m1["low"]
        m1.loc[c1h < c3l, "fvg_flag"] = 1
        m1.loc[c1l > c3h, "fvg_flag"] = 1

    # Sweep proxy: previous bar breaks level and current closes back inside.
    m1["sweep_flag"] = 0
    level_hi = m1["high"].rolling(20).max().shift(2)
    level_lo = m1["low"].rolling(20).min().shift(2)
    b2h = m1["high"].shift(1)
    b2l = m1["low"].shift(1)
    b1c = m1["close"]
    m1.loc[(b2h > level_hi) & (b1c < level_hi), "sweep_flag"] = 1
    m1.loc[(b2l < level_lo) & (b1c > level_lo), "sweep_flag"] = 1

    # OB proxy: if BOS happened within last 10 bars and price retraced into that bar range.
    m1["ob_flag"] = 0
    bos_idx = m1.index[m1["bos_flag"] == 1].to_numpy()
    if len(bos_idx) > 0:
        last_ob_low = pd.Series(np.nan, index=m1.index)
        last_ob_high = pd.Series(np.nan, index=m1.index)
        # Approx OB as last opposite candle before BOS: use BOS-1 candle range.
        bos_prev_low = m1["low"].shift(1).where(m1["bos_flag"] == 1)
        bos_prev_high = m1["high"].shift(1).where(m1["bos_flag"] == 1)
        last_ob_low = bos_prev_low.ffill()
        last_ob_high = bos_prev_high.ffill()
        in_zone = (m1["close"] >= last_ob_low) & (m1["close"] <= last_ob_high)
        recent_bos = m1["bos_flag"].rolling(10).max().shift(1).fillna(0) > 0
        m1.loc[in_zone & recent_bos, "ob_flag"] = 1

    # Regime/news/twitter/pattern placeholders for offline training can be updated
    # by replaying stored logs; for MT5-only training set neutral defaults.
    m1["regime_code"] = 2
    m1["news_block"] = 0
    m1["twitter_sentiment"] = 0.0
    m1["candle_pattern_score"] = 0

    # Spread pips from MT5 spread field; digits-aware conversion approximated.
    m1["spread_pips"] = np.maximum(0.0, m1["spread"].astype(float) / 10.0)

    # For M5-derived features align last known M5 bar for each M1 timestamp.
    m5 = m5.copy()
    m5["time_ms"] = m5["time_ms"].astype("int64")
    m1 = m1.merge(m5[["time_ms", "close"]].rename(columns={"close": "m5_close"}), how="left", on="time_ms")
    m1["m5_close"] = m1["m5_close"].ffill()

    # Build indicator set by calling inference builder row-wise only at the end to keep parity.
    # Vectorize by applying builder to last rows is expensive; instead compute with same functions in features.py
    # isn't exposed. So we re-use builder on rolling windows sparsely in walk-forward later.
    # Here we precompute a compact indicator set directly:
    from scalper.data.features import _ema, _rsi, _atr, _macd, _bb, _slope, add_time_cyc, _body_wick_ratios

    m1["ema8"] = _ema(m1["close"], settings.ema_fast)
    m1["ema21"] = _ema(m1["close"], settings.ema_mid)
    m1["ema55"] = _ema(m1["close"], settings.ema_slow)
    m1["ema8_slope"] = _slope(m1["ema8"])
    m1["ema21_slope"] = _slope(m1["ema21"])
    m1["ema55_slope"] = _slope(m1["ema55"])
    m1["rsi14"] = _rsi(m1["close"], settings.rsi_period)
    m1["atr14"] = _atr(m1["high"], m1["low"], m1["close"], settings.atr_period)
    macd, sig, hist = _macd(m1["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal)
    m1["macd"] = macd
    m1["macd_hist"] = hist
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

    # M5 indicators: resample M1 to M5 to ensure alignment in training data
    m1["time_dt"] = pd.to_datetime(m1["time_ms"], unit="ms", utc=True)
    m1 = m1.set_index("time_dt")
    m5r = m1["close"].resample("5min").last().dropna().to_frame("close")
    m5r["ema21_m5"] = _ema(m5r["close"], settings.ema_mid)
    m5r["ema21_slope_m5"] = _slope(m5r["ema21_m5"])
    m5r["rsi14_m5"] = _rsi(m5r["close"], settings.rsi_period)
    macd5, sig5, hist5 = _macd(m5r["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal)
    m5r["macd_m5"] = macd5
    m5r["macd_hist_m5"] = hist5
    m5r = m5r.reset_index().rename(columns={"time_dt": "time_dt_m5"})
    m5r["time_ms_m5"] = (m5r["time_dt_m5"].astype("int64") // 1_000_000).astype("int64")
    # Join nearest prior 5min bar
    m1 = m1.reset_index()
    m1["time_ms"] = (m1["time_dt"].astype("int64") // 1_000_000).astype("int64")
    m1 = m1.merge(m5r[["time_ms_m5", "ema21_m5", "ema21_slope_m5", "rsi14_m5", "macd_m5", "macd_hist_m5"]],
                  how="left", left_on=(m1["time_ms"] // 300000) * 300000, right_on="time_ms_m5")
    m1[["ema21_m5", "ema21_slope_m5", "rsi14_m5", "macd_m5", "macd_hist_m5"]] = m1[
        ["ema21_m5", "ema21_slope_m5", "rsi14_m5", "macd_m5", "macd_hist_m5"]
    ].ffill()

    feature_cols = [
        "ema8","ema21","ema55","ema8_slope","ema21_slope","ema55_slope",
        "ema21_m5","ema21_slope_m5","rsi14","rsi14_m5","atr14",
        "macd","macd_hist","macd_m5","macd_hist_m5",
        "bb_upper","bb_lower","bb_width","bb_pct_b",
        "body_ratio","upper_wick_ratio","lower_wick_ratio",
        "mom_1","mom_3","mom_5","roll_vol_10","roll_vol_20",
        "hour_sin","hour_cos","day_sin","day_cos",
        "spread_pips","dist_sr_pips","dist_session_hilo_pips",
        "bos_flag","fvg_flag","sweep_flag","ob_flag",
        "regime_code","news_block","twitter_sentiment","candle_pattern_score",
    ]
    return m1[feature_cols].copy()


def _walk_forward_slices(settings: Settings, time_index: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Builds walk-forward index slices based on months windows."""
    dt = pd.to_datetime(time_index, unit="ms", utc=True)
    start = dt.min()
    end = dt.max()
    slices: list[tuple[np.ndarray, np.ndarray]] = []
    cur = start
    while cur + pd.DateOffset(months=settings.walk_forward_train_months + settings.walk_forward_test_months) <= end:
        train_end = cur + pd.DateOffset(months=settings.walk_forward_train_months)
        test_end = train_end + pd.DateOffset(months=settings.walk_forward_test_months)
        train_mask = (dt >= cur) & (dt < train_end)
        test_mask = (dt >= train_end) & (dt < test_end)
        tr_idx = np.where(train_mask.to_numpy())[0]
        te_idx = np.where(test_mask.to_numpy())[0]
        if len(tr_idx) > 10_000 and len(te_idx) > 2_000:
            slices.append((tr_idx, te_idx))
        cur = cur + pd.DateOffset(months=settings.walk_forward_test_months)
    return slices


async def train_symbol(settings: Settings, mt5c: MT5Connector, db: TradeLogDB, registry: ModelRegistry, symbol: str) -> TrainResult:
    """Trains and deploys model for a single symbol."""
    ensure_dirs(settings)
    si = await mt5c.symbol_info(symbol)
    pip = _pip_size(si)

    end = datetime.now(tz=UTC)
    start = end - timedelta(days=365 * 2)

    df_m1 = await _fetch_history_m1(mt5c, symbol, start, end)
    # Build M5 from M1
    dt = pd.to_datetime(df_m1["time_ms"], unit="ms", utc=True)
    df_m1 = df_m1.copy()
    df_m1["dt"] = dt
    df_m5 = (
        df_m1.set_index("dt")
        .resample("5min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum", "spread": "mean", "real_volume": "sum"})
        .dropna()
        .reset_index()
    )
    df_m5["time_ms"] = (df_m5["dt"].astype("int64") // 1_000_000).astype("int64")
    df_m5 = df_m5.drop(columns=["dt"])

    X = _engineer_training_features(settings, df_m1, df_m5, pip_size=pip)

    y_long = label_directional(df_m1, direction="long", tp_pips=settings.tp_pips, dd_pips=settings.sl_pips_min, horizon_bars=10, pip_size=pip)
    y_short = label_directional(df_m1, direction="short", tp_pips=settings.tp_pips, dd_pips=settings.sl_pips_min, horizon_bars=10, pip_size=pip)
    # Directional label: positive for either direction success; model will learn context and be used with direction-specific filtering.
    y = ((y_long.fillna(0) + y_short.fillna(0)) > 0).astype(int)

    df = X.copy()
    df["y"] = y.values
    df = df.dropna().reset_index(drop=True)

    slices = _walk_forward_slices(settings, df_m1.loc[df.index, "time_ms"] if "time_ms" in df_m1.columns else df_m1["time_ms"])
    if not slices:
        # fallback single split last month test
        n = len(df)
        cut = int(n * 0.85)
        slices = [(np.arange(0, cut), np.arange(cut, n))]

    best_params, model = await tune_lightgbm(settings, df.drop(columns=["y"]), df["y"], slices)

    # Evaluate on last slice
    tr_idx, te_idx = slices[-1]
    Xtr, ytr = df.drop(columns=["y"]).iloc[tr_idx], df["y"].iloc[tr_idx]
    Xte, yte = df.drop(columns=["y"]).iloc[te_idx], df["y"].iloc[te_idx]
    proba = model.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, proba)) if len(np.unique(yte)) > 1 else 0.5

    # Approx Sharpe using threshold-based pseudo trades
    thr = settings.ml_confidence_threshold
    returns = np.where(proba >= thr, 1.0, 0.0) - np.where(proba < (1 - thr), 1.0, 0.0)
    shrp = float(sharpe_ratio(pd.Series(returns)))

    model_path = settings.eurusd_model_path if symbol.upper() == "EURUSD" else settings.gbpusd_model_path
    model_path = str(Path(model_path).expanduser().resolve())
    cur = registry.get(symbol)
    deploy = True
    if cur and "sharpe" in cur:
        deploy = shrp >= float(cur["sharpe"]) - 0.1

    if deploy:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        await registry.update(symbol, {"sharpe": shrp, "auc": auc, "params": best_params, "updated_ms": utc_now_ms(), "path": model_path})
        await db.insert_model_version(symbol=symbol, path=model_path, sharpe=shrp, auc=auc, params_json=best_params, created_ms=utc_now_ms())
    else:
        log.info("model_not_deployed", extra={"event": "train", "symbol": symbol, "new_sharpe": shrp, "cur_sharpe": cur.get("sharpe")})

    return TrainResult(symbol=symbol, model_path=model_path, sharpe=shrp, auc=auc, n_samples=int(len(df)))


async def train_all(settings: Settings) -> list[TrainResult]:
    """Trains models for all configured symbols."""
    setup_logging(settings)
    ensure_dirs(settings)
    db = TradeLogDB(settings)
    await db.init()
    mt5c = MT5Connector(settings)
    await mt5c.connect_with_retry()
    registry = ModelRegistry(settings)
    await registry.load()
    results: list[TrainResult] = []
    try:
        for sym in settings.symbols_list:
            results.append(await train_symbol(settings, mt5c, db, registry, sym))
    finally:
        await registry.save()
        await mt5c.shutdown()
        await db.close()
    return results


if __name__ == "__main__":
    async def _main() -> None:
        s = Settings()
        res = await train_all(s)
        for r in res:
            log.info("train_result", extra={"event": "train_result", "symbol": r.symbol, "sharpe": r.sharpe, "auc": r.auc})
    asyncio.run(_main())
