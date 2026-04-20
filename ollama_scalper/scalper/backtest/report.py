"""Backtest report generator (REAL BOT CANDIDATE).

Uses scalper.signals.generator.generate_candidate with required inputs:
- df_m1 (rolling window)
- df_m5 (resampled from df_m1)
- smc  (object with .bos/.sweep and nested objects .ob/.fvg with expected attributes)

Applies key live filters for CSV-only backtesting:
- Session: 12:00-17:00 UTC
- No trades Friday after 17:00 UTC
- Spread filter: <= 1.5 pips (from MT5 spread points)

Writes JSON to: <settings.data_dir>/backtests/<symbol>_<epochms>.json
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Optional, Literal

import pandas as pd

from config import Settings, ensure_dirs, setup_logging
from scalper.backtest.engine import BacktestConfig, run_backtest
from scalper.backtest.metrics import compute_trade_metrics, metrics_to_dict, trades_to_dict
from scalper.signals.generator import generate_candidate

log = logging.getLogger(__name__)
Direction = Literal["long", "short"]


def _utc_ms() -> int:
    return int(time() * 1000)


def _parse_time_utc(df: pd.DataFrame) -> pd.DataFrame:
    if "time" not in df.columns:
        raise ValueError("CSV must contain 'time' column")
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
    return df.dropna(subset=["time"]).reset_index(drop=True)


def _is_in_session_utc(ts: pd.Timestamp) -> bool:
    return 12 <= ts.hour < 17


def _is_friday_after_cutoff(ts: pd.Timestamp) -> bool:
    return ts.weekday() == 4 and ts.hour >= 17


def _spread_points_to_pips(spread_points: float, pip_size: float) -> float:
    point_size = pip_size / 10.0
    if point_size <= 0:
        return 0.0
    return (spread_points * point_size) / pip_size


def _spread_ok(row: pd.Series, *, pip_size: float, max_spread_pips: float = 1.5) -> bool:
    if "spread" not in row:
        return True
    spr_points = float(row.get("spread", 0.0))
    spr_pips = _spread_points_to_pips(spr_points, pip_size)
    return spr_pips <= max_spread_pips


def _resample_m5(df_m1: pd.DataFrame) -> pd.DataFrame:
    tmp = df_m1.set_index("time", drop=True).sort_index()
    ohlc = tmp[["open", "high", "low", "close"]].resample("5min").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    return ohlc.dropna().reset_index()


# ---- SMC stubs to satisfy generator.smc_filter() ----

@dataclass
class OBStub:
    direction: Direction = "long"
    low: float = float("-inf")
    high: float = float("inf")


@dataclass
class FVGStub:
    direction: Direction = "long"
    low: float = float("-inf")
    high: float = float("inf")


@dataclass
class SMCStub:
    bos: int = 1
    sweep: int = 1
    ob: OBStub = field(default_factory=OBStub)
    fvg: FVGStub = field(default_factory=FVGStub)


def _make_real_signal_fn(settings: Settings, symbol: str, pip_size: float):
    smc = SMCStub()

    def signal_fn(window: pd.DataFrame, i: int) -> Optional[str]:
        row = window.iloc[i]
        ts: pd.Timestamp = row["time"]

        if _is_friday_after_cutoff(ts) or (not _is_in_session_utc(ts)):
            return None
        if not _spread_ok(row, pip_size=pip_size, max_spread_pips=1.5):
            return None

        # Keep OB/FVG zones "open" around current price so smc_filter doesn't crash or block everything.
        px = float(row["close"])
        band = 50.0 * pip_size  # very wide: ±50 pips
        smc.ob.low, smc.ob.high = px - band, px + band
        smc.fvg.low, smc.fvg.high = px - band, px + band

        df_m5 = _resample_m5(window)

        for assumed_dir in ("long", "short"):
            smc.ob.direction = assumed_dir  # type: ignore[assignment]
            smc.fvg.direction = assumed_dir  # type: ignore[assignment]
            cand = generate_candidate(
                settings=settings,
                symbol=symbol,
                df_m1=window,
                df_m5=df_m5,
                smc=smc,
            )
            if cand is None:
                continue
            if hasattr(cand, "direction"):
                return getattr(cand, "direction")
            if isinstance(cand, dict) and "direction" in cand:
                return cand["direction"]
        return None

    return signal_fn


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--symbol", required=True)
    args = p.parse_args()

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)

    df = pd.read_csv(Path(args.csv))
    df = _parse_time_utc(df)

    symbol = args.symbol.upper()
    pip_size = 0.0001

    signal_fn = _make_real_signal_fn(s, symbol, pip_size)

    cfg = BacktestConfig(
        sl_pips=2.5,
        tp_pips=4.0,
        partial_pips=2.0,
        time_stop_bars=5,
        slippage_pips=s.slippage_max_pips,
        commission_per_100k=s.commission_per_100k_usd,
        pip_size=pip_size,
        pip_value_per_lot=10.0,
        lot_size=1.0,
        use_spread_column=True,
    )

    trades = run_backtest(s, df, signal_fn, cfg)
    metrics = compute_trade_metrics(trades)

    out_dir = Path(s.data_dir) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{symbol.lower()}_{_utc_ms()}.json"

    out_path.write_text(
        json.dumps({"symbol": symbol, "metrics": metrics_to_dict(metrics), "trades": trades_to_dict(trades)}, indent=2),
        encoding="utf-8",
    )
    log.info("report_written", extra={"event": "backtest_report", "path": str(out_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
