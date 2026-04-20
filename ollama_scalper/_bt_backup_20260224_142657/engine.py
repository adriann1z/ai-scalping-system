# scalper/backtest/metrics.py
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class TradeResult:
    """Single backtest trade result."""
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
class TradeMetrics:
    """Aggregate trade metrics."""
    n: int
    win_rate: float
    pnl_usd: float
    avg_pnl_usd: float
    sharpe: float
    avg_mae_pips: float
    avg_mfe_pips: float


def compute_trade_metrics(trades: list[TradeResult]) -> TradeMetrics:
    """Computes aggregate metrics for a list of trades."""
    if not trades:
        return TradeMetrics(
            n=0,
            win_rate=0.0,
            pnl_usd=0.0,
            avg_pnl_usd=0.0,
            sharpe=0.0,
            avg_mae_pips=0.0,
            avg_mfe_pips=0.0,
        )

    pnls = np.array([t.pnl_usd for t in trades], dtype=float)
    wins = float(np.mean(pnls > 0.0))
    total = float(np.sum(pnls))
    avg = float(np.mean(pnls))
    std = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0
    sharpe = float(avg / std) if std > 0 else 0.0

    avg_mae = float(np.mean([t.mae_pips for t in trades]))
    avg_mfe = float(np.mean([t.mfe_pips for t in trades]))

    return TradeMetrics(
        n=len(trades),
        win_rate=wins,
        pnl_usd=total,
        avg_pnl_usd=avg,
        sharpe=sharpe,
        avg_mae_pips=avg_mae,
        avg_mfe_pips=avg_mfe,
    )


def trade_metrics_to_dict(m: TradeMetrics) -> dict:
    """Serializes TradeMetrics to JSON-safe dict."""
    return asdict(m)


def trades_to_dict(trades: list[TradeResult]) -> list[dict]:
    """Serializes TradeResult list to JSON-safe dict list."""
    return [asdict(t) for t in trades]


if __name__ == "__main__":
    # Minimal sanity check
    t = TradeResult(
        direction="long",
        entry=1.0,
        exit=1.0004,
        pnl_pips=4.0,
        pnl_usd=37.0,
        bars_held=3,
        reason="tp",
        mae_pips=1.2,
        mfe_pips=4.5,
    )
    print(compute_trade_metrics([t]))


# scalper/backtest/engine.py
"""Backtesting engine (bid/ask-aware).

Replays M1 bars for a symbol with provided signal function and simulates:
- SL/TP (checked against bid/ask extremes)
- partial at +partial_pips and SL moved to BE
- time stop after time_stop_bars
- spread (from MT5 'spread' column in points), slippage, commission included

The engine assumes signals are generated on CLOSED bars only (no lookahead):
signal_fn(window, i) is evaluated at bar i close, then execution occurs at bar i close
with spread/slippage applied.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import pandas as pd

from config import Settings
from scalper.backtest.metrics import TradeResult

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]
SignalFn = Callable[[pd.DataFrame, int], Optional[Direction]]


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest config."""
    sl_pips: float
    tp_pips: float
    partial_pips: float
    time_stop_bars: int
    slippage_pips: float
    commission_per_100k: float  # USD per 100k per side (per 1.0 lot)
    pip_size: float
    pip_value_per_lot: float  # USD per pip per 1.0 lot
    lot_size: float = 1.0
    use_spread_column: bool = True


def _to_float(val: object, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        return default


def _spread_points_to_pips(spread_points: float, pip_size: float) -> float:
    """Converts MT5 spread points -> pips for FX (5-digit: 1 pip = 10 points)."""
    # For most FX pairs in MT5: point = pip_size/10 when pip_size is 0.0001 or 0.01.
    point_size = pip_size / 10.0
    if point_size <= 0:
        return 0.0
    return (spread_points * point_size) / pip_size


def _get_spread_pips(row: pd.Series, cfg: BacktestConfig) -> float:
    if not cfg.use_spread_column:
        return 0.0
    if "spread" not in row:
        return 0.0
    spread_points = _to_float(row.get("spread", 0.0), 0.0)
    return _spread_points_to_pips(spread_points, cfg.pip_size)


def run_backtest(
    settings: Settings,
    df_m1: pd.DataFrame,
    signal_fn: SignalFn,
    cfg: BacktestConfig,
) -> list[TradeResult]:
    """Runs backtest on M1 bars with bid/ask, slippage, commission, partial, MFE/MAE."""
    trades: list[TradeResult] = []

    in_trade = False
    entry_idx = 0
    direction: Direction = "long"

    entry_px = 0.0  # executed entry
    sl = 0.0
    tp = 0.0

    # Position state
    lots = 0.0
    partial_done = False
    realized_usd = 0.0

    # MFE/MAE tracking in pips
    mfe_pips = 0.0
    mae_pips = 0.0

    slip_px = cfg.slippage_pips * cfg.pip_size

    def commission_usd(lots_: float) -> float:
        # per side commission
        return cfg.commission_per_100k * lots_

    def pips_to_usd(pips: float, lots_: float) -> float:
        return pips * cfg.pip_value_per_lot * lots_

    def mid_to_bid(mid: float, spr_px: float) -> float:
        return mid - spr_px / 2.0

    def mid_to_ask(mid: float, spr_px: float) -> float:
        return mid + spr_px / 2.0

    def exit_fill_from_mid(mid: float, spr_px: float) -> float:
        # Exit on bid for long, ask for short, plus slippage.
        if direction == "long":
            return mid_to_bid(mid, spr_px) - slip_px
        return mid_to_ask(mid, spr_px) + slip_px

    def close_trade(exit_px: float, reason: str, bars_held: int) -> None:
        nonlocal in_trade, lots, realized_usd
        # Remaining lots PnL
        pnl_pips_rem = (
            (exit_px - entry_px) / cfg.pip_size
            if direction == "long"
            else (entry_px - exit_px) / cfg.pip_size
        )
        total_usd = realized_usd + pips_to_usd(pnl_pips_rem, lots)

        # Final exit commission
        total_usd -= commission_usd(lots)

        # Convert to "effective" pips for total trade (across original lot_size)
        denom = cfg.pip_value_per_lot * cfg.lot_size
        eff_pips = (total_usd / denom) if denom else pnl_pips_rem

        trades.append(
            TradeResult(
                direction=direction,
                entry=entry_px,
                exit=exit_px,
                pnl_pips=float(eff_pips),
                pnl_usd=float(total_usd),
                bars_held=bars_held,
                reason=reason,
                mae_pips=float(mae_pips),
                mfe_pips=float(mfe_pips),
            )
        )
        in_trade = False
        lots = 0.0
        realized_usd = 0.0

    for i in range(60, len(df_m1) - cfg.time_stop_bars - 2):
        window = df_m1.iloc[: i + 1]

        if not in_trade:
            sig = signal_fn(window, i)
            if sig is None:
                continue

            direction = sig
            entry_idx = i
            lots = cfg.lot_size
            partial_done = False
            realized_usd = 0.0
            mfe_pips = 0.0
            mae_pips = 0.0

            row = df_m1.iloc[i]
            mid_close = _to_float(row["close"])
            spr_pips = _get_spread_pips(row, cfg)
            spr_px = spr_pips * cfg.pip_size

            # Entry fill: long at ask + slippage, short at bid - slippage
            if direction == "long":
                entry_px = mid_to_ask(mid_close, spr_px) + slip_px
                sl = entry_px - cfg.sl_pips * cfg.pip_size
                tp = entry_px + cfg.tp_pips * cfg.pip_size
            else:
                entry_px = mid_to_bid(mid_close, spr_px) - slip_px
                sl = entry_px + cfg.sl_pips * cfg.pip_size
                tp = entry_px - cfg.tp_pips * cfg.pip_size

            # Entry commission
            realized_usd -= commission_usd(lots)

            in_trade = True
            continue

        # Manage open trade on next bar
        future = df_m1.iloc[i + 1]
        hi_mid = _to_float(future["high"])
        lo_mid = _to_float(future["low"])
        close_mid = _to_float(future["close"])
        bars_open = (i + 1) - entry_idx

        spr_pips = _get_spread_pips(future, cfg)
        spr_px = spr_pips * cfg.pip_size

        # Bid/ask extremes (approx)
        bid_hi = mid_to_bid(hi_mid, spr_px)
        bid_lo = mid_to_bid(lo_mid, spr_px)
        ask_hi = mid_to_ask(hi_mid, spr_px)
        ask_lo = mid_to_ask(lo_mid, spr_px)

        # Update MFE/MAE
        if direction == "long":
            mfe_pips = max(mfe_pips, (bid_hi - entry_px) / cfg.pip_size)
            mae_pips = max(mae_pips, (entry_px - bid_lo) / cfg.pip_size)
        else:
            mfe_pips = max(mfe_pips, (entry_px - ask_lo) / cfg.pip_size)
            mae_pips = max(mae_pips, (ask_hi - entry_px) / cfg.pip_size)

        # TP/SL checks (conservative)
        if direction == "long":
            if bid_lo <= sl:
                close_trade(exit_fill_from_mid(sl + spr_px / 2.0, spr_px), "sl", bars_open)
                continue
            if bid_hi >= tp:
                close_trade(exit_fill_from_mid(tp + spr_px / 2.0, spr_px), "tp", bars_open)
                continue

            # Partial: close half at +partial_pips, move SL to BE
            partial_level = entry_px + cfg.partial_pips * cfg.pip_size
            if (not partial_done) and (bid_hi >= partial_level):
                exit_px = (partial_level) - slip_px  # bid at level minus slippage
                pnl_pips = (exit_px - entry_px) / cfg.pip_size
                realized_usd += pips_to_usd(pnl_pips, lots * 0.5)
                realized_usd -= commission_usd(lots * 0.5)
                lots *= 0.5
                partial_done = True
                sl = entry_px
        else:
            if ask_hi >= sl:
                close_trade(exit_fill_from_mid(sl - spr_px / 2.0, spr_px), "sl", bars_open)
                continue
            if ask_lo <= tp:
                close_trade(exit_fill_from_mid(tp - spr_px / 2.0, spr_px), "tp", bars_open)
                continue

            partial_level = entry_px - cfg.partial_pips * cfg.pip_size
            if (not partial_done) and (ask_lo <= partial_level):
                exit_px = (partial_level) + slip_px  # ask at level plus slippage
                pnl_pips = (entry_px - exit_px) / cfg.pip_size
                realized_usd += pips_to_usd(pnl_pips, lots * 0.5)
                realized_usd -= commission_usd(lots * 0.5)
                lots *= 0.5
                partial_done = True
                sl = entry_px

        # Time stop (exit at close)
        if bars_open >= cfg.time_stop_bars:
            exit_px = exit_fill_from_mid(close_mid, spr_px)
            close_trade(exit_px, "time_stop", bars_open)

    return trades


if __name__ == "__main__":
    import argparse

    from config import ensure_dirs, setup_logging

    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=False, default="")
    args = p.parse_args()

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)

    if args.csv:
        df = pd.read_csv(args.csv)

        def sig_fn(win: pd.DataFrame, i: int) -> Optional[Direction]:
            return "long" if i % 50 == 0 else None

        cfg = BacktestConfig(
            sl_pips=2.5,
            tp_pips=4.0,
            partial_pips=2.0,
            time_stop_bars=5,
            slippage_pips=s.slippage_max_pips,
            commission_per_100k=s.commission_per_100k_usd,
            pip_size=0.0001,
            pip_value_per_lot=10.0,
            lot_size=1.0,
            use_spread_column=True,
        )
        trades = run_backtest(s, df, sig_fn, cfg)
        from scalper.backtest.metrics import compute_trade_metrics

        m = compute_trade_metrics(trades)
        log.info("backtest_done", extra={"event": "backtest", "n": m.n, "sharpe": m.sharpe})


# scalper/backtest/report.py
"""Backtest report generator.

Writes a JSON report to settings.data_dir/backtests/.

CLI:
  python -m scalper.backtest.report --csv <path> --symbol EURUSD
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import time

import pandas as pd

from config import Settings, ensure_dirs, setup_logging
from scalper.backtest.engine import BacktestConfig, run_backtest
from scalper.backtest.metrics import compute_trade_metrics, trade_metrics_to_dict, trades_to_dict

log = logging.getLogger(__name__)


def _utc_ms() -> int:
    return int(time() * 1000)


def main() -> int:
    """CLI entrypoint."""
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to normalized M1 CSV (time,open,high,low,close,spread).")
    p.add_argument("--symbol", required=True, help="Symbol name (e.g. EURUSD, GBPUSD).")
    args = p.parse_args()

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Default signal: no trades. This module is meant to evaluate a provided signal_fn.
    # If you want a quick sanity run, set a simple periodic signal here.
    def signal_fn(win: pd.DataFrame, i: int):
        return "long" if i % 50 == 0 else None

    cfg = BacktestConfig(
        sl_pips=s.backtest_sl_pips if hasattr(s, "backtest_sl_pips") else 2.5,
        tp_pips=s.backtest_tp_pips if hasattr(s, "backtest_tp_pips") else 4.0,
        partial_pips=s.backtest_partial_pips if hasattr(s, "backtest_partial_pips") else 2.0,
        time_stop_bars=s.backtest_time_stop_bars if hasattr(s, "backtest_time_stop_bars") else 5,
        slippage_pips=s.slippage_max_pips,
        commission_per_100k=s.commission_per_100k_usd,
        pip_size=0.0001,
        pip_value_per_lot=10.0,
        lot_size=1.0,
        use_spread_column=True,
    )

    trades = run_backtest(s, df, signal_fn, cfg)
    metrics = compute_trade_metrics(trades)

    out_dir = Path(s.data_dir) / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.symbol.lower()}_{_utc_ms()}.json"

    payload = {
        "symbol": args.symbol.upper(),
        "metrics": trade_metrics_to_dict(metrics),
        "trades": trades_to_dict(trades),
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("report_written", extra={"event": "backtest_report", "path": str(out_path)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())