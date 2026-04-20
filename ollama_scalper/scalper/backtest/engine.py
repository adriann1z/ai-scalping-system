"""Simple backtesting engine (bid/ask-aware).

Replays M1 bars for a symbol with provided signal function and simulates:
- SL/TP (checked against bid/ask extremes)
- partial close at +partial_pips and move SL to BE
- time stop after time_stop_bars
- spread (from MT5 'spread' column in points), slippage, commission included

Assumes signal_fn(window, i) uses CLOSED bars only.
Execution uses bar i close as the reference mid price and applies spread/slippage.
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


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest config."""
    sl_pips: float
    tp_pips: float
    partial_pips: float
    time_stop_bars: int
    slippage_pips: float
    commission_per_100k: float  # USD per 100k (per 1.0 lot, per side)
    pip_size: float
    pip_value_per_lot: float  # USD per pip per 1.0 lot
    lot_size: float = 1.0
    use_spread_column: bool = True


SignalFn = Callable[[pd.DataFrame, int], Optional[Direction]]


def _to_float(val: object, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        return default


def _spread_points_to_pips(spread_points: float, pip_size: float) -> float:
    """Converts MT5 spread points -> pips for typical FX (5-digit: 1 pip = 10 points)."""
    point_size = pip_size / 10.0
    if point_size <= 0:
        return 0.0
    return (spread_points * point_size) / pip_size


def _get_spread_pips(row: pd.Series, cfg: BacktestConfig) -> float:
    if (not cfg.use_spread_column) or ("spread" not in row):
        return 0.0
    return _spread_points_to_pips(_to_float(row.get("spread", 0.0), 0.0), cfg.pip_size)


def run_backtest(
    settings: Settings,
    df_m1: pd.DataFrame,
    signal_fn: SignalFn,
    cfg: BacktestConfig,
) -> list[TradeResult]:
    """Runs backtest on M1 bars with spread, slippage, commission, partial, and MFE/MAE."""
    trades: list[TradeResult] = []

    in_trade = False
    entry_idx = 0
    direction: Direction = "long"

    entry_px = 0.0
    sl = 0.0
    tp = 0.0

    lots = 0.0
    partial_done = False
    realized_usd = 0.0

    mfe_pips = 0.0
    mae_pips = 0.0

    slip_px = cfg.slippage_pips * cfg.pip_size

    def commission_usd(lots_: float) -> float:
        return cfg.commission_per_100k * lots_

    def pips_to_usd(pips: float, lots_: float) -> float:
        return pips * cfg.pip_value_per_lot * lots_

    def mid_to_bid(mid: float, spr_px: float) -> float:
        return mid - spr_px / 2.0

    def mid_to_ask(mid: float, spr_px: float) -> float:
        return mid + spr_px / 2.0

    def exit_fill_from_mid(mid: float, spr_px: float) -> float:
        if direction == "long":
            return mid_to_bid(mid, spr_px) - slip_px
        return mid_to_ask(mid, spr_px) + slip_px

    def close_trade(exit_px: float, reason: str, bars_held: int) -> None:
        nonlocal in_trade, lots, realized_usd

        pnl_pips_rem = (
            (exit_px - entry_px) / cfg.pip_size
            if direction == "long"
            else (entry_px - exit_px) / cfg.pip_size
        )

        total_usd = realized_usd + pips_to_usd(pnl_pips_rem, lots)
        total_usd -= commission_usd(lots)  # final exit commission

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

            # Entry fill at ask/bid + slippage
            if direction == "long":
                entry_px = mid_to_ask(mid_close, spr_px) + slip_px
                sl = entry_px - cfg.sl_pips * cfg.pip_size
                tp = entry_px + cfg.tp_pips * cfg.pip_size
            else:
                entry_px = mid_to_bid(mid_close, spr_px) - slip_px
                sl = entry_px + cfg.sl_pips * cfg.pip_size
                tp = entry_px - cfg.tp_pips * cfg.pip_size

            realized_usd -= commission_usd(lots)  # entry commission
            in_trade = True
            continue

        # Next bar management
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

        # SL/TP checks (conservative)
        if direction == "long":
            if bid_lo <= sl:
                close_trade(exit_fill_from_mid(sl + spr_px / 2.0, spr_px), "sl", bars_open)
                continue
            if bid_hi >= tp:
                close_trade(exit_fill_from_mid(tp + spr_px / 2.0, spr_px), "tp", bars_open)
                continue

            # Partial close 50% at +partial_pips
            partial_level = entry_px + cfg.partial_pips * cfg.pip_size
            if (not partial_done) and (bid_hi >= partial_level):
                exit_px = partial_level - slip_px  # bid at level, minus slippage
                pnl_pips = (exit_px - entry_px) / cfg.pip_size
                realized_usd += pips_to_usd(pnl_pips, lots * 0.5)
                realized_usd -= commission_usd(lots * 0.5)
                lots *= 0.5
                partial_done = True
                sl = entry_px  # BE for remainder
        else:
            if ask_hi >= sl:
                close_trade(exit_fill_from_mid(sl - spr_px / 2.0, spr_px), "sl", bars_open)
                continue
            if ask_lo <= tp:
                close_trade(exit_fill_from_mid(tp - spr_px / 2.0, spr_px), "tp", bars_open)
                continue

            partial_level = entry_px - cfg.partial_pips * cfg.pip_size
            if (not partial_done) and (ask_lo <= partial_level):
                exit_px = partial_level + slip_px  # ask at level, plus slippage
                pnl_pips = (entry_px - exit_px) / cfg.pip_size
                realized_usd += pips_to_usd(pnl_pips, lots * 0.5)
                realized_usd -= commission_usd(lots * 0.5)
                lots *= 0.5
                partial_done = True
                sl = entry_px

        # Time stop
        if bars_open >= cfg.time_stop_bars:
            exit_px = exit_fill_from_mid(close_mid, spr_px)
            close_trade(exit_px, "time_stop", bars_open)

    return trades


if __name__ == "__main__":
    import argparse

    from config import Settings, ensure_dirs, setup_logging
    from scalper.backtest.metrics import compute_trade_metrics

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
        m = compute_trade_metrics(trades)
        log.info("backtest_done", extra={"event": "backtest", "n": m.n, "sharpe": m.sharpe})
