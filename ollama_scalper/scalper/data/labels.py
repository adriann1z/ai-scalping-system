"""Label generation for supervised learning.

Label definition (per spec):
1 if +4 pips within 10 bars without -2 pip drawdown from entry,
else 0. Labels are created for both long and short directions and
then mapped to a directional probability target via model training.

Run as script with a CSV of bars to generate labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


def label_directional(
    bars_m1: pd.DataFrame,
    *,
    direction: Direction,
    tp_pips: float,
    dd_pips: float,
    horizon_bars: int,
    pip_size: float,
) -> pd.Series:
    """Generates binary labels for a given direction using lookahead windows.

    Args:
        bars_m1: DataFrame with columns open/high/low/close.
        direction: 'long' or 'short'.
        tp_pips: Take-profit threshold in pips.
        dd_pips: Max adverse excursion allowed in pips.
        horizon_bars: Lookahead horizon in bars.
        pip_size: Price increment per pip.

    Returns:
        Series of labels aligned with bars (last horizon bars are NaN).
    """
    highs = bars_m1["high"].to_numpy(dtype=float)
    lows = bars_m1["low"].to_numpy(dtype=float)
    entry = bars_m1["close"].to_numpy(dtype=float)

    n = len(bars_m1)
    y = np.full(n, np.nan, dtype=float)

    tp = tp_pips * pip_size
    dd = dd_pips * pip_size

    for i in range(n - horizon_bars):
        e = entry[i]
        future_high = highs[i + 1 : i + 1 + horizon_bars]
        future_low = lows[i + 1 : i + 1 + horizon_bars]
        if direction == "long":
            hit_tp = np.any(future_high >= e + tp)
            hit_dd = np.any(future_low <= e - dd)
        else:
            hit_tp = np.any(future_low <= e - tp)
            hit_dd = np.any(future_high >= e + dd)
        y[i] = 1.0 if (hit_tp and not hit_dd) else 0.0
    return pd.Series(y, index=bars_m1.index, name=f"y_{direction}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=False, default="")
    args = p.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        y_long = label_directional(df, direction="long", tp_pips=4, dd_pips=2, horizon_bars=10, pip_size=0.0001)
        y_short = label_directional(df, direction="short", tp_pips=4, dd_pips=2, horizon_bars=10, pip_size=0.0001)
        log.info("labels_done", extra={"event": "labels"})
