"""Backtest report generator.

Writes a JSON report to settings.data_dir/backtests/.

Run as script with CSV input to generate report.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from config import Settings, ensure_dirs, setup_logging, utc_now_ms
from scalper.backtest.engine import BacktestConfig, run_backtest
from scalper.backtest.metrics import compute_trade_metrics

log = logging.getLogger(__name__)


def write_report(settings: Settings, symbol: str, trades: list[Any], metrics: Any) -> str:
    """Writes report and returns path."""
    ensure_dirs(settings)
    out_dir = Path(settings.data_dir).expanduser().resolve() / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{symbol.lower()}_{utc_now_ms()}.json"
    payload = {"symbol": symbol, "metrics": asdict(metrics), "trades": [t.__dict__ for t in trades]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=False, default="")
    p.add_argument("--symbol", required=False, default="EURUSD")
    args = p.parse_args()

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)

    if args.csv:
        df = pd.read_csv(args.csv)
        cfg = BacktestConfig(
            sl_pips=s.sl_pips_min, tp_pips=s.tp_pips, partial_pips=s.partial_tp_pips, time_stop_bars=5,
            slippage_pips=s.slippage_max_pips, commission_per_100k=s.commission_per_100k_usd, pip_size=0.0001, pip_value_per_lot=10.0
        )
        def _sig(win: pd.DataFrame, i: int):
            return "long" if i % 100 == 0 else None
        trades = run_backtest(s, df, _sig, cfg)
        m = compute_trade_metrics(trades)
        rp = write_report(s, args.symbol, trades, m)
        log.info("report_written", extra={"event": "backtest_report", "path": rp})
