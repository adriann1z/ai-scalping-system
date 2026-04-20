"""Global pre-trade filters (Layers 1-2 + platform constraints).

Applies:
- session window and Friday cutoff
- force-close time
- spread filter
- regime filter effects
- news blocks
- Reuters sentiment and Twitter sentiment rules
- max simultaneous positions per pair and total

Run as script to evaluate filters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Optional, Tuple

from config import Settings, is_friday_after_cutoff, within_session, utc_now_ms
from scalper.regime.detector import RegimeState
from scalper.risk.manager import RiskState
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilterDecision:
    """Filter outcome."""
    allowed: bool
    size_mult: float
    reason: str


def apply_global_filters(
    settings: Settings,
    symbol: str,
    *,
    now: datetime,
    spread_pips: float,
    regime: RegimeState,
    news_blocked: bool,
    news_reason: str,
    reuters_sentiment: float,
    twitter_sentiment: float,
    twitter_block_until_ms: int,
    risk_state: RiskState,
    open_positions_total: int,
    open_positions_symbol: int,
    ollama_online: bool,
) -> FilterDecision:
    """Applies filters and returns size multiplier and reason."""
    if not settings.trading_enabled:
        return FilterDecision(False, 0.0, "trading_disabled")
    if risk_state.equity < settings.min_equity_usd and settings.trading_enabled:
        return FilterDecision(False, 0.0, "equity_below_min")
    if is_friday_after_cutoff(now, settings.friday_cutoff_utc):
        return FilterDecision(False, 0.0, "friday_cutoff")
    if not within_session(now, settings.session_start_utc, settings.session_end_utc):
        return FilterDecision(False, 0.0, "outside_session")
    if spread_pips > settings.spread_max_pips:
        return FilterDecision(False, 0.0, "spread_too_high")
    if regime.size_mult <= 0.0:
        return FilterDecision(False, 0.0, f"regime_block:{regime.regime}")
    if news_blocked:
        return FilterDecision(False, 0.0, news_reason or "news_block")
    if reuters_sentiment < -0.6:
        return FilterDecision(False, 0.0, "reuters_sentiment_block")
    if twitter_block_until_ms and utc_now_ms() < twitter_block_until_ms:
        return FilterDecision(False, 0.0, "twitter_pair_block")

    if open_positions_symbol >= settings.max_trades_per_pair:
        return FilterDecision(False, 0.0, "max_positions_pair")
    if open_positions_total >= settings.max_total_trades:
        return FilterDecision(False, 0.0, "max_positions_total")

    size_mult = float(regime.size_mult)
    if twitter_sentiment < settings.twitter_reduce_size_score:
        size_mult *= 0.5
    if not ollama_online:
        size_mult *= 0.5
    return FilterDecision(True, size_mult, "ok")


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    from scalper.regime.detector import RegimeState

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    now = datetime.now(tz=UTC)
    rs = RegimeState("TRENDING", 2, 30, 0.0002, 0.0002, 1.0, "test")
    from scalper.risk.manager import RiskState
    rd = apply_global_filters(
        s,
        "EURUSD",
        now=now,
        spread_pips=0.8,
        regime=rs,
        news_blocked=False,
        news_reason="",
        reuters_sentiment=0.0,
        twitter_sentiment=0.0,
        twitter_block_until_ms=0,
        risk_state=RiskState(equity=5000, daily_start_equity=5000, daily_pnl=0, halted=False, halt_reason=""),
        open_positions_total=0,
        open_positions_symbol=0,
        ollama_online=True,
    )
    log.info("filter", extra={"event": "filter", "allowed": rd.allowed, "size_mult": rd.size_mult})
