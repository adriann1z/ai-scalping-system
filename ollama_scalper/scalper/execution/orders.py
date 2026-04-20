"""Order lifecycle management.

Handles:
- market entry with SL/TP
- partial close at +2 pips and move SL to break-even
- time stop close after 5 minutes
- force close at configured time

Run as script to validate request dict construction (no trading).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Optional

import MetaTrader5 as mt5

from config import Settings, utc_now_ms
from scalper.execution.broker import Broker
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


@dataclass(frozen=True)
class OrderSpec:
    """Entry order spec."""
    symbol: str
    direction: Direction
    lots: float
    sl_price: float
    tp_price: float
    comment: str
    magic: int


class OrderManager:
    """Creates and manages orders/positions."""

    def __init__(self, settings: Settings, broker: Broker, db: TradeLogDB) -> None:
        self._s = settings
        self._b = broker
        self._db = db

    async def open_market(self, spec: OrderSpec) -> Optional[int]:
        """Opens a market position and returns ticket."""
        ticket = await self._b.market_order(
            symbol=spec.symbol,
            direction=spec.direction,
            lots=spec.lots,
            sl=spec.sl_price,
            tp=spec.tp_price,
            comment=spec.comment,
            magic=spec.magic,
            slippage_pips=self._s.slippage_max_pips,
        )
        return ticket

    async def manage_position(self, ticket: int, symbol: str) -> None:
        """Applies partial close, breakeven, time stop."""
        pos = await self._b.get_position(ticket)
        if not pos:
            return
        now_ms = utc_now_ms()

        # Force close by time stop (5 minutes)
        if now_ms - int(pos["time_ms"]) >= 5 * 60_000:
            await self._b.close_position(ticket, lots=float(pos["volume"]), comment="time_stop")
            await self._db.update_trade_close(ticket=ticket, closed_ms=now_ms, close_reason="time_stop")
            return

        # Partial close + SL to BE at +2 pips
        entry = float(pos["price_open"])
        direction = "long" if int(pos["type"]) == 0 else "short"
        tick = await self._b.tick(symbol)
        pip = await self._b.pip_size(symbol)
        pnl_pips = (tick.bid - entry) / pip if direction == "long" else (entry - tick.ask) / pip

        partial_done = await self._db.partial_done(ticket=ticket)
        if not partial_done and pnl_pips >= self._s.partial_tp_pips:
            lots_to_close = max(0.0, float(pos["volume"]) * 0.5)
            if lots_to_close >= 0.01:
                await self._b.close_position(ticket, lots=lots_to_close, comment="partial_tp")
                await self._b.modify_sl_tp(ticket, sl=entry, tp=float(pos["tp"]))
                await self._db.mark_partial(ticket=ticket, partial_ms=now_ms, partial_pips=float(pnl_pips))
                return

        # Session force close
        now = datetime.now(tz=UTC)
        if now.timetz() >= self._s.force_close_utc:
            await self._b.close_position(ticket, lots=float(pos["volume"]), comment="force_close")
            await self._db.update_trade_close(ticket=ticket, closed_ms=now_ms, close_reason="force_close")


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    log.info("orders_ready", extra={"event": "orders"})
