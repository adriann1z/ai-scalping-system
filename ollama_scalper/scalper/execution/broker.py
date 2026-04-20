"""Broker execution wrappers.

Provides:
- market order
- position fetch/close/modify
- pip size and pip value estimation
- slippage modeling

All MT5 calls executed via MT5Connector thread wrappers where possible.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal, Optional

import MetaTrader5 as mt5

from config import Settings, RetryPolicy, async_retry
from scalper.mt5_connector import MT5Connector, Tick

log = logging.getLogger(__name__)

Direction = Literal["long", "short"]


class Broker:
    """Execution layer around MT5 terminal."""

    def __init__(self, settings: Settings, mt5c: MT5Connector) -> None:
        self._s = settings
        self._mt5 = mt5c

    async def tick(self, symbol: str) -> Tick:
        """Gets latest tick."""
        return await self._mt5.tick(symbol)

    async def pip_size(self, symbol: str) -> float:
        """Returns pip size in price units."""
        si = await self._mt5.symbol_info(symbol)
        point = float(si.point)
        digits = int(si.digits)
        return point * (10 if digits in (3, 5) else 1)

    async def pip_value_per_lot_usd(self, symbol: str) -> float:
        """Estimates USD pip value for 1.0 lot using MT5 order_calc_profit."""
        tick = await self.tick(symbol)
        pip = await self.pip_size(symbol)
        si = await self._mt5.symbol_info(symbol)
        lot = float(si.volume_min) if float(si.volume_min) > 0 else 1.0
        price_open = float(tick.ask)
        price_close = float(tick.ask + pip)

        async def _op() -> Any:
            return await asyncio.to_thread(
                mt5.order_calc_profit, mt5.ORDER_TYPE_BUY, symbol, lot, price_open, price_close
            )

        prof = await async_retry(_op, logger=log, op_name="order_calc_profit")
        if prof is None:
            # Fallback: assume $10 per pip per standard lot for majors
            return 10.0
        return abs(float(prof)) / max(1e-9, (pip / pip))  # normalize to per-pip

    async def market_order(
        self,
        *,
        symbol: str,
        direction: Direction,
        lots: float,
        sl: float,
        tp: float,
        comment: str,
        magic: int,
        slippage_pips: float,
    ) -> Optional[int]:
        """Places a market order, returns ticket."""
        if lots < 0.01:
            return None
        tick = await self.tick(symbol)
        pip = await self.pip_size(symbol)
        deviation = int(max(1.0, slippage_pips) / max(1e-9, pip))  # in points-ish; approximate

        order_type = mt5.ORDER_TYPE_BUY if direction == "long" else mt5.ORDER_TYPE_SELL
        price = float(tick.ask) if direction == "long" else float(tick.bid)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(lots),
            "type": order_type,
            "price": price,
            "sl": float(sl),
            "tp": float(tp),
            "deviation": deviation,
            "magic": int(magic),
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        async def _op() -> Any:
            return await asyncio.to_thread(mt5.order_send, request)

        res = await async_retry(_op, logger=log, op_name="order_send")
        if res is None:
            return None
        if int(res.retcode) not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
            log.warning("order_rejected", extra={"event": "order_reject", "symbol": symbol, "retcode": int(res.retcode)})
            return None
        return int(res.order) if int(res.order) > 0 else int(res.deal)

    async def get_position(self, ticket: int) -> Optional[dict[str, Any]]:
        """Gets position by ticket."""
        pos = await self._mt5.positions()
        for p in pos:
            if int(p["ticket"]) == int(ticket):
                return p
        return None

    async def close_position(self, ticket: int, lots: float, comment: str) -> bool:
        """Closes some or all of a position."""
        pos = await self.get_position(ticket)
        if not pos:
            return False
        symbol = str(pos["symbol"])
        direction = "short" if int(pos["type"]) == 0 else "long"  # reverse to close
        tick = await self.tick(symbol)
        price = float(tick.bid) if direction == "long" else float(tick.ask)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(lots),
            "type": mt5.ORDER_TYPE_BUY if direction == "long" else mt5.ORDER_TYPE_SELL,
            "position": int(ticket),
            "price": price,
            "deviation": 20,
            "magic": int(pos["magic"]),
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }

        async def _op() -> Any:
            return await asyncio.to_thread(mt5.order_send, request)

        res = await async_retry(_op, logger=log, op_name="position_close")
        return bool(res and int(res.retcode) == mt5.TRADE_RETCODE_DONE)

    async def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        """Modifies SL/TP for a position."""
        request = {"action": mt5.TRADE_ACTION_SLTP, "position": int(ticket), "sl": float(sl), "tp": float(tp)}
        async def _op() -> Any:
            return await asyncio.to_thread(mt5.order_send, request)
        res = await async_retry(_op, logger=log, op_name="modify_sltp")
        return bool(res and int(res.retcode) in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED))


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    import asyncio
    from scalper.mt5_connector import MT5Connector

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        mt5c = MT5Connector(s)
        await mt5c.connect_with_retry()
        try:
            b = Broker(s, mt5c)
            for sym in s.symbols_list:
                pv = await b.pip_value_per_lot_usd(sym)
                log.info("pip_value", extra={"event": "pip_value", "symbol": sym, "pip_value": pv})
        finally:
            await mt5c.shutdown()

    asyncio.run(_main())
