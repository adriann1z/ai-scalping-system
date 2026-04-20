"""MetaTrader 5 connector with async-friendly wrappers.

Uses MetaTrader5 package (sync) executed in a thread pool to avoid blocking
the asyncio event loop.

Run as script to test connection and fetch a tick.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional

import MetaTrader5 as mt5

from config import Settings, RetryPolicy, async_retry

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tick:
    """Market tick data."""
    symbol: str
    time_ms: int
    bid: float
    ask: float
    last: float


@dataclass(frozen=True)
class AccountInfo:
    """Account snapshot."""
    login: int
    equity: float
    balance: float
    margin_free: float
    currency: str


class MT5Connector:
    """Async wrapper around MetaTrader5 terminal.

    Args:
        settings: Application settings.

    Notes:
        All MT5 calls are executed via asyncio.to_thread to avoid blocking.
    """

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._connected = False
        self._last_ai = None  # last known account_info

    async def connect(self) -> None:
        """Initializes MT5 terminal and logs in (single attempt)."""
        ok = await asyncio.to_thread(
            lambda: mt5.initialize(
                path=self._s.mt5_path or "",
                login=int(self._s.mt5_login or 0),
                password=self._s.mt5_password or "",
                server=self._s.mt5_server,
                timeout=int(self._s.mt5_timeout_ms),
            ),
        )
        if not ok:
            err = mt5.last_error()
            raise RuntimeError(f"mt5_initialize_failed: {err}")
        self._connected = True

        for sym in self._s.symbols_list:
            await asyncio.to_thread(mt5.symbol_select, sym, True)

    async def connect_with_retry(self) -> None:
        """Connects with configured retries."""
        policy = RetryPolicy(
            max_attempts=self._s.mt5_max_retries,
            base_delay=0.5,
            max_delay=5.0,
            jitter=0.25,
        )
        await async_retry(self.connect, policy=policy, logger=log, op_name="mt5_connect")

    async def shutdown(self) -> None:
        """Shuts down MT5 connection."""
        if self._connected:
            await asyncio.to_thread(mt5.shutdown)
        self._connected = False

    async def account_info(self) -> AccountInfo:
        """Returns account information (fail-soft on MT5 IPC drops)."""
        ai = await asyncio.to_thread(mt5.account_info)
        if ai is not None:
            self._last_ai = ai
            return ai
    
        err = mt5.last_error()
        log.warning('mt5_account_info_none', extra={'event':'mt5_account_info_none','err':err})
    
        # Attempt one reconnect
        try:
            self._connected = False
            await asyncio.to_thread(mt5.shutdown)
        except Exception:
            pass
    
        try:
            await self.connect_with_retry()
            ai2 = await asyncio.to_thread(mt5.account_info)
            if ai2 is not None:
                self._last_ai = ai2
                return ai2
        except Exception as e:
            log.warning('mt5_reconnect_failed', extra={'event':'mt5_reconnect_failed','err':str(e)})
    
        if self._last_ai is not None:
            return self._last_ai
    
        raise RuntimeError(f"mt5_account_info_none: {err}")
