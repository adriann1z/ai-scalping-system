"""Watchdog for main trading loop.

Auto-restarts the provided coroutine factory after a crash,
waiting 30 seconds.

Run as script to demonstrate restart behavior.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

log = logging.getLogger(__name__)


class Watchdog:
    """Crash watchdog wrapper."""

    def __init__(self, *, restart_delay_seconds: int = 30) -> None:
        self._delay = restart_delay_seconds

    async def run_forever(self, runner: Callable[[], Awaitable[None]]) -> None:
        """Runs runner forever, restarting on failure."""
        while True:
            try:
                await runner()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("main_loop_crash", extra={"event": "watchdog_crash"})
                await asyncio.sleep(self._delay)


if __name__ == "__main__":
    import asyncio

    async def flaky() -> None:
        await asyncio.sleep(1)
        raise RuntimeError("boom")

    async def _main() -> None:
        w = Watchdog(restart_delay_seconds=2)
        await w.run_forever(flaky)

    asyncio.run(_main())
