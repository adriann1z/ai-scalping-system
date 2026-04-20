"""Health check service and Prometheus metrics.

Starts:
- Prometheus metrics HTTP server on settings.metrics_port
- FastAPI health endpoint on settings.health_port

Run as script to start servers.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI
import uvicorn
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from config import Settings

log = logging.getLogger(__name__)

TRADES_OPENED = Counter("trades_opened_total", "Total trades opened", ["symbol"])
TRADES_CLOSED = Counter("trades_closed_total", "Total trades closed", ["symbol", "reason"])
TRADES_SKIPPED = Counter("trades_skipped_total", "Total trades skipped", ["symbol", "reason"])
OLLAMA_OFFLINE = Gauge("ollama_offline", "1 if Ollama offline")
MT5_CONNECTED = Gauge("mt5_connected", "1 if MT5 connected")
EQUITY = Gauge("account_equity", "Account equity")
LOOP_LATENCY = Histogram("main_loop_latency_seconds", "Main loop latency seconds")


class HealthService:
    """Runs metrics and health servers."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._app = FastAPI()
        self._server: Optional[uvicorn.Server] = None
        self._setup_routes()

    def _setup_routes(self) -> None:
        @self._app.get("/health")
        async def health() -> dict[str, str]:
            return {"status": "ok"}

    async def start(self) -> None:
        """Starts Prometheus and FastAPI servers."""
        start_http_server(self._s.metrics_port)
        config = uvicorn.Config(self._app, host="0.0.0.0", port=self._s.health_port, log_level="warning")
        self._server = uvicorn.Server(config)
        loop = asyncio.get_running_loop()
        loop.create_task(self._server.serve())
        log.info("health_started", extra={"event": "health_started", "metrics_port": self._s.metrics_port, "health_port": self._s.health_port})

    async def stop(self) -> None:
        """Stops FastAPI server."""
        if self._server:
            self._server.should_exit = True


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        hs = HealthService(s)
        await hs.start()
        while True:
            await asyncio.sleep(3600)

    asyncio.run(_main())
