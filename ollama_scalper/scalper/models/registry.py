"""Model registry management.

Keeps JSON metadata for deployed models (path, sharpe, auc, params).
Stored at settings.model_registry_path.

Run as script to load/save registry.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from config import Settings

log = logging.getLogger(__name__)


class ModelRegistry:
    """Simple JSON-backed model registry."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._path = Path(settings.model_registry_path).expanduser().resolve()
        self._data: dict[str, dict[str, Any]] = {}

    async def load(self) -> None:
        """Loads registry from disk if exists."""
        if self._path.exists():
            self._data = json.loads(self._path.read_text(encoding="utf-8"))
        else:
            self._data = {}

    async def save(self) -> None:
        """Saves registry to disk."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self, symbol: str) -> Optional[dict[str, Any]]:
        """Gets registry entry."""
        return self._data.get(symbol.upper())

    async def update(self, symbol: str, entry: dict[str, Any]) -> None:
        """Updates registry entry."""
        self._data[symbol.upper()] = entry


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    import asyncio

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        r = ModelRegistry(s)
        await r.load()
        await r.update("EURUSD", {"sharpe": 0.0, "updated_ms": 0})
        await r.save()
        log.info("registry_saved", extra={"event": "registry"})
    asyncio.run(_main())
