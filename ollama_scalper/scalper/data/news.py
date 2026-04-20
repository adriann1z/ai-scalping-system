"""News calendar and blocking logic.

Implements:
- ForexFactory scraping every N minutes for RED-impact events in USD/EUR/GBP.
- Special blocks for NFP/CPI/FOMC/ECB/BOE windows.

Stores active blocks in SQLite via TradeLogDB.

Run as script to fetch and print next events to logs.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Iterable, List, Optional

import httpx
from bs4 import BeautifulSoup

from config import Settings, async_retry, utc_now_ms
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)

CURRENCY_RE = re.compile(r"\b(USD|EUR|GBP)\b", re.IGNORECASE)


@dataclass(frozen=True)
class CalendarEvent:
    """Economic calendar event."""
    name: str
    currency: str
    impact: str
    time_ms: int


class NewsBlocker:
    """Maintains news-based trading blocks."""

    def __init__(self, settings: Settings, db: TradeLogDB) -> None:
        self._s = settings
        self._db = db
        self._client = httpx.AsyncClient(timeout=10.0, follow_redirects=True)

    async def close(self) -> None:
        """Closes HTTP client."""
        await self._client.aclose()

    async def fetch_forexfactory_red(self) -> list[CalendarEvent]:
        """Fetches upcoming red events from ForexFactory calendar."""
        async def _op() -> str:
            r = await self._client.get(self._s.forexfactory_url, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r.text

        html = await async_retry(_op, logger=log, op_name="forexfactory_fetch")
        soup = BeautifulSoup(html, "lxml")
        rows = soup.select("tr.calendar__row")
        out: list[CalendarEvent] = []

        now = datetime.now(tz=UTC)
        current_date = now.date()

        for row in rows:
            impact_el = row.select_one("td.calendar__impact span")
            currency_el = row.select_one("td.calendar__currency")
            title_el = row.select_one("td.calendar__event")
            time_el = row.select_one("td.calendar__time")
            if not (impact_el and currency_el and title_el and time_el):
                continue
            impact = impact_el.get("title") or impact_el.get_text(strip=True)
            currency = currency_el.get_text(strip=True).upper()
            title = title_el.get_text(" ", strip=True)
            tstr = time_el.get_text(strip=True)

            if "High" not in impact and "RED" not in impact and "high" not in impact:
                continue
            if currency not in {"USD", "EUR", "GBP"}:
                continue

            # ForexFactory times are often in user's timezone; assume UTC for VPS baseline.
            # If time is "All Day" or blank, skip.
            if not tstr or "All Day" in tstr or tstr in {"", "--"}:
                continue
            try:
                hh, mm = tstr.split(":")
                dt = datetime(current_date.year, current_date.month, current_date.day, int(hh), int(mm), tzinfo=UTC)
                # If parsed time already passed by > 6h, likely next day.
                if dt < now - timedelta(hours=6):
                    dt = dt + timedelta(days=1)
            except Exception:
                continue

            out.append(CalendarEvent(name=title, currency=currency, impact="RED", time_ms=int(dt.timestamp() * 1000)))

        return out

    def _special_window_minutes(self, name: str) -> Optional[tuple[int, int]]:
        n = name.upper()
        if "NONFARM" in n or "NFP" in n:
            return (self._s.nfp_block_before_min, self._s.nfp_block_after_min)
        if "CPI" in n or "CONSUMER PRICE" in n:
            return (self._s.cpi_block_before_min, self._s.cpi_block_after_min)
        if "FOMC" in n or "FED" in n or "INTEREST RATE" in n:
            return (self._s.fomc_block_before_min, self._s.fomc_block_after_min)
        if "ECB" in n:
            return (self._s.ecb_boe_block_before_min, self._s.ecb_boe_block_after_min)
        if "BOE" in n or "BANK OF ENGLAND" in n:
            return (self._s.ecb_boe_block_before_min, self._s.ecb_boe_block_after_min)
        return None

    async def refresh_blocks(self) -> None:
        """Refreshes news blocks in DB based on latest calendar."""
        events = await self.fetch_forexfactory_red()
        now_ms = utc_now_ms()
        for ev in events:
            window = self._special_window_minutes(ev.name)
            if window:
                before, after = window
            else:
                before, after = (self._s.news_block_red_minutes, self._s.news_block_red_minutes)
            start_ms = ev.time_ms - before * 60_000
            end_ms = ev.time_ms + after * 60_000
            await self._db.upsert_news_block(
                currency=ev.currency,
                event_name=ev.name,
                start_ms=start_ms,
                end_ms=end_ms,
                source="forexfactory",
                created_ms=now_ms,
            )
        await self._db.prune_news_blocks(now_ms=now_ms)

    async def is_blocked(self, symbol: str, now_ms: int) -> tuple[bool, str]:
        """Returns whether the symbol is blocked and reason."""
        # Map symbol to currencies
        sym = symbol.upper()
        currencies = set()
        if "EUR" in sym:
            currencies.add("EUR")
        if "GBP" in sym:
            currencies.add("GBP")
        if "USD" in sym:
            currencies.add("USD")
        active = await self._db.active_news_blocks(now_ms=now_ms)
        for b in active:
            if b["currency"].upper() in currencies:
                return True, f"news_block:{b['currency']}:{b['event_name']}"
        return False, ""


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs
    from scalper.risk.trade_log import TradeLogDB

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        db = TradeLogDB(s)
        await db.init()
        nb = NewsBlocker(s, db)
        try:
            await nb.refresh_blocks()
            blocked, reason = await nb.is_blocked("EURUSD", utc_now_ms())
            log.info("blocked_check", extra={"event": "news_check", "symbol": "EURUSD", "reason": reason})
        finally:
            await nb.close()
            await db.close()

    asyncio.run(_main())
