"""SQLite trade logging and state storage.

Tables:
- trades
- layer_decisions
- ollama_decisions
- model_versions
- risk_params
- suggestions
- regime_log
- news_blocks
- performance_weekly

All timestamps are stored as int64 epoch milliseconds.

Run as script to create DB and verify schema.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import aiosqlite

from config import Settings

log = logging.getLogger(__name__)


class TradeLogDB:
    """Async SQLite database helper."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._path = Path(settings.db_path).expanduser().resolve()
        self._conn: Optional[aiosqlite.Connection] = None

    async def init(self) -> None:
        """Initializes the database and creates tables."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._create_tables()
        await self._conn.commit()

    async def close(self) -> None:
        """Closes DB connection."""
        if self._conn:
            await self._conn.close()
        self._conn = None

    async def _create_tables(self) -> None:
        assert self._conn
        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS trades (
                ticket INTEGER PRIMARY KEY,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                lots REAL NOT NULL,
                entry_price REAL NOT NULL,
                sl REAL NOT NULL,
                tp REAL NOT NULL,
                opened_ms INTEGER NOT NULL,
                closed_ms INTEGER,
                close_reason TEXT,
                pnl_usd REAL,
                pnl_pips REAL,
                mae_pips REAL,
                mfe_pips REAL,
                daily_total_usd REAL,
                meta_json TEXT
            );

            CREATE TABLE IF NOT EXISTS layer_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket INTEGER,
                symbol TEXT NOT NULL,
                time_ms INTEGER NOT NULL,
                layer INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                data_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ollama_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket INTEGER,
                symbol TEXT NOT NULL,
                time_ms INTEGER NOT NULL,
                approved INTEGER NOT NULL,
                confidence REAL NOT NULL,
                reason TEXT NOT NULL,
                model TEXT NOT NULL,
                context_json TEXT NOT NULL,
                response_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                path TEXT NOT NULL,
                sharpe REAL NOT NULL,
                auc REAL NOT NULL,
                params_json TEXT NOT NULL,
                created_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS risk_params (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                base_risk_pct REAL NOT NULL,
                ml_threshold REAL NOT NULL,
                spread_max_pips REAL NOT NULL,
                updated_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS suggestions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_ms INTEGER NOT NULL,
                suggestions_json TEXT NOT NULL,
                risk_flag INTEGER NOT NULL,
                risk_reason TEXT NOT NULL,
                best_condition TEXT NOT NULL,
                worst_condition TEXT NOT NULL,
                model TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS regime_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                time_ms INTEGER NOT NULL,
                regime TEXT NOT NULL,
                adx REAL NOT NULL,
                atr REAL NOT NULL,
                atr_avg REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_blocks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                currency TEXT NOT NULL,
                event_name TEXT NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                source TEXT NOT NULL,
                created_ms INTEGER NOT NULL,
                UNIQUE(currency, event_name, start_ms, end_ms)
            );

            CREATE TABLE IF NOT EXISTS performance_weekly (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week_start_ms INTEGER NOT NULL,
                win_rate REAL NOT NULL,
                pnl_usd REAL NOT NULL,
                sharpe REAL NOT NULL,
                avg_mae_pips REAL NOT NULL,
                avg_mfe_pips REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS position_flags (
                ticket INTEGER PRIMARY KEY,
                partial_done INTEGER NOT NULL,
                partial_ms INTEGER,
                partial_pips REAL
            );
            """
        )

        # Ensure singleton risk params row exists.
        cur = await self._conn.execute("SELECT COUNT(*) AS n FROM risk_params WHERE id=1;")
        row = await cur.fetchone()
        if int(row["n"]) == 0:
            await self._conn.execute(
                "INSERT INTO risk_params (id, base_risk_pct, ml_threshold, spread_max_pips, updated_ms) VALUES (1, ?, ?, ?, ?);",
                (self._s.base_risk_pct, self._s.ml_confidence_threshold, self._s.spread_max_pips, 0),
            )

    async def insert_trade_open(
        self,
        *,
        ticket: int,
        symbol: str,
        direction: str,
        lots: float,
        entry_price: float,
        sl: float,
        tp: float,
        opened_ms: int,
        meta: dict[str, Any],
    ) -> None:
        """Inserts a new opened trade."""
        assert self._conn
        await self._conn.execute(
            """
            INSERT OR REPLACE INTO trades
            (ticket, symbol, direction, lots, entry_price, sl, tp, opened_ms, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (ticket, symbol, direction, lots, entry_price, sl, tp, opened_ms, json.dumps(meta, ensure_ascii=False)),
        )
        await self._conn.execute(
            "INSERT OR REPLACE INTO position_flags (ticket, partial_done) VALUES (?, 0);",
            (ticket,),
        )
        await self._conn.commit()

    async def update_trade_close(
        self,
        *,
        ticket: int,
        closed_ms: int,
        close_reason: str,
        pnl_usd: Optional[float] = None,
        pnl_pips: Optional[float] = None,
        mae_pips: Optional[float] = None,
        mfe_pips: Optional[float] = None,
        daily_total_usd: Optional[float] = None,
    ) -> None:
        """Updates trade close fields."""
        assert self._conn
        await self._conn.execute(
            """
            UPDATE trades
            SET closed_ms=?, close_reason=?, pnl_usd=COALESCE(?, pnl_usd), pnl_pips=COALESCE(?, pnl_pips),
                mae_pips=COALESCE(?, mae_pips), mfe_pips=COALESCE(?, mfe_pips),
                daily_total_usd=COALESCE(?, daily_total_usd)
            WHERE ticket=?;
            """,
            (closed_ms, close_reason, pnl_usd, pnl_pips, mae_pips, mfe_pips, daily_total_usd, ticket),
        )
        await self._conn.commit()

    async def insert_layer_decision(self, *, ticket: Optional[int], symbol: str, time_ms: int, layer: int, passed: bool, data: dict[str, Any]) -> None:
        """Logs a layer decision."""
        assert self._conn
        await self._conn.execute(
            "INSERT INTO layer_decisions (ticket, symbol, time_ms, layer, passed, data_json) VALUES (?, ?, ?, ?, ?, ?);",
            (ticket, symbol, time_ms, layer, int(passed), json.dumps(data, ensure_ascii=False)),
        )
        await self._conn.commit()

    async def insert_ollama_decision(
        self,
        *,
        ticket: Optional[int],
        symbol: str,
        time_ms: int,
        approved: bool,
        confidence: float,
        reason: str,
        model: str,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        """Logs an Ollama decision."""
        assert self._conn
        await self._conn.execute(
            """
            INSERT INTO ollama_decisions
            (ticket, symbol, time_ms, approved, confidence, reason, model, context_json, response_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ticket,
                symbol,
                time_ms,
                int(approved),
                float(confidence),
                reason,
                model,
                json.dumps(context, ensure_ascii=False),
                json.dumps(response, ensure_ascii=False),
            ),
        )
        await self._conn.commit()

    async def insert_model_version(self, *, symbol: str, path: str, sharpe: float, auc: float, params_json: dict[str, Any], created_ms: int) -> None:
        """Logs model version."""
        assert self._conn
        await self._conn.execute(
            "INSERT INTO model_versions (symbol, path, sharpe, auc, params_json, created_ms) VALUES (?, ?, ?, ?, ?, ?);",
            (symbol, path, float(sharpe), float(auc), json.dumps(params_json, ensure_ascii=False), int(created_ms)),
        )
        await self._conn.commit()

    async def get_risk_params(self) -> dict[str, Any]:
        """Gets current risk params."""
        assert self._conn
        cur = await self._conn.execute("SELECT * FROM risk_params WHERE id=1;")
        row = await cur.fetchone()
        return dict(row) if row else {}

    async def set_risk_params(self, *, base_risk_pct: float, ml_threshold: float, spread_max_pips: float, updated_ms: int) -> None:
        """Updates current risk params."""
        assert self._conn
        await self._conn.execute(
            "UPDATE risk_params SET base_risk_pct=?, ml_threshold=?, spread_max_pips=?, updated_ms=? WHERE id=1;",
            (float(base_risk_pct), float(ml_threshold), float(spread_max_pips), int(updated_ms)),
        )
        await self._conn.commit()

    async def weekly_performance_summary(self) -> dict[str, Any]:
        """Computes weekly summary for auto tuning."""
        assert self._conn
        cur = await self._conn.execute(
            """
            SELECT
                COUNT(*) AS n,
                SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS win_rate,
                AVG(COALESCE(mae_pips, 0)) AS avg_mae_pips,
                SUM(COALESCE(pnl_usd, 0)) AS pnl_usd
            FROM trades
            WHERE closed_ms IS NOT NULL AND closed_ms >= (strftime('%s','now','-28 day') * 1000);
            """
        )
        row = await cur.fetchone()
        win_rate = float(row["win_rate"] or 0.0)
        pnl_usd = float(row["pnl_usd"] or 0.0)
        avg_mae = float(row["avg_mae_pips"] or 0.0)

        # Consecutive winning/losing weeks from performance_weekly
        cur2 = await self._conn.execute("SELECT pnl_usd FROM performance_weekly ORDER BY week_start_ms DESC LIMIT 8;")
        rows = await cur2.fetchall()
        losing = 0
        winning = 0
        for r in rows:
            p = float(r["pnl_usd"])
            if p < 0 and winning == 0:
                losing += 1
            elif p > 0 and losing == 0:
                winning += 1
            else:
                break
        return {"win_rate": win_rate, "avg_mae_pips": avg_mae, "pnl_usd": pnl_usd, "losing_weeks": losing, "winning_weeks": winning}

    async def insert_suggestions(
        self,
        *,
        suggestions: list[str],
        risk_flag: int,
        risk_reason: str,
        best_condition: str,
        worst_condition: str,
        model: str,
        created_ms: int,
    ) -> None:
        """Stores weekly suggestions."""
        assert self._conn
        await self._conn.execute(
            """
            INSERT INTO suggestions (created_ms, suggestions_json, risk_flag, risk_reason, best_condition, worst_condition, model)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (int(created_ms), json.dumps(suggestions, ensure_ascii=False), int(risk_flag), risk_reason, best_condition, worst_condition, model),
        )
        await self._conn.commit()

    async def log_regime(self, *, symbol: str, time_ms: int, regime: str, adx: float, atr: float, atr_avg: float) -> None:
        """Logs regime changes."""
        assert self._conn
        await self._conn.execute(
            "INSERT INTO regime_log (symbol, time_ms, regime, adx, atr, atr_avg) VALUES (?, ?, ?, ?, ?, ?);",
            (symbol, int(time_ms), regime, float(adx), float(atr), float(atr_avg)),
        )
        await self._conn.commit()

    async def upsert_news_block(self, *, currency: str, event_name: str, start_ms: int, end_ms: int, source: str, created_ms: int) -> None:
        """Upserts a news block."""
        assert self._conn
        await self._conn.execute(
            """
            INSERT OR IGNORE INTO news_blocks (currency, event_name, start_ms, end_ms, source, created_ms)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (currency, event_name, int(start_ms), int(end_ms), source, int(created_ms)),
        )
        await self._conn.commit()

    async def prune_news_blocks(self, *, now_ms: int) -> None:
        """Deletes expired news blocks."""
        assert self._conn
        await self._conn.execute("DELETE FROM news_blocks WHERE end_ms < ?;", (int(now_ms),))
        await self._conn.commit()

    async def active_news_blocks(self, *, now_ms: int) -> list[dict[str, Any]]:
        """Returns active blocks."""
        assert self._conn
        cur = await self._conn.execute("SELECT * FROM news_blocks WHERE start_ms <= ? AND end_ms >= ?;", (int(now_ms), int(now_ms)))
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def partial_done(self, *, ticket: int) -> bool:
        """Returns whether partial close already executed."""
        assert self._conn
        cur = await self._conn.execute("SELECT partial_done FROM position_flags WHERE ticket=?;", (int(ticket),))
        row = await cur.fetchone()
        return bool(row and int(row["partial_done"]) == 1)

    async def mark_partial(self, *, ticket: int, partial_ms: int, partial_pips: float) -> None:
        """Marks partial close done."""
        assert self._conn
        await self._conn.execute(
            "UPDATE position_flags SET partial_done=1, partial_ms=?, partial_pips=? WHERE ticket=?;",
            (int(partial_ms), float(partial_pips), int(ticket)),
        )
        await self._conn.commit()

    async def weekly_stats(self, *, days: int = 7) -> dict[str, Any]:
        """Returns aggregated stats for last N days."""
        assert self._conn
        cur = await self._conn.execute(
            """
            SELECT
                COUNT(*) AS n,
                SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS wins,
                SUM(CASE WHEN pnl_usd <= 0 THEN 1 ELSE 0 END) AS losses,
                SUM(COALESCE(pnl_usd, 0)) AS pnl_usd,
                AVG(COALESCE(pnl_pips, 0)) AS avg_pips,
                AVG(COALESCE(mae_pips, 0)) AS avg_mae_pips,
                AVG(COALESCE(mfe_pips, 0)) AS avg_mfe_pips
            FROM trades
            WHERE closed_ms IS NOT NULL AND closed_ms >= (strftime('%s','now', ?) * 1000);
            """,
            (f"-{int(days)} day",),
        )
        row = await cur.fetchone()
        n = int(row["n"] or 0)
        wins = int(row["wins"] or 0)
        win_rate = wins / n if n else 0.0
        return {
            "n": n,
            "wins": wins,
            "losses": int(row["losses"] or 0),
            "win_rate": win_rate,
            "pnl_usd": float(row["pnl_usd"] or 0.0),
            "avg_pips": float(row["avg_pips"] or 0.0),
            "avg_mae_pips": float(row["avg_mae_pips"] or 0.0),
            "avg_mfe_pips": float(row["avg_mfe_pips"] or 0.0),
        }


if __name__ == "__main__":
    import asyncio
    from config import Settings, setup_logging, ensure_dirs

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        db = TradeLogDB(s)
        await db.init()
        await db.close()
        log.info("db_ready", extra={"event": "db_ready", "path": str(Path(s.db_path).expanduser().resolve())})

    asyncio.run(_main())
