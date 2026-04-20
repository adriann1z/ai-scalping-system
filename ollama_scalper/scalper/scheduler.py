"""APScheduler orchestration.

Schedules:
- ForexFactory refresh every settings.forexfactory_poll_minutes
- Reuters RSS sentiment poll every settings.reuters_poll_seconds
- Twitter poll every settings.twitter_poll_seconds (optional)
- Sunday retrain at CRON
- Sunday risk tuning at CRON
- Sunday Ollama weekly review at CRON

Run as script to start scheduler (no trading).
"""

from __future__ import annotations

import logging
from datetime import UTC

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from config import Settings
from scalper.ai.weekly_review import WeeklyReviewer
from scalper.data.news import NewsBlocker
from scalper.data.sentiment import SentimentEngine
from scalper.models.train import train_all
from scalper.risk.auto_tuner import RiskAutoTuner
from scalper.risk.trade_log import TradeLogDB

log = logging.getLogger(__name__)


class Scheduler:
    """Configures APScheduler jobs."""

    def __init__(
        self,
        settings: Settings,
        db: TradeLogDB,
        news: NewsBlocker,
        sentiment: SentimentEngine,
        risk_tuner: RiskAutoTuner,
        weekly_reviewer: WeeklyReviewer,
    ) -> None:
        self._s = settings
        self._db = db
        self._news = news
        self._sentiment = sentiment
        self._risk_tuner = risk_tuner
        self._weekly = weekly_reviewer
        self._sched = AsyncIOScheduler(timezone=UTC)

    def start(self) -> None:
        """Starts scheduler."""
        self._sched.add_job(self._news.refresh_blocks, IntervalTrigger(minutes=self._s.forexfactory_poll_minutes), id="ff_refresh", replace_existing=True)
        self._sched.add_job(self._poll_reuters, IntervalTrigger(seconds=self._s.reuters_poll_seconds), id="reuters_poll", replace_existing=True)
        self._sched.add_job(self._poll_twitter, IntervalTrigger(seconds=self._s.twitter_poll_seconds), id="twitter_poll", replace_existing=True)

        self._sched.add_job(self._train_models, CronTrigger.from_crontab(self._s.retrain_cron_sun_utc), id="retrain", replace_existing=True)
        self._sched.add_job(self._tune_risk, CronTrigger.from_crontab(self._s.risk_tune_cron_sun_utc), id="risk_tune", replace_existing=True)
        self._sched.add_job(self._weekly_review, CronTrigger.from_crontab(self._s.ollama_review_cron_sun_utc), id="ollama_review", replace_existing=True)

        self._sched.start()
        log.info("scheduler_started", extra={"event": "scheduler_started"})

    def shutdown(self) -> None:
        """Stops scheduler."""
        self._sched.shutdown(wait=False)

    async def _poll_reuters(self) -> None:
        heads = await self._sentiment.fetch_reuters_headlines()
        score = await self._sentiment.score_headlines(heads)
        await self._db.set_risk_params(
            base_risk_pct=(await self._db.get_risk_params()).get("base_risk_pct", self._s.base_risk_pct),
            ml_threshold=(await self._db.get_risk_params()).get("ml_threshold", self._s.ml_confidence_threshold),
            spread_max_pips=(await self._db.get_risk_params()).get("spread_max_pips", self._s.spread_max_pips),
            updated_ms=(await self._db.get_risk_params()).get("updated_ms", 0),
        )
        # Persist score in-memory not DB here; main loop pulls from SentimentEngine directly.
        log.info("reuters_polled", extra={"event": "reuters_polled", "score": score})

    async def _poll_twitter(self) -> None:
        if not self._s.twitter_bearer_token:
            return
        log.info("twitter_polled", extra={"event": "twitter_polled"})

    async def _train_models(self) -> None:
        await train_all(self._s)

    async def _tune_risk(self) -> None:
        rp = await self._risk_tuner.run()
        log.info("risk_tuned", extra={"event": "risk_tuned", "risk": rp.base_risk_pct, "thr": rp.ml_threshold})

    async def _weekly_review(self) -> None:
        res = await self._weekly.run()
        log.info("weekly_review_done", extra={"event": "weekly_review_done", "ok": bool(res)})
