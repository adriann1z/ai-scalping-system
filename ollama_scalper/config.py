"""Global configuration, logging, retries, and shared utilities.

All runtime knobs are sourced from environment variables using Pydantic v2
BaseSettings. Strategy parameters should not be hardcoded elsewhere.

This module also exposes:
- JSON structured logging with daily rotation retention
- Simple async retry helper (exponential backoff)
- UTC time helpers using epoch milliseconds

Run as a script to validate configuration loading.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, time as dtime, timedelta, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence, Tuple, Type, TypeVar

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

T = TypeVar("T")


def utc_now_ms() -> int:
    """Returns current UTC time as epoch milliseconds."""
    return int(time.time() * 1000)


def ms_to_dt_utc(ms: int) -> datetime:
    """Converts epoch milliseconds to UTC datetime."""
    return datetime.fromtimestamp(ms / 1000, tz=UTC)


def dt_to_ms(dt: datetime) -> int:
    """Converts datetime to epoch milliseconds (UTC)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def parse_hhmm(value: str) -> dtime:
    """Parses HH:MM string into datetime.time."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM: {value}")
    return dtime(hour=int(parts[0]), minute=int(parts[1]), tzinfo=UTC)


def is_friday_after_cutoff(now: datetime, cutoff: dtime) -> bool:
    """Returns True if it's Friday at/after cutoff time (UTC)."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return now.weekday() == 4 and now.timetz() >= cutoff


def within_session(now: datetime, start: object, end: object) -> bool:
    """Returns True if now is within [start, end) in UTC.

    start/end can be either:
      - str 'HH:MM'
      - datetime.time
    """
    if now.tzinfo is None:
        now_utc = now.replace(tzinfo=timezone.utc)
    else:
        now_utc = now.astimezone(timezone.utc)

    def _to_hm(v: object) -> tuple[int, int]:
        if hasattr(v, 'hour') and hasattr(v, 'minute'):
            return int(getattr(v, 'hour')), int(getattr(v, 'minute'))
        s = str(v)
        parts = s.split(':')
        if len(parts) < 2:
            raise ValueError(f'Invalid session time: {v!r}')
        return int(parts[0]), int(parts[1])

    sh, sm = _to_hm(start)
    eh, em = _to_hm(end)

    now_min = now_utc.hour * 60 + now_utc.minute
    start_min = sh * 60 + sm
    end_min = eh * 60 + em

    if start_min <= end_min:
        return start_min <= now_min < end_min
    return now_min >= start_min or now_min < end_min
class Settings(BaseSettings):
    """Application settings sourced from environment variables.

    Attributes:
        trading_enabled: Master switch for strategy execution.
        environment: Label for the runtime environment (demo/prod).
        data_dir: Root directory for DB/logs and cached files.
        db_path: SQLite database path.
        mt5_login: MT5 account login.
        mt5_password: MT5 account password.
        mt5_server: MT5 server name.
        mt5_path: Optional terminal path.
        symbols: Comma-separated list of symbols.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    trading_enabled: bool = Field(default=True, validation_alias="TRADING_ENABLED")
    environment: str = Field(default="demo", validation_alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    data_dir: str = Field(default="./data", validation_alias="DATA_DIR")
    db_path: str = Field(default="./data/scalper.sqlite", validation_alias="DB_PATH")
    metrics_port: int = Field(default=8000, validation_alias="METRICS_PORT")
    health_port: int = Field(default=8001, validation_alias="HEALTH_PORT")

    mt5_login: Optional[int] = Field(default=None, validation_alias="MT5_LOGIN")
    mt5_password: Optional[str] = Field(default=None, validation_alias="MT5_PASSWORD")
    mt5_server: str = Field(default="ICMarketsSC-Demo", validation_alias="MT5_SERVER")
    mt5_path: Optional[str] = Field(default=None, validation_alias="MT5_PATH")
    mt5_timeout_ms: int = Field(default=5000, validation_alias="MT5_TIMEOUT_MS")
    mt5_max_retries: int = Field(default=3, validation_alias="MT5_MAX_RETRIES")

    symbols: str = Field(default="EURUSD,GBPUSD", validation_alias="SYMBOLS")

    session_start_utc: dtime = Field(default_factory=lambda: parse_hhmm("12:00"), validation_alias="SESSION_START_UTC")
    session_end_utc: dtime = Field(default_factory=lambda: parse_hhmm("17:00"), validation_alias="SESSION_END_UTC")
    friday_cutoff_utc: dtime = Field(default_factory=lambda: parse_hhmm("17:00"), validation_alias="FRIDAY_CUTOFF_UTC")
    force_close_utc: dtime = Field(default_factory=lambda: parse_hhmm("16:45"), validation_alias="FORCE_CLOSE_UTC")

    base_risk_pct: float = Field(default=0.015, validation_alias="BASE_RISK_PCT")
    daily_loss_limit_pct: float = Field(default=0.03, validation_alias="DAILY_LOSS_LIMIT_PCT")
    min_equity_usd: float = Field(default=3000.0, validation_alias="MIN_EQUITY_USD")
    max_trades_per_pair: int = Field(default=1, validation_alias="MAX_TRADES_PER_PAIR")
    max_total_trades: int = Field(default=2, validation_alias="MAX_TOTAL_TRADES")
    spread_max_pips: float = Field(default=1.5, validation_alias="SPREAD_MAX_PIPS")

    sl_pips_min: float = Field(default=2.0, validation_alias="SL_PIPS_MIN")
    sl_pips_max: float = Field(default=3.0, validation_alias="SL_PIPS_MAX")
    tp_pips: float = Field(default=4.0, validation_alias="TP_PIPS")
    partial_tp_pips: float = Field(default=2.0, validation_alias="PARTIAL_TP_PIPS")
    slippage_max_pips: float = Field(default=0.5, validation_alias="SLIPPAGE_MAX_PIPS")
    commission_per_100k_usd: float = Field(default=3.50, validation_alias="COMMISSION_PER_100K_USD")

    adx_trending: float = Field(default=25.0, validation_alias="ADX_TRENDING")
    adx_ranging_low: float = Field(default=15.0, validation_alias="ADX_RANGING_LOW")
    atr_high_vol_mult: float = Field(default=2.0, validation_alias="ATR_HIGH_VOL_MULT")
    atr_low_vol_mult: float = Field(default=0.5, validation_alias="ATR_LOW_VOL_MULT")
    atr_avg_period: int = Field(default=20, validation_alias="ATR_AVG_PERIOD")

    ema_fast: int = Field(default=8, validation_alias="EMA_FAST")
    ema_mid: int = Field(default=21, validation_alias="EMA_MID")
    ema_slow: int = Field(default=55, validation_alias="EMA_SLOW")
    rsi_period: int = Field(default=14, validation_alias="RSI_PERIOD")
    atr_period: int = Field(default=14, validation_alias="ATR_PERIOD")
    bb_period: int = Field(default=20, validation_alias="BB_PERIOD")
    bb_std: float = Field(default=2.0, validation_alias="BB_STD")
    macd_fast: int = Field(default=12, validation_alias="MACD_FAST")
    macd_slow: int = Field(default=26, validation_alias="MACD_SLOW")
    macd_signal: int = Field(default=9, validation_alias="MACD_SIGNAL")
    adx_period: int = Field(default=14, validation_alias="ADX_PERIOD")

    forexfactory_url: str = Field(default="https://www.forexfactory.com/calendar", validation_alias="FOREXFACTORY_URL")
    forexfactory_poll_minutes: int = Field(default=30, validation_alias="FOREXFACTORY_POLL_MINUTES")
    reuters_rss_url: str = Field(default="https://www.reuters.com/rssFeed/topNews", validation_alias="REUTERS_RSS_URL")
    reuters_poll_seconds: int = Field(default=300, validation_alias="REUTERS_POLL_SECONDS")
    news_block_red_minutes: int = Field(default=30, validation_alias="NEWS_BLOCK_RED_MINUTES")

    nfp_block_before_min: int = Field(default=60, validation_alias="NFP_BLOCK_BEFORE_MIN")
    nfp_block_after_min: int = Field(default=30, validation_alias="NFP_BLOCK_AFTER_MIN")
    cpi_block_before_min: int = Field(default=30, validation_alias="CPI_BLOCK_BEFORE_MIN")
    cpi_block_after_min: int = Field(default=30, validation_alias="CPI_BLOCK_AFTER_MIN")
    fomc_block_before_min: int = Field(default=120, validation_alias="FOMC_BLOCK_BEFORE_MIN")
    fomc_block_after_min: int = Field(default=60, validation_alias="FOMC_BLOCK_AFTER_MIN")
    ecb_boe_block_before_min: int = Field(default=60, validation_alias="ECB_BOE_BLOCK_BEFORE_MIN")
    ecb_boe_block_after_min: int = Field(default=30, validation_alias="ECB_BOE_BLOCK_AFTER_MIN")

    twitter_bearer_token: Optional[str] = Field(default=None, validation_alias="TWITTER_BEARER_TOKEN")
    twitter_poll_seconds: int = Field(default=600, validation_alias="TWITTER_POLL_SECONDS")
    twitter_tweets_per_pair: int = Field(default=50, validation_alias="TWITTER_TWEETS_PER_PAIR")
    twitter_reduce_size_score: float = Field(default=-0.5, validation_alias="TWITTER_REDUCE_SIZE_SCORE")
    twitter_block_score: float = Field(default=-0.7, validation_alias="TWITTER_BLOCK_SCORE")
    twitter_block_minutes: int = Field(default=15, validation_alias="TWITTER_BLOCK_MINUTES")

    ollama_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_URL")
    ollama_primary_model: str = Field(default="llama3.1", validation_alias="OLLAMA_PRIMARY_MODEL")
    ollama_fallback_model: str = Field(default="mistral", validation_alias="OLLAMA_FALLBACK_MODEL")
    ollama_timeout_seconds: float = Field(default=5.0, validation_alias="OLLAMA_TIMEOUT_SECONDS")
    ollama_min_confidence: float = Field(default=0.60, validation_alias="OLLAMA_MIN_CONFIDENCE")

    ml_confidence_threshold: float = Field(default=0.62, validation_alias="ML_CONFIDENCE_THRESHOLD")
    ml_threshold_min: float = Field(default=0.62, validation_alias="ML_THRESHOLD_MIN")
    ml_threshold_max: float = Field(default=0.75, validation_alias="ML_THRESHOLD_MAX")
    retrain_cron_sun_utc: str = Field(default="0 3 * * 0", validation_alias="RETRAIN_CRON_SUN_UTC")
    risk_tune_cron_sun_utc: str = Field(default="0 4 * * 0", validation_alias="RISK_TUNE_CRON_SUN_UTC")
    ollama_review_cron_sun_utc: str = Field(default="30 4 * * 0", validation_alias="OLLAMA_REVIEW_CRON_SUN_UTC")

    walk_forward_train_months: int = Field(default=4, validation_alias="WALK_FORWARD_TRAIN_MONTHS")
    walk_forward_test_months: int = Field(default=1, validation_alias="WALK_FORWARD_TEST_MONTHS")
    optuna_trials: int = Field(default=50, validation_alias="OPTUNA_TRIALS")
    optuna_budget_minutes: int = Field(default=30, validation_alias="OPTUNA_BUDGET_MINUTES")

    model_dir: str = Field(default="./models", validation_alias="MODEL_DIR")
    eurusd_model_path: str = Field(default="./models/eurusd_model.pkl", validation_alias="EURUSD_MODEL_PATH")
    gbpusd_model_path: str = Field(default="./models/gbpusd_model.pkl", validation_alias="GBPUSD_MODEL_PATH")
    model_registry_path: str = Field(default="./models/registry.json", validation_alias="MODEL_REGISTRY_PATH")

    telegram_bot_token: Optional[str] = Field(default=None, validation_alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: Optional[str] = Field(default=None, validation_alias="TELEGRAM_CHAT_ID")
    telegram_enabled: bool = Field(default=False, validation_alias="TELEGRAM_ENABLED")

    @field_validator("symbols")
    @classmethod
    def _validate_symbols(cls, v: str) -> str:
        parts = [p.strip().upper() for p in v.split(",") if p.strip()]
        if not parts:
            raise ValueError("SYMBOLS cannot be empty")
        return ",".join(parts)

    @property
    def symbols_list(self) -> list[str]:
        """Returns parsed symbols list."""
        return [p.strip().upper() for p in self.symbols.split(",") if p.strip()]


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts_ms": utc_now_ms(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("symbol", "event", "trade_id", "pair", "direction"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings: Settings) -> None:
    """Configures root logger with JSON formatting and rotation."""
    data_dir = Path(settings.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    root.handlers.clear()

    formatter = JsonFormatter()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    file_handler = TimedRotatingFileHandler(
        filename=str(log_dir / "scalper.jsonl"),
        when="D",
        interval=1,
        backupCount=30,
        encoding="utf-8",
        utc=True,
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


@dataclass(frozen=True)
class RetryPolicy:
    """Retry policy configuration."""
    max_attempts: int
    base_delay: float
    max_delay: float
    jitter: float


DEFAULT_RETRY = RetryPolicy(max_attempts=3, base_delay=0.4, max_delay=5.0, jitter=0.25)


async def async_retry(
    func: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy = DEFAULT_RETRY,
    retry_on: Tuple[Type[BaseException], ...] = (Exception,),
    logger: Optional[logging.Logger] = None,
    op_name: str = "operation",
) -> T:
    """Runs an async callable with retries and exponential backoff.

    Args:
        func: Zero-arg coroutine factory to execute.
        policy: RetryPolicy configuration.
        retry_on: Exception types that trigger retry.
        logger: Optional logger.
        op_name: Operation name for logs.

    Returns:
        Result of the callable.

    Raises:
        Last exception if all retries exhausted.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return await func()
        except retry_on as exc:
            if attempt >= policy.max_attempts:
                if logger:
                    logger.exception("%s failed after retries", op_name)
                raise
            delay = min(policy.max_delay, policy.base_delay * (2 ** (attempt - 1)))
            delay = max(0.0, delay + random.uniform(-policy.jitter, policy.jitter))
            if logger:
                logger.warning("%s retrying in %.2fs (attempt %d)", op_name, delay, attempt)
            await asyncio.sleep(delay)


def ensure_dirs(settings: Settings) -> None:
    """Ensures required directories exist."""
    Path(settings.data_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)
    Path(settings.model_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    logging.getLogger(__name__).info("settings_loaded")
