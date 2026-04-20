"""ollama_scalper main entrypoint.

Runs fully automated demo scalping system for MT5 using:
- Layered filters and signals
- LightGBM confirmation
- Ollama hard gate
- Risk management + self-tuning schedules
- SQLite logging, Prometheus metrics, FastAPI health
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any, Optional

import MetaTrader5 as mt5
import pandas as pd

from config import Settings, ensure_dirs, setup_logging, utc_now_ms
from scalper.ai.ollama_gate import OllamaClient
from scalper.ai.weekly_review import WeeklyReviewer
from scalper.backtest.metrics import sharpe_ratio
from scalper.data.fetcher import MarketDataFetcher
from scalper.data.news import NewsBlocker
from scalper.data.sentiment import SentimentEngine
from scalper.data.features import build_features
from scalper.execution.broker import Broker
from scalper.execution.orders import OrderManager, OrderSpec
from scalper.execution.sizing import compute_lot_size
from scalper.infra.health import HealthService, EQUITY, MT5_CONNECTED, OLLAMA_OFFLINE, TRADES_OPENED, TRADES_CLOSED, TRADES_SKIPPED, LOOP_LATENCY
from scalper.infra.watchdog import Watchdog
from scalper.models.inference import ModelInference
from scalper.notifications.telegram import TelegramNotifier
from scalper.regime.detector import detect_regime
from scalper.risk.auto_tuner import RiskAutoTuner
from scalper.risk.manager import RiskManager
from scalper.risk.trade_log import TradeLogDB
from scalper.scheduler import Scheduler
from scalper.signals.filters import apply_global_filters
from scalper.signals.generator import generate_candidate
from scalper.structure.levels import compute_levels
from scalper.structure.patterns import pattern_score
from scalper.structure.smc import compute_smc

log = logging.getLogger(__name__)


def _direction_to_mt5_type(direction: str) -> int:
    return mt5.ORDER_TYPE_BUY if direction == "long" else mt5.ORDER_TYPE_SELL


async def _history_deal_profit(symbol: str, from_ms: int, to_ms: int, ticket: int) -> Optional[dict[str, Any]]:
    """Attempts to find closed deal info for ticket in MT5 history."""
    d1 = datetime.fromtimestamp(from_ms / 1000, tz=UTC)
    d2 = datetime.fromtimestamp(to_ms / 1000, tz=UTC)

    def _op() -> Any:
        return mt5.history_deals_get(d1, d2)

    deals = await asyncio.to_thread(_op)
    if deals is None:
        return None
    for d in deals:
        if int(getattr(d, "position_id", 0)) == int(ticket) or int(getattr(d, "order", 0)) == int(ticket) or int(getattr(d, "deal", 0)) == int(ticket):
            return {"profit": float(getattr(d, "profit", 0.0)), "price": float(getattr(d, "price", 0.0)), "time_ms": int(getattr(d, "time_msc", 0))}
    return None


class ScalperApp:
    """Main application orchestrator."""

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.db = TradeLogDB(settings)
        self.mt5c = None  # set in start
        self.ollama = OllamaClient(settings)
        self.sentiment = SentimentEngine(settings, self.ollama)
        self.news = None
        self.health = HealthService(settings)
        self.telegram = TelegramNotifier(settings)
        self.risk_mgr = RiskManager(settings)
        self.model_inf = ModelInference(settings)
        self._daily_start_equity: float = 0.0
        self._daily_date = datetime.now(tz=UTC).date()
        self._halted_until_date = None
        self._reuters_score: float = 0.0
        self._reuters_updated_ms: int = 0
        self._twitter_scores: dict[str, float] = {sym: 0.0 for sym in settings.symbols_list}
        self._twitter_block_until_ms: dict[str, int] = {sym: 0 for sym in settings.symbols_list}
        self._last_regime: dict[str, str] = {}
        self._scheduler: Optional[Scheduler] = None

    async def start(self) -> None:
        """Starts services and initializes connections."""
        ensure_dirs(self.s)
        await self.db.init()
        from scalper.mt5_connector import MT5Connector
        self.mt5c = MT5Connector(self.s)
        await self.mt5c.connect_with_retry()
        MT5_CONNECTED.set(1)
        await self.health.start()
        self.news = NewsBlocker(self.s, self.db)
        self.model_inf.load()
        await self._reset_daily()
        # Scheduler
        risk_tuner = RiskAutoTuner(self.s, self.db)
        weekly = WeeklyReviewer(self.s, self.db, self.ollama)
        self._scheduler = Scheduler(self.s, self.db, self.news, self.sentiment, risk_tuner, weekly)
        self._scheduler.start()

    async def stop(self) -> None:
        """Stops services."""
        if self._scheduler:
            self._scheduler.shutdown()
        if self.news:
            await self.news.close()
        await self.sentiment.close()
        await self.ollama.close()
        await self.telegram.close()
        if self.mt5c:
            await self.mt5c.shutdown()
        MT5_CONNECTED.set(0)
        await self.health.stop()
        await self.db.close()

    async def _reset_daily(self) -> None:
        """Resets daily counters at UTC midnight."""
        assert self.mt5c
        ai = await self.mt5c.account_info()
        self._daily_start_equity = float(ai.equity)
        self._daily_date = datetime.now(tz=UTC).date()
        self._halted_until_date = None
        EQUITY.set(ai.equity)

    async def _maybe_roll_day(self) -> None:
        now = datetime.now(tz=UTC).date()
        if now != self._daily_date:
            await self._reset_daily()

    def _halted(self) -> bool:
        if self._halted_until_date is None:
            return False
        return datetime.now(tz=UTC).date() < self._halted_until_date

    async def _update_sentiment(self) -> None:
        now_ms = utc_now_ms()
        if now_ms - self._reuters_updated_ms >= self.s.reuters_poll_seconds * 1000:
            try:
                heads = await self.sentiment.fetch_reuters_headlines()
                self._reuters_score = await self.sentiment.score_headlines(heads)
                self._reuters_updated_ms = now_ms
            except Exception:
                log.exception("reuters_sentiment_error", extra={"event": "reuters_sentiment_error"})

        # Twitter per pair
        if self.s.twitter_bearer_token:
            for sym in self.s.symbols_list:
                if now_ms - self._reuters_updated_ms >= self.s.twitter_poll_seconds * 1000:
                    q = f"({sym}) (forex OR fx OR {sym[:3]}{sym[3:]}) -is:retweet lang:en"
                    try:
                        tweets = await self.sentiment.twitter_search(q, self.s.twitter_tweets_per_pair)
                        sc = await self.sentiment.score_tweets(tweets)
                        self._twitter_scores[sym] = sc
                        if sc < self.s.twitter_block_score:
                            self._twitter_block_until_ms[sym] = now_ms + self.s.twitter_block_minutes * 60_000
                    except Exception:
                        log.exception("twitter_sentiment_error", extra={"event": "twitter_sentiment_error", "symbol": sym})

    async def _enforce_risk(self) -> bool:
        """Enforces risk limits; returns True if trading halted."""
        assert self.mt5c
        ai = await self.mt5c.account_info()
        EQUITY.set(ai.equity)
        state = self.risk_mgr.compute_state(ai.equity, self._daily_start_equity, False, "")
        if self.risk_mgr.emergency_equity_floor(ai.equity):
            await self.telegram.error("💀 Equity below $3,000 (emergency halt)")
            log.error("equity_floor_hit", extra={"event": "equity_floor_hit"})
            return True
        if self.risk_mgr.daily_loss_limit_hit(state):
            await self.telegram.warn("🚨 Daily loss limit hit (halted until tomorrow)")
            log.warning("daily_loss_limit_hit", extra={"event": "daily_loss_limit_hit"})
            # Close all positions
            pos = await self.mt5c.positions()
            from scalper.execution.broker import Broker
            b = Broker(self.s, self.mt5c)
            for p in pos:
                try:
                    await b.close_position(int(p["ticket"]), float(p["volume"]), comment="daily_loss_limit")
                except Exception:
                    log.exception("close_failed", extra={"event": "close_failed", "ticket": int(p["ticket"])})
            self._halted_until_date = datetime.now(tz=UTC).date() + timedelta(days=1)
            return True
        return False

    async def loop_once(self) -> None:
        """Runs a single main loop iteration."""
        assert self.mt5c and self.news
        start_t = asyncio.get_running_loop().time()
        await self._maybe_roll_day()
        await self._update_sentiment()

        if self._halted():
            return
        if await self._enforce_risk():
            return

        ollama_online = await self.ollama.ping()
        OLLAMA_OFFLINE.set(0 if ollama_online else 1)
        if not ollama_online:
            await self.telegram.warn("🔌 Ollama offline (running at half size)")

        # Refresh ForexFactory blocks occasionally (scheduler also does)
        # Evaluate symbols
        broker = Broker(self.s, self.mt5c)
        fetcher = MarketDataFetcher(self.s, self.mt5c)
        om = OrderManager(self.s, broker, self.db)

        positions = await self.mt5c.positions()
        positions_by_symbol: dict[str, list[dict[str, Any]]] = {sym: [] for sym in self.s.symbols_list}
        for p in positions:
            positions_by_symbol.setdefault(str(p["symbol"]).upper(), []).append(p)

        # Manage existing positions
        for p in positions:
            try:
                await om.manage_position(int(p["ticket"]), str(p["symbol"]))
            except Exception:
                log.exception("manage_position_error", extra={"event": "manage_position_error", "ticket": int(p["ticket"])})

        open_total = len(positions)

        for sym in self.s.symbols_list:
            if positions_by_symbol.get(sym) and len(positions_by_symbol[sym]) >= 1:
                continue

            spread = await self.mt5c.spread_pips(sym)
            m1 = (await fetcher.bars(sym, "M1", 250)).df
            m5 = (await fetcher.bars(sym, "M5", 250)).df

            # Regime (Layer 1)
            regime = detect_regime(self.s, m5)
            if self._last_regime.get(sym) != regime.regime:
                self._last_regime[sym] = regime.regime
                await self.db.log_regime(symbol=sym, time_ms=utc_now_ms(), regime=regime.regime, adx=regime.adx, atr=regime.atr, atr_avg=regime.atr_avg)
                await self.telegram.send(f"⚠️ Regime change ({sym}): {regime.regime} (ADX {regime.adx:.1f})")

            # News block (Layer 2)
            blocked, news_reason = await self.news.is_blocked(sym, utc_now_ms())

            # Risk params
            rp = await self.db.get_risk_params()
            base_risk_pct = float(rp.get("base_risk_pct", self.s.base_risk_pct))
            ml_thr = float(rp.get("ml_threshold", self.s.ml_confidence_threshold))
            spread_max = float(rp.get("spread_max_pips", self.s.spread_max_pips))
            self.s.ml_confidence_threshold = ml_thr
            self.s.spread_max_pips = spread_max

            ai = await self.mt5c.account_info()
            risk_state = self.risk_mgr.compute_state(ai.equity, self._daily_start_equity, False, "")

            # Global filters
            fd = apply_global_filters(
                self.s,
                sym,
                now=datetime.now(tz=UTC),
                spread_pips=spread,
                regime=regime,
                news_blocked=blocked,
                news_reason=news_reason,
                reuters_sentiment=self._reuters_score,
                twitter_sentiment=self._twitter_scores.get(sym, 0.0),
                twitter_block_until_ms=self._twitter_block_until_ms.get(sym, 0),
                risk_state=risk_state,
                open_positions_total=open_total,
                open_positions_symbol=len(positions_by_symbol.get(sym, [])),
                ollama_online=ollama_online,
            )
            if not fd.allowed:
                TRADES_SKIPPED.labels(symbol=sym, reason=fd.reason).inc()
                await self.db.insert_layer_decision(ticket=None, symbol=sym, time_ms=utc_now_ms(), layer=1, passed=False, data={"reason": fd.reason})
                continue

            # S/R levels + SMC + pattern (Layer 4)
            si = await self.mt5c.symbol_info(sym)
            pip = float(si.point) * (10 if int(si.digits) in (3, 5) else 1)
            lv = compute_levels(m1, pip_size=pip)
            if lv.closest_dist_pips <= 2.0:
                TRADES_SKIPPED.labels(symbol=sym, reason="near_sr").inc()
                continue

            smc = compute_smc(m1)
            cand = generate_candidate(self.s, sym, m1, m5, smc)
            if not cand:
                TRADES_SKIPPED.labels(symbol=sym, reason="no_candidate").inc()
                continue

            # Build ML features (Layer 6)
            dist_session = float(lv.closest_dist_pips)  # conservative proxy
            feat = build_features(
                self.s,
                m1,
                m5,
                spread_pips=float(spread),
                dist_sr_pips=float(lv.closest_dist_pips),
                dist_session_hilo_pips=float(dist_session),
                bos_flag=1 if smc.bos != 0 else 0,
                fvg_flag=1 if (smc.fvg and not smc.fvg.mitigated) else 0,
                sweep_flag=1 if smc.sweep != 0 else 0,
                ob_flag=1 if smc.ob else 0,
                regime_code=int(regime.code),
                news_block=int(blocked),
                twitter_sentiment=float(self._twitter_scores.get(sym, 0.0)),
                candle_pattern_score=int(pattern_score(m1)),
            )
            inf = self.model_inf.score(sym, feat)
            await self.db.insert_layer_decision(ticket=None, symbol=sym, time_ms=utc_now_ms(), layer=6, passed=inf.passed, data={"proba": inf.proba, "threshold": inf.threshold})
            if not inf.passed:
                TRADES_SKIPPED.labels(symbol=sym, reason="ml_reject").inc()
                continue

            # Ollama gate (Layer 7)
            context = {
                "pair": sym,
                "direction": cand.direction,
                "last_10_m1": m1.tail(10).to_dict(orient="records"),
                "m5_trend_filter": cand.direction,
                "sr_levels": {"support": lv.support[-10:], "resistance": lv.resistance[-10:], "closest_dist_pips": lv.closest_dist_pips},
                "smc": {"bos": smc.bos, "sweep": smc.sweep, "ob": asdict(smc.ob) if smc.ob else None, "fvg": asdict(smc.fvg) if smc.fvg else None},
                "regime": asdict(regime),
                "news_blocked": blocked,
                "news_reason": news_reason,
                "reuters_sentiment": self._reuters_score,
                "twitter_sentiment": self._twitter_scores.get(sym, 0.0),
                "ml_confidence": inf.proba,
                "session_time_utc": datetime.now(tz=UTC).isoformat(),
                "daily_pnl_usd": risk_state.daily_pnl,
            }
            od = await self.ollama.trade_gate(context)
            if od is None:
                await self.telegram.warn("🔌 Ollama unreachable or timeout; proceeding with size reduced")
            else:
                await self.db.insert_ollama_decision(
                    ticket=None,
                    symbol=sym,
                    time_ms=utc_now_ms(),
                    approved=od.approved,
                    confidence=od.confidence,
                    reason=od.reason,
                    model=od.model,
                    context=context,
                    response=od.raw_json,
                )
                if not od.approved or od.confidence < self.s.ollama_min_confidence:
                    TRADES_SKIPPED.labels(symbol=sym, reason="ollama_reject").inc()
                    await self.telegram.send(f"⛔ Trade skipped by Ollama ({sym}) — {od.reason}")
                    continue

            # SL/TP (ATR-adjusted)
            atr = float(feat["atr14"].iloc[0])
            atr_pips = atr / pip
            stop_pips = max(self.s.sl_pips_min, min(self.s.sl_pips_max, atr_pips))
            tp_pips = self.s.tp_pips

            tick = await broker.tick(sym)
            entry_price = float(tick.ask) if cand.direction == "long" else float(tick.bid)
            if cand.direction == "long":
                sl_price = entry_price - stop_pips * pip
                tp_price = entry_price + tp_pips * pip
            else:
                sl_price = entry_price + stop_pips * pip
                tp_price = entry_price - tp_pips * pip

            pv = await broker.pip_value_per_lot_usd(sym)
            size = compute_lot_size(
                self.s,
                equity_usd=float(ai.equity),
                risk_pct=float(base_risk_pct),
                stop_pips=float(stop_pips),
                pip_value_per_lot_usd=float(pv),
                size_mult=float(fd.size_mult),
            )
            if size.lots < 0.01:
                TRADES_SKIPPED.labels(symbol=sym, reason="size_too_small").inc()
                continue

            magic = 20260224
            spec = OrderSpec(symbol=sym, direction=cand.direction, lots=size.lots, sl_price=sl_price, tp_price=tp_price, comment="ollama_scalper", magic=magic)
            ticket = await om.open_market(spec)
            if not ticket:
                TRADES_SKIPPED.labels(symbol=sym, reason="order_failed").inc()
                await self.telegram.error(f"❌ Order failed ({sym})")
                continue

            TRADES_OPENED.labels(symbol=sym).inc()
            await self.db.insert_trade_open(
                ticket=ticket,
                symbol=sym,
                direction=cand.direction,
                lots=size.lots,
                entry_price=entry_price,
                sl=sl_price,
                tp=tp_price,
                opened_ms=utc_now_ms(),
                meta={"ml_proba": inf.proba, "regime": regime.regime, "reuters_sentiment": self._reuters_score, "twitter_sentiment": self._twitter_scores.get(sym, 0.0), "ollama": od.raw_json if od else None},
            )
            reason = od.reason if od else "ollama_offline"
            await self.telegram.send(f"🟢 Trade opened {sym} {cand.direction} lots={size.lots:.2f} SL={sl_price:.5f} TP={tp_price:.5f} — {reason}")

        LOOP_LATENCY.observe(max(0.0, asyncio.get_running_loop().time() - start_t))

    async def run(self) -> None:
        """Runs the main loop forever."""
        while True:
            await self.loop_once()
            await asyncio.sleep(2.0)


async def _run_app() -> None:
    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    app = ScalperApp(s)
    await app.start()
    try:
        await app.run()
    finally:
        await app.stop()


if __name__ == "__main__":
    wd = Watchdog(restart_delay_seconds=30)
    asyncio.run(wd.run_forever(_run_app))
