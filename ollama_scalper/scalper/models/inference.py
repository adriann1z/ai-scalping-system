"""Model inference utilities.

Loads per-symbol LightGBM models and produces confidence scores.

Run as script to load model and score dummy features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from config import Settings

log = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Inference result."""
    symbol: str
    proba: float
    threshold: float
    passed: bool


class ModelInference:
    """Loads and serves models for live inference."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._models: dict[str, Any] = {}

    def load(self) -> None:
        """Loads all available models from disk."""
        mapping = {
            "EURUSD": self._s.eurusd_model_path,
            "GBPUSD": self._s.gbpusd_model_path,
        }
        for sym, p in mapping.items():
            path = Path(p).expanduser().resolve()
            if path.exists():
                self._models[sym] = joblib.load(path)
                log.info("model_loaded", extra={"event": "model_loaded", "symbol": sym, "path": str(path)})

    def score(self, symbol: str, X: pd.DataFrame) -> InferenceResult:
        """Returns predicted probability and pass/fail."""
        sym = symbol.upper()
        model = self._models.get(sym)
        if model is None:
            return InferenceResult(symbol=sym, proba=0.0, threshold=self._s.ml_confidence_threshold, passed=False)
        proba = float(model.predict_proba(X)[:, 1][0])
        passed = proba >= float(self._s.ml_confidence_threshold)
        return InferenceResult(symbol=sym, proba=proba, threshold=float(self._s.ml_confidence_threshold), passed=passed)


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    import pandas as pd

    s = Settings()
    setup_logging(s)
    ensure_dirs(s)
    mi = ModelInference(s)
    mi.load()
    dummy = pd.DataFrame([{"ema8": 0.0, "ema21": 0.0, "ema55": 0.0,
                           "ema8_slope": 0.0, "ema21_slope": 0.0, "ema55_slope": 0.0,
                           "ema21_m5": 0.0, "ema21_slope_m5": 0.0, "rsi14": 50.0, "rsi14_m5": 50.0, "atr14": 0.0001,
                           "macd": 0.0, "macd_hist": 0.0, "macd_m5": 0.0, "macd_hist_m5": 0.0,
                           "bb_upper": 0.0, "bb_lower": 0.0, "bb_width": 0.0, "bb_pct_b": 0.5,
                           "body_ratio": 0.2, "upper_wick_ratio": 0.2, "lower_wick_ratio": 0.2,
                           "mom_1": 0.0, "mom_3": 0.0, "mom_5": 0.0,
                           "roll_vol_10": 0.0, "roll_vol_20": 0.0,
                           "hour_sin": 0.0, "hour_cos": 1.0, "day_sin": 0.0, "day_cos": 1.0,
                           "spread_pips": 1.0, "dist_sr_pips": 10.0, "dist_session_hilo_pips": 10.0,
                           "bos_flag": 0, "fvg_flag": 0, "sweep_flag": 0, "ob_flag": 0,
                           "regime_code": 2, "news_block": 0, "twitter_sentiment": 0.0, "candle_pattern_score": 0}])
    res = mi.score("EURUSD", dummy)
    log.info("inference", extra={"event": "inference", "symbol": res.symbol, "proba": res.proba})
