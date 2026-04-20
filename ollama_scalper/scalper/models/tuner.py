"""LightGBM + Optuna tuning.

Runs Optuna optimization within a time budget. Uses provided walk-forward
slices and evaluates via AUC on test sets.

Run as script for a dummy optimization.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Tuple

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import Settings

log = logging.getLogger(__name__)


def _make_dataset(X: pd.DataFrame, y: pd.Series) -> lgb.Dataset:
    return lgb.Dataset(X, label=y, free_raw_data=False)


async def tune_lightgbm(
    settings: Settings,
    X: pd.DataFrame,
    y: pd.Series,
    slices: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], Any]:
    """Tunes LightGBM hyperparameters with Optuna and returns best model.

    Args:
        settings: Settings.
        X: Feature dataframe.
        y: Labels series.
        slices: List of (train_idx, test_idx) arrays.

    Returns:
        (best_params, fitted_model)
    """
    budget_s = int(settings.optuna_budget_minutes * 60)
    start_t = time.time()

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 20, 100),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        }
        scores = []
        for tr_idx, te_idx in slices:
            Xtr, ytr = X.iloc[tr_idx], y.iloc[tr_idx]
            Xte, yte = X.iloc[te_idx], y.iloc[te_idx]
            clf = lgb.LGBMClassifier(**params)
            clf.fit(Xtr, ytr)
            proba = clf.predict_proba(Xte)[:, 1]
            if len(np.unique(yte)) < 2:
                score = 0.5
            else:
                score = roc_auc_score(yte, proba)
            scores.append(score)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize")
    for _ in range(int(settings.optuna_trials)):
        if time.time() - start_t > budget_s:
            break
        study.optimize(objective, n_trials=1, catch=(Exception,))

    best = study.best_params if study.best_params else {}
    best_params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        **best,
        "n_estimators": int(best.get("n_estimators", 300)),
        "max_depth": int(best.get("max_depth", 5)),
        "num_leaves": int(best.get("num_leaves", 50)),
        "min_child_samples": int(best.get("min_child_samples", 20)),
        "learning_rate": float(best.get("learning_rate", 0.05)),
        "subsample": float(best.get("subsample", 0.9)),
        "colsample_bytree": float(best.get("colsample_bytree", 0.9)),
        "reg_lambda": float(best.get("reg_lambda", 0.0)),
    }
    model = lgb.LGBMClassifier(**best_params)
    model.fit(X, y)
    return best_params, model


if __name__ == "__main__":
    from config import Settings, setup_logging, ensure_dirs
    import pandas as pd
    import numpy as np
    import asyncio

    async def _main() -> None:
        s = Settings()
        setup_logging(s)
        ensure_dirs(s)
        X = pd.DataFrame(np.random.randn(5000, 10), columns=[f"f{i}" for i in range(10)])
        y = pd.Series((np.random.rand(5000) > 0.7).astype(int))
        slices = [(np.arange(0, 4000), np.arange(4000, 5000))]
        params, model = await tune_lightgbm(s, X, y, slices)
        log.info("tuned", extra={"event": "tune", "params": str(params)[:200]})
    asyncio.run(_main())
