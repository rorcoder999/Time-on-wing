"""Rung 2: gradient boosting on window aggregates.

This is the strongest non-deep model on C-MAPSS and it trains in seconds, which
makes it the right vehicle for the ablations (RUL cap sweep, feature groups) and
the right thing for the deep models to be measured against. It also carries the
cheapest useful uncertainty on offer: three quantile fits.
"""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.windows import WindowSet
from ..features.window_features import window_features
from .base import FitContext, RulModel, register

log = logging.getLogger(__name__)

DEFAULT_PARAMS: dict = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}


@register("lightgbm")
class LightGbmRul(RulModel):
    """LightGBM on rolling mean/std/min/max/last/slope/delta per sensor."""

    name = "lightgbm"
    supports_quantiles = True

    def __init__(
        self,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 50,
        params: dict | None = None,
    ) -> None:
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.booster_: lgb.Booster | None = None
        self.quantile_boosters_: dict[float, lgb.Booster] = {}
        self.feature_names_: list[str] = []
        self.rul_cap_: int = 125
        self.best_iteration_: int | None = None

    # -- fitting ------------------------------------------------------------
    def _dataset(self, windows: WindowSet) -> tuple[np.ndarray, list[str]]:
        return window_features(windows)

    def fit(self, ctx: FitContext) -> "LightGbmRul":
        if ctx.train.y is None:
            raise ValueError("lightgbm requires training targets")
        x, names = self._dataset(ctx.train)
        self.feature_names_ = names
        self.rul_cap_ = ctx.rul_cap
        params = {**self.params, "seed": ctx.seed, "num_threads": 0}

        train_set = lgb.Dataset(x, label=ctx.train.y, feature_name=names)
        callbacks = [lgb.log_evaluation(period=0)]
        valid_sets = []
        if ctx.val is not None and len(ctx.val) > 0:
            vx, _ = self._dataset(ctx.val)
            valid_sets = [lgb.Dataset(vx, label=ctx.val.y, feature_name=names, reference=train_set)]
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))
        self.booster_ = lgb.train(
            params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        self.best_iteration_ = self.booster_.best_iteration or self.num_boost_round
        return self

    def fit_quantiles(self, ctx: FitContext, quantiles: tuple[float, ...]) -> "LightGbmRul":
        """Fit one booster per quantile. Cheapest honest uncertainty available."""
        x, names = self._dataset(ctx.train)
        self.feature_names_ = names
        self.rul_cap_ = ctx.rul_cap
        rounds = self.best_iteration_ or self.num_boost_round
        for q in quantiles:
            params = {
                **self.params,
                "objective": "quantile",
                "alpha": float(q),
                "metric": "quantile",
                "seed": ctx.seed,
                "num_threads": 0,
            }
            self.quantile_boosters_[float(q)] = lgb.train(
                params,
                lgb.Dataset(x, label=ctx.train.y, feature_name=names),
                num_boost_round=rounds,
                callbacks=[lgb.log_evaluation(period=0)],
            )
        return self

    # -- prediction ---------------------------------------------------------
    def predict(self, windows: WindowSet) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("fit before predict")
        x, _ = self._dataset(windows)
        return self.clip(self.booster_.predict(x, num_iteration=self.best_iteration_), self.rul_cap_)

    def predict_quantiles(
        self, windows: WindowSet, quantiles: tuple[float, ...]
    ) -> dict[float, np.ndarray]:
        missing = [q for q in quantiles if float(q) not in self.quantile_boosters_]
        if missing:
            raise RuntimeError(f"quantile boosters not fitted for {missing}; call fit_quantiles")
        x, _ = self._dataset(windows)
        out = {
            float(q): self.clip(self.quantile_boosters_[float(q)].predict(x), self.rul_cap_)
            for q in quantiles
        }
        # Quantile boosters are fit independently and can cross; enforce order so
        # the interval is never inverted on the dashboard.
        levels = sorted(out)
        stacked = np.sort(np.vstack([out[q] for q in levels]), axis=0)
        return {q: stacked[i] for i, q in enumerate(levels)}

    def feature_importance(self) -> pd.Series | None:
        if self.booster_ is None:
            return None
        gains = self.booster_.feature_importance(importance_type="gain")
        return pd.Series(gains, index=self.feature_names_).sort_values(ascending=False)
