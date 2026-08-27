"""Rung 0 and rung 1: the baselines that keep the rest of the ladder honest.

These run in every benchmark and appear in every results table. On FD001 the
last-cycle ridge lands close enough to the sequence models that the gap is the
finding, not a footnote.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.windows import WindowSet
from ..features.window_features import last_cycle_features
from .base import FitContext, RulModel, register


@register("naive_mean")
class NaiveMeanRul(RulModel):
    """Rung 0. Predicts the mean training label, whatever the engine looks like.

    Its RMSE is the number every other model has to beat to have earned its
    existence, and on the high-RUL part of the test set it is hard to beat.
    """

    name = "naive_mean"

    def __init__(self) -> None:
        self.value_: float = 0.0
        self.rul_cap_: int = 125

    def fit(self, ctx: FitContext) -> "NaiveMeanRul":
        if ctx.train.y is None:
            raise ValueError("naive_mean requires training targets")
        self.value_ = float(np.mean(ctx.train.y))
        self.rul_cap_ = ctx.rul_cap
        return self

    def predict(self, windows: WindowSet) -> np.ndarray:
        return self.clip(np.full(len(windows), self.value_), self.rul_cap_)


@register("last_cycle_ridge")
class LastCycleRidge(RulModel):
    """Rung 1. Ridge on the final cycle's condition-normalised sensors.

    The engine's age is included as a feature: a planner always knows time on
    wing, so withholding it would make this a strawman rather than a baseline.
    Regularisation is chosen by internal CV over a fixed grid.
    """

    name = "last_cycle_ridge"

    def __init__(self, include_cycle: bool = True, alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)) -> None:
        self.include_cycle = include_cycle
        self.alphas = alphas
        self.pipeline_: Pipeline | None = None
        self.feature_names_: list[str] = []
        self.rul_cap_: int = 125

    def fit(self, ctx: FitContext) -> "LastCycleRidge":
        if ctx.train.y is None:
            raise ValueError("last_cycle_ridge requires training targets")
        x, names = last_cycle_features(ctx.train, include_cycle=self.include_cycle)
        self.feature_names_ = names
        self.rul_cap_ = ctx.rul_cap
        self.pipeline_ = Pipeline(
            [("scale", StandardScaler()), ("ridge", RidgeCV(alphas=self.alphas))]
        ).fit(x, ctx.train.y)
        return self

    def predict(self, windows: WindowSet) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("fit before predict")
        x, _ = last_cycle_features(windows, include_cycle=self.include_cycle)
        return self.clip(self.pipeline_.predict(x), self.rul_cap_)

    def feature_importance(self) -> pd.Series | None:
        if self.pipeline_ is None:
            return None
        ridge: Ridge = self.pipeline_.named_steps["ridge"]
        return pd.Series(np.abs(ridge.coef_), index=self.feature_names_).sort_values(ascending=False)
