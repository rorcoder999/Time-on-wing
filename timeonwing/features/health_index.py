"""Sensor-fusion health index.

Fourteen condition-normalised traces are unreadable on a dashboard, and a
maintenance planner has no use for fourteen numbers. The health index collapses
them into one: ~1 while the engine is healthy, ~0 at failure.

It is fit as a linear map from sensors to *fraction of the observable
degradation window remaining*, ``clip(RUL / R_early, 0, 1)``, on training units
only. Deliberately linear: the index has to be monotone-ish and interpretable
enough that a planner can look at the trace and see the knee, which a flexible
model would trade away for fit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ..data.loader import CYCLE_COL, UNIT_COL
from ..data.preprocess import RUL_COL

log = logging.getLogger(__name__)

HEALTH_INDEX_COL = "health_index"


@dataclass
class HealthIndex:
    """Linear sensor fusion into a single degradation trace."""

    feature_columns: tuple[str, ...]
    rul_cap: int = 125
    smoothing_window: int = 9
    alpha: float = 1.0

    model_: Ridge | None = field(default=None, init=False, repr=False)
    train_monotonicity_: float = field(default=0.0, init=False)

    def fit(self, train: pd.DataFrame) -> "HealthIndex":
        if RUL_COL not in train:
            raise ValueError(f"{RUL_COL} column required to fit the health index")
        x = train.loc[:, list(self.feature_columns)].to_numpy(dtype="float64")
        target = np.clip(train[RUL_COL].to_numpy(dtype="float64") / self.rul_cap, 0.0, 1.0)
        self.model_ = Ridge(alpha=self.alpha).fit(x, target)

        # How often the smoothed index actually decreases with age on training
        # units -- reported rather than enforced, so a poor fusion is visible.
        fitted = self.transform(train)
        deltas = fitted.groupby(train[UNIT_COL]).diff().dropna()
        self.train_monotonicity_ = float((deltas <= 0).mean())
        log.info(
            "health index fit on %d rows; %.1f%% of steps are non-increasing",
            len(train), 100 * self.train_monotonicity_,
        )
        return self

    def transform(self, frame: pd.DataFrame) -> pd.Series:
        """Health index per row, smoothed within each engine."""
        if self.model_ is None:
            raise RuntimeError("HealthIndex.transform called before fit")
        x = frame.loc[:, list(self.feature_columns)].to_numpy(dtype="float64")
        raw = pd.Series(self.model_.predict(x), index=frame.index, name=HEALTH_INDEX_COL)
        if self.smoothing_window > 1:
            raw = (
                raw.groupby(frame[UNIT_COL])
                .transform(lambda s: s.rolling(self.smoothing_window, min_periods=1).median())
            )
        return raw.rename(HEALTH_INDEX_COL).astype("float32")

    def attach(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        out[HEALTH_INDEX_COL] = self.transform(frame)
        return out

    def loadings(self) -> pd.Series:
        """Per-sensor weight, for the dashboard's model view."""
        if self.model_ is None:
            raise RuntimeError("HealthIndex.loadings called before fit")
        return pd.Series(self.model_.coef_, index=list(self.feature_columns)).sort_values()


def attach_health_index(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: tuple[str, ...],
    rul_cap: int = 125,
    smoothing_window: int = 9,
) -> tuple[pd.DataFrame, pd.DataFrame, HealthIndex]:
    """Fit on train, attach to both. Fitting on the combined frame would leak."""
    index = HealthIndex(feature_columns, rul_cap=rul_cap, smoothing_window=smoothing_window)
    index.fit(train)
    return index.attach(train), index.attach(test), index
