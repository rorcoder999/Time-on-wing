"""Condition-wise scaling, measured feature selection, and the RUL target.

Three things happen here, and each of them is a place where public C-MAPSS code
routinely goes wrong:

1. **Scaling is per operating condition**, fit on train only. On FD002/FD004 a
   global standardiser divides by the *between-condition* spread, which is
   roughly an order of magnitude larger than the degradation drift, so the
   signal survives only as a small residual. Standardising within condition
   removes the regime and leaves the drift.
2. **Uninformative sensors are found by measurement**, per subset, never by a
   copied index list. What was dropped and why is recorded in
   ``Preprocessor.feature_report()``.
3. **The RUL target is piecewise linear.** Degradation is not observable early
   in life, so the label is capped: a linear label would train the model to
   predict something that is not in the inputs. The cap is a parameter with a
   sensitivity study behind it, not a constant.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .conditions import CONDITION_COL, ConditionModel, fit_conditions
from .loader import CYCLE_COL, SENSOR_COLUMNS, UNIT_COL, CmapssSubset

log = logging.getLogger(__name__)

RUL_COL = "rul"  # true remaining cycles
RUL_LABEL_COL = "rul_label"  # piecewise-linear training target
DEFAULT_RUL_CAP = 125


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
def piecewise_linear_rul(rul: np.ndarray | pd.Series, cap: int = DEFAULT_RUL_CAP):
    """Cap the RUL target at ``cap`` cycles.

    ``RUL_label = min(true_RUL, R_early)``. Below the cap the label is linear in
    time; above it the engine is treated as healthy, because nothing in the
    sensors distinguishes 200 remaining cycles from 300.
    """
    if cap <= 0:
        raise ValueError("rul cap must be positive")
    if isinstance(rul, pd.Series):
        return rul.clip(upper=cap)
    return np.minimum(np.asarray(rul), cap)


def add_train_rul(train: pd.DataFrame, cap: int = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Attach true and capped RUL to run-to-failure training rows."""
    out = train.copy()
    lifetimes = out.groupby(UNIT_COL)[CYCLE_COL].transform("max")
    out[RUL_COL] = (lifetimes - out[CYCLE_COL]).astype("int32")
    out[RUL_LABEL_COL] = piecewise_linear_rul(out[RUL_COL], cap).astype("float32")
    return out


def add_test_rul(test: pd.DataFrame, test_rul: pd.Series, cap: int = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Attach RUL to truncated test rows using the supplied end-of-file truth.

    The published ``RUL_FDxxx.txt`` gives the RUL *after the last observed
    cycle*, so the RUL at an earlier cycle is that value plus the cycles still
    to come in the file.
    """
    out = test.copy()
    last_cycle = out.groupby(UNIT_COL)[CYCLE_COL].transform("max")
    end_rul = out[UNIT_COL].map(test_rul).astype("int32")
    out[RUL_COL] = (end_rul + (last_cycle - out[CYCLE_COL])).astype("int32")
    out[RUL_LABEL_COL] = piecewise_linear_rul(out[RUL_COL], cap).astype("float32")
    return out


# ---------------------------------------------------------------------------
# Feature selection + scaling
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureVerdict:
    sensor: str
    kept: bool
    reason: str
    max_within_condition_std: float
    max_within_condition_cv: float
    max_distinct_values: int


@dataclass
class Preprocessor:
    """Condition-wise standardiser with measured feature selection.

    Fit on training rows only. ``transform`` is pure application: it never looks
    at the statistics of the frame it is given.
    """

    min_distinct_values: int = 5
    min_coefficient_of_variation: float = 1e-5
    random_state: int = 0

    condition_model: ConditionModel | None = field(default=None, init=False)
    kept_sensors: tuple[str, ...] = field(default=(), init=False)
    dropped_sensors: tuple[str, ...] = field(default=(), init=False)
    verdicts: tuple[FeatureVerdict, ...] = field(default=(), init=False)
    means_: pd.DataFrame | None = field(default=None, init=False, repr=False)
    stds_: pd.DataFrame | None = field(default=None, init=False, repr=False)
    n_fit_rows_: int = field(default=0, init=False)

    # -- fitting ------------------------------------------------------------
    def fit(self, train: pd.DataFrame, expected_n_conditions: int | None = None) -> "Preprocessor":
        self.condition_model = fit_conditions(train, expected_n_conditions, self.random_state)
        conditions = self.condition_model.assign(train)
        sensors = list(SENSOR_COLUMNS)

        grouped = train.loc[:, sensors].groupby(conditions.to_numpy())
        stds = grouped.std(ddof=0)
        means = grouped.mean()
        distinct = grouped.nunique()
        cv = (stds / means.abs().replace(0.0, np.nan)).fillna(0.0)

        verdicts: list[FeatureVerdict] = []
        for sensor in sensors:
            # Informative if *some* operating condition shows real variation:
            # enough distinct levels not to be a quantised constant, and a
            # relative spread above measurement noise.
            informative = (
                (distinct[sensor] >= self.min_distinct_values)
                & (cv[sensor] >= self.min_coefficient_of_variation)
                & (stds[sensor] > 0)
            )
            keep = bool(informative.any())
            if keep:
                reason = "varies within operating condition"
            elif float(stds[sensor].max()) == 0.0:
                reason = "constant within every operating condition"
            elif int(distinct[sensor].max()) < self.min_distinct_values:
                reason = (
                    f"quantised: at most {int(distinct[sensor].max())} distinct values "
                    f"within a condition (< {self.min_distinct_values})"
                )
            else:
                reason = (
                    f"relative spread {float(cv[sensor].max()):.1e} below "
                    f"{self.min_coefficient_of_variation:.0e}"
                )
            verdicts.append(
                FeatureVerdict(
                    sensor=sensor,
                    kept=keep,
                    reason=reason,
                    max_within_condition_std=float(stds[sensor].max()),
                    max_within_condition_cv=float(cv[sensor].max()),
                    max_distinct_values=int(distinct[sensor].max()),
                )
            )

        self.verdicts = tuple(verdicts)
        self.kept_sensors = tuple(v.sensor for v in verdicts if v.kept)
        self.dropped_sensors = tuple(v.sensor for v in verdicts if not v.kept)
        if not self.kept_sensors:
            raise ValueError("feature selection dropped every sensor")

        kept = list(self.kept_sensors)
        self.means_ = means.loc[:, kept]
        # A kept sensor can still be flat inside one particular condition; guard
        # the division rather than emitting infinities.
        safe_std = stds.loc[:, kept].replace(0.0, np.nan)
        self.stds_ = safe_std.fillna(1.0).clip(lower=1e-9)
        self.n_fit_rows_ = int(len(train))

        log.info(
            "kept %d/%d sensors, dropped %s",
            len(self.kept_sensors), len(sensors), list(self.dropped_sensors),
        )
        return self

    # -- application --------------------------------------------------------
    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Standardise kept sensors within their operating condition."""
        if self.condition_model is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("Preprocessor.transform called before fit")
        out = frame.copy()
        conditions = self.condition_model.assign(frame)
        out[CONDITION_COL] = conditions
        kept = list(self.kept_sensors)
        values = out.loc[:, kept].to_numpy(dtype="float64")
        idx = conditions.to_numpy()
        mu = self.means_.to_numpy()[idx]
        sd = self.stds_.to_numpy()[idx]
        scaled = ((values - mu) / sd).astype("float32")
        # Whole-column assignment: several raw sensors are integer-typed and
        # in-place .loc writes would refuse the float result.
        out[kept] = pd.DataFrame(scaled, index=out.index, columns=kept)
        dropped = [c for c in self.dropped_sensors if c in out.columns]
        return out.drop(columns=dropped)

    def fit_transform(self, train: pd.DataFrame, expected_n_conditions: int | None = None) -> pd.DataFrame:
        return self.fit(train, expected_n_conditions).transform(train)

    # -- reporting ----------------------------------------------------------
    def feature_report(self) -> pd.DataFrame:
        """Why each sensor was kept or dropped -- goes into the run artifacts."""
        return pd.DataFrame(
            [
                {
                    "sensor": v.sensor,
                    "kept": v.kept,
                    "reason": v.reason,
                    "max_within_condition_std": v.max_within_condition_std,
                    "max_within_condition_cv": v.max_within_condition_cv,
                    "max_distinct_values": v.max_distinct_values,
                }
                for v in self.verdicts
            ]
        )


@dataclass
class PreparedSubset:
    """A subset with the target attached and sensors condition-normalised."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series
    preprocessor: Preprocessor
    rul_cap: int
    feature_columns: tuple[str, ...]

    @property
    def n_conditions(self) -> int:
        assert self.preprocessor.condition_model is not None
        return self.preprocessor.condition_model.n_conditions


def prepare_subset(
    subset: CmapssSubset,
    rul_cap: int = DEFAULT_RUL_CAP,
    min_distinct_values: int = 5,
    random_state: int = 0,
) -> PreparedSubset:
    """Fit preprocessing on the training units and apply it to both splits."""
    pre = Preprocessor(min_distinct_values=min_distinct_values, random_state=random_state)
    pre.fit(subset.train, expected_n_conditions=subset.meta.n_conditions)

    train = add_train_rul(pre.transform(subset.train), rul_cap)
    test = add_test_rul(pre.transform(subset.test), subset.test_rul, rul_cap)
    return PreparedSubset(
        name=subset.name,
        train=train,
        test=test,
        test_rul=subset.test_rul,
        preprocessor=pre,
        rul_cap=rul_cap,
        feature_columns=pre.kept_sensors,
    )
