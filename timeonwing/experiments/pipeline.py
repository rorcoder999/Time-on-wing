"""Turning a config into windowed, condition-normalised, unit-grouped data.

One place builds the data a model sees, so every model on the results table saw
exactly the same thing and the comparison means something.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.loader import CmapssSubset, load_subset
from ..data.preprocess import PreparedSubset, prepare_subset
from ..data.windows import (
    WindowPolicy,
    WindowSet,
    grouped_train_val_split,
    make_windows,
    resolve_window_length,
)
from ..features.health_index import HEALTH_INDEX_COL, HealthIndex

log = logging.getLogger(__name__)


@dataclass
class WindowConfig:
    length: int = 30
    padding: str = "none"
    stride: int = 1


@dataclass
class SubsetBundle:
    """Everything downstream needs for one subset, built once."""

    name: str
    raw: CmapssSubset
    prepared: PreparedSubset
    health_index: HealthIndex | None
    policy: WindowPolicy
    feature_columns: tuple[str, ...]
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    train_windows: WindowSet
    test_windows: WindowSet  # one window per engine, at its truncation point
    _test_all: WindowSet | None = field(default=None, repr=False)

    @property
    def train_units(self) -> np.ndarray:
        return np.unique(self.train_windows.units)

    @property
    def test_units(self) -> np.ndarray:
        return np.unique(self.test_windows.units)

    def test_windows_all_cycles(self) -> WindowSet:
        """Every window of every test engine -- for prediction trajectories."""
        if self._test_all is None:
            self._test_all = make_windows(
                self.test_frame,
                self.feature_columns,
                self.policy,
                target_column="rul_label",
                rul_column="rul",
            )
        return self._test_all

    def internal_split(self, val_fraction: float, seed: int) -> tuple[WindowSet, WindowSet]:
        """A unit-grouped holdout inside the training fleet, for early stopping."""
        fit_units, val_units = grouped_train_val_split(self.train_units, val_fraction, seed)
        return self.train_windows.for_units(fit_units), self.train_windows.for_units(val_units)

    def preprocessing_report(self) -> dict:
        pre = self.prepared.preprocessor
        assert pre.condition_model is not None
        return {
            "subset": self.name,
            "n_train_units": self.raw.meta.n_train_units,
            "n_test_units": self.raw.meta.n_test_units,
            "n_conditions_documented": self.raw.meta.n_conditions,
            "n_conditions_recovered": pre.condition_model.n_conditions,
            "condition_separation_ratio": pre.condition_model.separation_ratio,
            "fault_modes": list(self.raw.meta.fault_modes),
            "rul_cap": self.prepared.rul_cap,
            "sensors_kept": list(pre.kept_sensors),
            "sensors_dropped": [
                {"sensor": v.sensor, "reason": v.reason}
                for v in pre.verdicts
                if not v.kept
            ],
            "feature_columns": list(self.feature_columns),
            "window": self.policy.as_dict(),
            "n_train_windows": len(self.train_windows),
            "n_test_windows": len(self.test_windows),
            "health_index_monotonicity": (
                self.health_index.train_monotonicity_ if self.health_index else None
            ),
        }


def build_bundle(
    subset_name: str,
    raw_root: str | Path = "data/raw",
    rul_cap: int = 125,
    window: WindowConfig | None = None,
    use_health_index: bool = True,
    seed: int = 0,
) -> SubsetBundle:
    """Load, preprocess, fuse and window one subset."""
    window = window or WindowConfig()
    raw = load_subset(subset_name, raw_root)
    prepared = prepare_subset(raw, rul_cap=rul_cap, random_state=seed)

    train_frame, test_frame = prepared.train, prepared.test
    feature_columns = tuple(prepared.feature_columns)
    health_index: HealthIndex | None = None
    if use_health_index:
        health_index = HealthIndex(feature_columns, rul_cap=rul_cap).fit(train_frame)
        train_frame = health_index.attach(train_frame)
        test_frame = health_index.attach(test_frame)
        feature_columns = feature_columns + (HEALTH_INDEX_COL,)

    policy = resolve_window_length(
        window.length,
        raw.meta,
        padding=window.padding,  # type: ignore[arg-type]
        test_lengths=test_frame.groupby("unit")["cycle"].max(),
    )
    log.info("%s window: %s", subset_name, policy.note)

    train_windows = make_windows(
        train_frame, feature_columns, policy,
        target_column="rul_label", rul_column="rul", stride=window.stride,
    )
    test_windows = make_windows(
        test_frame, feature_columns, policy,
        target_column="rul_label", rul_column="rul", last_only=True,
    )
    return SubsetBundle(
        name=subset_name,
        raw=raw,
        prepared=prepared,
        health_index=health_index,
        policy=policy,
        feature_columns=feature_columns,
        train_frame=train_frame,
        test_frame=test_frame,
        train_windows=train_windows,
        test_windows=test_windows,
    )
