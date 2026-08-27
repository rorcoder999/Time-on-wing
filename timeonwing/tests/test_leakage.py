"""Leakage tests. These are the tests that matter most in this project.

Window-level shuffling and all-data scaling are the two failure modes that
silently improve every number in the results table, so they are checked
structurally rather than by eye.
"""

from __future__ import annotations

import numpy as np
import pytest

from timeonwing.data import windows as W
from timeonwing.data.preprocess import Preprocessor, add_train_rul, prepare_subset
from timeonwing.data.windows import LeakageError

from .conftest import needs_raw_data


# ---------------------------------------------------------------------------
# Splits group on the engine
# ---------------------------------------------------------------------------
def test_grouped_train_val_split_shares_no_unit():
    units = np.arange(1, 51)
    train_units, val_units = W.grouped_train_val_split(units, val_fraction=0.2, seed=3)
    assert len(val_units) == 10
    assert set(train_units).isdisjoint(val_units)
    assert set(train_units) | set(val_units) == set(units)


def test_grouped_kfold_covers_every_unit_exactly_once_in_validation():
    units = np.arange(1, 26)
    seen: list[int] = []
    for train_units, val_units in W.grouped_kfold(units, n_splits=5):
        assert set(train_units).isdisjoint(val_units)
        seen.extend(val_units.tolist())
    assert sorted(seen) == units.tolist()


def test_assert_no_unit_overlap_raises_on_shared_unit():
    with pytest.raises(LeakageError):
        W.assert_no_unit_overlap([1, 2, 3], [3, 4])


def test_window_split_by_unit_never_shares_an_engine(synthetic_frame):
    pre = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)
    frame = add_train_rul(pre.transform(synthetic_frame))
    policy = W.WindowPolicy(20, 20, "none", 20)
    windows = W.make_windows(frame, pre.kept_sensors, policy, target_column="rul_label")
    train_units, val_units = W.grouped_train_val_split(windows.units, 0.34, seed=1)
    train_w = windows.for_units(train_units)
    val_w = windows.for_units(val_units)
    assert set(np.unique(train_w.units)).isdisjoint(np.unique(val_w.units))
    assert len(train_w) + len(val_w) == len(windows)


# ---------------------------------------------------------------------------
# Scalers see train only
# ---------------------------------------------------------------------------
def test_scaler_statistics_differ_from_an_all_data_fit(synthetic_frame):
    units = sorted(synthetic_frame["unit"].unique())
    train = synthetic_frame[synthetic_frame["unit"].isin(units[:4])]
    held_out = synthetic_frame[synthetic_frame["unit"].isin(units[4:])]

    train_only = Preprocessor().fit(train, expected_n_conditions=2)
    all_data = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)

    assert train_only.n_fit_rows_ == len(train)
    assert train_only.n_fit_rows_ < all_data.n_fit_rows_
    shared = [c for c in train_only.kept_sensors if c in all_data.kept_sensors]
    assert shared, "expected some sensors to survive both fits"
    diff = (train_only.means_[shared].to_numpy() - all_data.means_[shared].to_numpy())
    assert np.abs(diff).max() > 0, "train-only statistics are identical to an all-data fit"

    # Applying train statistics to unseen units must not re-centre them.
    transformed = train_only.transform(held_out)
    assert abs(float(transformed[list(shared)].to_numpy().mean())) > 1e-6


@needs_raw_data
def test_prepared_subset_scaler_is_fit_on_train_only(fd001):
    prepared = prepare_subset(fd001)
    kept = list(prepared.feature_columns)
    train_scaled = prepared.train[kept].to_numpy()
    test_scaled = prepared.test[kept].to_numpy()
    # Train is centred by construction; test is not, because its statistics were
    # never used. If test were also exactly centred, something fit on it.
    assert abs(train_scaled.mean()) < 1e-4
    assert abs(test_scaled.mean()) > 1e-4


# ---------------------------------------------------------------------------
# Window length respects the shortest test unit
# ---------------------------------------------------------------------------
@needs_raw_data
@pytest.mark.parametrize("requested", [30, 50, 100])
def test_window_length_never_exceeds_shortest_test_sequence(fd004, requested):
    policy = W.resolve_window_length(requested, fd004.meta, padding="none")
    assert policy.length <= fd004.meta.min_test_length
    assert policy.length == min(requested, fd004.meta.min_test_length)


@needs_raw_data
def test_no_test_unit_is_dropped_by_windowing(fd004):
    prepared = prepare_subset(fd004)
    policy = W.resolve_window_length(30, fd004.meta, padding="none")
    windows = W.make_windows(
        prepared.test, prepared.feature_columns, policy, rul_column="rul", last_only=True
    )
    assert len(np.unique(windows.units)) == fd004.meta.n_test_units
    assert len(windows) == fd004.meta.n_test_units


@needs_raw_data
def test_padding_is_explicit_and_counted(fd004):
    lengths = fd004.test.groupby("unit")["cycle"].max()
    policy = W.resolve_window_length(30, fd004.meta, padding="edge", test_lengths=lengths)
    assert policy.length == 30
    assert policy.n_test_units_padded == int((lengths < 30).sum()) > 0
    assert "left-padded" in policy.note


def test_unpadded_window_longer_than_a_sequence_raises(synthetic_frame):
    pre = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)
    frame = pre.transform(synthetic_frame)
    policy = W.WindowPolicy(500, 500, "none", 500)
    with pytest.raises(ValueError, match="shorter than window|cannot fill window"):
        W.make_windows(frame, pre.kept_sensors, policy)
