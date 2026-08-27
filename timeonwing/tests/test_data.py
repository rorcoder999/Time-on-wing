"""Loader, condition clustering and target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from timeonwing.data.conditions import (
    ConditionClusteringError,
    fit_conditions,
    infer_n_conditions,
)
from timeonwing.data.loader import (
    RAW_COLUMNS,
    SENSOR_COLUMNS,
    SUBSETS,
    DataValidationError,
    load_subset,
    sensor_reference_table,
)
from timeonwing.data.preprocess import (
    Preprocessor,
    add_test_rul,
    add_train_rul,
    piecewise_linear_rul,
    prepare_subset,
)

from .conftest import RAW_ROOT, needs_raw_data


def test_sensor_names_are_physical_and_unique():
    table = sensor_reference_table()
    assert len(table) == 24  # 3 settings + 21 sensors
    assert table["name"].is_unique
    assert table["raw_column"].tolist() == list(range(3, 27))
    # No sensor_1..21 style names anywhere.
    assert not any(name.startswith("sensor_") for name in table["name"])
    assert "T24_LPC_outlet_temp" in SENSOR_COLUMNS
    assert "Nc_core_speed" in SENSOR_COLUMNS


def test_raw_column_layout_matches_the_file_format():
    assert len(RAW_COLUMNS) == 26
    assert RAW_COLUMNS[:2] == ("unit", "cycle")


@needs_raw_data
@pytest.mark.parametrize("name", SUBSETS)
def test_every_subset_loads_and_validates(name):
    subset = load_subset(name, RAW_ROOT)
    meta = subset.meta
    assert meta.n_train_units > 0 and meta.n_test_units > 0
    assert len(subset.test_rul) == meta.n_test_units
    assert not subset.train.isna().any().any()
    assert not subset.test.isna().any().any()
    # Documented counts, allowing for the FD004 readme transposition.
    assert {meta.n_train_units, meta.n_test_units} == {
        meta.declared_train_units,
        meta.declared_test_units,
    }


@needs_raw_data
def test_unknown_subset_rejected():
    with pytest.raises(KeyError):
        load_subset("FD005", RAW_ROOT)


def test_non_contiguous_cycles_are_rejected(tmp_path, synthetic_frame):
    broken = synthetic_frame.copy()
    broken.loc[5, "cycle"] = 99
    path = tmp_path / "train_FD001.txt"
    broken.to_csv(path, sep=" ", header=False, index=False)
    (tmp_path / "test_FD001.txt").write_text(path.read_text())
    (tmp_path / "RUL_FD001.txt").write_text("\n".join("10" for _ in range(6)))
    with pytest.raises(DataValidationError):
        load_subset("FD001", tmp_path)


@needs_raw_data
@pytest.mark.parametrize(
    "name,expected", [("FD001", 1), ("FD002", 6), ("FD003", 1), ("FD004", 6)]
)
def test_operating_conditions_recovered(name, expected):
    subset = load_subset(name, RAW_ROOT)
    assert infer_n_conditions(subset.train) == expected
    model = fit_conditions(subset.train, expected_n_conditions=expected)
    assert model.n_conditions == expected
    if expected > 1:
        # Six tight, widely separated clusters -- not a marginal partition.
        assert model.separation_ratio > 50
    labels = model.assign(subset.test)
    assert set(labels.unique()) <= set(range(expected))


@needs_raw_data
def test_condition_count_mismatch_is_an_error(fd002):
    with pytest.raises(ConditionClusteringError):
        fit_conditions(fd002.train, expected_n_conditions=1)


@pytest.fixture(scope="session")
def fd002():
    return load_subset("FD002", RAW_ROOT)


def test_piecewise_linear_target_caps_early_life():
    values = np.array([0, 50, 125, 200, 300])
    capped = piecewise_linear_rul(values, cap=125)
    assert capped.tolist() == [0, 50, 125, 125, 125]
    with pytest.raises(ValueError):
        piecewise_linear_rul(values, cap=0)


def test_train_rul_counts_down_to_zero_at_failure(synthetic_frame):
    frame = add_train_rul(synthetic_frame, cap=125)
    for _, block in frame.groupby("unit"):
        assert block["rul"].min() == 0
        assert block["rul"].max() == block["cycle"].max() - 1
        assert block["rul"].is_monotonic_decreasing


def test_test_rul_adds_the_published_end_of_file_truth():
    frame = pd.DataFrame({"unit": [1, 1, 1], "cycle": [1, 2, 3]})
    truth = pd.Series([10], index=pd.Index([1], name="unit"))
    out = add_test_rul(frame, truth, cap=125)
    assert out["rul"].tolist() == [12, 11, 10]


def test_uninformative_sensors_are_dropped_by_measurement(synthetic_frame):
    pre = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)
    report = pre.feature_report()
    constant = SENSOR_COLUMNS[0]
    assert constant in pre.dropped_sensors
    reason = report.loc[report["sensor"] == constant, "reason"].iloc[0]
    assert "constant" in reason
    assert all(r for r in report.loc[report["kept"], "reason"])


@needs_raw_data
def test_dropped_sensor_sets_differ_between_subsets(fd001, fd004):
    a = prepare_subset(fd001).preprocessor.dropped_sensors
    b = prepare_subset(fd004).preprocessor.dropped_sensors
    # Measured per subset, so FD004's six conditions keep sensors FD001 drops.
    assert set(a) != set(b)
    assert set(b) < set(a)


@needs_raw_data
@pytest.mark.parametrize(
    "name,expected_kept", [("FD001", 14), ("FD002", 14), ("FD003", 15), ("FD004", 16)]
)
def test_measured_sensor_retention_per_subset(name, expected_kept):
    """Pins the counts quoted in the README. They are measured, not chosen: the
    six-condition subsets keep channels that carry no within-condition variation
    at sea level, which is exactly why a shared drop-list is wrong."""
    subset = load_subset(name, RAW_ROOT)
    prepared = prepare_subset(subset)
    assert len(prepared.feature_columns) == expected_kept
    assert len(prepared.preprocessor.dropped_sensors) == 21 - expected_kept


@needs_raw_data
def test_condition_wise_scaling_beats_global_scaling_on_fd004(fd004):
    """Within-condition standardisation should leave a much larger share of the
    sensor variance to degradation than a global standardiser does."""
    prepared = prepare_subset(fd004)
    kept = list(prepared.feature_columns)
    raw = fd004.train.loc[:, kept].to_numpy(dtype=float)
    global_scaled = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    condition_scaled = prepared.train.loc[:, kept].to_numpy(dtype=float)

    rul = add_train_rul(fd004.train)["rul"].clip(upper=125).to_numpy(dtype=float)

    def mean_abs_corr(matrix: np.ndarray) -> float:
        centred = matrix - matrix.mean(axis=0)
        target = rul - rul.mean()
        denom = np.sqrt((centred**2).sum(axis=0) * (target**2).sum())
        return float(np.abs((centred * target[:, None]).sum(axis=0) / denom).mean())

    assert mean_abs_corr(condition_scaled) > 2 * mean_abs_corr(global_scaled)
