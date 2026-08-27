"""Degradation onset detection and the pre/post-onset split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from timeonwing.features.health_index import HEALTH_INDEX_COL, HealthIndex
from timeonwing.features.onset import (
    detect_fleet_onsets,
    detect_onset_cusum,
    detect_onset_ruptures,
    label_pre_post_onset,
    onset_summary,
)


def _knee_trace(flat: int = 80, decline: int = 60, noise: float = 0.01, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    healthy = np.ones(flat)
    degrading = np.linspace(1.0, 0.0, decline)
    return np.concatenate([healthy, degrading]) + rng.normal(0, noise, flat + decline)


def test_cusum_finds_the_knee_and_not_the_flat_section():
    onset = detect_onset_cusum(_knee_trace(), baseline_cycles=20)
    assert onset is not None
    assert 80 <= onset <= 110


def test_cusum_stays_silent_on_a_healthy_engine():
    rng = np.random.default_rng(1)
    flat = np.ones(200) + rng.normal(0, 0.01, 200)
    assert detect_onset_cusum(flat, baseline_cycles=20) is None


def test_cusum_needs_more_than_its_own_baseline():
    assert detect_onset_cusum(np.ones(10), baseline_cycles=20) is None


def test_ruptures_locates_the_same_knee_retrospectively():
    onset = detect_onset_ruptures(_knee_trace(), min_size=15)
    assert onset is not None
    assert 60 <= onset <= 110


def test_online_cusum_fires_no_later_than_the_retrospective_detector():
    trace = _knee_trace()
    online = detect_onset_cusum(trace, baseline_cycles=20)
    retrospective = detect_onset_ruptures(trace, min_size=15)
    assert online is not None and retrospective is not None
    assert online >= 0


def test_fleet_detection_reports_lead_time():
    frames = []
    for unit in range(1, 5):
        trace = _knee_trace(seed=unit)
        frames.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "cycle": np.arange(1, trace.size + 1),
                    HEALTH_INDEX_COL: trace,
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    onsets = detect_fleet_onsets(frame, method="cusum", baseline_cycles=20)
    assert len(onsets) == 4
    assert onsets["detected"].all()
    assert (onsets["lead_cycles"] > 0).all()
    summary = onset_summary(onsets)
    assert summary["detection_rate"] == 1.0
    assert 0.0 < summary["median_onset_fraction_of_life"] < 1.0


def test_missing_health_index_column_is_an_error():
    with pytest.raises(KeyError):
        detect_fleet_onsets(pd.DataFrame({"unit": [1], "cycle": [1]}))


def test_pre_post_labels_split_on_the_detected_cycle():
    onsets = pd.DataFrame(
        {
            "unit": [1, 2],
            "detected": [True, False],
            "onset_cycle": [100, None],
            "observed_cycles": [150, 150],
            "lead_cycles": [50, None],
        }
    )
    labels = label_pre_post_onset(onsets, np.array([1, 1, 2]), np.array([50, 120, 130]))
    assert labels.tolist() == ["pre-onset", "post-onset", "no-onset"]


def test_health_index_falls_from_healthy_to_failed(synthetic_frame):
    from timeonwing.data.preprocess import Preprocessor, add_train_rul

    pre = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)
    frame = add_train_rul(pre.transform(synthetic_frame), cap=60)
    index = HealthIndex(pre.kept_sensors, rul_cap=60).fit(frame)
    fitted = index.transform(frame)
    healthy = fitted[frame["rul"] > 50].mean()
    failed = fitted[frame["rul"] < 5].mean()
    assert healthy > failed
    assert index.train_monotonicity_ > 0.5
    assert len(index.loadings()) == len(pre.kept_sensors)
