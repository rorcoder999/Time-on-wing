"""The NASA score is the metric the project is judged on -- pin it down exactly."""

from __future__ import annotations

import math

import numpy as np
import pytest

from timeonwing.evaluation import metrics as M


def test_nasa_score_hand_computed_values():
    # d = predicted - true. Hand values from Saxena & Goebel (2008).
    assert M.nasa_score([100.0], [90.0]) == pytest.approx(math.exp(10 / 13) - 1)
    assert M.nasa_score([100.0], [100.0]) == pytest.approx(0.0)
    assert M.nasa_score([100.0], [110.0]) == pytest.approx(math.exp(10 / 10) - 1)


def test_nasa_score_penalises_late_harder_than_early():
    early = M.nasa_score([100.0], [90.0])  # predicted less life than remains
    late = M.nasa_score([100.0], [110.0])  # predicted more life than remains
    assert late > early
    # ... and the gap widens with magnitude, which is the whole point.
    assert M.nasa_score([100.0], [70.0]) < M.nasa_score([100.0], [130.0])


def test_nasa_score_is_a_sum_and_per_engine_is_its_mean():
    truth = [50.0, 80.0, 120.0]
    pred = [55.0, 70.0, 120.0]
    assert M.nasa_score(truth, pred) == pytest.approx(3 * M.nasa_score_per_engine(truth, pred))


def test_rmse_mae_bias():
    assert M.rmse([1.0, 2.0], [2.0, 4.0]) == pytest.approx(math.sqrt((1 + 4) / 2))
    assert M.mae([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.5)
    assert M.bias([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.5)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.rmse([1.0, 2.0], [1.0])


def test_coverage_and_width():
    truth = [10.0, 20.0, 30.0, 40.0]
    lo = [0.0, 15.0, 35.0, 30.0]
    hi = [20.0, 25.0, 45.0, 50.0]
    assert M.coverage(truth, lo, hi) == pytest.approx(0.75)
    assert M.mean_interval_width(lo, hi) == pytest.approx(15.0)


def test_interval_score_penalises_misses():
    truth = [10.0]
    tight_hit = M.interval_score(truth, [9.0], [11.0])
    tight_miss = M.interval_score(truth, [12.0], [14.0])
    assert tight_miss > tight_hit




def test_calibration_curve_recovers_nominal_levels():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0.0, 1.0, size=50_000)
    quantiles = {q: np.full(truth.shape, q) for q in (0.1, 0.5, 0.9)}
    levels, empirical = M.calibration_curve(truth, quantiles)
    assert np.allclose(levels, [0.1, 0.5, 0.9])
    assert np.allclose(empirical, [0.1, 0.5, 0.9], atol=0.01)
    assert M.calibration_error(truth, quantiles) < 0.01
