"""Scoring. Written before any model, so nothing is ever scored ad hoc.

The NASA asymmetric score is the metric the benchmark was defined around and
the one that matches the maintenance consequence: a *late* prediction (claiming
more life than the engine has) risks an in-service failure, an *early* one costs
a serviceable engine. RMSE alone hides that distinction, so both are reported
everywhere. A model that wins on RMSE and loses on score is the worse model for
the job.

    Saxena, Goebel, Simon & Eklund (2008), "Damage Propagation Modeling for
    Aircraft Engine Run-to-Failure Simulation", PHM08.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EARLY_CONSTANT = 13.0  # d < 0, conservative -- shallower penalty
LATE_CONSTANT = 10.0  # d >= 0, dangerous -- steeper penalty


def _as_array(values) -> np.ndarray:
    return np.asarray(values, dtype="float64").ravel()


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t, p = _as_array(y_true), _as_array(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: y_true {t.shape} vs y_pred {p.shape}")
    if t.size == 0:
        raise ValueError("empty prediction set")
    return t, p


def rmse(y_true, y_pred) -> float:
    t, p = _check(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(y_true, y_pred) -> float:
    t, p = _check(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def bias(y_true, y_pred) -> float:
    """Mean signed error. Positive means the model is late on average."""
    t, p = _check(y_true, y_pred)
    return float(np.mean(p - t))


def nasa_score_elements(y_true, y_pred) -> np.ndarray:
    """Per-engine NASA penalty.

    d = predicted - true;  s = exp(-d/13) - 1 for d < 0,  exp(d/10) - 1 for d >= 0.
    """
    t, p = _check(y_true, y_pred)
    d = p - t
    return np.where(d < 0.0, np.expm1(-d / EARLY_CONSTANT), np.expm1(d / LATE_CONSTANT))


def nasa_score(y_true, y_pred) -> float:
    """Total NASA score. Lower is better; it is a sum, so it scales with n."""
    return float(np.sum(nasa_score_elements(y_true, y_pred)))


def nasa_score_per_engine(y_true, y_pred) -> float:
    """Mean NASA penalty per engine -- comparable across subsets of unequal size."""
    return float(np.mean(nasa_score_elements(y_true, y_pred)))


def late_fraction(y_true, y_pred) -> float:
    """Share of engines the model claims have more life left than they do."""
    t, p = _check(y_true, y_pred)
    return float(np.mean(p > t))


@dataclass(frozen=True)
class PointMetrics:
    n: int
    rmse: float
    mae: float
    bias: float
    nasa_score: float
    nasa_score_per_engine: float
    late_fraction: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_point(y_true, y_pred) -> PointMetrics:
    t, p = _check(y_true, y_pred)
    return PointMetrics(
        n=int(t.size),
        rmse=rmse(t, p),
        mae=mae(t, p),
        bias=bias(t, p),
        nasa_score=nasa_score(t, p),
        nasa_score_per_engine=nasa_score_per_engine(t, p),
        late_fraction=late_fraction(t, p),
    )


# ---------------------------------------------------------------------------
# Interval / distribution metrics
# ---------------------------------------------------------------------------
def coverage(y_true, lower, upper) -> float:
    """Empirical share of truths inside the interval. Compare against nominal."""
    t = _as_array(y_true)
    lo, hi = _as_array(lower), _as_array(upper)
    if not (t.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lower and upper must have the same shape")
    return float(np.mean((t >= lo) & (t <= hi)))


def mean_interval_width(lower, upper) -> float:
    lo, hi = _as_array(lower), _as_array(upper)
    return float(np.mean(hi - lo))


def interval_score(y_true, lower, upper, alpha: float = 0.2) -> float:
    """Winkler interval score: width plus a penalty for missing the truth.

    Rewards narrow intervals only when they are honest, which is the property a
    maintenance planner needs and that coverage alone does not pin down.
    """
    t, lo, hi = _as_array(y_true), _as_array(lower), _as_array(upper)
    width = hi - lo
    below = (2.0 / alpha) * np.clip(lo - t, 0.0, None)
    above = (2.0 / alpha) * np.clip(t - hi, 0.0, None)
    return float(np.mean(width + below + above))


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    t, p = _check(y_true, y_pred)
    d = t - p
    return float(np.mean(np.maximum(quantile * d, (quantile - 1.0) * d)))


@dataclass(frozen=True)
class IntervalMetrics:
    nominal_coverage: float
    empirical_coverage: float
    mean_width: float
    interval_score: float
    coverage_error: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_interval(y_true, lower, upper, nominal: float = 0.9) -> IntervalMetrics:
    emp = coverage(y_true, lower, upper)
    return IntervalMetrics(
        nominal_coverage=float(nominal),
        empirical_coverage=emp,
        mean_width=mean_interval_width(lower, upper),
        interval_score=interval_score(y_true, lower, upper, alpha=1.0 - nominal),
        coverage_error=emp - float(nominal),
    )


def calibration_curve(
    y_true, quantile_predictions: dict[float, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Nominal vs empirical quantile levels.

    ``quantile_predictions`` maps a level q to the predicted q-quantile of RUL.
    A calibrated model puts a fraction q of the truths below its q-quantile, so
    a perfectly calibrated curve is the diagonal.
    """
    t = _as_array(y_true)
    levels = np.array(sorted(quantile_predictions), dtype="float64")
    empirical = np.array(
        [float(np.mean(t <= _as_array(quantile_predictions[float(q)]))) for q in levels]
    )
    return levels, empirical


def calibration_error(y_true, quantile_predictions: dict[float, np.ndarray]) -> float:
    """Mean absolute deviation of the calibration curve from the diagonal."""
    levels, empirical = calibration_curve(y_true, quantile_predictions)
    return float(np.mean(np.abs(empirical - levels)))
