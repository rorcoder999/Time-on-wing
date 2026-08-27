"""The decision layer: from a RUL distribution to a removal recommendation.

RUL is an input to a decision, not an output. Given a predictive distribution
over remaining cycles and an explicit cost asymmetry -- an unplanned in-service
failure against pulling a still-serviceable engine -- this module picks the
removal lead time that minimises expected cost, and simulates the resulting
policy across the fleet against the two policies a maintenance organisation
would otherwise run:

* **run to failure** -- every engine fails in service;
* **hard time** -- every engine comes off at a fixed age, chosen from the
  *training* fleet's lifetime distribution, never from the test truth.

Cost is reported per engine and per achieved flight cycle. The per-cycle figure
is the one that matters: it charges the policy for the life it throws away, so
"remove everything immediately" is not free.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def normal_ppf(p: np.ndarray | float) -> np.ndarray:
    """Vectorised inverse standard-normal CDF (Acklam's rational approximation).

    Kept local so the evaluation package stays free of a SciPy dependency.
    Accurate to ~1e-9 over (0, 1), which is far beyond what a quantile
    interpolation needs.
    """
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p = np.clip(np.asarray(p, dtype="float64"), 1e-12, 1 - 1e-12)
    lo, hi = 0.02425, 1 - 0.02425
    out = np.empty_like(p)

    left = p < lo
    if left.any():
        q = np.sqrt(-2 * np.log(p[left]))
        out[left] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    right = p > hi
    if right.any():
        q = np.sqrt(-2 * np.log(1 - p[right]))
        out[right] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    mid = ~(left | right)
    if mid.any():
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1
        )
    return out


@dataclass(frozen=True)
class CostModel:
    """The cost asymmetry the whole decision layer turns on.

    Three quantities, all in units of one planned removal:

    * ``cost_failure`` -- an unplanned in-service failure: unscheduled removal,
      possible secondary damage, an aircraft out of service. Typically 10-100x
      a planned shop visit, which is why the NASA score is asymmetric too.
    * ``cost_removal`` -- a planned removal of a serviceable engine.
    * ``cost_per_wasted_cycle`` -- the price of the life thrown away by pulling
      an engine early. Without it "remove everything now" would be optimal at
      any cost ratio. It is not a free parameter: removing an engine one whole
      lifetime early costs exactly one extra removal, so the default is
      ``cost_removal / mean_engine_life``.
    """

    cost_failure: float = 20.0
    cost_removal: float = 1.0
    cost_per_wasted_cycle: float = 1.0 / 200.0

    def __post_init__(self) -> None:
        if self.cost_removal <= 0 or self.cost_failure <= 0:
            raise ValueError("costs must be positive")
        if self.cost_per_wasted_cycle < 0:
            raise ValueError("wasted-life cost cannot be negative")
        if self.cost_failure < self.cost_removal:
            raise ValueError("an in-service failure cannot be cheaper than a planned removal")

    @property
    def ratio(self) -> float:
        return self.cost_failure / self.cost_removal

    @classmethod
    def from_ratio(cls, ratio: float, mean_engine_life: float = 200.0) -> "CostModel":
        return cls(
            cost_failure=float(ratio),
            cost_removal=1.0,
            cost_per_wasted_cycle=1.0 / float(mean_engine_life),
        )

    def engine_costs(self, failed: np.ndarray, wasted_cycles: np.ndarray) -> np.ndarray:
        """Realised cost per engine."""
        return np.where(
            failed,
            self.cost_failure,
            self.cost_removal + self.cost_per_wasted_cycle * np.maximum(wasted_cycles, 0.0),
        )


# ---------------------------------------------------------------------------
# Predictive distributions
# ---------------------------------------------------------------------------
@dataclass
class PredictiveDistribution:
    """Per-engine RUL distribution, held as samples.

    Samples rather than a parametric form because the three uncertainty models
    produce three different shapes (quantile boosters, a Gaussian mixture,
    dropout draws) and the policy has to treat them identically.
    """

    units: np.ndarray  # (n,)
    samples: np.ndarray  # (n, n_samples)

    @classmethod
    def from_quantiles(
        cls, units: np.ndarray, quantiles: dict[float, np.ndarray], n_samples: int = 401
    ) -> "PredictiveDistribution":
        """Invert a piecewise-linear quantile function on a uniform grid."""
        levels = np.array(sorted(quantiles), dtype="float64")
        if levels.size < 2:
            raise ValueError("need at least two quantile levels")
        values = np.vstack([np.asarray(quantiles[float(q)], dtype="float64") for q in levels])
        values = np.sort(values, axis=0)  # guard against crossing quantiles

        # Interpolate the quantile function in *normal-score* space rather
        # than in probability space. Beyond the outermost supplied quantile the
        # slope is continued in z, so the tails decay like a Gaussian instead of
        # terminating at a hard bound. A hard bound would tell the policy that
        # failing sooner than the model's lowest quantile is impossible, and it
        # would then run every engine to that bound whatever an in-service
        # failure costs -- the cost ratio would stop moving the recommendation,
        # which is the one thing this layer exists to do. RUL cannot be
        # negative, so samples are floored at zero.
        z_levels = normal_ppf(levels)
        eps = 5e-4
        grid_levels = np.linspace(eps, 1.0 - eps, n_samples)
        z_grid = normal_ppf(grid_levels)

        lower_slope = (values[1] - values[0]) / (z_levels[1] - z_levels[0])
        upper_slope = (values[-1] - values[-2]) / (z_levels[-1] - z_levels[-2])

        samples = np.empty((values.shape[1], n_samples))
        for i in range(values.shape[1]):
            column = np.interp(z_grid, z_levels, values[:, i])
            below = z_grid < z_levels[0]
            above = z_grid > z_levels[-1]
            column[below] = values[0, i] + lower_slope[i] * (z_grid[below] - z_levels[0])
            column[above] = values[-1, i] + upper_slope[i] * (z_grid[above] - z_levels[-1])
            samples[i] = np.maximum(column, 0.0)
        return cls(units=np.asarray(units), samples=samples)

    @classmethod
    def from_point(cls, units: np.ndarray, predictions: np.ndarray) -> "PredictiveDistribution":
        """A degenerate distribution, so point models can enter the comparison."""
        values = np.asarray(predictions, dtype="float64").reshape(-1, 1)
        return cls(units=np.asarray(units), samples=values)

    def cdf(self, tau: np.ndarray | float) -> np.ndarray:
        """P(RUL <= tau) per engine, for a scalar or per-engine tau."""
        tau_arr = np.broadcast_to(np.asarray(tau, dtype="float64"), (self.samples.shape[0],))
        return (self.samples <= tau_arr[:, None]).mean(axis=1)

    def expected_min(self, tau: np.ndarray | float) -> np.ndarray:
        """E[min(RUL, tau)] per engine -- the life the policy expects to use."""
        tau_arr = np.broadcast_to(np.asarray(tau, dtype="float64"), (self.samples.shape[0],))
        return np.minimum(self.samples, tau_arr[:, None]).mean(axis=1)

    def quantile(self, level: float) -> np.ndarray:
        return np.quantile(self.samples, level, axis=1)

    @property
    def mean(self) -> np.ndarray:
        return self.samples.mean(axis=1)


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def expected_cost(
    distribution: PredictiveDistribution, tau: np.ndarray | float, cost: CostModel
) -> np.ndarray:
    """Expected cost per engine of planning removal ``tau`` cycles from now.

    Raising tau trades a higher chance of failing first against less life left
    on the wing at removal. The minimiser is the recommendation; the cost ratio
    is what decides where it sits.
    """
    tau_arr = np.broadcast_to(
        np.asarray(tau, dtype="float64"), (distribution.samples.shape[0],)
    )
    failure_probability = distribution.cdf(tau_arr)
    wasted = np.maximum(distribution.samples - tau_arr[:, None], 0.0).mean(axis=1)
    return (
        cost.cost_failure * failure_probability
        + cost.cost_removal * (1.0 - failure_probability)
        + cost.cost_per_wasted_cycle * wasted
    )


def optimal_lead_times(
    distribution: PredictiveDistribution,
    cost: CostModel,
    max_lead: int = 125,
) -> np.ndarray:
    """Per-engine removal lead time minimising expected cost."""
    grid = np.arange(0, max_lead + 1, dtype="float64")
    n = distribution.samples.shape[0]
    best_tau = np.zeros(n)
    best_cost = np.full(n, np.inf)
    for tau in grid:
        costs = expected_cost(distribution, tau, cost)
        better = costs < best_cost
        best_cost[better] = costs[better]
        best_tau[better] = tau
    return best_tau


def simulate(
    lead_times: np.ndarray,
    true_rul: np.ndarray,
    observed_age: np.ndarray,
    cost: CostModel,
    label: str = "policy",
) -> dict:
    """Realised outcome of a set of removal decisions on the actual fleet."""
    tau = np.asarray(lead_times, dtype="float64")
    rul = np.asarray(true_rul, dtype="float64")
    age = np.asarray(observed_age, dtype="float64")
    failed = tau > rul  # the engine reaches failure before its planned removal
    wasted = np.where(failed, 0.0, rul - tau)
    achieved_life = age + np.where(failed, rul, tau)
    costs = cost.engine_costs(failed, wasted)
    return {
        "policy": label,
        "cost_ratio": cost.ratio,
        "n_engines": int(tau.size),
        "n_failures": int(failed.sum()),
        "failure_rate": float(failed.mean()),
        "cost_per_engine": float(costs.mean()),
        "cost_per_1000_cycles": float(1000.0 * costs.sum() / achieved_life.sum()),
        "mean_achieved_life": float(achieved_life.mean()),
        "mean_wasted_life": float(wasted.mean()),
        "mean_lead_time": float(tau.mean()),
    }


def run_to_failure(true_rul: np.ndarray, observed_age: np.ndarray, cost: CostModel) -> dict:
    """Every engine stays on wing until it fails: no life wasted, every failure
    unplanned. The utilisation ceiling and the safety floor."""
    huge = np.asarray(true_rul, dtype="float64") + 1.0
    return simulate(huge, true_rul, observed_age, cost, label="run_to_failure")


def fit_hard_time(train_lifetimes: np.ndarray, cost: CostModel, max_age: int | None = None) -> int:
    """Choose the fixed removal age from the *training* fleet's lifetimes.

    A real hard-time limit is set from fleet reliability data, not from the
    engines it will be applied to, so tuning it on the test truth would hand the
    baseline information the model never gets. This is the strongest form of the
    baseline: the cost-optimal hard time for this cost ratio, not a round number.
    """
    lifetimes = np.asarray(train_lifetimes, dtype="float64")
    ceiling = int(max_age or lifetimes.max())
    best_age, best_cost = 1, np.inf
    for age in range(1, ceiling + 1):
        failed = lifetimes < age
        costs = cost.engine_costs(failed, lifetimes - age)
        mean_cost = float(costs.mean())
        if mean_cost < best_cost:
            best_cost, best_age = mean_cost, age
    return int(best_age)


def hard_time_policy(
    removal_age: int, true_rul: np.ndarray, observed_age: np.ndarray, cost: CostModel
) -> dict:
    """Apply a fixed removal age to the fleet at its current ages."""
    age = np.asarray(observed_age, dtype="float64")
    lead = np.maximum(removal_age - age, 0.0)
    result = simulate(lead, true_rul, age, cost, label="hard_time")
    result["removal_age"] = int(removal_age)
    return result


def model_policy(
    distribution: PredictiveDistribution,
    true_rul: np.ndarray,
    observed_age: np.ndarray,
    cost: CostModel,
    max_lead: int = 125,
    label: str = "model",
) -> dict:
    lead = optimal_lead_times(distribution, cost, max_lead=max_lead)
    result = simulate(lead, true_rul, observed_age, cost, label=label)
    result["median_lead_time"] = float(np.median(lead))
    return result


# ---------------------------------------------------------------------------
def compare_policies(
    distribution: PredictiveDistribution,
    true_rul: np.ndarray,
    observed_age: np.ndarray,
    train_lifetimes: np.ndarray,
    cost: CostModel,
    max_lead: int = 125,
    label: str = "model",
) -> pd.DataFrame:
    """The headline comparison at one cost ratio."""
    removal_age = fit_hard_time(train_lifetimes, cost)
    rows = [
        run_to_failure(true_rul, observed_age, cost),
        hard_time_policy(removal_age, true_rul, observed_age, cost),
        model_policy(distribution, true_rul, observed_age, cost, max_lead=max_lead, label=label),
    ]
    frame = pd.DataFrame(rows)
    reference = frame.loc[frame["policy"] == "hard_time", "cost_per_engine"].iloc[0]
    frame["vs_hard_time_pct"] = (frame["cost_per_engine"] - reference) / reference * 100.0
    return frame


def sweep_cost_ratio(
    distribution: PredictiveDistribution,
    true_rul: np.ndarray,
    observed_age: np.ndarray,
    train_lifetimes: np.ndarray,
    ratios: tuple[float, ...] = (2, 5, 10, 20, 50, 100),
    max_lead: int = 125,
    label: str = "model",
) -> pd.DataFrame:
    """Expected cost for all three policies across the cost-ratio sweep."""
    mean_life = float(np.mean(train_lifetimes))
    frames = []
    for ratio in ratios:
        cost = CostModel.from_ratio(float(ratio), mean_engine_life=mean_life)
        frames.append(
            compare_policies(
                distribution, true_rul, observed_age, train_lifetimes, cost, max_lead, label
            )
        )
    return pd.concat(frames, ignore_index=True)


def decision_boundary(lead_times: np.ndarray, lower_bounds: np.ndarray) -> float:
    """The RUL limit line drawn on the fleet view.

    The policy itself is per engine -- each one gets its own removal lead time,
    which is the entire advantage over a fixed hard-time limit. A display still
    needs one rule, the way an exceedance limit is one line, so the line is
    placed where the per-engine policy actually flips: the highest lower
    predictive bound among the engines it says to remove now. Engines to the
    left of it are the ones the policy has called.

    A single common horizon was the obvious alternative and it is the wrong
    answer: on a fleet with a few dying engines and many healthy ones, the best
    common horizon collapses to zero -- it must protect the worst engine, so it
    removes the whole fleet. That collapse *is* the argument for per-engine
    decisions, so it belongs in the write-up rather than on the display.
    """
    removing = np.asarray(lead_times, dtype="float64") <= 0.0
    if not removing.any():
        return 0.0
    return float(np.asarray(lower_bounds, dtype="float64")[removing].max())


def removal_recommendations(
    distribution: PredictiveDistribution,
    observed_age: np.ndarray,
    cost: CostModel,
    max_lead: int = 125,
    alert_quantile: float = 0.1,
) -> pd.DataFrame:
    """Per-engine recommendation for the fleet view.

    ``alert`` is raised when the engine's lower predictive bound has crossed the
    fleet removal limit. The limit itself is placed where the per-engine policy
    flips (see :func:`decision_boundary`), so the alarm set contains every
    engine the policy says to remove now -- and the screen stays readable,
    because a planner can see why a row is red from the row itself rather than
    having to trust a per-engine optimisation they cannot see.
    """
    lead = optimal_lead_times(distribution, cost, max_lead=max_lead)
    lower = distribution.quantile(alert_quantile)
    threshold = decision_boundary(lead, lower)
    table = pd.DataFrame(
        {
            "unit": distribution.units,
            "observed_age": np.asarray(observed_age, dtype="float64"),
            "predicted_rul": distribution.mean,
            "lower_bound": lower,
            "upper_bound": distribution.quantile(1.0 - alert_quantile),
            "recommended_lead_cycles": lead,
            "alert": lower <= threshold,
        }
    ).sort_values("predicted_rul")
    table.attrs["removal_threshold"] = float(threshold)
    return table
