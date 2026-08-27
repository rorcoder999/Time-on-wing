"""The decision layer. These are the numbers the project is actually about."""

from __future__ import annotations

import numpy as np
import pytest

from timeonwing.evaluation.policy import (
    CostModel,
    decision_boundary,
    PredictiveDistribution,
    compare_policies,
    fit_hard_time,
    hard_time_policy,
    model_policy,
    optimal_lead_times,
    removal_recommendations,
    run_to_failure,
    simulate,
    sweep_cost_ratio,
)


def test_cost_model_rejects_a_cheaper_failure():
    with pytest.raises(ValueError):
        CostModel(cost_failure=1.0, cost_removal=5.0)
    assert CostModel.from_ratio(20).ratio == 20


def test_wasted_life_is_priced_from_mean_engine_life():
    cost = CostModel.from_ratio(20, mean_engine_life=250.0)
    # Removing an engine one full life early costs exactly one extra removal.
    assert cost.cost_per_wasted_cycle * 250.0 == pytest.approx(cost.cost_removal)
    costs = cost.engine_costs(np.array([False, True]), np.array([250.0, 0.0]))
    assert costs.tolist() == pytest.approx([2.0, 20.0])


def test_distribution_from_quantiles_recovers_its_own_quantiles():
    quantiles = {0.1: np.array([10.0]), 0.5: np.array([30.0]), 0.9: np.array([70.0])}
    dist = PredictiveDistribution.from_quantiles(np.array([1]), quantiles)
    assert dist.quantile(0.5) == pytest.approx(30.0, abs=1.0)
    assert dist.quantile(0.1) == pytest.approx(10.0, abs=1.5)
    assert dist.cdf(30.0) == pytest.approx(0.5, abs=0.05)
    assert dist.expected_min(0.0) == pytest.approx(0.0)


def test_distribution_tails_decay_rather_than_terminate():
    """A hard lower bound would tell the policy that early failure is
    impossible, and the cost ratio would stop mattering."""
    quantiles = {0.1: np.array([40.0]), 0.5: np.array([50.0]), 0.9: np.array([60.0])}
    dist = PredictiveDistribution.from_quantiles(np.array([1]), quantiles)
    assert 0.0 < float(dist.cdf(25.0)[0]) < 0.02
    assert float(dist.cdf(40.0)[0]) == pytest.approx(0.1, abs=0.02)
    assert float(dist.samples.min()) >= 0.0


def test_simulate_charges_failures_and_wasted_life():
    cost = CostModel(cost_failure=10.0, cost_removal=1.0, cost_per_wasted_cycle=0.0)
    # engine A removed 10 cycles early, engine B run 5 cycles too long
    result = simulate(
        lead_times=np.array([20.0, 40.0]),
        true_rul=np.array([30.0, 35.0]),
        observed_age=np.array([100.0, 100.0]),
        cost=cost,
    )
    assert result["n_failures"] == 1
    assert result["mean_wasted_life"] == pytest.approx(5.0)  # (30-20) and 0, averaged
    assert result["cost_per_engine"] == pytest.approx((1.0 + 10.0) / 2)


def test_run_to_failure_never_removes_early():
    cost = CostModel.from_ratio(20, 200.0)
    result = run_to_failure(np.array([10.0, 50.0]), np.array([100.0, 200.0]), cost)
    assert result["failure_rate"] == 1.0
    assert result["mean_wasted_life"] == 0.0


def test_hard_time_is_fitted_on_training_lifetimes_only():
    rng = np.random.default_rng(0)
    lifetimes = rng.normal(200, 20, size=500)
    cheap = fit_hard_time(lifetimes, CostModel.from_ratio(2, 200.0))
    expensive = fit_hard_time(lifetimes, CostModel.from_ratio(100, 200.0))
    # A harsher failure penalty must pull the removal age earlier, never later.
    assert expensive <= cheap


def test_optimal_lead_time_shortens_as_failure_gets_more_expensive():
    quantiles = {0.1: np.array([20.0]), 0.5: np.array([50.0]), 0.9: np.array([90.0])}
    dist = PredictiveDistribution.from_quantiles(np.array([1]), quantiles)
    cheap = optimal_lead_times(dist, CostModel.from_ratio(2, 200.0))
    expensive = optimal_lead_times(dist, CostModel.from_ratio(100, 200.0))
    assert expensive[0] < cheap[0]


def test_a_confident_model_beats_hard_time_on_a_heterogeneous_fleet():
    """The point of the decision layer: per-engine lead times pay off exactly
    when engine lifetimes vary and the model can tell them apart."""
    rng = np.random.default_rng(1)
    n = 400
    true_rul = rng.uniform(5, 120, size=n)
    age = rng.uniform(100, 200, size=n)
    # A well-calibrated model: truth plus modest noise, expressed as quantiles.
    centre = true_rul + rng.normal(0, 8, size=n)
    dist = PredictiveDistribution.from_quantiles(
        np.arange(n),
        {0.1: np.maximum(centre - 11, 0.0), 0.5: np.maximum(centre, 0.0), 0.9: centre + 11},
    )
    lifetimes = age + true_rul
    cost = CostModel.from_ratio(20, float(lifetimes.mean()))
    frame = compare_policies(dist, true_rul, age, lifetimes, cost)
    model_row = frame.set_index("policy").loc["model"]
    hard_row = frame.set_index("policy").loc["hard_time"]
    failure_row = frame.set_index("policy").loc["run_to_failure"]
    assert model_row["cost_per_engine"] < hard_row["cost_per_engine"]
    assert model_row["vs_hard_time_pct"] < 0
    assert failure_row["cost_per_engine"] == pytest.approx(cost.cost_failure)


def test_sweep_covers_every_ratio_and_policy():
    rng = np.random.default_rng(2)
    n = 60
    true_rul = rng.uniform(5, 100, size=n)
    age = rng.uniform(80, 150, size=n)
    dist = PredictiveDistribution.from_quantiles(
        np.arange(n), {0.1: true_rul - 20, 0.5: true_rul, 0.9: true_rul + 20}
    )
    frame = sweep_cost_ratio(dist, true_rul, age, age + true_rul, ratios=(2, 20, 100))
    assert set(frame["policy"]) == {"run_to_failure", "hard_time", "model"}
    assert len(frame) == 9
    # More expensive failures must not lengthen the model policy's lead times.
    model_rows = frame[frame["policy"] == "model"].sort_values("cost_ratio")
    assert model_rows["mean_lead_time"].is_monotonic_decreasing


def test_removal_recommendations_flag_the_engines_nearest_the_limit():
    rng = np.random.default_rng(4)
    n = 120
    true_rul = np.concatenate([rng.uniform(80, 120, n - 10), rng.uniform(2, 12, 10)])
    centre = true_rul + rng.normal(0, 5, n)
    dist = PredictiveDistribution.from_quantiles(
        np.arange(n),
        {0.1: np.maximum(centre - 8, 0.0), 0.5: np.maximum(centre, 0.0), 0.9: centre + 8},
    )
    age = rng.uniform(100, 180, n)
    table = removal_recommendations(dist, age, CostModel.from_ratio(20, 200.0))
    threshold = table.attrs["removal_threshold"]
    flagged = table[table["alert"]]
    assert 0 < len(flagged) < n
    # The ten dying engines are the ones a planner should be looking at.
    assert set(range(n - 10, n)) <= set(flagged["unit"])
    # The limit line sits exactly where the per-engine policy flips, and the
    # alarm set is readable straight off the screen: red iff the lower bound is
    # at or left of the line.
    assert threshold == pytest.approx(flagged["lower_bound"].max())
    assert (flagged["lower_bound"] <= threshold).all()
    assert (table.loc[~table["alert"], "lower_bound"] > threshold).all()
    # Every engine the policy says to remove now is on the list.
    assert table.loc[table["recommended_lead_cycles"] == 0, "alert"].all()
