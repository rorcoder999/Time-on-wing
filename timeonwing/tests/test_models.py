"""Model contract: every rung takes the same windows and returns clipped RUL."""

from __future__ import annotations

import numpy as np
import pytest

from timeonwing.data import windows as W
from timeonwing.data.preprocess import Preprocessor, add_train_rul
from timeonwing.models.base import MODEL_REGISTRY, FitContext, build_model


@pytest.fixture
def small_windows(synthetic_frame):
    pre = Preprocessor().fit(synthetic_frame, expected_n_conditions=2)
    frame = add_train_rul(pre.transform(synthetic_frame), cap=60)
    policy = W.WindowPolicy(15, 15, "none", 15)
    return W.make_windows(frame, pre.kept_sensors, policy, target_column="rul_label", rul_column="rul")


@pytest.fixture
def context(small_windows):
    fit_units, val_units = W.grouped_train_val_split(small_windows.units, 0.34, seed=0)
    return FitContext(
        train=small_windows.for_units(fit_units),
        val=small_windows.for_units(val_units),
        rul_cap=60,
        seed=0,
    )


@pytest.mark.parametrize("name", ["naive_mean", "last_cycle_ridge", "lightgbm"])
def test_torch_free_models_fit_and_predict_in_range(name, context, small_windows):
    model = build_model(name)
    model.fit(context)
    predictions = model.predict(small_windows)
    assert predictions.shape == (len(small_windows),)
    assert predictions.min() >= 0.0
    assert predictions.max() <= context.rul_cap


def test_naive_mean_predicts_the_training_mean(context, small_windows):
    model = build_model("naive_mean").fit(context)
    assert model.predict(small_windows)[0] == pytest.approx(float(np.mean(context.train.y)))
    assert len(set(model.predict(small_windows).tolist())) == 1


def test_ridge_beats_the_naive_mean_on_its_own_training_fleet(context):
    from timeonwing.evaluation.metrics import rmse

    naive = build_model("naive_mean").fit(context)
    ridge = build_model("last_cycle_ridge").fit(context)
    assert rmse(context.train.y, ridge.predict(context.train)) < rmse(
        context.train.y, naive.predict(context.train)
    )


def test_lightgbm_quantiles_are_ordered_and_clipped(context, small_windows):
    model = build_model("lightgbm", num_boost_round=40)
    model.fit(context)
    model.fit_quantiles(context, (0.1, 0.5, 0.9))
    quantiles = model.predict_quantiles(small_windows, (0.1, 0.5, 0.9))
    assert np.all(quantiles[0.1] <= quantiles[0.5] + 1e-9)
    assert np.all(quantiles[0.5] <= quantiles[0.9] + 1e-9)
    assert quantiles[0.9].max() <= context.rul_cap


def test_quantiles_are_refused_by_models_that_cannot_produce_them(context, small_windows):
    model = build_model("last_cycle_ridge").fit(context)
    with pytest.raises(NotImplementedError):
        model.predict_quantiles(small_windows, (0.1, 0.9))


def test_unknown_model_name_is_an_error():
    with pytest.raises(KeyError):
        build_model("definitely_not_a_model")


def test_registry_holds_the_torch_free_rungs():
    assert {"naive_mean", "last_cycle_ridge", "lightgbm"} <= set(MODEL_REGISTRY)


torch = pytest.importorskip("torch", reason="sequence models need PyTorch")


@pytest.mark.parametrize("name", ["cnn", "lstm", "transformer"])
def test_sequence_models_fit_and_predict_in_range(name, context, small_windows):
    model = build_model(name, epochs=2, patience=2, batch_size=64)
    model.fit(context)
    predictions = model.predict(small_windows)
    assert predictions.shape == (len(small_windows),)
    assert predictions.min() >= 0.0 and predictions.max() <= context.rul_cap


def test_deep_ensemble_intervals_are_ordered(context, small_windows):
    model = build_model("deep_ensemble", n_members=2, epochs=2, patience=2, batch_size=64)
    model.fit(context)
    quantiles = model.predict_quantiles(small_windows, (0.1, 0.5, 0.9))
    assert np.all(quantiles[0.1] <= quantiles[0.9])
    mean, variance = model.predict_mean_variance(small_windows)
    assert np.all(variance >= 0)


def test_mc_dropout_produces_spread(context, small_windows):
    model = build_model("mc_dropout", n_samples=8, epochs=2, patience=2, batch_size=64)
    model.fit(context)
    _, variance = model.predict_mean_variance(small_windows)
    assert variance.mean() > 0, "dropout sampling produced no spread at all"
