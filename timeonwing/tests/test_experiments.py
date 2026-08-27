"""Config plumbing, artifact loading, and the table generator."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from timeonwing.evaluation.analysis import (
    baseline_gap,
    error_by_group,
    error_by_rul_bucket,
    load_run,
    markdown_table,
)
from timeonwing.experiments.config import load_config


def test_config_round_trips_models_and_window(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        textwrap.dedent(
            """
            run_name: unit_test
            seed: 7
            subsets: [FD001, FD003]
            rul_cap: 130
            window: {length: 25, padding: edge, stride: 2}
            validation: {n_splits: 3, val_fraction: 0.25, truncations_per_unit: 2}
            models:
              - name: naive_mean
              - name: lightgbm
                alias: lightgbm_quantile
                cv: false
                quantiles: [0.1, 0.9]
            """
        )
    )
    config = load_config(path)
    assert config.run_name == "unit_test"
    assert config.subsets == ("FD001", "FD003")
    assert config.rul_cap == 130
    assert config.window.length == 25 and config.window.padding == "edge"
    assert config.validation.n_splits == 3
    assert config.models[1].label == "lightgbm_quantile"
    assert config.models[1].quantiles == (0.1, 0.9)
    assert config.models[0].label == "naive_mean" and config.models[0].cv is True
    assert config.out_dir == Path("results/runs/unit_test")


def test_config_overrides_win(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("run_name: base\nmodels: []\n")
    config = load_config(path, run_name="override", subsets=("FD002",))
    assert config.run_name == "override" and config.subsets == ("FD002",)


def _write_artifact(run_dir: Path, subset: str, model: str, rmse: float, score: float) -> None:
    directory = run_dir / "subsets" / subset / "models"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{model}.json").write_text(
        json.dumps(
            {
                "subset": subset,
                "model": model,
                "train_seconds": 1.5,
                "window_length": 30,
                "test": {
                    "n": 100, "rmse": rmse, "mae": rmse * 0.7, "bias": 0.5,
                    "nasa_score": score, "nasa_score_per_engine": score / 100,
                    "late_fraction": 0.5,
                },
                "test_capped": {"n": 100, "rmse": rmse - 1, "mae": 1, "bias": 0,
                                "nasa_score": score, "nasa_score_per_engine": score / 100,
                                "late_fraction": 0.5},
                "cv": {"rmse_mean": rmse + 1, "rmse_std": 0.5},
            }
        )
    )


def test_load_run_flattens_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    _write_artifact(run_dir, "FD001", "last_cycle_ridge", 21.0, 1200.0)
    _write_artifact(run_dir, "FD001", "lightgbm", 14.0, 350.0)
    frame = load_run(run_dir)
    assert set(frame["model"]) == {"last_cycle_ridge", "lightgbm"}
    assert "test_rmse" in frame and "cv_rmse_mean" in frame and "capped_rmse" in frame


def test_load_run_fails_loudly_on_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path)


def test_markdown_table_orders_the_ladder_and_bolds_the_best(tmp_path):
    run_dir = tmp_path / "run"
    _write_artifact(run_dir, "FD001", "lightgbm", 14.0, 350.0)
    _write_artifact(run_dir, "FD001", "naive_mean", 42.0, 18000.0)
    _write_artifact(run_dir, "FD001", "last_cycle_ridge", 21.0, 1200.0)
    table = markdown_table(load_run(run_dir), "test_rmse")
    lines = [line for line in table.splitlines() if line.startswith("| `")]
    assert [line.split("`")[1] for line in lines] == [
        "naive_mean", "last_cycle_ridge", "lightgbm",
    ]
    assert "**14.00**" in table


def test_baseline_gap_is_relative_to_ridge(tmp_path):
    run_dir = tmp_path / "run"
    _write_artifact(run_dir, "FD001", "last_cycle_ridge", 20.0, 1200.0)
    _write_artifact(run_dir, "FD001", "lightgbm", 15.0, 350.0)
    gap = baseline_gap(load_run(run_dir))
    assert gap.loc["lightgbm", "FD001"] == pytest.approx(-25.0)
    assert "last_cycle_ridge" not in gap.index


def test_error_by_rul_bucket_partitions_the_test_set():
    truth = [10, 30, 60, 90, 110, 200]
    predicted = [12, 25, 70, 80, 100, 125]
    table = error_by_rul_bucket(truth, predicted)
    assert table["n"].sum() == len(truth)
    assert set(table.columns) >= {"true_rul_bucket", "n", "rmse", "late_fraction"}


def test_error_by_group_splits_on_labels():
    import numpy as np

    table = error_by_group(
        [10, 20, 30, 40], [12, 18, 35, 44], np.array(["pre", "pre", "post", "post"]), "regime"
    )
    assert set(table["regime"]) == {"pre", "post"}
    assert table["n"].tolist() == [2, 2]


def test_data_and_evaluation_packages_import_without_torch():
    """The deep-learning dependency stays out of the data and evaluation
    packages, so the pipeline runs on a box with no PyTorch."""
    script = textwrap.dedent(
        """
        import sys
        class Block:
            def find_module(self, name, path=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch is blocked for this test")
                return None
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch is blocked for this test")
                return None
        sys.meta_path.insert(0, Block())
        import timeonwing.data.loader, timeonwing.data.preprocess, timeonwing.data.windows
        import timeonwing.features.health_index, timeonwing.features.onset
        import timeonwing.evaluation.metrics, timeonwing.evaluation.analysis
        import timeonwing.evaluation.policy
        import timeonwing.models.baselines, timeonwing.models.gbm
        assert "torch" not in sys.modules, "something imported torch"
        print("clean")
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "clean" in result.stdout
