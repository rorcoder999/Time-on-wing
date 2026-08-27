"""Loading run artifacts for the dashboard, with caching.

The dashboard reads what a run wrote. It refits nothing, so the numbers on the
screen are the same numbers as in RESULTS.md by construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..data.loader import load_subset
from ..experiments.pipeline import WindowConfig, build_bundle
from ..features.onset import detect_fleet_onsets

DEFAULT_RUN = Path("results/runs/benchmark")
DEFAULT_ANALYSIS = Path("results/analysis")


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    analysis_dir: Path
    config: dict

    @property
    def subsets(self) -> list[str]:
        return list(self.config["subsets"])

    @property
    def rul_cap(self) -> int:
        return int(self.config["rul_cap"])

    @property
    def window(self) -> WindowConfig:
        return WindowConfig(**self.config["window"])


def load_artifacts(run_dir: Path = DEFAULT_RUN, analysis_dir: Path = DEFAULT_ANALYSIS) -> RunArtifacts:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_path} not found. Run:\n"
            "  python -m timeonwing.experiments.run --config experiments/configs/benchmark.yaml\n"
            "  python -m timeonwing.experiments.analyse"
        )
    return RunArtifacts(run_dir, analysis_dir, json.loads(config_path.read_text()))


def model_names(artifacts: RunArtifacts, subset: str) -> list[str]:
    directory = artifacts.run_dir / "subsets" / subset / "predictions"
    return sorted(path.stem for path in directory.glob("*.csv"))


def predictions(artifacts: RunArtifacts, subset: str, model: str) -> pd.DataFrame:
    return pd.read_csv(artifacts.run_dir / "subsets" / subset / "predictions" / f"{model}.csv")


def trajectories(artifacts: RunArtifacts, subset: str) -> pd.DataFrame | None:
    path = artifacts.run_dir / "subsets" / subset / "trajectories" / "lightgbm_quantile.csv"
    return pd.read_csv(path) if path.exists() else None


def metrics_table(artifacts: RunArtifacts) -> pd.DataFrame:
    from ..evaluation.analysis import load_run

    return load_run(artifacts.run_dir)


def preprocessing(artifacts: RunArtifacts, subset: str) -> dict:
    return json.loads(
        (artifacts.run_dir / "subsets" / subset / "preprocessing.json").read_text()
    )


def analysis_csv(artifacts: RunArtifacts, name: str) -> pd.DataFrame | None:
    path = artifacts.analysis_dir / name
    return pd.read_csv(path) if path.exists() else None


def subset_frames(artifacts: RunArtifacts, subset: str, raw_root: str = "data/raw"):
    """Condition-normalised train/test frames plus onset table for drill-down."""
    bundle = build_bundle(
        subset, raw_root=raw_root, rul_cap=artifacts.rul_cap, window=artifacts.window
    )
    onsets = detect_fleet_onsets(bundle.test_frame, method="cusum")
    return bundle, onsets


def raw_subset(subset: str, raw_root: str = "data/raw"):
    return load_subset(subset, raw_root)
