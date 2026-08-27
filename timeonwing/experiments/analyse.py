"""Post-run analysis: error structure, onset split, calibration, and the policy.

Reads the artifacts a benchmark run wrote -- it does not refit anything except
the preprocessing needed to recover the health index -- and produces the tables
and figures the report and the dashboard use.

    python -m timeonwing.experiments.analyse --run results/runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.loader import load_subset
from ..evaluation import metrics as M
from ..evaluation.analysis import error_by_group, error_by_rul_bucket
from ..evaluation.policy import (
    CostModel,
    PredictiveDistribution,
    compare_policies,
    removal_recommendations,
    sweep_cost_ratio,
)
from ..experiments.pipeline import WindowConfig, build_bundle
from ..features.onset import detect_fleet_onsets, label_pre_post_onset, onset_summary

log = logging.getLogger("timeonwing.analyse")

HEADLINE_COST_RATIO = 20.0
COST_RATIOS: tuple[float, ...] = (2, 3, 5, 10, 20, 35, 50, 75, 100)
ALERT_QUANTILE = 0.1


def _quantile_columns(frame: pd.DataFrame) -> dict[float, np.ndarray]:
    columns = {c: int(c[1:]) / 100.0 for c in frame.columns if c.startswith("q") and c[1:].isdigit()}
    return {level: frame[name].to_numpy(dtype="float64") for name, level in columns.items()}


def load_predictions(run_dir: Path, subset: str) -> dict[str, pd.DataFrame]:
    directory = run_dir / "subsets" / subset / "predictions"
    return {path.stem: pd.read_csv(path) for path in sorted(directory.glob("*.csv"))}


# ---------------------------------------------------------------------------
def error_structure(predictions: dict[str, pd.DataFrame], subset: str) -> pd.DataFrame:
    frames = []
    for model, frame in predictions.items():
        table = error_by_rul_bucket(frame["true_rul"], frame["predicted_rul"])
        table.insert(0, "model", model)
        table.insert(0, "subset", subset)
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def onset_analysis(
    subset: str, raw_root: str, predictions: dict[str, pd.DataFrame], rul_cap: int, window: WindowConfig
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Onset per engine, and error split by whether degradation was observable."""
    bundle = build_bundle(subset, raw_root=raw_root, rul_cap=rul_cap, window=window)
    train_onsets = detect_fleet_onsets(bundle.train_frame, method="cusum")
    retrospective = detect_fleet_onsets(bundle.train_frame, method="ruptures")
    test_onsets = detect_fleet_onsets(bundle.test_frame, method="cusum")

    summary = {
        "subset": subset,
        "train_cusum": onset_summary(train_onsets),
        "train_ruptures_retrospective": onset_summary(retrospective),
        "test_cusum": onset_summary(test_onsets),
    }

    frames = []
    for model, frame in predictions.items():
        labels = label_pre_post_onset(
            test_onsets, frame["unit"].to_numpy(), frame["cycle"].to_numpy()
        )
        table = error_by_group(frame["true_rul"], frame["predicted_rul"], labels, "onset_regime")
        table.insert(0, "model", model)
        table.insert(0, "subset", subset)
        frames.append(table)
    return summary, pd.concat(frames, ignore_index=True), test_onsets


def calibration_analysis(predictions: dict[str, pd.DataFrame], subset: str) -> pd.DataFrame:
    rows = []
    for model, frame in predictions.items():
        quantiles = _quantile_columns(frame)
        if len(quantiles) < 2:
            continue
        levels, empirical = M.calibration_curve(frame["true_rul"], quantiles)
        for level, observed in zip(levels, empirical):
            rows.append(
                {
                    "subset": subset,
                    "model": model,
                    "nominal": float(level),
                    "empirical": float(observed),
                    "deviation": float(observed - level),
                }
            )
    return pd.DataFrame(rows)


def policy_analysis(
    subset: str, raw_root: str, predictions: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cost of the model policy against run-to-failure and hard-time replacement."""
    raw = load_subset(subset, raw_root)
    train_lifetimes = raw.train_lifetimes().to_numpy(dtype="float64")
    mean_life = float(train_lifetimes.mean())

    sweeps, recommendations = [], []
    for model, frame in predictions.items():
        quantiles = _quantile_columns(frame)
        if len(quantiles) >= 2:
            distribution = PredictiveDistribution.from_quantiles(frame["unit"].to_numpy(), quantiles)
        else:
            distribution = PredictiveDistribution.from_point(
                frame["unit"].to_numpy(), frame["predicted_rul"].to_numpy()
            )
        true_rul = frame["true_rul"].to_numpy(dtype="float64")
        age = frame["cycle"].to_numpy(dtype="float64")

        sweep = sweep_cost_ratio(
            distribution, true_rul, age, train_lifetimes, ratios=COST_RATIOS, label="model"
        )
        sweep.insert(0, "model", model)
        sweep.insert(0, "subset", subset)
        sweeps.append(sweep)

        cost = CostModel.from_ratio(HEADLINE_COST_RATIO, mean_life)
        table = removal_recommendations(distribution, age, cost, alert_quantile=ALERT_QUANTILE)
        table.insert(0, "model", model)
        table.insert(0, "subset", subset)
        table["true_rul"] = table["unit"].map(dict(zip(frame["unit"], true_rul)))
        table["removal_threshold"] = table.attrs["removal_threshold"]
        recommendations.append(table)

    return pd.concat(sweeps, ignore_index=True), pd.concat(recommendations, ignore_index=True)


# ---------------------------------------------------------------------------
def run(run_dir: Path, out_dir: Path, raw_root: str) -> None:
    config = json.loads((run_dir / "config.json").read_text())
    window = WindowConfig(**config["window"])
    rul_cap = int(config["rul_cap"])
    subsets = list(config["subsets"])
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets, onset_errors, calibration, sweeps, recommendations, onset_tables = [], [], [], [], [], []
    onset_summaries = []
    for subset in subsets:
        log.info("analysing %s", subset)
        predictions = load_predictions(run_dir, subset)
        buckets.append(error_structure(predictions, subset))
        summary, onset_error, test_onsets = onset_analysis(
            subset, raw_root, predictions, rul_cap, window
        )
        onset_summaries.append(summary)
        onset_errors.append(onset_error)
        test_onsets.insert(0, "subset", subset)
        onset_tables.append(test_onsets)
        calibration.append(calibration_analysis(predictions, subset))
        sweep, recommendation = policy_analysis(subset, raw_root, predictions)
        sweeps.append(sweep)
        recommendations.append(recommendation)

    pd.concat(buckets, ignore_index=True).to_csv(out_dir / "error_by_rul_bucket.csv", index=False)
    pd.concat(onset_errors, ignore_index=True).to_csv(out_dir / "error_by_onset_regime.csv", index=False)
    pd.concat(onset_tables, ignore_index=True).to_csv(out_dir / "test_onsets.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(out_dir / "calibration.csv", index=False)
    policy = pd.concat(sweeps, ignore_index=True)
    policy.to_csv(out_dir / "policy_sweep.csv", index=False)
    pd.concat(recommendations, ignore_index=True).to_csv(out_dir / "fleet_recommendations.csv", index=False)
    (out_dir / "onset_summary.json").write_text(json.dumps(onset_summaries, indent=2, default=str))

    headline = (
        policy[(policy["cost_ratio"] == HEADLINE_COST_RATIO) & (policy["policy"] == "model")]
        .sort_values(["subset", "cost_per_engine"])
        .groupby("subset")
        .head(1)
    )
    headline.to_csv(out_dir / "policy_headline.csv", index=False)
    log.info("wrote analysis to %s", out_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("results/runs/benchmark"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.run, args.out, args.raw_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
