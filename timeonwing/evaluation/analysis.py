"""Error analysis and results-table generation from run artifacts.

Nothing in the report is typed by hand: :func:`load_run` reads the JSON a run
wrote and :func:`results_table` turns it into the markdown that ships.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

DEFAULT_RUL_EDGES: tuple[float, ...] = (0, 25, 50, 75, 100, 125, np.inf)


def error_by_rul_bucket(
    y_true, y_pred, edges: tuple[float, ...] = DEFAULT_RUL_EDGES
) -> pd.DataFrame:
    """Break error down by how far from failure the engine actually was.

    Averaging over the whole test set hides the structure that matters: much of
    the C-MAPSS test fleet is truncated far from failure, where no sensor
    carries the answer, and a headline RMSE mixes that regime with the one a
    planner acts on.
    """
    t = np.asarray(y_true, dtype="float64").ravel()
    p = np.asarray(y_pred, dtype="float64").ravel()
    buckets = pd.cut(t, bins=list(edges), right=False)
    rows = []
    for interval, idx in pd.Series(range(len(t))).groupby(buckets, observed=True):
        sel = idx.to_numpy()
        if sel.size == 0:
            continue
        point = M.evaluate_point(t[sel], p[sel])
        rows.append(
            {
                "true_rul_bucket": str(interval),
                "n": point.n,
                "rmse": point.rmse,
                "mae": point.mae,
                "bias": point.bias,
                "nasa_score_per_engine": point.nasa_score_per_engine,
                "late_fraction": point.late_fraction,
            }
        )
    return pd.DataFrame(rows)


def error_by_group(y_true, y_pred, group_labels: np.ndarray, group_name: str = "group") -> pd.DataFrame:
    """Point metrics computed separately per label (used for pre/post onset)."""
    t = np.asarray(y_true, dtype="float64").ravel()
    p = np.asarray(y_pred, dtype="float64").ravel()
    g = np.asarray(group_labels).ravel()
    rows = []
    for label in pd.unique(g):
        sel = g == label
        if sel.sum() == 0:
            continue
        point = M.evaluate_point(t[sel], p[sel])
        rows.append({group_name: label, **point.as_dict()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Run artifacts -> tables
# ---------------------------------------------------------------------------
def load_run(run_dir: str | Path) -> pd.DataFrame:
    """Flatten every model result written by a run into one frame."""
    run_dir = Path(run_dir)
    records: list[dict] = []
    for path in sorted(run_dir.glob("subsets/*/models/*.json")):
        payload = json.loads(path.read_text())
        row = {
            "subset": payload["subset"],
            "model": payload["model"],
            "train_seconds": payload.get("train_seconds"),
            "window_length": payload.get("window_length"),
            "n_test_units": payload["test"]["n"],
        }
        for key, value in payload["test"].items():
            row[f"test_{key}"] = value
        for key, value in (payload.get("test_capped") or {}).items():
            row[f"capped_{key}"] = value
        cv = payload.get("cv") or {}
        for key, value in cv.items():
            row[f"cv_{key}"] = value
        intervals = payload.get("intervals") or {}
        for key, value in intervals.items():
            row[f"interval_{key}"] = value
        records.append(row)
    if not records:
        raise FileNotFoundError(f"no model artifacts under {run_dir}")
    return pd.DataFrame(records)


MODEL_ORDER: tuple[str, ...] = (
    "naive_mean",
    "last_cycle_ridge",
    "lightgbm",
    "cnn",
    "lstm",
    "transformer",
    "lightgbm_quantile",
    "deep_ensemble",
    "mc_dropout",
)


def _order_models(frame: pd.DataFrame) -> pd.DataFrame:
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    frame = frame.copy()
    frame["_rank"] = frame["model"].map(lambda m: rank.get(m, len(rank)))
    return frame.sort_values(["_rank", "model", "subset"]).drop(columns="_rank")


def results_table(frame: pd.DataFrame, metric_columns: tuple[str, ...] = ("test_rmse", "test_nasa_score")) -> pd.DataFrame:
    """Model x subset table for the requested metrics."""
    frame = _order_models(frame)
    pieces = []
    for metric in metric_columns:
        pivot = frame.pivot(index="model", columns="subset", values=metric)
        pivot.columns = pd.MultiIndex.from_product([[metric], pivot.columns])
        pieces.append(pivot)
    table = pd.concat(pieces, axis=1)
    order = [m for m in MODEL_ORDER if m in table.index] + [
        m for m in table.index if m not in MODEL_ORDER
    ]
    return table.loc[order]


def _fmt(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{value:,.{digits}f}"


def markdown_table(
    frame: pd.DataFrame,
    metric: str,
    digits: int = 2,
    subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004"),
    highlight_best: bool = True,
) -> str:
    """One metric, models down the side, all four subsets across."""
    frame = _order_models(frame)
    pivot = frame.pivot(index="model", columns="subset", values=metric)
    present = [s for s in subsets if s in pivot.columns]
    pivot = pivot.reindex(columns=present)
    order = [m for m in MODEL_ORDER if m in pivot.index] + [
        m for m in pivot.index if m not in MODEL_ORDER
    ]
    pivot = pivot.loc[order]

    best = pivot.min(axis=0) if highlight_best else None
    header = "| model | " + " | ".join(present) + " |"
    rule = "|:---|" + "---:|" * len(present)
    lines = [header, rule]
    for model, row in pivot.iterrows():
        cells = []
        for subset in present:
            text = _fmt(row[subset], digits)
            if best is not None and np.isfinite(row[subset]) and row[subset] == best[subset]:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def baseline_gap(frame: pd.DataFrame, baseline: str = "last_cycle_ridge", metric: str = "test_rmse") -> pd.DataFrame:
    """How much each model actually buys over the ridge baseline, per subset.

    Reported prominently on purpose. If the gap is small, that is the finding.
    """
    pivot = frame.pivot(index="model", columns="subset", values=metric)
    if baseline not in pivot.index:
        raise KeyError(f"baseline {baseline!r} not in results")
    reference = pivot.loc[baseline]
    relative = (pivot - reference) / reference * 100.0
    return relative.drop(index=baseline)
