"""The benchmark runner.

One command reproduces the whole table:

    python -m timeonwing.experiments.run --config experiments/configs/benchmark.yaml

Every model on every subset is fitted on unit-grouped data, scored by
:mod:`timeonwing.evaluation.metrics`, and written to ``results/runs/<name>/`` as
JSON. The report is generated from those artifacts, so a number in the README
cannot drift away from the code that produced it.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.windows import WindowSet, grouped_kfold, sample_truncations
from ..evaluation import metrics as M
from ..models.base import FitContext, build_model
from .config import ModelSpec, RunConfig, load_config
from .pipeline import SubsetBundle, build_bundle

log = logging.getLogger("timeonwing.run")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional; the data and evaluation packages never import it
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
def _fit_once(spec: ModelSpec, ctx: FitContext):
    model = build_model(spec.name, **spec.params)
    started = time.perf_counter()
    model.fit(ctx)
    model.train_seconds = time.perf_counter() - started
    return model


def cross_validate(
    spec: ModelSpec, bundle: SubsetBundle, config: RunConfig
) -> dict | None:
    """Unit-grouped CV on the training fleet, scored at sampled truncations.

    The folds group on engine id, and the held-out engines are cut at random
    cycles rather than scored at every cycle, so validation looks like the test
    protocol instead of over-weighting early life.
    """
    if not spec.cv or config.validation.n_splits < 2:
        return None
    scores: list[dict] = []
    for fold, (fit_units, val_units) in enumerate(
        grouped_kfold(bundle.train_units, config.validation.n_splits)
    ):
        fold_train = bundle.train_windows.for_units(fit_units)
        fold_val_full = bundle.train_windows.for_units(val_units)
        fold_val = sample_truncations(
            fold_val_full, config.validation.truncations_per_unit, seed=config.seed + fold
        )
        # Early stopping needs its own held-out engines, drawn from the fold's
        # training engines only.
        inner_fit_units, inner_val_units = _inner_split(fold_train, config, fold)
        ctx = FitContext(
            train=fold_train.for_units(inner_fit_units),
            val=fold_train.for_units(inner_val_units),
            rul_cap=config.rul_cap,
            seed=config.seed + fold,
        )
        model = _fit_once(spec, ctx)
        preds = model.predict(fold_val)
        assert fold_val.rul_true is not None and fold_val.y is not None
        # Scored against the *capped* target. Held-out training engines are cut
        # at random cycles, so a cut early in life has an uncapped RUL of 300+
        # that no capped model can express and that the NASA score's exponential
        # turns into a meaningless number. The published test set does not have
        # that problem -- it is already truncated near failure -- so the test
        # metrics below are computed against the uncapped truth.
        point = M.evaluate_point(fold_val.y, preds)
        row = point.as_dict()
        row["rmse_uncapped"] = M.rmse(fold_val.rul_true, preds)
        scores.append(row)
    frame = pd.DataFrame(scores)
    summary = {f"{k}_mean": float(frame[k].mean()) for k in frame.columns}
    summary.update({f"{k}_std": float(frame[k].std(ddof=0)) for k in ("rmse", "nasa_score_per_engine")})
    summary["n_folds"] = len(scores)
    summary["target"] = "capped"
    return summary


def _inner_split(windows: WindowSet, config: RunConfig, seed_offset: int = 0):
    from ..data.windows import grouped_train_val_split

    return grouped_train_val_split(
        np.unique(windows.units), config.validation.val_fraction, config.seed + 100 + seed_offset
    )


def evaluate_on_test(
    spec: ModelSpec, bundle: SubsetBundle, config: RunConfig
) -> dict:
    """Fit on the whole training fleet, predict the published test set once."""
    fit_units, val_units = _inner_split(bundle.train_windows, config)
    ctx = FitContext(
        train=bundle.train_windows.for_units(fit_units),
        val=bundle.train_windows.for_units(val_units),
        rul_cap=config.rul_cap,
        seed=config.seed,
    )
    model = _fit_once(spec, ctx)

    test = bundle.test_windows
    assert test.rul_true is not None and test.y is not None
    predictions = model.predict(test)

    payload: dict = {
        "subset": bundle.name,
        "model": spec.label,
        "registry_name": spec.name,
        "params": spec.params,
        "train_seconds": model.train_seconds,
        "window_length": bundle.policy.length,
        "n_train_windows": len(ctx.train),
        # Primary metrics are against the uncapped published truth: that is the
        # quantity a planner needs, and capping the *evaluation* target as well
        # as the training label quietly deletes the hardest engines.
        "test": M.evaluate_point(test.rul_true, predictions).as_dict(),
        # Secondary: the capped comparison much of the literature reports.
        "test_capped": M.evaluate_point(test.y, predictions).as_dict(),
    }

    frame = pd.DataFrame(
        {
            "unit": test.units,
            "cycle": test.cycles,
            "true_rul": test.rul_true,
            "true_rul_capped": test.y,
            "predicted_rul": predictions,
        }
    )

    if spec.quantiles:
        if not getattr(model, "supports_quantiles", False):
            raise ValueError(f"model {spec.name!r} cannot produce quantiles")
        fit_quantiles = getattr(model, "fit_quantiles", None)
        if callable(fit_quantiles):
            fit_quantiles(ctx, spec.quantiles)
        quantile_predictions = model.predict_quantiles(test, spec.quantiles)
        levels = sorted(quantile_predictions)
        lower, upper = quantile_predictions[levels[0]], quantile_predictions[levels[-1]]
        nominal = levels[-1] - levels[0]
        payload["intervals"] = {
            "quantiles": [float(q) for q in levels],
            **M.evaluate_interval(test.rul_true, lower, upper, nominal=nominal).as_dict(),
            "calibration_error": M.calibration_error(test.rul_true, quantile_predictions),
        }
        for q in levels:
            frame[f"q{int(round(q * 100)):02d}"] = quantile_predictions[q]

    payload["_predictions"] = frame
    return payload


# ---------------------------------------------------------------------------
def run(config: RunConfig) -> Path:
    set_seed(config.seed)
    out_dir = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config.as_dict(), indent=2, default=str))

    summary_rows: list[dict] = []
    for subset_name in config.subsets:
        bundle = build_bundle(
            subset_name,
            raw_root=config.raw_root,
            rul_cap=config.rul_cap,
            window=config.window,
            use_health_index=config.use_health_index,
            seed=config.seed,
        )
        subset_dir = out_dir / "subsets" / subset_name
        (subset_dir / "models").mkdir(parents=True, exist_ok=True)
        (subset_dir / "preprocessing.json").write_text(
            json.dumps(bundle.preprocessing_report(), indent=2, default=str)
        )

        for spec in config.models:
            log.info("[%s] %s", subset_name, spec.label)
            payload = evaluate_on_test(spec, bundle, config)
            payload["cv"] = cross_validate(spec, bundle, config)
            predictions = payload.pop("_predictions")
            if config.save_predictions:
                pred_dir = subset_dir / "predictions"
                pred_dir.mkdir(parents=True, exist_ok=True)
                predictions.to_csv(pred_dir / f"{spec.label}.csv", index=False)
            (subset_dir / "models" / f"{spec.label}.json").write_text(
                json.dumps(payload, indent=2, default=str)
            )
            log.info(
                "  RMSE %.2f | NASA %.0f | %.1fs",
                payload["test"]["rmse"], payload["test"]["nasa_score"], payload["train_seconds"],
            )
            summary_rows.append(
                {
                    "subset": subset_name,
                    "model": spec.label,
                    "rmse": payload["test"]["rmse"],
                    "nasa_score": payload["test"]["nasa_score"],
                    "train_seconds": payload["train_seconds"],
                }
            )

    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2))
    log.info("wrote %s", out_dir)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--subsets", nargs="*", default=None)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    overrides: dict = {}
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.subsets:
        overrides["subsets"] = tuple(args.subsets)
    if args.out_root:
        overrides["out_root"] = args.out_root
    config = load_config(args.config, **overrides)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
