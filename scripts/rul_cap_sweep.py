"""Sensitivity of the benchmark to the piecewise-linear RUL cap (R_early).

R_early = 125 is inherited from the literature without much argument. It is a
hyperparameter: it decides how much of an engine's life the model is told to
treat as indistinguishable from new. Sweeping it and plotting RMSE and the NASA
score per subset costs one afternoon and turns an inherited constant into a
justified choice -- and the two metrics do not agree about where the optimum is,
which is the interesting part.

    python scripts/rul_cap_sweep.py --caps 100 110 120 125 130 140 150
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from timeonwing.data.loader import SUBSETS  # noqa: E402
from timeonwing.evaluation import metrics as M  # noqa: E402
from timeonwing.experiments.pipeline import WindowConfig, build_bundle  # noqa: E402
from timeonwing.models.base import FitContext, build_model  # noqa: E402
from timeonwing.style import PALETTE, SERIES, use_style  # noqa: E402

log = logging.getLogger("rul_cap_sweep")


def sweep(caps: list[int], subsets: list[str], raw_root: str, models: list[str], seed: int) -> pd.DataFrame:
    rows = []
    for subset in subsets:
        for cap in caps:
            bundle = build_bundle(
                subset, raw_root=raw_root, rul_cap=cap, window=WindowConfig(), seed=seed
            )
            fit_windows, val_windows = bundle.internal_split(0.2, seed)
            ctx = FitContext(train=fit_windows, val=val_windows, rul_cap=cap, seed=seed)
            for name in models:
                model = build_model(name).fit(ctx)
                predictions = model.predict(bundle.test_windows)
                assert bundle.test_windows.rul_true is not None
                point = M.evaluate_point(bundle.test_windows.rul_true, predictions)
                rows.append({"subset": subset, "rul_cap": cap, "model": name, **point.as_dict()})
                log.info(
                    "%s cap=%d %s: RMSE %.2f NASA %.0f", subset, cap, name, point.rmse, point.nasa_score
                )
    return pd.DataFrame(rows)


def plot(frame: pd.DataFrame, out: Path, model: str) -> None:
    subset_frame = frame[frame["model"] == model]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharex=True)
    for column, subset in enumerate(SUBSETS):
        block = subset_frame[subset_frame["subset"] == subset].sort_values("rul_cap")
        if block.empty:
            continue
        best_rmse = block.loc[block["rmse"].idxmin(), "rul_cap"]
        best_score = block.loc[block["nasa_score"].idxmin(), "rul_cap"]
        axes[0, column].plot(block["rul_cap"], block["rmse"], color=SERIES[0], marker="o", ms=3)
        axes[0, column].axvline(best_rmse, color=PALETTE["muted"], ls=":", lw=1)
        axes[1, column].plot(block["rul_cap"], block["nasa_score"], color=SERIES[1], marker="o", ms=3)
        axes[1, column].axvline(best_score, color=PALETTE["muted"], ls=":", lw=1)
        axes[0, column].set_title(subset, loc="left")
        axes[1, column].set_xlabel("R_early [cycles]")
    axes[0, 0].set_ylabel("RMSE [cycles]")
    axes[1, 0].set_ylabel("NASA score")
    fig.suptitle(
        f"RUL CAP SENSITIVITY — {model}; dotted rule marks each metric's own optimum", y=1.0
    )
    fig.savefig(out / "rul_cap_sweep.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--caps", type=int, nargs="*", default=[100, 110, 120, 125, 130, 140, 150])
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    ap.add_argument("--models", nargs="*", default=["last_cycle_ridge", "lightgbm"])
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    ap.add_argument("--figures", type=Path, default=Path("results/figures"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("timeonwing.data").setLevel(logging.WARNING)
    use_style()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    frame = sweep(args.caps, args.subsets, args.raw_root, args.models, args.seed)
    frame.to_csv(args.out / "rul_cap_sweep.csv", index=False)
    plot(frame, args.figures, "lightgbm" if "lightgbm" in args.models else args.models[0])
    log.info("wrote %s", args.out / "rul_cap_sweep.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
