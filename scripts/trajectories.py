"""Precompute RUL prediction trajectories for the dashboard's unit drill-down.

The plot most C-MAPSS projects omit: how the estimate for one engine evolved as
more of its history arrived, and whether the interval actually narrowed as
failure approached. Computing it needs predictions at every cycle of an engine,
not just at its truncation point, so it is precomputed here (a LightGBM
quantile refit, seconds per subset) and written as a run artifact.

    python scripts/trajectories.py --run results/runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from timeonwing.data.loader import SUBSETS
from timeonwing.experiments.pipeline import WindowConfig, build_bundle
from timeonwing.models.base import FitContext, build_model

log = logging.getLogger("trajectories")

QUANTILES = (0.05, 0.1, 0.5, 0.9, 0.95)


def select_units(bundle, n_units: int, seed: int) -> np.ndarray:
    """The engines closest to removal, plus a random sample of the rest.

    The dashboard needs both: the ones a planner would open first, and a few
    healthy ones to show what a quiet trace looks like.
    """
    end_rul = bundle.raw.test_rul.sort_values()
    urgent = end_rul.index[: n_units // 2].to_numpy()
    remaining = np.setdiff1d(end_rul.index.to_numpy(), urgent)
    rng = np.random.default_rng(seed)
    sample = rng.choice(remaining, size=min(n_units - urgent.size, remaining.size), replace=False)
    return np.sort(np.concatenate([urgent, sample]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("results/runs/benchmark"))
    ap.add_argument("--subsets", nargs="*", default=list(SUBSETS))
    ap.add_argument("--n-units", type=int, default=40)
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("timeonwing.data").setLevel(logging.WARNING)

    config = json.loads((args.run / "config.json").read_text())
    window = WindowConfig(**config["window"])
    rul_cap = int(config["rul_cap"])
    seed = int(config["seed"])

    for subset in args.subsets:
        bundle = build_bundle(
            subset, raw_root=args.raw_root, rul_cap=rul_cap, window=window, seed=seed
        )
        fit_windows, val_windows = bundle.internal_split(
            config["validation"]["val_fraction"], seed
        )
        ctx = FitContext(train=fit_windows, val=val_windows, rul_cap=rul_cap, seed=seed)
        model = build_model("lightgbm").fit(ctx)
        model.fit_quantiles(ctx, QUANTILES)

        units = select_units(bundle, args.n_units, seed)
        all_windows = bundle.test_windows_all_cycles()
        selected = all_windows.for_units(units)
        predictions = model.predict(selected)
        quantiles = model.predict_quantiles(selected, QUANTILES)

        frame = pd.DataFrame(
            {
                "unit": selected.units,
                "cycle": selected.cycles,
                "true_rul": selected.rul_true,
                "predicted_rul": predictions,
                **{f"q{int(round(q * 100)):02d}": values for q, values in quantiles.items()},
            }
        )
        out = args.run / "subsets" / subset / "trajectories"
        out.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out / "lightgbm_quantile.csv", index=False)
        log.info("%s: %d rows for %d engines", subset, len(frame), len(units))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
