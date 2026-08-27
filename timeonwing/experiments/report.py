"""Generate RESULTS.md and the report figures from run artifacts.

Nothing here is hand-typed. Every number in the report is read back out of the
JSON and CSV a run produced, so the document cannot drift away from the code.

    python -m timeonwing.experiments.report --run results/runs/benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..data.loader import SUBSETS, channel_symbol  # noqa: E402
from ..evaluation.analysis import baseline_gap, load_run, markdown_table  # noqa: E402
from ..style import PALETTE, SERIES, use_style  # noqa: E402

log = logging.getLogger("timeonwing.report")

UNCERTAINTY_MODELS = ("lightgbm_quantile", "deep_ensemble", "mc_dropout")
HEADLINE_RATIO = 20.0


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_model_comparison(results: pd.DataFrame, out: Path) -> None:
    models = [m for m in results["model"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    for ax, metric, label in (
        (axes[0], "test_rmse", "RMSE [cycles]"),
        (axes[1], "test_nasa_score_per_engine", "NASA score per engine"),
    ):
        pivot = results.pivot(index="model", columns="subset", values=metric).reindex(models)
        width = 0.8 / len(pivot.columns)
        positions = np.arange(len(pivot))
        for i, subset in enumerate(pivot.columns):
            ax.bar(
                positions + i * width, pivot[subset], width=width,
                color=SERIES[i % len(SERIES)], label=subset,
            )
        ax.set_xticks(positions + 0.4 - width / 2)
        ax.set_xticklabels(pivot.index, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(label)
        ax.set_yscale("log" if metric.endswith("per_engine") else "linear")
    axes[0].legend(ncol=4, fontsize=7)
    fig.suptitle("MODEL LADDER — all four subsets, RMSE and NASA score", y=1.02)
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)


def figure_error_structure(buckets: pd.DataFrame, out: Path, models: tuple[str, ...]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, subset in zip(axes, SUBSETS):
        block = buckets[buckets["subset"] == subset]
        for i, model in enumerate(models):
            rows = block[block["model"] == model]
            if rows.empty:
                continue
            ax.plot(
                range(len(rows)), rows["rmse"], marker="o", ms=3,
                color=SERIES[i % len(SERIES)], label=model,
            )
        labels = block[block["model"] == models[0]]["true_rul_bucket"].tolist()
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([l.strip("[)").replace(".0", "").replace(", ", "–") for l in labels],
                           rotation=45, ha="right", fontsize=7)
        ax.set_title(subset, loc="left")
        ax.set_xlabel("true RUL at truncation")
    axes[0].set_ylabel("RMSE [cycles]")
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "ERROR IS CONCENTRATED WHERE THE ANSWER IS NOT IN THE SENSORS", y=1.04
    )
    fig.savefig(out / "error_by_rul_bucket.png")
    plt.close(fig)


def figure_calibration(calibration: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, subset in zip(axes, SUBSETS):
        block = calibration[calibration["subset"] == subset]
        ax.plot([0, 1], [0, 1], color=PALETTE["muted"], ls="--", lw=1)
        for i, model in enumerate(UNCERTAINTY_MODELS):
            rows = block[block["model"] == model].sort_values("nominal")
            if rows.empty:
                continue
            ax.plot(
                rows["nominal"], rows["empirical"], marker="o", ms=3,
                color=SERIES[i % len(SERIES)], label=model,
            )
        ax.set_title(subset, loc="left")
        ax.set_xlabel("nominal quantile")
    axes[0].set_ylabel("empirical quantile")
    axes[0].legend(fontsize=7)
    fig.suptitle("CALIBRATION — a point below the diagonal means the interval is too narrow", y=1.04)
    fig.savefig(out / "calibration.png")
    plt.close(fig)


def figure_policy(policy: pd.DataFrame, out: Path, model: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=False)
    for ax, subset in zip(axes, SUBSETS):
        block = policy[(policy["subset"] == subset) & (policy["model"] == model)]
        for i, name in enumerate(("run_to_failure", "hard_time", "model")):
            rows = block[block["policy"] == name].sort_values("cost_ratio")
            if rows.empty:
                continue
            ax.plot(
                rows["cost_ratio"], rows["cost_per_engine"], marker="o", ms=3,
                color=SERIES[i % len(SERIES)], label=name,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axvline(HEADLINE_RATIO, color=PALETTE["muted"], ls=":", lw=1)
        ax.set_title(subset, loc="left")
        ax.set_xlabel("C_failure / C_removal")
    axes[0].set_ylabel("expected cost per engine\n[planned removals]")
    axes[0].legend(fontsize=7)
    fig.suptitle(
        f"MAINTENANCE POLICY COST — {model} predictive distribution vs the two standard policies",
        y=1.03,
    )
    fig.savefig(out / "policy_sweep.png")
    plt.close(fig)


def figure_fleet_view(recommendations: pd.DataFrame, out: Path, subset: str, model: str) -> None:
    """Static export of the fleet screen: engines sorted by predicted RUL."""
    block = recommendations[
        (recommendations["subset"] == subset) & (recommendations["model"] == model)
    ].sort_values("predicted_rul")
    block = block.head(40)
    threshold = float(block["removal_threshold"].iloc[0])

    fig, ax = plt.subplots(figsize=(7.6, 9.2))
    positions = np.arange(len(block))
    for y, (_, row) in zip(positions, block.iterrows()):
        colour = PALETTE["alarm"] if row["alert"] else PALETTE["trace"]
        ax.plot([row["lower_bound"], row["upper_bound"]], [y, y], color=colour, lw=3, alpha=0.85)
        ax.plot(row["predicted_rul"], y, marker="|", ms=10, color=PALETTE["ink"])
        ax.plot(row["true_rul"], y, marker="o", ms=3.2, color=PALETTE["trace_alt"])
    ax.axvline(threshold, color=PALETTE["alarm"], lw=1.2)
    ax.text(
        threshold + 1, len(block) - 0.5, f"REMOVAL LIMIT {threshold:.0f}",
        color=PALETTE["alarm"], fontsize=7, va="top",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels([f"ESN {int(u):03d}" for u in block["unit"]], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("remaining useful life [cycles]")
    ax.set_title(
        f"FLEET STATUS — {subset} · {model} · 80% interval · o = truth\n"
        f"{int(block['alert'].sum())} of {len(block)} shown engines at or past the removal limit",
        loc="left",
    )
    fig.savefig(out / f"fleet_view_{subset}.png")
    plt.close(fig)


def figure_health_and_onset(out: Path, subset: str, raw_root: str, rul_cap: int) -> None:
    from ..experiments.pipeline import WindowConfig, build_bundle
    from ..features.health_index import HEALTH_INDEX_COL
    from ..features.onset import detect_fleet_onsets

    bundle = build_bundle(subset, raw_root=raw_root, rul_cap=rul_cap, window=WindowConfig())
    onsets = detect_fleet_onsets(bundle.train_frame, method="cusum").set_index("unit")
    units = bundle.train_frame["unit"].unique()[:6]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for i, unit in enumerate(units):
        block = bundle.train_frame[bundle.train_frame["unit"] == unit]
        ax.plot(
            block["cycle"], block[HEALTH_INDEX_COL], color=SERIES[i % len(SERIES)],
            label=f"ESN {int(unit):03d}", lw=1.0,
        )
        onset = onsets.loc[unit, "onset_cycle"]
        if pd.notna(onset):
            ax.axvline(float(onset), color=SERIES[i % len(SERIES)], ls=":", lw=0.9, alpha=0.7)
    ax.axhline(1.0, color=PALETTE["muted"], lw=0.8, ls="--")
    ax.axhline(0.0, color=PALETTE["alarm"], lw=0.8)
    ax.set_xlabel("cycle")
    ax.set_ylabel("health index")
    ax.legend(ncol=3, fontsize=7)
    ax.set_title(
        f"{subset} — fused health index with CUSUM onset (dotted); 1 = healthy, 0 = failed",
        loc="left",
    )
    fig.savefig(out / f"health_index_{subset}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def preprocessing_table(run_dir: Path, subsets: list[str]) -> str:
    rows = []
    for subset in subsets:
        payload = json.loads((run_dir / "subsets" / subset / "preprocessing.json").read_text())
        rows.append(
            {
                "subset": subset,
                "train / test units": f"{payload['n_train_units']} / {payload['n_test_units']}",
                "conditions": payload["n_conditions_recovered"],
                "fault modes": len(payload["fault_modes"]),
                "sensors kept": len(payload["sensors_kept"]),
                "sensors dropped": len(payload["sensors_dropped"]),
                "window": payload["window"]["length"],
                "shortest test unit": payload["window"]["min_test_length"],
                "train windows": f"{payload['n_train_windows']:,}",
            }
        )
    frame = pd.DataFrame(rows)
    return frame.to_markdown(index=False)


def dropped_sensor_table(run_dir: Path, subsets: list[str]) -> str:
    rows = []
    for subset in subsets:
        payload = json.loads((run_dir / "subsets" / subset / "preprocessing.json").read_text())
        for entry in payload["sensors_dropped"]:
            rows.append(
                {"subset": subset, "sensor": channel_symbol(entry["sensor"]), "reason": entry["reason"]}
            )
    frame = pd.DataFrame(rows)
    pivot = (
        frame.assign(dropped="dropped")
        .pivot_table(index=["sensor", "reason"], columns="subset", values="dropped", aggfunc="first")
        .fillna("kept")
        .reset_index()
    )
    return pivot.to_markdown(index=False)


def uncertainty_table(results: pd.DataFrame) -> str:
    rows = results[results["model"].isin(UNCERTAINTY_MODELS)].copy()
    if rows.empty:
        return "_no interval predictions in this run_"
    table = rows.pivot_table(
        index="model",
        columns="subset",
        values=["interval_empirical_coverage", "interval_mean_width", "interval_calibration_error"],
    )
    table = table.round(3)
    table.columns = [f"{a.replace('interval_', '')} · {b}" for a, b in table.columns]
    return table.reset_index().to_markdown(index=False)


def policy_table(policy: pd.DataFrame, model: str, ratio: float = HEADLINE_RATIO) -> str:
    block = policy[(policy["model"] == model) & (policy["cost_ratio"] == ratio)]
    table = block.pivot(index="policy", columns="subset", values="cost_per_engine").round(3)
    order = [p for p in ("run_to_failure", "hard_time", "model") if p in table.index]
    return table.loc[order].reset_index().to_markdown(index=False)


def _pct(value: float) -> str:
    return f"{value:+.1f}%"


def build_report(
    run_dir: Path, analysis_dir: Path, figures_dir: Path, out_path: Path, raw_root: str
) -> None:
    config = json.loads((run_dir / "config.json").read_text())
    subsets = list(config["subsets"])
    results = load_run(run_dir)

    policy = pd.read_csv(analysis_dir / "policy_sweep.csv")
    buckets = pd.read_csv(analysis_dir / "error_by_rul_bucket.csv")
    onset_errors = pd.read_csv(analysis_dir / "error_by_onset_regime.csv")
    calibration = pd.read_csv(analysis_dir / "calibration.csv")
    recommendations = pd.read_csv(analysis_dir / "fleet_recommendations.csv")
    onset_summaries = json.loads((analysis_dir / "onset_summary.json").read_text())
    cap_sweep_path = analysis_dir / "rul_cap_sweep.csv"

    # Pick the uncertainty model to lead with: best mean interval score.
    interval_rows = results[results["model"].isin(UNCERTAINTY_MODELS)]
    policy_model = (
        interval_rows.groupby("model")["interval_interval_score"].mean().idxmin()
        if not interval_rows.empty
        else results["model"].iloc[0]
    )

    use_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_model_comparison(results, figures_dir)
    best_point_models = tuple(
        m for m in ("last_cycle_ridge", "lightgbm", "lstm", "deep_ensemble") if m in set(results["model"])
    )
    figure_error_structure(buckets, figures_dir, best_point_models)
    figure_calibration(calibration, figures_dir)
    figure_policy(policy, figures_dir, policy_model)
    figure_fleet_view(recommendations, figures_dir, "FD004" if "FD004" in subsets else subsets[0], policy_model)
    figure_health_and_onset(figures_dir, "FD004" if "FD004" in subsets else subsets[0], raw_root, int(config["rul_cap"]))

    headline = policy[(policy["cost_ratio"] == HEADLINE_RATIO) & (policy["model"] == policy_model)]
    headline_pivot = headline.pivot(index="policy", columns="subset", values="cost_per_engine")
    advantage = {
        subset: float(
            (headline_pivot.loc["model", subset] - headline_pivot.loc["hard_time", subset])
            / headline_pivot.loc["hard_time", subset]
            * 100.0
        )
        for subset in headline_pivot.columns
    }

    gap = baseline_gap(results, "last_cycle_ridge", "test_rmse")
    lgbm_gap = gap.loc["lightgbm"] if "lightgbm" in gap.index else None

    lines: list[str] = []
    add = lines.append
    add("# TIME-ON-WING — results\n")
    add(
        "_Generated by `python -m timeonwing.experiments.report`. Every figure in this document "
        "is read back out of the run artifacts in `results/`; none of it is typed by hand._\n"
    )
    add(f"Run: `{config['run_name']}` · seed {config['seed']} · R_early = {config['rul_cap']} · "
        f"window {config['window']['length']} (padding `{config['window']['padding']}`)\n")

    # -- headline ----------------------------------------------------------
    add("## 1. Headline — the decision, not the regression\n")
    add(
        f"At a {HEADLINE_RATIO:.0f}:1 cost ratio between an unplanned in-service failure and a "
        f"planned early removal, the `{policy_model}` predictive distribution drives a per-engine "
        "removal policy whose expected cost per engine, against a cost-optimal hard-time limit "
        "fitted on the training fleet, is:\n"
    )
    add(
        "| subset | "
        + " | ".join(str(s) for s in headline_pivot.columns)
        + " |\n|:---|"
        + "---:|" * len(headline_pivot.columns)
    )
    for name in ("run_to_failure", "hard_time", "model"):
        if name not in headline_pivot.index:
            continue
        add(
            f"| `{name}` | "
            + " | ".join(f"{headline_pivot.loc[name, s]:.3f}" for s in headline_pivot.columns)
            + " |"
        )
    add(
        "| **model vs hard time** | "
        + " | ".join(_pct(advantage[s]) for s in headline_pivot.columns)
        + " |\n"
    )
    add(
        "Costs are in units of one planned removal. Wasted life is priced explicitly at "
        "`C_removal / mean engine life`, so pulling every engine immediately is not free — "
        "without that term the optimal policy at any cost ratio is to ground the fleet.\n"
    )
    add("![policy](results/figures/policy_sweep.png)\n")

    # -- benchmark ---------------------------------------------------------
    add("## 2. Benchmark — all four subsets, RMSE and the NASA score\n")
    add("RMSE against the published (uncapped) test RUL, in cycles. Lower is better; best per subset in bold.\n")
    add(markdown_table(results, "test_rmse", digits=2) + "\n")
    add("NASA asymmetric score, summed over the subset's test engines.\n")
    add(markdown_table(results, "test_nasa_score", digits=0) + "\n")
    add("NASA score per engine — comparable across subsets of different size.\n")
    add(markdown_table(results, "test_nasa_score_per_engine", digits=2) + "\n")
    add("Training time, seconds (single CPU box, final fit on the full training fleet).\n")
    add(markdown_table(results, "train_seconds", digits=1, highlight_best=False) + "\n")
    add("![models](results/figures/model_comparison.png)\n")

    if lgbm_gap is not None:
        add("### What the ladder actually buys\n")
        add(
            "Change in RMSE relative to the last-cycle ridge baseline, per subset "
            "(negative = better than ridge):\n"
        )
        add(gap.round(1).to_markdown() + "\n")

    # -- uncertainty -------------------------------------------------------
    add("## 3. Uncertainty\n")
    add(
        "90% central intervals (the 0.05 and 0.95 quantiles). Coverage is the share of test "
        "engines whose true RUL falls inside; width is in cycles; calibration error is the mean "
        "absolute deviation of the whole quantile curve from the diagonal.\n"
    )
    add(uncertainty_table(results) + "\n")
    add("![calibration](results/figures/calibration.png)\n")

    # -- error structure ---------------------------------------------------
    add("## 4. Where the error is\n")
    add(
        "Averaging over the whole test set mixes two different problems. Much of the C-MAPSS "
        "test fleet is truncated far from failure, where the degradation signal genuinely is not "
        "there yet.\n"
    )
    add("![error](results/figures/error_by_rul_bucket.png)\n")
    add("### Pre-onset versus post-onset\n")
    add(
        "CUSUM on the fused health index splits each engine's record at the cycle where "
        "degradation first becomes observable. Errors either side of that line:\n"
    )
    onset_pivot = (
        onset_errors[onset_errors["model"] == policy_model]
        .pivot_table(index="subset", columns="onset_regime", values="rmse")
        .round(2)
    )
    add(onset_pivot.reset_index().to_markdown(index=False) + "\n")
    add("![health](results/figures/health_index_FD004.png)\n")
    lead_rows = []
    for entry in onset_summaries:
        lead_rows.append(
            {
                "subset": entry["subset"],
                "detected (train)": f"{entry['train_cusum']['n_detected']}/{entry['train_cusum']['n_units']}",
                "median onset, fraction of life": round(
                    entry["train_cusum"]["median_onset_fraction_of_life"] or float("nan"), 2
                ),
                "median warning before failure [cycles]": entry["train_cusum"]["median_lead_cycles"],
                "retrospective onset, fraction of life": round(
                    entry["train_ruptures_retrospective"]["median_onset_fraction_of_life"] or float("nan"), 2
                ),
            }
        )
    add(pd.DataFrame(lead_rows).to_markdown(index=False) + "\n")

    # -- fleet view --------------------------------------------------------
    add("## 5. Fleet view\n")
    add(
        "The screen a maintenance planner would look at: engines sorted by predicted RUL, the "
        "interval drawn as a bar, one alarm colour reserved for engines the policy says to "
        "remove now.\n"
    )
    add("![fleet](results/figures/fleet_view_FD004.png)\n")

    # -- cap sensitivity ---------------------------------------------------
    if cap_sweep_path.exists():
        add("## 6. R_early sensitivity\n")
        cap = pd.read_csv(cap_sweep_path)
        best = (
            cap[cap["model"] == "lightgbm"]
            .groupby("subset")
            .apply(
                lambda g: pd.Series(
                    {
                        "best cap by RMSE": int(g.loc[g["rmse"].idxmin(), "rul_cap"]),
                        "RMSE there": round(float(g["rmse"].min()), 2),
                        "best cap by NASA score": int(g.loc[g["nasa_score"].idxmin(), "rul_cap"]),
                        "score there": round(float(g["nasa_score"].min()), 1),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )
        add(
            "The cap is a hyperparameter, not a constant. Swept for the LightGBM model, the two "
            "metrics do not agree on where it should sit:\n"
        )
        add(best.to_markdown(index=False) + "\n")
        add("![caps](results/figures/rul_cap_sweep.png)\n")

    # -- data handling -----------------------------------------------------
    add("## 7. Data handling, per subset\n")
    add(preprocessing_table(run_dir, subsets) + "\n")
    add(
        "Sensors are dropped by measured within-condition variance and quantisation, per subset, "
        "not from a copied index list — which is why FD004 keeps channels FD001 discards:\n"
    )
    add(dropped_sensor_table(run_dir, subsets) + "\n")

    out_path.write_text("\n".join(lines) + "\n")
    log.info("wrote %s", out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("results/runs/benchmark"))
    ap.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    ap.add_argument("--figures", type=Path, default=Path("results/figures"))
    ap.add_argument("--out", type=Path, default=Path("RESULTS.md"))
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("timeonwing.data").setLevel(logging.WARNING)
    build_report(args.run, args.analysis, args.figures, args.out, args.raw_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
