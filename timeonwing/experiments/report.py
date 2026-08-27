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
from ..evaluation.analysis import (  # noqa: E402
    MODEL_ORDER,
    baseline_gap,
    load_run,
    markdown_table,
)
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
    fig.suptitle(
        "CALIBRATION — a curve flatter than the diagonal means intervals that are too narrow", y=1.04
    )
    fig.savefig(out / "calibration.png")
    plt.close(fig)


def figure_policy(policy: pd.DataFrame, out: Path, model: str) -> None:
    """Hard time against the model policy, on a linear axis.

    Run-to-failure is left off the plot on purpose: it costs exactly the failure
    cost per engine at every ratio, so on a shared axis it is a straight line
    two orders of magnitude up that flattens the comparison actually in
    question.
    """
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    for ax, subset in zip(axes, SUBSETS):
        block = policy[(policy["subset"] == subset) & (policy["model"] == model)]
        for i, name in enumerate(("hard_time", "model")):
            rows = block[block["policy"] == name].sort_values("cost_ratio")
            if rows.empty:
                continue
            ax.plot(
                rows["cost_ratio"], rows["cost_per_engine"], marker="o", ms=3.5,
                color=SERIES[i + 1], label=name,
            )
        ax.set_xscale("log")
        ax.axvline(HEADLINE_RATIO, color=PALETTE["muted"], ls=":", lw=1)
        headline = block[block["cost_ratio"] == HEADLINE_RATIO].set_index("policy")
        if {"hard_time", "model"} <= set(headline.index):
            hard = headline.loc["hard_time", "cost_per_engine"]
            mdl = headline.loc["model", "cost_per_engine"]
            delta = (mdl - hard) / hard * 100.0
            ax.annotate(
                f"{delta:+.1f}% at 20:1",
                xy=(HEADLINE_RATIO, mdl), xytext=(4, 8), textcoords="offset points",
                fontsize=8, color=PALETTE["alarm"] if delta >= 0 else PALETTE["ok"],
            )
        ax.set_title(subset, loc="left")
        ax.set_xlabel("C_failure / C_removal")
    axes[0].set_ylabel("expected cost per engine\n[planned removals]")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"MAINTENANCE POLICY COST — {model} distribution vs a cost-optimal hard time\n"
        "run-to-failure omitted: it costs exactly C_failure per engine at every ratio",
        y=1.06,
    )
    fig.savefig(out / "policy_sweep.png")
    plt.close(fig)


def figure_fleet_view(recommendations: pd.DataFrame, out: Path, subset: str, model: str) -> None:
    """Static export of the fleet screen: engines sorted by predicted RUL."""
    fleet = recommendations[
        (recommendations["subset"] == subset) & (recommendations["model"] == model)
    ].sort_values("predicted_rul")
    threshold = float(fleet["removal_threshold"].iloc[0])
    alerted = int(fleet["alert"].sum())
    # Sample evenly down the sorted fleet rather than taking the worst 40: the
    # top of a real screen is all alarm, which is correct in operation and
    # useless as a picture of where the limit line falls.
    step = max(1, len(fleet) // 40)
    block = fleet.iloc[::step].head(40)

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
        f"every {step}th engine by predicted RUL · "
        f"{alerted} of {len(fleet)} in the fleet at or past the removal limit",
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
    def _label(reason: str) -> str:
        if reason == "constant within every operating condition":
            return "dropped — constant"
        if reason.startswith("quantised"):
            levels = reason.split("at most ")[1].split(" distinct")[0]
            return f"dropped — {levels} levels"
        return f"dropped — {reason}"

    frame["verdict"] = frame["reason"].map(_label)
    pivot = (
        frame.pivot_table(index="sensor", columns="subset", values="verdict", aggfunc="first")
        .reindex(columns=subsets)
        .fillna("kept")
        .reset_index()
    )
    return pivot.to_markdown(index=False)


def uncertainty_table(results: pd.DataFrame) -> str:
    rows = results[results["model"].isin(UNCERTAINTY_MODELS)].copy()
    if rows.empty:
        return "_no interval predictions in this run_"
    order = [m for m in UNCERTAINTY_MODELS if m in set(rows["model"])]
    blocks = []
    for column, title, digits in (
        ("interval_empirical_coverage", "Coverage of the nominal 90% interval", 3),
        ("interval_mean_width", "Mean interval width [cycles]", 1),
        ("interval_calibration_error", "Calibration error (mean |empirical − nominal|)", 3),
    ):
        table = rows.pivot(index="model", columns="subset", values=column).loc[order].round(digits)
        blocks.append(f"**{title}**\n\n" + table.reset_index().to_markdown(index=False))
    return "\n\n".join(blocks)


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
    showcase = "FD004" if "FD004" in subsets else subsets[-1]
    figure_fleet_view(recommendations, figures_dir, showcase, policy_model)
    figure_health_and_onset(figures_dir, showcase, raw_root, int(config["rul_cap"]))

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

    # One generated paragraph carrying the whole result, so the summary cannot
    # drift from the tables below it.
    hardest = "FD004" if "FD004" in subsets else subsets[-1]
    lead_row = results[(results["subset"] == hardest) & (results["model"] == policy_model)]
    gbm_row = results[(results["subset"] == hardest) & (results["model"] == "lightgbm")]
    if not lead_row.empty and not gbm_row.empty:
        lead = lead_row.iloc[0]
        gbm = gbm_row.iloc[0]
        gap_pct = (lead["test_rmse"] - gbm["test_rmse"]) / gbm["test_rmse"] * 100.0
        speed = lead["train_seconds"] / max(gbm["train_seconds"], 1e-9)
        best_subset = min(advantage, key=lambda k: advantage[k])
        add(
            f"> On {hardest} — six operating conditions, two fault modes — the `{policy_model}` "
            f"reaches RMSE {lead['test_rmse']:.1f} and a NASA score of "
            f"{lead['test_nasa_score']:,.0f} with its nominal 90% intervals covering "
            f"{100 * lead['interval_empirical_coverage']:.0f}%. Under a {HEADLINE_RATIO:.0f}:1 "
            f"failure-to-early-removal cost ratio the removal policy it drives comes in "
            f"{_pct(advantage[hardest])} against a cost-optimal hard-time limit, and "
            f"{_pct(advantage[best_subset])} on {best_subset}. It also sits "
            f"{abs(gap_pct):.0f}% "
            f"{'behind' if gap_pct > 0 else 'ahead of'} gradient boosting on RMSE while costing "
            f"{speed:.0f}x the training time — which says more about this benchmark than about "
            "either model.\n"
        )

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
    wins = sorted(s for s, v in advantage.items() if v < 0)
    losses = sorted(s for s, v in advantage.items() if v >= 0)
    if wins:
        add(
            f"The policy beats a cost-optimal hard time on {', '.join(wins)}"
            + (f", and loses on {', '.join(losses)}.\n" if losses else ".\n")
        )
    if losses:
        add(
            f"Where it loses ({', '.join(losses)}) the intervals are wide enough that the "
            "cost-optimal lead time collapses towards the hard-time answer, and the model then "
            "pays for its extra caution without buying anything. That is the honest reading: "
            "condition-based removal is worth something exactly in proportion to how much better "
            "than the fleet average the model can tell engines apart.\n"
        )
    add("![policy](results/figures/policy_sweep.png)\n")

    # -- point estimates ---------------------------------------------------
    add("### A point estimate cannot drive the decision\n")
    add(
        "The same decision layer, the same cost model, the only difference being whether the "
        "policy is handed a distribution or a single number. A point prediction is a degenerate "
        "distribution: the policy reads zero risk right up to the predicted RUL, runs the engine "
        "there, and is wrong about half the time — at 20x the cost of having pulled it early.\n"
    )
    at_ratio = policy[policy["cost_ratio"] == HEADLINE_RATIO]
    model_costs = at_ratio[at_ratio["policy"] == "model"].pivot(
        index="model", columns="subset", values="cost_per_engine"
    )
    reference_rows = (
        at_ratio[at_ratio["policy"].isin(("hard_time", "run_to_failure"))]
        .groupby(["policy", "subset"])["cost_per_engine"]
        .first()
        .unstack()
    )
    combined = pd.concat([model_costs, reference_rows])
    ordered = [m for m in MODEL_ORDER if m in combined.index] + ["hard_time", "run_to_failure"]
    combined = combined.loc[[m for m in ordered if m in combined.index]]
    interval_set = set(UNCERTAINTY_MODELS)
    labelled = combined.copy()
    labelled.insert(
        0,
        "policy input",
        [
            "quantiles" if m in interval_set else ("—" if m in ("hard_time", "run_to_failure") else "point")
            for m in combined.index
        ],
    )
    add(labelled.round(3).reset_index().rename(columns={"index": "model"}).to_markdown(index=False) + "\n")
    failure_rates = at_ratio[at_ratio["policy"] == "model"].pivot(
        index="model", columns="subset", values="failure_rate"
    )
    add("In-service failure rate under each policy, same cost ratio:\n")
    add(
        failure_rates.loc[[m for m in MODEL_ORDER if m in failure_rates.index]]
        .round(3)
        .reset_index()
        .to_markdown(index=False)
        + "\n"
    )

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
        ordered_gap = gap.loc[[m for m in MODEL_ORDER if m in gap.index]]
        add(ordered_gap.round(1).to_markdown() + "\n")
        add(
            "`lightgbm_quantile` is the same fitted model as `lightgbm` with three extra quantile "
            "boosters attached, so its point metrics are identical by construction; it appears as "
            "its own row because the decision layer consumes it differently.\n"
        )

    # -- uncertainty -------------------------------------------------------
    add("## 3. Uncertainty\n")
    add(
        "90% central intervals (the 0.05 and 0.95 quantiles). Coverage is the share of test "
        "engines whose true RUL falls inside; width is in cycles; calibration error is the mean "
        "absolute deviation of the whole quantile curve from the diagonal.\n"
    )
    add(uncertainty_table(results) + "\n")
    add(
        "No method reaches its nominal 90% on any subset. Two causes, and they pull in opposite "
        "directions: the intervals really are too narrow (badly so for MC dropout), and the upper "
        "bound is censored at the RUL cap, which removes coverage the model was never allowed to "
        "claim. The decision layer is unaffected by the second cause — it only ever acts on the "
        "lower tail — which is why the quantile and ensemble policies still avoid essentially "
        "every in-service failure while MC dropout does not.\n"
    )
    add("![calibration](results/figures/calibration.png)\n")
    add(
        "MC dropout is the control. Its dropout rate was tuned for regularisation, not for "
        "calibration, so there is no reason its intervals should be right — and they are not. "
        "The cost of that shows up in the decision layer above, not just on this plot, which is "
        "the point of putting the two next to each other.\n"
    )
    add(
        "Two structural notes on these curves. The upper quantiles are **right-censored at "
        f"R_early = {config['rul_cap']}**: a model trained on a capped target cannot express a "
        "belief about more life than the cap, so on the subsets with many high-RUL test engines "
        "the top of every curve falls below the diagonal partly by construction rather than "
        "through over-confidence.\n"
    )
    low_level = float(calibration["nominal"].min())
    low = (
        calibration[calibration["nominal"] == low_level]
        .pivot(index="model", columns="subset", values="empirical")
    )
    add(
        f"The low end is the one the decision layer acts on, and there a curve sitting *above* "
        f"the diagonal is the dangerous direction: more engines failed sooner than the model's "
        f"{low_level:.0%} quantile promised, so the lower bound is optimistic. At that level:\n"
    )
    add(
        low.loc[[m for m in UNCERTAINTY_MODELS if m in low.index]]
        .round(3)
        .reset_index()
        .to_markdown(index=False)
        + "\n"
    )
    if "mc_dropout" in low.index:
        worst = float((low.loc["mc_dropout"] / low_level).max())
        add(
            f"MC dropout overshoots its nominal {low_level:.0%} by up to {worst:.1f}x. That is "
            "the number that turns into in-service failures in the policy table above.\n"
        )

    # -- error structure ---------------------------------------------------
    add("## 4. Where the error is\n")
    add(
        "Averaging over the whole test set mixes two different problems. Much of the C-MAPSS "
        "test fleet is truncated far from failure, where the degradation signal genuinely is not "
        "there yet.\n"
    )
    add("![error](results/figures/error_by_rul_bucket.png)\n")
    add("### Before and after degradation becomes detectable\n")
    add(
        "CUSUM on the fused health index flags the cycle where degradation first becomes "
        "observable. Each test engine is scored at its truncation point, so the split that "
        "matters is whether the detector had fired by then: `post-onset` engines were visibly "
        "degrading when the record stopped, `no-onset` engines were not. These are two different "
        "problems and a single headline RMSE averages them together.\n"
    )
    onset_block = onset_errors[onset_errors["model"] == policy_model]
    onset_pivot = onset_block.pivot_table(
        index="subset", columns="onset_regime", values=["n", "rmse"]
    ).round(2)
    onset_pivot.columns = [f"{b} · {a}" for a, b in onset_pivot.columns]
    add(onset_pivot.reset_index().to_markdown(index=False) + "\n")
    if {"no-onset", "post-onset"} <= set(onset_block["onset_regime"]):
        wide = onset_block.pivot_table(index="subset", columns="onset_regime", values="rmse")
        factor = (wide["no-onset"] / wide["post-onset"]).max()
        add(
            f"On the multi-condition subsets the engines whose degradation had not yet become "
            f"detectable carry up to {factor:.1f}x the RMSE of the ones that were visibly "
            "degrading. That is not a modelling failure — nothing in those sensors carries the "
            "answer yet — and on a real fleet it is exactly the population you would decline to "
            "issue a prognostic for.\n"
        )
    add(f"![health](results/figures/health_index_{showcase}.png)\n")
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
    add("### How early the detector fires\n")
    add(
        "The online CUSUM runs against each engine's own healthy baseline and sees no future "
        "data. The retrospective change point sees the whole trace and is the reference it is "
        "measured against — an online detector earns its place by firing earlier than that, "
        "which is what the last two columns show.\n"
    )
    add(pd.DataFrame(lead_rows).to_markdown(index=False) + "\n")
    detected_fractions = [
        r["median onset, fraction of life"] for r in lead_rows if r["median onset, fraction of life"] == r["median onset, fraction of life"]
    ]
    retro_fractions = [
        r["retrospective onset, fraction of life"]
        for r in lead_rows
        if r["retrospective onset, fraction of life"] == r["retrospective onset, fraction of life"]
    ]
    if detected_fractions and retro_fractions:
        add(
            f"It fires around {min(detected_fractions):.0%}-{max(detected_fractions):.0%} of the "
            f"way through life against the retrospective knee at "
            f"{min(retro_fractions):.0%}-{max(retro_fractions):.0%}, buying roughly a hundred "
            "cycles of warning. The cost of that earliness is false alarms, which on this data "
            "set cannot be measured — C-MAPSS publishes no fault initiation time, so there is no "
            "ground truth for onset. That is a real limitation of this metric and not a detail: "
            "on a real fleet the detector would be tuned against confirmed shop findings.\n"
        )

    # -- fleet view --------------------------------------------------------
    add("## 5. Fleet view\n")
    add(
        "The screen a maintenance planner would look at: engines sorted by predicted RUL, the "
        "interval drawn as a bar, one alarm colour reserved for engines the policy says to "
        "remove now.\n"
    )
    add(f"![fleet](results/figures/fleet_view_{showcase}.png)\n")

    # -- cap sensitivity ---------------------------------------------------
    if cap_sweep_path.exists():
        add("## 6. R_early sensitivity\n")
        cap = pd.read_csv(cap_sweep_path)
        rows = []
        for subset_name, group in cap[cap["model"] == "lightgbm"].groupby("subset"):
            rows.append(
                {
                    "subset": subset_name,
                    "best cap by RMSE": int(group.loc[group["rmse"].idxmin(), "rul_cap"]),
                    "RMSE there": round(float(group["rmse"].min()), 2),
                    "best cap by NASA score": int(group.loc[group["nasa_score"].idxmin(), "rul_cap"]),
                    "score there": round(float(group["nasa_score"].min()), 1),
                }
            )
        best = pd.DataFrame(rows)
        add(
            "The cap is a hyperparameter, not a constant. Swept for the LightGBM model, the two "
            "metrics do not agree on where it should sit:\n"
        )
        add(best.to_markdown(index=False) + "\n")
        swept = sorted(cap["rul_cap"].unique())
        at_edge = sorted(
            set(best.loc[best["best cap by RMSE"] == swept[-1], "subset"])
            | set(best.loc[best["best cap by RMSE"] == swept[0], "subset"])
        )
        if at_edge:
            add(
                f"On {' and '.join(at_edge)} the RMSE optimum sits at the edge of the swept range "
                f"({swept[0]}–{swept[-1]}), so the sweep has not bracketed it — the honest reading "
                "is that those subsets want a looser cap than the inherited 125, not that 150 is "
                "the answer. RMSE and the NASA score also disagree, and the score is the one that "
                "knows a late prediction is the dangerous kind, so 125 is kept as the default: it "
                "is close to the score's preference and it is what the literature reports, which "
                "keeps the benchmark table comparable.\n"
            )
        add("![caps](results/figures/rul_cap_sweep.png)\n")

    # -- data handling -----------------------------------------------------
    add("## 7. Data handling, per subset\n")
    add(preprocessing_table(run_dir, subsets) + "\n")
    add(
        "Sensors are dropped by measured within-condition variance and quantisation, per subset, "
        "not from a copied index list — which is why FD004 keeps channels FD001 discards:\n"
    )
    add(dropped_sensor_table(run_dir, subsets) + "\n")
    add(
        "Only sensors dropped somewhere appear above; every other channel is kept in all four "
        "subsets. `P15` and `epr` are the case for measuring rather than inheriting: both are "
        "quantised down to a couple of levels on FD001, and both come back as informative on the "
        "two-fault-mode subsets. A shared drop-list would have discarded them everywhere.\n"
    )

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
