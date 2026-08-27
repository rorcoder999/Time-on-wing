"""Exploratory plots and tables written to ``dev_plots/``.

Answers the questions preprocessing decisions depend on: what the operating
conditions look like, which sensors carry signal in which subset, how the
degradation drift shows up after condition-wise scaling, and how much of the
test set sits at a RUL nothing could predict.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from timeonwing.data.conditions import CONDITION_COL  # noqa: E402
from timeonwing.data.loader import SETTING_COLUMNS, SUBSETS, channel_symbol, load_all  # noqa: E402
from timeonwing.data.preprocess import add_train_rul, prepare_subset  # noqa: E402
from timeonwing.style import PALETTE, SERIES, use_style  # noqa: E402

log = logging.getLogger("eda")


def plot_condition_clusters(subsets, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, name in zip(axes, SUBSETS):
        subset = subsets[name]
        sample = subset.train.sample(min(6000, len(subset.train)), random_state=0)
        prepared = prepare_subset(subset)
        labels = prepared.preprocessor.condition_model.assign(sample)
        for c in sorted(labels.unique()):
            m = labels == c
            ax.scatter(
                sample.loc[m, SETTING_COLUMNS[0]],
                sample.loc[m, SETTING_COLUMNS[1]],
                s=4, color=SERIES[c % len(SERIES)], label=f"C{c}", alpha=0.7,
            )
        ax.set_title(f"{name} — {labels.nunique()} condition(s)")
        ax.set_xlabel("altitude [kft]")
    axes[0].set_ylabel("Mach")
    axes[-1].legend(markerscale=2, loc="upper left")
    fig.suptitle("OPERATING CONDITIONS — flight envelope occupancy", y=1.04)
    fig.savefig(out / "conditions_clusters.png")
    plt.close(fig)


def plot_sensor_traces(subsets, out: Path) -> None:
    for name in ("FD001", "FD004"):
        subset = subsets[name]
        prepared = prepare_subset(subset)
        units = prepared.train["unit"].unique()[:4]
        sensors = list(prepared.feature_columns)[:6]
        fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), sharex=True)
        for ax, sensor in zip(axes.ravel(), sensors):
            for i, unit in enumerate(units):
                block = prepared.train[prepared.train["unit"] == unit]
                ax.plot(
                    block["cycle"], block[sensor],
                    color=SERIES[i % len(SERIES)], alpha=0.85, label=f"ESN {unit:03d}",
                )
            ax.set_title(channel_symbol(sensor), loc="left")
        axes[0, 0].legend(ncol=2)
        for ax in axes[-1]:
            ax.set_xlabel("cycle")
        fig.suptitle(
            f"{name} — condition-normalised sensor drift, four training engines", y=1.0
        )
        fig.savefig(out / f"sensor_traces_{name}.png")
        plt.close(fig)


def plot_scaling_comparison(subsets, out: Path) -> None:
    """The FD004 argument for condition-wise scaling, in one figure."""
    subset = subsets["FD004"]
    prepared = prepare_subset(subset)
    sensor = "T50_LPT_outlet_temp"
    unit = prepared.train["unit"].unique()[0]
    raw_block = subset.train[subset.train["unit"] == unit]
    scaled_block = prepared.train[prepared.train["unit"] == unit]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].plot(raw_block["cycle"], raw_block[sensor], color=PALETTE["trace_alt"])
    axes[0].set_title("raw — six flight conditions dominate", loc="left")
    axes[0].set_ylabel(f"{channel_symbol(sensor)} [degR]")
    axes[1].plot(scaled_block["cycle"], scaled_block[sensor], color=PALETTE["trace"])
    axes[1].set_title("condition-normalised — degradation drift visible", loc="left")
    axes[1].set_ylabel("z within condition")
    for ax in axes:
        ax.set_xlabel("cycle")
    fig.suptitle(f"FD004 ESN {unit:03d} — why scaling is per operating condition", y=1.03)
    fig.savefig(out / "scaling_comparison_FD004.png")
    plt.close(fig)


def plot_rul_distributions(subsets, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for i, name in enumerate(SUBSETS):
        subset = subsets[name]
        lifetimes = subset.train_lifetimes()
        axes[0].hist(
            lifetimes, bins=30, histtype="step", label=name, color=SERIES[i], linewidth=1.4
        )
        axes[1].hist(
            subset.test_rul, bins=30, histtype="step", label=name, color=SERIES[i], linewidth=1.4
        )
    axes[0].set_title("training engine lifetimes [cycles]", loc="left")
    axes[1].set_title("test RUL at truncation [cycles]", loc="left")
    axes[1].axvline(125, color=PALETTE["muted"], linestyle="--", linewidth=1.0)
    axes[1].text(127, axes[1].get_ylim()[1] * 0.8, "R_early = 125", color=PALETTE["muted"], fontsize=8)
    for ax in axes:
        ax.legend()
        ax.set_xlabel("cycles")
    fig.suptitle("LIFE AND TRUNCATION — much of the test fleet is far from failure", y=1.03)
    fig.savefig(out / "rul_distributions.png")
    plt.close(fig)


def plot_variance_table(subsets, out: Path) -> pd.DataFrame:
    frames = []
    for name in SUBSETS:
        report = prepare_subset(subsets[name]).preprocessor.feature_report()
        report.insert(0, "subset", name)
        frames.append(report)
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out / "sensor_variance_report.csv", index=False)

    pivot = table.pivot(index="sensor", columns="subset", values="kept")
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.imshow(
        pivot.to_numpy().astype(float),
        cmap=matplotlib.colors.ListedColormap([PALETTE["paper"], PALETTE["trace"]]),
        aspect="auto", vmin=0, vmax=1,
    )
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), [channel_symbol(s) for s in pivot.index])
    ax.set_title("SENSOR RETENTION BY SUBSET\nfilled = varies within operating condition", loc="left")
    ax.grid(False)
    fig.savefig(out / "sensor_retention.png")
    plt.close(fig)
    return table


def plot_degradation_vs_rul(subsets, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, name in zip(axes, SUBSETS):
        prepared = prepare_subset(subsets[name])
        frame = prepared.train
        rul_bins = pd.cut(frame["rul"].clip(upper=200), bins=np.arange(0, 210, 10))
        sensor = "T50_LPT_outlet_temp"
        grouped = frame.groupby(rul_bins, observed=True)[sensor]
        centres = [interval.mid for interval in grouped.mean().index]
        ax.plot(centres, grouped.mean().to_numpy(), color=PALETTE["trace"])
        ax.fill_between(
            centres,
            (grouped.mean() - grouped.std()).to_numpy(),
            (grouped.mean() + grouped.std()).to_numpy(),
            color=PALETTE["band"], alpha=0.5,
        )
        ax.invert_xaxis()
        ax.set_title(name, loc="left")
        ax.set_xlabel("true RUL [cycles]")
    axes[0].set_ylabel("T50 (z within condition)")
    fig.suptitle("DEGRADATION IS FLAT UNTIL LATE LIFE — the case for a capped target", y=1.04)
    fig.savefig(out / "degradation_vs_rul.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("dev_plots"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    use_style()
    args.out.mkdir(parents=True, exist_ok=True)

    subsets = load_all(args.raw)
    summary = pd.DataFrame(
        [
            {
                "subset": name,
                "train_units": s.meta.n_train_units,
                "test_units": s.meta.n_test_units,
                "conditions": s.meta.n_conditions,
                "fault_modes": s.meta.n_fault_modes,
                "min_train_len": s.meta.min_train_length,
                "min_test_len": s.meta.min_test_length,
                "max_test_len": s.meta.max_test_length,
                "median_test_rul": float(s.test_rul.median()),
            }
            for name, s in subsets.items()
        ]
    )
    summary.to_csv(args.out / "subset_summary.csv", index=False)
    log.info("subset summary\n%s", summary.to_string(index=False))

    plot_condition_clusters(subsets, args.out)
    plot_sensor_traces(subsets, args.out)
    plot_scaling_comparison(subsets, args.out)
    plot_rul_distributions(subsets, args.out)
    table = plot_variance_table(subsets, args.out)
    plot_degradation_vs_rul(subsets, args.out)
    log.info(
        "sensors dropped per subset:\n%s",
        table[~table["kept"]].groupby("subset")["sensor"].apply(list).to_string(),
    )
    log.info("wrote plots and tables to %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
