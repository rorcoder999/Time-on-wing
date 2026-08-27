"""TIME-ON-WING — engine condition monitoring dashboard.

    streamlit run timeonwing/dashboard/app.py

Four screens: the fleet a planner triages from, one engine in detail, the model
behind the numbers, and the cost model that turns a RUL distribution into a
removal decision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from timeonwing.dashboard import data as D
from timeonwing.dashboard.theme import CSS, register_template, status_strip
from timeonwing.data.loader import channel_symbol
from timeonwing.evaluation.analysis import MODEL_ORDER
from timeonwing.evaluation.policy import (
    CostModel,
    PredictiveDistribution,
    compare_policies,
    removal_recommendations,
)
from timeonwing.features.health_index import HEALTH_INDEX_COL
from timeonwing.style import PALETTE, SERIES

st.set_page_config(page_title="TIME-ON-WING", layout="wide", initial_sidebar_state="expanded")
register_template()
st.markdown(CSS, unsafe_allow_html=True)

QUANTILE_PAIR = ("q10", "q90")
WIDE_PAIR = ("q05", "q95")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _artifacts(run_dir: str, analysis_dir: str):
    return D.load_artifacts(Path(run_dir), Path(analysis_dir))


@st.cache_data(show_spinner=False)
def _predictions(run_dir: str, analysis_dir: str, subset: str, model: str) -> pd.DataFrame:
    return D.predictions(_artifacts(run_dir, analysis_dir), subset, model)


@st.cache_data(show_spinner=False)
def _metrics(run_dir: str, analysis_dir: str) -> pd.DataFrame:
    return D.metrics_table(_artifacts(run_dir, analysis_dir))


@st.cache_data(show_spinner=False)
def _analysis(run_dir: str, analysis_dir: str, name: str):
    return D.analysis_csv(_artifacts(run_dir, analysis_dir), name)


@st.cache_data(show_spinner=False)
def _trajectories(run_dir: str, analysis_dir: str, subset: str):
    return D.trajectories(_artifacts(run_dir, analysis_dir), subset)


@st.cache_resource(show_spinner="preparing engine data …")
def _frames(run_dir: str, analysis_dir: str, subset: str):
    return D.subset_frames(_artifacts(run_dir, analysis_dir), subset)


@st.cache_data(show_spinner=False)
def _preprocessing(run_dir: str, analysis_dir: str, subset: str) -> dict:
    return D.preprocessing(_artifacts(run_dir, analysis_dir), subset)


def _distribution(frame: pd.DataFrame) -> PredictiveDistribution:
    levels = {
        int(c[1:]) / 100.0: frame[c].to_numpy(dtype="float64")
        for c in frame.columns
        if c.startswith("q") and c[1:].isdigit()
    }
    if len(levels) >= 2:
        return PredictiveDistribution.from_quantiles(frame["unit"].to_numpy(), levels)
    return PredictiveDistribution.from_point(
        frame["unit"].to_numpy(), frame["predicted_rul"].to_numpy()
    )


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------
def fleet_view(run: str, analysis: str, subset: str, model: str, ratio: float) -> None:
    frame = _predictions(run, analysis, subset, model)
    raw = D.raw_subset(subset)
    mean_life = float(raw.train_lifetimes().mean())
    cost = CostModel.from_ratio(ratio, mean_life)
    distribution = _distribution(frame)
    table = removal_recommendations(distribution, frame["cycle"].to_numpy(dtype="float64"), cost)
    truth = dict(zip(frame["unit"], frame["true_rul"]))
    table["true_rul"] = table["unit"].map(truth)
    threshold = table.attrs["removal_threshold"]

    alerts = int(table["alert"].sum())
    st.markdown(
        status_strip(
            [
                ("fleet", f"{len(table)} ESN", ""),
                ("subset", subset, ""),
                ("source", model, ""),
                ("cost ratio", f"{ratio:.0f} : 1", ""),
                ("removal limit", f"{threshold:.0f} cyc", ""),
                ("at limit", f"{alerts}", "tow-alarm" if alerts else "tow-ok"),
            ]
        ),
        unsafe_allow_html=True,
    )

    controls = st.columns([2, 3])
    with controls[0]:
        view = st.radio(
            "view",
            ("whole fleet, sampled", "most urgent first"),
            horizontal=True,
            help=(
                "The top of a fleet list sorted by RUL is all alarm, which is correct in "
                "operation and useless as a picture of where the limit falls."
            ),
        )
    with controls[1]:
        shown = st.slider("engines shown", 10, min(80, len(table)), min(40, len(table)), 5)
    ordered = table.sort_values("predicted_rul")
    if view == "most urgent first":
        block = ordered.head(shown)
    else:
        step = max(1, len(ordered) // shown)
        block = ordered.iloc[::step].head(shown)

    figure = go.Figure()
    labels = [f"ESN {int(u):03d}" for u in block["unit"]]
    for name, mask, colour in (
        ("at removal limit", block["alert"], PALETTE["alarm"]),
        ("serviceable", ~block["alert"], PALETTE["trace"]),
    ):
        rows = block[mask]
        if rows.empty:
            continue
        row_labels = [f"ESN {int(u):03d}" for u in rows["unit"]]
        figure.add_trace(
            go.Bar(
                y=row_labels,
                x=rows["upper_bound"] - rows["lower_bound"],
                base=rows["lower_bound"],
                orientation="h",
                marker=dict(color=colour, line=dict(width=0)),
                name=name,
                width=0.55,
                customdata=np.stack([rows["lower_bound"], rows["upper_bound"]], axis=1),
                hovertemplate="%{y}<br>interval %{customdata[0]:.0f}–%{customdata[1]:.0f} cyc"
                              "<extra></extra>",
            )
        )
    figure.add_trace(
        go.Scatter(
            y=labels, x=block["predicted_rul"], mode="markers", name="predicted RUL",
            marker=dict(symbol="line-ns", size=11, line=dict(width=2, color=PALETTE["ink"])),
        )
    )
    figure.add_trace(
        go.Scatter(
            y=labels, x=block["true_rul"], mode="markers", name="truth",
            marker=dict(symbol="circle-open", size=6, color=PALETTE["trace_alt"]),
        )
    )
    figure.add_vline(x=threshold, line=dict(color=PALETTE["alarm"], width=1.4))
    figure.add_annotation(
        x=threshold, y=1.02, yref="paper", text=f"REMOVAL LIMIT {threshold:.0f}",
        showarrow=False, font=dict(color=PALETTE["alarm"], size=10), xanchor="left",
    )
    figure.update_layout(
        barmode="overlay",
        height=max(360, 21 * len(block)),
        xaxis_title="remaining useful life [cycles]",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=-0.08),
        title=f"FLEET STATUS — {subset}",
    )
    st.plotly_chart(figure, use_container_width=True)

    display = block.assign(
        status=np.where(block["alert"], "REMOVE", "SERVICEABLE"),
    )[
        ["unit", "status", "observed_age", "predicted_rul", "lower_bound", "upper_bound",
         "recommended_lead_cycles", "true_rul"]
    ].rename(
        columns={
            "unit": "ESN", "observed_age": "time on wing", "predicted_rul": "RUL est",
            "lower_bound": "RUL lo", "upper_bound": "RUL hi",
            "recommended_lead_cycles": "removal in", "true_rul": "RUL actual",
        }
    )
    st.dataframe(display.round(1), use_container_width=True, hide_index=True, height=340)


def unit_view(run: str, analysis: str, subset: str) -> None:
    bundle, onsets = _frames(run, analysis, subset)
    trajectory = _trajectories(run, analysis, subset)
    available = (
        sorted(trajectory["unit"].unique()) if trajectory is not None else sorted(bundle.test_frame["unit"].unique())
    )
    unit = st.selectbox("engine serial number", available, format_func=lambda u: f"ESN {int(u):03d}")

    block = bundle.test_frame[bundle.test_frame["unit"] == unit].sort_values("cycle")
    onset_row = onsets.set_index("unit").loc[unit]
    onset_cycle = float(onset_row["onset_cycle"]) if bool(onset_row["detected"]) else None
    end_rul = float(bundle.raw.test_rul.loc[unit])

    st.markdown(
        status_strip(
            [
                ("esn", f"{int(unit):03d}", ""),
                ("time on wing", f"{int(block['cycle'].max())} cyc", ""),
                ("health index", f"{block[HEALTH_INDEX_COL].iloc[-1]:.2f}", ""),
                ("onset detected", f"{int(onset_cycle)} cyc" if onset_cycle else "not flagged",
                 "tow-alarm" if onset_cycle else "tow-ok"),
                ("true RUL", f"{end_rul:.0f} cyc", ""),
            ]
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2])
    with left:
        sensors = st.multiselect(
            "sensor channels",
            list(bundle.prepared.feature_columns),
            default=list(bundle.prepared.feature_columns)[:4],
            format_func=channel_symbol,
        )
        smoothing = st.slider(
            "trend smoothing [cycles]", 1, 25, 9, 2,
            help="Rolling median. Cycle-to-cycle scatter is sensor noise; the drift is the signal.",
        )
        figure = go.Figure()
        for i, sensor in enumerate(sensors):
            series = block[sensor]
            if smoothing > 1:
                series = series.rolling(smoothing, min_periods=1, center=True).median()
            figure.add_trace(
                go.Scatter(
                    x=block["cycle"], y=series, mode="lines",
                    name=channel_symbol(sensor), line=dict(width=1.2, color=SERIES[i % len(SERIES)]),
                )
            )
        if onset_cycle:
            figure.add_vline(x=onset_cycle, line=dict(color=PALETTE["alarm"], width=1.2, dash="dot"))
        figure.update_layout(
            height=330, title="SENSOR TRACES — condition-normalised, rolling median",
            xaxis_title="cycle", yaxis_title="z within operating condition",
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(figure, use_container_width=True)

    with right:
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=block["cycle"], y=block[HEALTH_INDEX_COL], mode="lines",
                line=dict(color=PALETTE["trace"], width=1.4), name="health index",
            )
        )
        figure.add_hline(y=1.0, line=dict(color=PALETTE["muted"], width=0.8, dash="dash"))
        figure.add_hline(y=0.0, line=dict(color=PALETTE["alarm"], width=1.0))
        if onset_cycle:
            figure.add_vline(x=onset_cycle, line=dict(color=PALETTE["alarm"], width=1.2, dash="dot"))
            figure.add_annotation(
                x=onset_cycle, y=1.05, yref="paper", text="ONSET", showarrow=False,
                font=dict(color=PALETTE["alarm"], size=10), xanchor="left",
            )
        figure.update_layout(
            height=330, title="FUSED HEALTH INDEX", xaxis_title="cycle",
            yaxis_title="1 = healthy · 0 = failed",
        )
        st.plotly_chart(figure, use_container_width=True)

    if trajectory is None:
        st.info("Prediction trajectories not precomputed — run `python scripts/trajectories.py`.")
        return
    rows = trajectory[trajectory["unit"] == unit].sort_values("cycle")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=np.concatenate([rows["cycle"], rows["cycle"][::-1]]),
            y=np.concatenate([rows["q90"], rows["q10"][::-1]]),
            fill="toself", fillcolor="rgba(183,199,206,0.55)", line=dict(width=0),
            name="80% interval", hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(x=rows["cycle"], y=rows["predicted_rul"], mode="lines",
                   line=dict(color=PALETTE["trace"], width=1.6), name="RUL estimate")
    )
    figure.add_trace(
        go.Scatter(x=rows["cycle"], y=rows["true_rul"], mode="lines",
                   line=dict(color=PALETTE["trace_alt"], width=1.2, dash="dash"), name="true RUL")
    )
    if onset_cycle:
        figure.add_vline(x=onset_cycle, line=dict(color=PALETTE["alarm"], width=1.2, dash="dot"))
    figure.update_layout(
        height=340, title="RUL ESTIMATE AS THE RECORD ARRIVES — does the interval narrow?",
        xaxis_title="cycles observed", yaxis_title="remaining useful life [cycles]",
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(figure, use_container_width=True)


def model_view(run: str, analysis: str, subset: str, model: str) -> None:
    metrics = _metrics(run, analysis)
    block = metrics[metrics["subset"] == subset].set_index("model")
    row = block.loc[model] if model in block.index else block.iloc[0]

    st.markdown(
        status_strip(
            [
                ("model", model, ""),
                ("RMSE", f"{row['test_rmse']:.2f} cyc", ""),
                ("NASA score", f"{row['test_nasa_score']:,.0f}", ""),
                ("per engine", f"{row['test_nasa_score_per_engine']:.2f}", ""),
                ("late predictions", f"{100 * row['test_late_fraction']:.0f}%",
                 "tow-alarm" if row["test_late_fraction"] > 0.5 else "tow-ok"),
                ("train time", f"{row['train_seconds']:.1f} s", ""),
            ]
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        frame = _predictions(run, analysis, subset, model)
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=frame["true_rul"], y=frame["predicted_rul"] - frame["true_rul"],
                mode="markers", marker=dict(size=5, color=PALETTE["trace"], opacity=0.75),
                name="error", hovertemplate="true %{x:.0f} · error %{y:+.0f}<extra></extra>",
            )
        )
        figure.add_hline(y=0, line=dict(color=PALETTE["muted"], width=1))
        figure.update_layout(
            height=330, title="ERROR VS TRUE RUL — above zero is a late prediction",
            xaxis_title="true RUL [cycles]", yaxis_title="predicted − true [cycles]",
        )
        st.plotly_chart(figure, use_container_width=True)
    with right:
        calibration = _analysis(run, analysis, "calibration.csv")
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                       line=dict(color=PALETTE["muted"], dash="dash", width=1), name="calibrated")
        )
        if calibration is not None:
            for i, name in enumerate(sorted(calibration["model"].unique())):
                rows = calibration[
                    (calibration["subset"] == subset) & (calibration["model"] == name)
                ].sort_values("nominal")
                if rows.empty:
                    continue
                figure.add_trace(
                    go.Scatter(x=rows["nominal"], y=rows["empirical"], mode="lines+markers",
                               name=name, line=dict(color=SERIES[i % len(SERIES)], width=1.4))
                )
        figure.update_layout(
            height=330, title="CALIBRATION — flatter than the diagonal = intervals too narrow",
            xaxis_title="nominal quantile", yaxis_title="empirical quantile",
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(figure, use_container_width=True)

    st.markdown("### Benchmark — all subsets")
    table = metrics.pivot(index="model", columns="subset", values=["test_rmse", "test_nasa_score"])
    ladder = [m for m in MODEL_ORDER if m in table.index] + [
        m for m in table.index if m not in MODEL_ORDER
    ]
    st.dataframe(table.loc[ladder].round(2), use_container_width=True)

    preprocessing = _preprocessing(run, analysis, subset)
    st.markdown("### Data handling")
    st.markdown(
        status_strip(
            [
                ("conditions", str(preprocessing["n_conditions_recovered"]), ""),
                ("sensors kept", str(len(preprocessing["sensors_kept"])), ""),
                ("window", f"{preprocessing['window']['length']} cyc", ""),
                ("shortest test unit", f"{preprocessing['window']['min_test_length']} cyc", ""),
                ("train windows", f"{preprocessing['n_train_windows']:,}", ""),
            ]
        ),
        unsafe_allow_html=True,
    )
    st.caption(preprocessing["window"]["note"])
    dropped = pd.DataFrame(preprocessing["sensors_dropped"])
    if not dropped.empty:
        dropped["sensor"] = dropped["sensor"].map(channel_symbol)
        st.dataframe(dropped, use_container_width=True, hide_index=True)


def policy_view(run: str, analysis: str, subset: str, model: str, ratio: float) -> None:
    frame = _predictions(run, analysis, subset, model)
    raw = D.raw_subset(subset)
    lifetimes = raw.train_lifetimes().to_numpy(dtype="float64")
    cost = CostModel.from_ratio(ratio, float(lifetimes.mean()))
    distribution = _distribution(frame)
    comparison = compare_policies(
        distribution,
        frame["true_rul"].to_numpy(dtype="float64"),
        frame["cycle"].to_numpy(dtype="float64"),
        lifetimes,
        cost,
    ).set_index("policy")

    model_cost = comparison.loc["model", "cost_per_engine"]
    hard_cost = comparison.loc["hard_time", "cost_per_engine"]
    advantage = (model_cost - hard_cost) / hard_cost * 100.0
    st.markdown(
        status_strip(
            [
                ("cost ratio", f"{ratio:.0f} : 1", ""),
                ("hard-time limit", f"{int(comparison.loc['hard_time', 'removal_age'])} cyc", ""),
                ("median lead", f"{comparison.loc['model', 'median_lead_time']:.0f} cyc", ""),
                ("model cost/engine", f"{model_cost:.3f}", ""),
                ("vs hard time", f"{advantage:+.1f}%", "tow-ok" if advantage < 0 else "tow-alarm"),
                ("in-service failures", f"{int(comparison.loc['model', 'n_failures'])}",
                 "tow-alarm" if comparison.loc["model", "n_failures"] else "tow-ok"),
            ]
        ),
        unsafe_allow_html=True,
    )

    sweep = _analysis(run, analysis, "policy_sweep.csv")
    left, right = st.columns([5, 3])
    with left:
        figure = go.Figure()
        if sweep is not None:
            block = sweep[(sweep["subset"] == subset) & (sweep["model"] == model)]
            # run-to-failure is left off the chart: it costs exactly C_failure at
            # every ratio, so on a shared axis it flattens the comparison that
            # matters. It stays in the table alongside.
            for i, name in enumerate(("hard_time", "model")):
                rows = block[block["policy"] == name].sort_values("cost_ratio")
                if rows.empty:
                    continue
                figure.add_trace(
                    go.Scatter(x=rows["cost_ratio"], y=rows["cost_per_engine"], mode="lines+markers",
                               name=name, line=dict(color=SERIES[i + 1], width=1.6))
                )
        figure.add_vline(x=ratio, line=dict(color=PALETTE["alarm"], width=1.2, dash="dot"))
        figure.update_layout(
            height=360,
            title="EXPECTED COST PER ENGINE — model vs cost-optimal hard time",
            xaxis_title="C_failure / C_removal", yaxis_title="cost [planned removals]",
            xaxis_type="log", legend=dict(orientation="h", y=1.06, x=0),
        )
        st.plotly_chart(figure, use_container_width=True)
    with right:
        display = comparison.reset_index()[
            ["policy", "cost_per_engine", "failure_rate", "mean_wasted_life"]
        ].rename(
            columns={
                "cost_per_engine": "cost/ESN", "failure_rate": "fail rate",
                "mean_wasted_life": "waste [cyc]",
            }
        )
        st.dataframe(display.round(3), use_container_width=True, hide_index=True)
        st.caption(
            "Costs are in units of one planned removal. Wasted life is priced at "
            "C_removal / mean engine life, so removing the whole fleet immediately is not free."
        )


# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.markdown("## TIME-ON-WING")
    st.sidebar.caption("turbofan removal planning · NASA C-MAPSS")
    run_dir = st.sidebar.text_input("run directory", str(D.DEFAULT_RUN))
    analysis_dir = st.sidebar.text_input("analysis directory", str(D.DEFAULT_ANALYSIS))
    try:
        artifacts = _artifacts(run_dir, analysis_dir)
    except FileNotFoundError as error:
        st.error(str(error))
        return

    subset = st.sidebar.selectbox("subset", artifacts.subsets, index=len(artifacts.subsets) - 1)
    models = D.model_names(artifacts, subset)
    interval_models = [m for m in models if m in ("lightgbm_quantile", "deep_ensemble", "mc_dropout")]
    default = interval_models[0] if interval_models else models[0]
    model = st.sidebar.selectbox("model", models, index=models.index(default))
    ratio = st.sidebar.select_slider(
        "cost ratio  C_failure : C_removal",
        options=[2, 3, 5, 10, 20, 35, 50, 75, 100],
        value=20,
    )
    screen = st.sidebar.radio("screen", ["Fleet", "Engine", "Model", "Policy"])
    st.sidebar.caption(
        "One alarm colour is used, and only for an engine the cost-optimal policy says to remove."
    )

    st.markdown(f"# {screen} — {subset}")
    if screen == "Fleet":
        fleet_view(run_dir, analysis_dir, subset, model, float(ratio))
    elif screen == "Engine":
        unit_view(run_dir, analysis_dir, subset)
    elif screen == "Model":
        model_view(run_dir, analysis_dir, subset, model)
    else:
        policy_view(run_dir, analysis_dir, subset, model, float(ratio))


main()
