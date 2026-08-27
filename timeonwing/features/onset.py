"""Degradation onset detection on the fused health index.

Most of an engine's life is flat. The cycle where degradation first becomes
observable -- the knee -- is worth finding for two reasons: it is the quantity a
planner would actually act on first, and it splits the error analysis into the
regime where a RUL estimate can be believed and the regime where it cannot.

Two detectors, because they fail differently:

* **CUSUM** against the engine's own healthy baseline. Online, needs no future
  data, and is what a monitoring system would really run.
* **Binary segmentation** (``ruptures``) over the whole trace. Offline and
  retrospective, so it sees the knee more precisely -- useful as the reference
  the online detector is measured against.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..data.loader import CYCLE_COL, UNIT_COL
from .health_index import HEALTH_INDEX_COL

log = logging.getLogger(__name__)

Method = Literal["cusum", "ruptures"]


@dataclass(frozen=True)
class Onset:
    unit: int
    detected: bool
    onset_cycle: int | None
    observed_cycles: int
    #: cycles between detection and the end of the record (failure, for training
    #: units) -- the warning a planner would have had
    lead_cycles: int | None


def detect_onset_cusum(
    values: np.ndarray,
    baseline_cycles: int = 20,
    drift: float = 3.0,
    threshold: float = 20.0,
    min_baseline_std: float = 1e-3,
) -> int | None:
    """One-sided CUSUM on a decreasing health index.

    The baseline is the engine's own first ``baseline_cycles`` samples, so no
    fleet statistic and nothing from the future enters the decision.

    ``drift`` and ``threshold`` were calibrated on training engines (see
    ``scripts/onset_analysis.py``): the health index is median-smoothed, which
    makes its early-life standard deviation optimistically small, so a textbook
    k=0.5 / h=6 CUSUM alarms at ~20% of life on every engine -- a detector that
    fires on everything early tells a planner nothing. The defaults put the
    median alarm at roughly 45-55% of life, earlier than the retrospective
    change point (~76%) as an online detector should be, without flagging the
    whole fleet in its first fifty cycles.
    """
    if values.size <= baseline_cycles + 1:
        return None
    baseline = values[:baseline_cycles]
    mean = float(baseline.mean())
    std = max(float(baseline.std(ddof=0)), min_baseline_std)
    cumulative = 0.0
    for i in range(baseline_cycles, values.size):
        cumulative = max(0.0, cumulative + (mean - values[i]) / std - drift)
        if cumulative > threshold:
            return i  # index into the trace; caller maps to a cycle number
    return None


def detect_onset_ruptures(values: np.ndarray, min_size: int = 15) -> int | None:
    """Single change point by binary segmentation (offline, retrospective)."""
    if values.size < 3 * min_size:
        return None
    try:
        import ruptures as rpt
    except ImportError:  # pragma: no cover - optional dependency
        log.warning("ruptures not installed; falling back to CUSUM")
        return detect_onset_cusum(values)
    algo = rpt.Binseg(model="l2", min_size=min_size, jump=5).fit(values.astype("float64"))
    breakpoints = algo.predict(n_bkps=1)
    index = int(breakpoints[0])
    return index if 0 < index < values.size else None


def detect_fleet_onsets(
    frame: pd.DataFrame,
    method: Method = "cusum",
    health_column: str = HEALTH_INDEX_COL,
    **kwargs,
) -> pd.DataFrame:
    """Onset per engine, with the warning it would have given."""
    if health_column not in frame:
        raise KeyError(f"{health_column} not in frame; fit the health index first")
    results: list[Onset] = []
    for unit, block in frame.groupby(UNIT_COL, sort=True):
        block = block.sort_values(CYCLE_COL)
        values = block[health_column].to_numpy(dtype="float64")
        cycles = block[CYCLE_COL].to_numpy()
        index = (
            detect_onset_cusum(values, **kwargs)
            if method == "cusum"
            else detect_onset_ruptures(values, **kwargs)
        )
        if index is None:
            results.append(Onset(int(unit), False, None, int(cycles.size), None))
        else:
            onset_cycle = int(cycles[index])
            results.append(
                Onset(int(unit), True, onset_cycle, int(cycles.size), int(cycles[-1] - onset_cycle))
            )
    table = pd.DataFrame([r.__dict__ for r in results])
    log.info(
        "%s onset detection: %d/%d engines flagged, median lead %.0f cycles",
        method, int(table["detected"].sum()), len(table),
        float(table.loc[table["detected"], "lead_cycles"].median()) if table["detected"].any() else float("nan"),
    )
    return table


def label_pre_post_onset(
    onsets: pd.DataFrame, units: np.ndarray, cycles: np.ndarray
) -> np.ndarray:
    """Label each prediction ``pre-onset`` / ``post-onset`` / ``no-onset``.

    Predictions made before degradation is observable are a different problem
    from predictions made after, and averaging the two together is what makes
    published C-MAPSS error figures hard to interpret.
    """
    lookup = onsets.set_index("unit")
    labels = np.empty(len(units), dtype=object)
    for i, (unit, cycle) in enumerate(zip(units, cycles)):
        if unit not in lookup.index:
            labels[i] = "no-onset"
            continue
        row = lookup.loc[unit]
        if not bool(row["detected"]):
            labels[i] = "no-onset"
        else:
            labels[i] = "post-onset" if cycle >= float(row["onset_cycle"]) else "pre-onset"
    return labels


def onset_summary(onsets: pd.DataFrame) -> dict:
    detected = onsets[onsets["detected"]]
    return {
        "n_units": int(len(onsets)),
        "n_detected": int(len(detected)),
        "detection_rate": float(len(detected) / max(len(onsets), 1)),
        "median_onset_cycle": float(detected["onset_cycle"].median()) if len(detected) else None,
        "median_lead_cycles": float(detected["lead_cycles"].median()) if len(detected) else None,
        "median_onset_fraction_of_life": (
            float((detected["onset_cycle"] / detected["observed_cycles"]).median())
            if len(detected)
            else None
        ),
    }
