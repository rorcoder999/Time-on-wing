"""Window-aggregated features for the non-sequence models.

A fixed-length window of condition-normalised sensors is collapsed to a vector:
level (mean, last), spread (std, min, max, range) and trend (least-squares slope
over the window, and the last-minus-first delta). The slope is what carries the
degradation information -- on this benchmark the absolute level of a sensor says
more about the engine's build variation than about its remaining life.
"""

from __future__ import annotations

import numpy as np

from ..data.loader import channel_symbol
from ..data.windows import WindowSet

AGGREGATIONS: tuple[str, ...] = ("mean", "std", "min", "max", "last", "slope", "delta")


def _slopes(x: np.ndarray) -> np.ndarray:
    """Least-squares slope per (window, feature) over the window's time axis."""
    n = x.shape[1]
    t = np.arange(n, dtype="float64")
    t_centred = t - t.mean()
    denom = float((t_centred**2).sum())
    if denom == 0.0:
        return np.zeros((x.shape[0], x.shape[2]), dtype="float32")
    centred = x - x.mean(axis=1, keepdims=True)
    return ((centred * t_centred[None, :, None]).sum(axis=1) / denom).astype("float32")


def window_feature_names(feature_columns: tuple[str, ...]) -> list[str]:
    names = [f"{channel_symbol(c)}_{agg}" for agg in AGGREGATIONS for c in feature_columns]
    names.append("cycle")
    return names


def window_features(windows: WindowSet) -> tuple[np.ndarray, list[str]]:
    """(n, n_features) matrix of aggregates, plus the engine's age in cycles.

    Age is included deliberately: a maintenance planner always knows how long the
    engine has been on wing, so withholding it would make the baseline weaker
    than the situation it stands in for.
    """
    x = windows.X.astype("float64")
    blocks = [
        x.mean(axis=1),
        x.std(axis=1),
        x.min(axis=1),
        x.max(axis=1),
        x[:, -1, :],
        _slopes(x),
        x[:, -1, :] - x[:, 0, :],
    ]
    matrix = np.concatenate([b.astype("float32") for b in blocks], axis=1)
    matrix = np.concatenate([matrix, windows.cycles.astype("float32")[:, None]], axis=1)
    return matrix, window_feature_names(windows.feature_columns)


def last_cycle_features(windows: WindowSet, include_cycle: bool = True) -> tuple[np.ndarray, list[str]]:
    """Just the final cycle of each window -- the rung-1 baseline's input."""
    matrix = windows.X[:, -1, :].astype("float32")
    names = [channel_symbol(c) for c in windows.feature_columns]
    if include_cycle:
        matrix = np.concatenate([matrix, windows.cycles.astype("float32")[:, None]], axis=1)
        names = names + ["cycle"]
    return matrix, names
