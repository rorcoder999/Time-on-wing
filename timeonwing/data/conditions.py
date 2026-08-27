"""Operating-condition clustering.

On FD002/FD004 the three operational settings take six discrete values; the
resulting regime shift is an order of magnitude larger than the degradation
signal, so every sensor has to be standardised *within* its operating
condition. That makes the condition label a hard dependency of preprocessing,
which in turn makes it worth verifying rather than assuming: the fitter checks
that the clusters it found are actually well separated and that their count
matches what the subset documents.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .loader import SETTING_COLUMNS

log = logging.getLogger(__name__)

CONDITION_COL = "condition"

# Settings are recorded with sensor noise; rounding to this grid collapses each
# flight condition to a single point without merging distinct conditions (the
# six C-MAPSS conditions are separated by whole units of altitude and ~0.1 Mach).
_GRID = {"alt_altitude": 0, "mach_number": 2, "TRA_throttle_resolver_angle": 0}

# A clustering is accepted only if the tightest gap between two cluster centres
# is at least this multiple of the widest within-cluster radius.
MIN_SEPARATION_RATIO = 5.0


class ConditionClusteringError(ValueError):
    """Raised when the recovered operating conditions do not match the subset."""


@dataclass
class ConditionModel:
    """Assigns operating-condition labels to rows. Fit on train only."""

    n_conditions: int
    centres: np.ndarray  # (k, 3) in raw setting units
    separation_ratio: float
    within_radius: float
    _kmeans: KMeans | None = field(default=None, repr=False)

    def assign(self, frame: pd.DataFrame) -> pd.Series:
        """Label each row with its operating condition (0-based, stable order)."""
        settings = frame.loc[:, list(SETTING_COLUMNS)].to_numpy(dtype=float)
        distances = ((settings[:, None, :] - self.centres[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        return pd.Series(labels.astype("int16"), index=frame.index, name=CONDITION_COL)

    def describe(self) -> pd.DataFrame:
        """Cluster centres in physical units, for reporting."""
        return pd.DataFrame(self.centres, columns=list(SETTING_COLUMNS)).rename_axis(CONDITION_COL)


def _grid_signature(frame: pd.DataFrame) -> pd.DataFrame:
    rounded = pd.DataFrame(index=frame.index)
    for col in SETTING_COLUMNS:
        rounded[col] = frame[col].round(_GRID[col])
    return rounded


def infer_n_conditions(frame: pd.DataFrame) -> int:
    """Count distinct flight conditions by collapsing settings onto a coarse grid.

    This is deliberately not a silhouette sweep: the conditions are exact
    simulator inputs contaminated by noise, so rounding recovers them directly
    and cannot be talked into an off-by-one by a marginal score.
    """
    return int(_grid_signature(frame).drop_duplicates().shape[0])


def fit_conditions(
    train: pd.DataFrame,
    expected_n_conditions: int | None = None,
    random_state: int = 0,
) -> ConditionModel:
    """Cluster the operational settings of the training rows.

    Args:
        train: training rows, containing the three setting columns.
        expected_n_conditions: the count the subset documents. When given, a
            mismatch is an error rather than a warning -- an unnoticed
            5-condition FD002 would silently corrupt every scaled sensor.
    """
    k = infer_n_conditions(train)
    if expected_n_conditions is not None and k != expected_n_conditions:
        raise ConditionClusteringError(
            f"recovered {k} operating conditions, subset documents {expected_n_conditions}"
        )

    settings = train.loc[:, list(SETTING_COLUMNS)].to_numpy(dtype=float)
    if k == 1:
        centres = settings.mean(axis=0, keepdims=True)
        radius = float(np.sqrt(((settings - centres) ** 2).sum(axis=1)).max())
        log.info("single operating condition; within-condition radius %.4f", radius)
        return ConditionModel(1, centres, separation_ratio=float("inf"), within_radius=radius)

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(settings)
    # Order clusters by altitude then Mach so labels are stable across runs.
    order = np.lexsort((kmeans.cluster_centers_[:, 1], kmeans.cluster_centers_[:, 0]))
    centres = kmeans.cluster_centers_[order]

    distances = ((settings[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    labels = distances.argmin(axis=1)
    within_radius = float(
        max(np.sqrt(((settings[labels == c] - centres[c]) ** 2).sum(axis=1)).max() for c in range(k))
    )
    centre_gaps = np.sqrt(((centres[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(centre_gaps, np.inf)
    min_gap = float(centre_gaps.min())
    ratio = min_gap / within_radius if within_radius > 0 else float("inf")
    if ratio < MIN_SEPARATION_RATIO:
        raise ConditionClusteringError(
            f"operating conditions are not well separated: closest centre gap {min_gap:.3f} "
            f"vs within-cluster radius {within_radius:.3f} (ratio {ratio:.2f})"
        )
    log.info(
        "%d operating conditions; centre gap %.3f, within radius %.3f (ratio %.1f)",
        k, min_gap, within_radius, ratio,
    )
    return ConditionModel(k, centres, separation_ratio=ratio, within_radius=within_radius, _kmeans=kmeans)
