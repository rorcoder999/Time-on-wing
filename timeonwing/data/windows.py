"""Sequence windowing and unit-grouped splitting.

Two rules are enforced structurally here rather than left to the caller:

* **A window never spans a split.** Splits are produced as *unit id* sets by
  :func:`grouped_train_val_split` and :func:`grouped_kfold`; there is no code
  path in this package that partitions a windowed array directly. Windows from
  one engine share that engine's manufacturing offset and overlap in time, so a
  row-level shuffle leaks and inflates every score computed after it.
* **The window cannot outrun the shortest test unit.** With
  ``padding="none"`` the requested length is clamped to the shortest test
  sequence in the subset, because the alternative -- quietly skipping the test
  units that are too short -- removes exactly the hardest engines from the
  evaluation. Padding is available, but it has to be asked for by name and it
  is reported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .loader import CYCLE_COL, UNIT_COL, SubsetMetadata

log = logging.getLogger(__name__)

Padding = Literal["none", "edge", "zero"]


class LeakageError(AssertionError):
    """Raised when a split would place one engine on both sides."""


# ---------------------------------------------------------------------------
# Window length policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowPolicy:
    """The window length actually used, and why."""

    requested_length: int
    length: int
    padding: Padding
    min_test_length: int
    n_test_units_padded: int = 0
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "requested_length": self.requested_length,
            "length": self.length,
            "padding": self.padding,
            "min_test_length": self.min_test_length,
            "n_test_units_padded": self.n_test_units_padded,
            "note": self.note,
        }


def resolve_window_length(
    requested: int,
    meta: SubsetMetadata,
    padding: Padding = "none",
    test_lengths: pd.Series | None = None,
) -> WindowPolicy:
    """Decide the window length for a subset, and record the reasoning."""
    if requested < 1:
        raise ValueError("window length must be >= 1")
    if padding == "none":
        length = min(requested, meta.min_test_length)
        note = (
            f"clamped from {requested} to the shortest test sequence in {meta.name}"
            if length < requested
            else "requested length fits every test unit"
        )
        return WindowPolicy(requested, length, padding, meta.min_test_length, 0, note)

    n_padded = 0
    if test_lengths is not None:
        n_padded = int((test_lengths < requested).sum())
    note = (
        f"{padding}-padding: {n_padded} test unit(s) shorter than {requested} cycles are "
        f"left-padded rather than dropped"
    )
    return WindowPolicy(requested, requested, padding, meta.min_test_length, n_padded, note)


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------
@dataclass
class WindowSet:
    """Windows with their provenance. ``units`` is what every split groups on."""

    X: np.ndarray  # (n, length, n_features)
    y: np.ndarray | None  # (n,) training target at the window's last cycle
    units: np.ndarray  # (n,) engine id
    cycles: np.ndarray  # (n,) cycle index of the window's last row
    rul_true: np.ndarray | None  # (n,) uncapped true RUL at that cycle
    feature_columns: tuple[str, ...]
    policy: WindowPolicy

    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[2])

    def select(self, mask: np.ndarray) -> "WindowSet":
        return WindowSet(
            X=self.X[mask],
            y=None if self.y is None else self.y[mask],
            units=self.units[mask],
            cycles=self.cycles[mask],
            rul_true=None if self.rul_true is None else self.rul_true[mask],
            feature_columns=self.feature_columns,
            policy=self.policy,
        )

    def for_units(self, units: Sequence[int]) -> "WindowSet":
        """Subset to whole engines -- the only sanctioned way to split."""
        wanted = np.isin(self.units, np.asarray(list(units)))
        return self.select(wanted)

    def flat(self) -> np.ndarray:
        """(n, length * n_features) view, for models that take flat vectors."""
        return self.X.reshape(len(self), -1)


def _pad_block(block: np.ndarray, length: int, padding: Padding) -> np.ndarray:
    deficit = length - block.shape[0]
    if deficit <= 0:
        return block
    if padding == "edge":
        head = np.repeat(block[:1], deficit, axis=0)
    elif padding == "zero":
        head = np.zeros((deficit, block.shape[1]), dtype=block.dtype)
    else:
        raise ValueError(f"sequence of {block.shape[0]} cycles is shorter than window {length}")
    return np.concatenate([head, block], axis=0)


def make_windows(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    policy: WindowPolicy,
    target_column: str | None = None,
    rul_column: str | None = None,
    stride: int = 1,
    last_only: bool = False,
) -> WindowSet:
    """Slice each engine's history into fixed-length windows.

    Args:
        last_only: keep only the final window of each engine. This is the test
            protocol -- one prediction per engine, at the truncation point.
    """
    length = policy.length
    features = list(feature_columns)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ruls: list[np.ndarray] = []
    units: list[np.ndarray] = []
    cycles: list[np.ndarray] = []

    for unit, block in frame.groupby(UNIT_COL, sort=True):
        block = block.sort_values(CYCLE_COL)
        values = block.loc[:, features].to_numpy(dtype="float32")
        cyc = block[CYCLE_COL].to_numpy()
        padded = _pad_block(values, length, policy.padding)
        n_pad = padded.shape[0] - values.shape[0]
        n_windows = padded.shape[0] - length + 1
        if n_windows <= 0:
            raise ValueError(f"unit {unit}: {values.shape[0]} cycles cannot fill window {length}")
        strided = np.lib.stride_tricks.sliding_window_view(padded, length, axis=0)
        strided = np.transpose(strided, (0, 2, 1))  # (n_windows, length, n_features)
        # A window's label is the value at its last cycle.
        end_positions = np.arange(n_windows) + length - 1 - n_pad
        keep = end_positions >= 0
        if last_only:
            keep = np.zeros(n_windows, dtype=bool)
            keep[-1] = True
        elif stride > 1:
            step = np.zeros(n_windows, dtype=bool)
            step[::stride] = True
            step[-1] = True  # always keep the final window of each engine
            keep &= step
        idx = np.flatnonzero(keep)
        xs.append(strided[idx])
        units.append(np.full(idx.shape[0], unit, dtype=np.int32))
        cycles.append(cyc[end_positions[idx]])
        if target_column is not None:
            ys.append(block[target_column].to_numpy(dtype="float32")[end_positions[idx]])
        if rul_column is not None:
            ruls.append(block[rul_column].to_numpy(dtype="float32")[end_positions[idx]])

    return WindowSet(
        X=np.concatenate(xs, axis=0),
        y=np.concatenate(ys) if ys else None,
        units=np.concatenate(units),
        cycles=np.concatenate(cycles),
        rul_true=np.concatenate(ruls) if ruls else None,
        feature_columns=tuple(features),
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Unit-grouped splitting
# ---------------------------------------------------------------------------
def assert_no_unit_overlap(*unit_groups: Sequence[int]) -> None:
    """Fail loudly if any engine appears in more than one side of a split."""
    seen: set[int] = set()
    for group in unit_groups:
        group_set = set(int(u) for u in group)
        overlap = seen & group_set
        if overlap:
            raise LeakageError(f"units appear on both sides of a split: {sorted(overlap)}")
        seen |= group_set


def grouped_train_val_split(
    units: Sequence[int], val_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split *engines*, not rows. Returns (train_units, val_units)."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    unique = np.unique(np.asarray(list(units)))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, int(round(len(unique) * val_fraction)))
    val_units, train_units = shuffled[:n_val], shuffled[n_val:]
    assert_no_unit_overlap(train_units, val_units)
    return np.sort(train_units), np.sort(val_units)


def grouped_kfold(units: Sequence[int], n_splits: int = 5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_units, val_units) for unit-grouped CV folds."""
    unique = np.unique(np.asarray(list(units)))
    if n_splits > len(unique):
        raise ValueError(f"{n_splits} folds requested for {len(unique)} units")
    splitter = GroupKFold(n_splits=n_splits)
    dummy = np.zeros((len(unique), 1))
    for train_idx, val_idx in splitter.split(dummy, groups=unique):
        train_units, val_units = unique[train_idx], unique[val_idx]
        assert_no_unit_overlap(train_units, val_units)
        yield np.sort(train_units), np.sort(val_units)


def sample_truncations(
    windows: WindowSet, n_per_unit: int = 5, seed: int = 0, include_last: bool = False
) -> WindowSet:
    """Draw random truncation points per engine, mirroring the test protocol.

    Held-out training units are run to failure, so scoring every one of their
    windows would weight the evaluation towards early life, where the answer is
    unknowable, and would not resemble the published test set at all -- there,
    each engine is cut at one random point. Sampling a few cut points per engine
    keeps validation on the same footing as the test protocol.
    """
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for unit in np.unique(windows.units):
        idx = np.flatnonzero(windows.units == unit)
        take = min(n_per_unit, idx.size)
        chosen = rng.choice(idx, size=take, replace=False)
        if include_last:
            chosen = np.unique(np.append(chosen, idx[-1]))
        keep.extend(chosen.tolist())
    mask = np.zeros(len(windows), dtype=bool)
    mask[np.array(sorted(keep), dtype=int)] = True
    return windows.select(mask)
