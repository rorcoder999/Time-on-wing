"""Shared fixtures. Tests that need the raw C-MAPSS files skip without them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timeonwing.data.loader import (
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    SUBSETS,
    load_subset,
)

RAW_ROOT = Path("data/raw")


def _have_raw() -> bool:
    return all((RAW_ROOT / f"train_{s}.txt").exists() for s in SUBSETS)


needs_raw_data = pytest.mark.skipif(
    not _have_raw(), reason="raw C-MAPSS files absent; run scripts/download_data.py"
)


@pytest.fixture(scope="session")
def fd001():
    if not _have_raw():
        pytest.skip("raw C-MAPSS files absent")
    return load_subset("FD001", RAW_ROOT)


@pytest.fixture(scope="session")
def fd004():
    if not _have_raw():
        pytest.skip("raw C-MAPSS files absent")
    return load_subset("FD004", RAW_ROOT)


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """A tiny fleet with two operating conditions and one degrading sensor.

    Enough structure to exercise scaling, windowing and splitting without
    touching the real files, so the leakage tests run anywhere.
    """
    rng = np.random.default_rng(7)
    rows = []
    for unit in range(1, 7):
        life = 60 + 10 * unit
        for cycle in range(1, life + 1):
            condition = cycle % 2  # alternate between two flight conditions
            offset = 100.0 * condition
            wear = (cycle / life) ** 2
            row = {"unit": unit, "cycle": cycle}
            row["alt_altitude"] = 0.0 + 20.0 * condition
            row["mach_number"] = 0.0 + 0.7 * condition
            row["TRA_throttle_resolver_angle"] = 100.0
            for i, sensor in enumerate(SENSOR_COLUMNS):
                if i == 0:
                    row[sensor] = 518.67  # constant -- must be dropped
                elif i == 1:
                    row[sensor] = offset + 10.0 * wear + rng.normal(0, 0.05)
                else:
                    row[sensor] = offset + rng.normal(0, 1.0)
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.loc[:, ["unit", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]]
