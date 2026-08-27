"""Parsing and validation of the raw NASA C-MAPSS text files.

The raw files are whitespace-delimited with 26 unnamed columns. Everything
downstream works with physically named columns, so the mapping between raw
column index and engine station lives here, once, in ``SENSOR_TABLE``.

Reference for the sensor mapping and the experimental scenario:
    A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
    Aircraft Engine Run-to-Failure Simulation", PHM08, Denver CO, Oct 2008.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")

UNIT_COL = "unit"
CYCLE_COL = "cycle"
ID_COLUMNS: tuple[str, ...] = (UNIT_COL, CYCLE_COL)


@dataclass(frozen=True)
class Channel:
    """One measured column, with the engine station it comes from."""

    raw_index: int  # 1-based index within the raw file
    column: str  # name used everywhere downstream
    symbol: str  # symbol used in the C-MAPSS documentation
    description: str
    units: str


# ---------------------------------------------------------------------------
# The three operational settings. They are not "settings" in a control sense --
# they are the flight condition, and on FD002/FD004 they take six discrete
# combinations that dominate every sensor reading.
# ---------------------------------------------------------------------------
SETTING_TABLE: tuple[Channel, ...] = (
    Channel(3, "alt_altitude", "alt", "Altitude", "kft"),
    Channel(4, "mach_number", "Mach", "Flight Mach number", "-"),
    Channel(5, "TRA_throttle_resolver_angle", "TRA", "Throttle resolver angle", "deg"),
)

# ---------------------------------------------------------------------------
# The 21 sensors, in raw column order. Names are station-based so that drift
# plots and feature importances read as engine measurements, not as indices.
# ---------------------------------------------------------------------------
SENSOR_TABLE: tuple[Channel, ...] = (
    Channel(6, "T2_fan_inlet_temp", "T2", "Total temperature at fan inlet", "degR"),
    Channel(7, "T24_LPC_outlet_temp", "T24", "Total temperature at LPC outlet", "degR"),
    Channel(8, "T30_HPC_outlet_temp", "T30", "Total temperature at HPC outlet", "degR"),
    Channel(9, "T50_LPT_outlet_temp", "T50", "Total temperature at LPT outlet", "degR"),
    Channel(10, "P2_fan_inlet_pressure", "P2", "Pressure at fan inlet", "psia"),
    Channel(11, "P15_bypass_duct_pressure", "P15", "Total pressure in bypass duct", "psia"),
    Channel(12, "P30_HPC_outlet_pressure", "P30", "Total pressure at HPC outlet", "psia"),
    Channel(13, "Nf_fan_speed", "Nf", "Physical fan speed", "rpm"),
    Channel(14, "Nc_core_speed", "Nc", "Physical core speed", "rpm"),
    Channel(15, "epr_engine_pressure_ratio", "epr", "Engine pressure ratio (P50/P2)", "-"),
    Channel(16, "Ps30_HPC_static_pressure", "Ps30", "Static pressure at HPC outlet", "psia"),
    Channel(17, "phi_fuel_flow_ratio", "phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    Channel(18, "NRf_corrected_fan_speed", "NRf", "Corrected fan speed", "rpm"),
    Channel(19, "NRc_corrected_core_speed", "NRc", "Corrected core speed", "rpm"),
    Channel(20, "BPR_bypass_ratio", "BPR", "Bypass ratio", "-"),
    Channel(21, "farB_burner_fuel_air_ratio", "farB", "Burner fuel-air ratio", "-"),
    Channel(22, "htBleed_bleed_enthalpy", "htBleed", "Bleed enthalpy", "-"),
    Channel(23, "Nf_dmd_demanded_fan_speed", "Nf_dmd", "Demanded fan speed", "rpm"),
    Channel(24, "PCNfR_dmd_demanded_corrected_fan_speed", "PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    Channel(25, "W31_HPT_coolant_bleed", "W31", "HPT coolant bleed", "lbm/s"),
    Channel(26, "W32_LPT_coolant_bleed", "W32", "LPT coolant bleed", "lbm/s"),
)

SETTING_COLUMNS: tuple[str, ...] = tuple(c.column for c in SETTING_TABLE)
SENSOR_COLUMNS: tuple[str, ...] = tuple(c.column for c in SENSOR_TABLE)
RAW_COLUMNS: tuple[str, ...] = ID_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

CHANNELS_BY_COLUMN: dict[str, Channel] = {
    c.column: c for c in SETTING_TABLE + SENSOR_TABLE
}


def channel_symbol(column: str) -> str:
    """Short documentation symbol for a column (``T24`` for the LPC outlet)."""
    channel = CHANNELS_BY_COLUMN.get(column)
    return channel.symbol if channel else column


# ---------------------------------------------------------------------------
# Subset metadata. `declared_*` values come from the data set's own readme.txt;
# they are cross-checked against what is actually in the files on every load.
# The FD004 readme swaps the train and test trajectory counts -- the files hold
# 249 train / 248 test units. This is a known erratum, recorded here so the
# validator does not have to choose between being wrong and being noisy.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SubsetMetadata:
    name: str
    declared_train_units: int
    declared_test_units: int
    n_conditions: int
    n_fault_modes: int
    fault_modes: tuple[str, ...]
    condition_description: str
    n_train_units: int = 0  # measured on load
    n_test_units: int = 0  # measured on load
    n_train_rows: int = 0
    n_test_rows: int = 0
    min_train_length: int = 0
    min_test_length: int = 0
    max_test_length: int = 0

    @property
    def multi_condition(self) -> bool:
        return self.n_conditions > 1


_DECLARED: dict[str, SubsetMetadata] = {
    "FD001": SubsetMetadata("FD001", 100, 100, 1, 1, ("HPC degradation",), "Sea level"),
    "FD002": SubsetMetadata("FD002", 260, 259, 6, 1, ("HPC degradation",), "Six flight conditions"),
    "FD003": SubsetMetadata("FD003", 100, 100, 1, 2, ("HPC degradation", "Fan degradation"), "Sea level"),
    "FD004": SubsetMetadata("FD004", 248, 249, 6, 2, ("HPC degradation", "Fan degradation"), "Six flight conditions"),
}

# Known readme erratum: (declared_train, declared_test) are swapped for FD004.
_README_ERRATA: dict[str, str] = {
    "FD004": "readme.txt states 248 train / 249 test; the files hold 249 train / 248 test.",
}


class DataValidationError(ValueError):
    """Raised when a raw file does not match what the benchmark guarantees."""


@dataclass
class CmapssSubset:
    """One C-MAPSS subset: run-to-failure train units, truncated test units."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series  # index: unit id, value: true RUL after the last test cycle
    meta: SubsetMetadata

    @property
    def train_units(self) -> list[int]:
        return sorted(self.train[UNIT_COL].unique().tolist())

    @property
    def test_units(self) -> list[int]:
        return sorted(self.test[UNIT_COL].unique().tolist())

    def train_lifetimes(self) -> pd.Series:
        """Total cycles to failure for each training unit."""
        return self.train.groupby(UNIT_COL)[CYCLE_COL].max()

    def test_lengths(self) -> pd.Series:
        """Observed (truncated) cycles for each test unit."""
        return self.test.groupby(UNIT_COL)[CYCLE_COL].max()


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    frame = pd.read_csv(path, sep=r"\s+", header=None, engine="c")
    # The files have two trailing whitespace-separated empty fields on some rows;
    # pandas yields 26 real columns plus possible all-NaN tail columns.
    frame = frame.dropna(axis=1, how="all")
    if frame.shape[1] != len(RAW_COLUMNS):
        raise DataValidationError(
            f"{path.name}: expected {len(RAW_COLUMNS)} columns, found {frame.shape[1]}"
        )
    frame.columns = list(RAW_COLUMNS)
    frame[UNIT_COL] = frame[UNIT_COL].astype("int32")
    frame[CYCLE_COL] = frame[CYCLE_COL].astype("int32")
    return frame


def _validate_frame(frame: pd.DataFrame, label: str) -> None:
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise DataValidationError(f"{label}: missing values in {bad}")
    if not frame[UNIT_COL].is_monotonic_increasing:
        raise DataValidationError(f"{label}: unit ids are not grouped in file order")
    for unit, block in frame.groupby(UNIT_COL, sort=False):
        cycles = block[CYCLE_COL].to_numpy()
        if cycles[0] != 1:
            raise DataValidationError(f"{label}: unit {unit} does not start at cycle 1")
        if not (cycles[1:] - cycles[:-1] == 1).all():
            raise DataValidationError(f"{label}: unit {unit} has non-contiguous cycles")


def load_subset(name: str, root: str | Path = "data/raw") -> CmapssSubset:
    """Load one subset, validating it against what the benchmark guarantees.

    Validation is loud on purpose: a silently mis-parsed file would poison every
    number downstream, and the failure modes here (column drift, a missing RUL
    row, a non-monotonic cycle index) are all cheap to detect on load.
    """
    if name not in _DECLARED:
        raise KeyError(f"unknown subset {name!r}; expected one of {SUBSETS}")
    root = Path(root)

    train = _read_table(root / f"train_{name}.txt")
    test = _read_table(root / f"test_{name}.txt")
    _validate_frame(train, f"train_{name}")
    _validate_frame(test, f"test_{name}")

    rul_path = root / f"RUL_{name}.txt"
    if not rul_path.exists():
        raise FileNotFoundError(f"{rul_path} not found. Run `python scripts/download_data.py`.")
    rul_values = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].astype("int32")

    test_units = sorted(test[UNIT_COL].unique().tolist())
    if len(rul_values) != len(test_units):
        raise DataValidationError(
            f"RUL_{name}: {len(rul_values)} rows for {len(test_units)} test units"
        )
    # RUL_FDxxx.txt is ordered by test unit id.
    test_rul = pd.Series(rul_values.to_numpy(), index=pd.Index(test_units, name=UNIT_COL), name="true_rul")

    declared = _DECLARED[name]
    train_lengths = train.groupby(UNIT_COL)[CYCLE_COL].max()
    test_lengths = test.groupby(UNIT_COL)[CYCLE_COL].max()
    meta = SubsetMetadata(
        name=declared.name,
        declared_train_units=declared.declared_train_units,
        declared_test_units=declared.declared_test_units,
        n_conditions=declared.n_conditions,
        n_fault_modes=declared.n_fault_modes,
        fault_modes=declared.fault_modes,
        condition_description=declared.condition_description,
        n_train_units=int(train[UNIT_COL].nunique()),
        n_test_units=len(test_units),
        n_train_rows=int(len(train)),
        n_test_rows=int(len(test)),
        min_train_length=int(train_lengths.min()),
        min_test_length=int(test_lengths.min()),
        max_test_length=int(test_lengths.max()),
    )

    declared_counts = {declared.declared_train_units, declared.declared_test_units}
    measured_counts = {meta.n_train_units, meta.n_test_units}
    if declared_counts != measured_counts:
        raise DataValidationError(
            f"{name}: unit counts {sorted(measured_counts)} do not match the documented "
            f"{sorted(declared_counts)}"
        )
    if (meta.n_train_units, meta.n_test_units) != (
        declared.declared_train_units,
        declared.declared_test_units,
    ):
        log.info("%s: %s", name, _README_ERRATA.get(name, "readme unit counts are transposed"))

    return CmapssSubset(name=name, train=train, test=test, test_rul=test_rul, meta=meta)


def load_all(root: str | Path = "data/raw") -> dict[str, CmapssSubset]:
    """Load all four subsets. Never report on one of these alone."""
    return {name: load_subset(name, root) for name in SUBSETS}


def sensor_reference_table() -> pd.DataFrame:
    """The documented channel mapping, for the README and the dashboard."""
    rows = [
        {
            "raw_column": c.raw_index,
            "symbol": c.symbol,
            "name": c.column,
            "description": c.description,
            "units": c.units,
            "kind": "setting" if c in SETTING_TABLE else "sensor",
        }
        for c in SETTING_TABLE + SENSOR_TABLE
    ]
    return pd.DataFrame(rows)
