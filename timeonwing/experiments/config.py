"""Run configuration. Experiments are described by YAML, never by argv alone."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .pipeline import WindowConfig


@dataclass
class ModelSpec:
    name: str  # registry key
    alias: str | None = None  # label in the results table
    params: dict = field(default_factory=dict)
    cv: bool = True
    quantiles: tuple[float, ...] | None = None

    @property
    def label(self) -> str:
        return self.alias or self.name


@dataclass
class ValidationConfig:
    n_splits: int = 5
    val_fraction: float = 0.2
    truncations_per_unit: int = 5


@dataclass
class RunConfig:
    run_name: str = "benchmark"
    seed: int = 0
    raw_root: str = "data/raw"
    out_root: str = "results/runs"
    subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")
    rul_cap: int = 125
    use_health_index: bool = True
    window: WindowConfig = field(default_factory=WindowConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    models: tuple[ModelSpec, ...] = ()
    save_predictions: bool = True

    @property
    def out_dir(self) -> Path:
        return Path(self.out_root) / self.run_name

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["models"] = [asdict(m) for m in self.models]
        payload["subsets"] = list(self.subsets)
        return payload


def load_config(path: str | Path, **overrides) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    window = WindowConfig(**(raw.pop("window", {}) or {}))
    validation = ValidationConfig(**(raw.pop("validation", {}) or {}))
    models = tuple(
        ModelSpec(
            name=m["name"],
            alias=m.get("alias"),
            params=m.get("params", {}) or {},
            cv=bool(m.get("cv", True)),
            quantiles=tuple(m["quantiles"]) if m.get("quantiles") else None,
        )
        for m in raw.pop("models", []) or []
    )
    subsets = tuple(raw.pop("subsets", ("FD001", "FD002", "FD003", "FD004")))
    return RunConfig(window=window, validation=validation, models=models, subsets=subsets, **raw)
