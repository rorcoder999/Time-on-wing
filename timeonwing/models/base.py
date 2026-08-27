"""Common model interface and registry.

Every rung of the ladder -- naive mean through deep ensemble -- takes the same
:class:`~timeonwing.data.windows.WindowSet` and returns predictions on the same
scale, so the benchmark runner never special-cases a model and no model can
quietly be scored on a different footing from its baseline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..data.windows import WindowSet


@dataclass
class FitContext:
    """Everything a model may look at while fitting. Note what is absent: the
    test set, and any statistic derived from it."""

    train: WindowSet
    val: WindowSet | None = None
    rul_cap: int = 125
    seed: int = 0
    extra: dict = field(default_factory=dict)


class RulModel(ABC):
    """A RUL regressor over fixed-length windows."""

    name: str = "model"
    supports_quantiles: bool = False
    #: seconds spent in :meth:`fit`, filled in by the runner
    train_seconds: float = 0.0

    @abstractmethod
    def fit(self, ctx: FitContext) -> "RulModel": ...

    @abstractmethod
    def predict(self, windows: WindowSet) -> np.ndarray: ...

    def predict_quantiles(
        self, windows: WindowSet, quantiles: tuple[float, ...]
    ) -> dict[float, np.ndarray]:
        raise NotImplementedError(f"{self.name} does not produce quantiles")

    def feature_importance(self) -> pd.Series | None:
        return None

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def clip(predictions: np.ndarray, rul_cap: int) -> np.ndarray:
        """RUL is non-negative, and a model trained on a capped target cannot
        speak about life beyond the cap. Clipping states that rather than
        letting the regression tail wander."""
        return np.clip(np.asarray(predictions, dtype="float64"), 0.0, float(rul_cap))


MODEL_REGISTRY: dict[str, Callable[..., RulModel]] = {}


def register(name: str) -> Callable[[Callable[..., RulModel]], Callable[..., RulModel]]:
    def decorator(factory: Callable[..., RulModel]) -> Callable[..., RulModel]:
        if name in MODEL_REGISTRY:
            raise KeyError(f"model {name!r} is already registered")
        MODEL_REGISTRY[name] = factory
        return factory

    return decorator


def build_model(name: str, **kwargs) -> RulModel:
    """Instantiate a model by its config name."""
    if name not in MODEL_REGISTRY:
        from . import baselines, gbm  # noqa: F401  (registration side effect)
    if name not in MODEL_REGISTRY:
        # Sequence models register on import; pull them in only when asked, so
        # the data and evaluation packages stay torch-free.
        from . import sequence, uncertainty  # noqa: F401
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
