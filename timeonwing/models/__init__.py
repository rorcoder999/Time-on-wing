"""Model ladder. Importing the package registers the torch-free rungs;
sequence and uncertainty models register lazily via ``build_model`` so that the
data and evaluation packages remain importable without PyTorch installed."""

from . import baselines, gbm  # noqa: F401  (registration side effect)
from .base import MODEL_REGISTRY, FitContext, RulModel, build_model, register

__all__ = ["MODEL_REGISTRY", "FitContext", "RulModel", "build_model", "register"]
