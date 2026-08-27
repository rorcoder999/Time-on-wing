"""Rung 4: predictive distributions, not point estimates.

A bare RUL number cannot be used for maintenance planning -- the decision layer
in :mod:`timeonwing.evaluation.policy` needs a distribution to take an
expectation over. Three ways of getting one, in ascending order of cost:

* **Quantile gradient boosting** -- three LightGBM fits, in
  :class:`~timeonwing.models.gbm.LightGbmRul`. Cheapest, and hard to beat.
* **Deep ensemble** -- five heteroscedastic sequence models on different seeds.
  The predictive variance is the sum of the members' own variance estimates and
  their disagreement, which is the part that matters near the truncation point.
* **MC dropout** -- one model, dropout left on at inference. Cheap, and usually
  badly calibrated; it is included so the calibration plot can show that rather
  than the project quietly leaving it out.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from ..data.windows import WindowSet
from .base import FitContext, RulModel, register
from .sequence import SequenceRulModel

log = logging.getLogger(__name__)

_SQRT2 = math.sqrt(2.0)


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF (no SciPy dependency)."""
    # Acklam's rational approximation is overkill here; erfinv via bisection on
    # math.erf is exact enough and runs once per requested quantile.
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / _SQRT2)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gaussian_quantiles(
    mean: np.ndarray, variance: np.ndarray, quantiles: tuple[float, ...], cap: float
) -> dict[float, np.ndarray]:
    sd = np.sqrt(np.maximum(variance, 1e-9))
    return {
        float(q): np.clip(mean + _normal_quantile(float(q)) * sd, 0.0, cap)
        for q in quantiles
    }


@register("deep_ensemble")
class DeepEnsemble(RulModel):
    """N independently seeded heteroscedastic sequence models.

    Predictive variance is the mixture variance -- mean of member variances plus
    the variance of member means -- so both the noise the members admit to and
    the disagreement between them widen the interval.
    """

    name = "deep_ensemble"
    supports_quantiles = True

    def __init__(self, architecture: str = "lstm", n_members: int = 5, **model_kwargs) -> None:
        self.architecture = architecture
        self.n_members = n_members
        self.model_kwargs = model_kwargs
        self.members_: list[SequenceRulModel] = []
        self.rul_cap_: int = 125


    def fit(self, ctx: FitContext) -> "DeepEnsemble":
        self.rul_cap_ = ctx.rul_cap
        self.members_ = []
        for member in range(self.n_members):
            model = SequenceRulModel(
                architecture=self.architecture,
                heteroscedastic=True,
                seed=ctx.seed + 1000 * (member + 1),
                **self.model_kwargs,
            )
            model.fit(ctx)
            self.members_.append(model)
            log.info("ensemble member %d/%d trained", member + 1, self.n_members)
        return self

    def _mixture(self, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        means, variances = [], []
        for model in self.members_:
            mean, variance = model.predict_mean_variance(windows)
            means.append(mean)
            variances.append(variance)
        means_arr = np.vstack(means)
        variances_arr = np.vstack(variances)
        mixture_mean = means_arr.mean(axis=0)
        mixture_variance = variances_arr.mean(axis=0) + means_arr.var(axis=0)
        return mixture_mean, mixture_variance

    def predict(self, windows: WindowSet) -> np.ndarray:
        mean, _ = self._mixture(windows)
        return self.clip(mean, self.rul_cap_)

    def predict_quantiles(self, windows: WindowSet, quantiles: tuple[float, ...]) -> dict[float, np.ndarray]:
        mean, variance = self._mixture(windows)
        return gaussian_quantiles(mean, variance, quantiles, float(self.rul_cap_))

    def predict_mean_variance(self, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        return self._mixture(windows)


@register("mc_dropout")
class MonteCarloDropout(RulModel):
    """One sequence model, sampled with dropout left on at inference.

    Included as a control. Dropout rate is a variance knob that was tuned for
    regularisation, not for calibration, so the intervals it produces have no
    reason to be right -- and the calibration plot shows they are not.
    """

    name = "mc_dropout"
    supports_quantiles = True

    def __init__(
        self, architecture: str = "lstm", n_samples: int = 50, dropout: float = 0.2, **model_kwargs
    ) -> None:
        self.architecture = architecture
        self.n_samples = n_samples
        self.dropout = dropout
        self.model_kwargs = model_kwargs
        self.model_: SequenceRulModel | None = None
        self.rul_cap_: int = 125

    def fit(self, ctx: FitContext) -> "MonteCarloDropout":
        self.rul_cap_ = ctx.rul_cap
        self.model_ = SequenceRulModel(
            architecture=self.architecture, dropout=self.dropout, seed=ctx.seed, **self.model_kwargs
        )
        self.model_.fit(ctx)
        return self

    def _samples(self, windows: WindowSet) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("fit before predict")
        import torch

        draws = []
        for i in range(self.n_samples):
            torch.manual_seed(10_000 + i)
            mean, _ = self.model_.forward_pass(windows, train_mode=True)
            draws.append(mean)
        return np.vstack(draws)

    def predict(self, windows: WindowSet) -> np.ndarray:
        return self.clip(self._samples(windows).mean(axis=0), self.rul_cap_)

    def predict_quantiles(self, windows: WindowSet, quantiles: tuple[float, ...]) -> dict[float, np.ndarray]:
        draws = self._samples(windows)
        return {
            float(q): np.clip(np.quantile(draws, float(q), axis=0), 0.0, float(self.rul_cap_))
            for q in quantiles
        }

    def predict_mean_variance(self, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        draws = self._samples(windows)
        return draws.mean(axis=0), draws.var(axis=0)
