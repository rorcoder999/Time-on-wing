"""Rung 3: sequence models over the raw window.

A 1D CNN, an LSTM and a small temporal transformer, all sharing one training
loop so the comparison is about the architecture and nothing else. They are
deliberately small: C-MAPSS has a few hundred engines per subset and overfits
readily, and the published gains of deep models over well-fed gradient boosting
on this benchmark are modest. Training time is recorded and reported, because a
20x cost for a 5% RMSE improvement is part of the comparison.

Optionally each model predicts a mean *and* a log-variance and is trained by
Gaussian negative log-likelihood, which is what makes an honest deep ensemble
possible in :mod:`timeonwing.models.uncertainty`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..data.windows import WindowSet
from .base import FitContext, RulModel, register

log = logging.getLogger(__name__)

MIN_LOG_VARIANCE = -6.0
MAX_LOG_VARIANCE = 4.0


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    grad_clip: float = 1.0
    num_threads: int = 0  # 0 = leave torch's default


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------
class CnnEncoder(nn.Module):
    """Stacked dilated 1D convolutions over the time axis."""

    def __init__(self, n_features: int, length: int, channels: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=4),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out_features = channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, F)
        h = self.net(x.transpose(1, 2))  # (B, C, L)
        return torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1)


class LstmEncoder(nn.Module):
    def __init__(self, n_features: int, length: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.out_features = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.dropout(output[:, -1, :])


class TransformerEncoder(nn.Module):
    """Small temporal transformer with learned positional embeddings."""

    def __init__(
        self, n_features: int, length: int, d_model: int = 64, heads: int = 4,
        layers: int = 2, dropout: float = 0.2,
    ):
        super().__init__()
        self.project = nn.Linear(n_features, d_model)
        self.positions = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.normal_(self.positions, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.dropout = nn.Dropout(dropout)
        self.out_features = d_model * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.project(x) + self.positions)
        return self.dropout(torch.cat([h.mean(dim=1), h[:, -1, :]], dim=1))


ENCODERS = {"cnn": CnnEncoder, "lstm": LstmEncoder, "transformer": TransformerEncoder}


class RulNet(nn.Module):
    """Encoder plus a small head predicting mean (and optionally log-variance)."""

    def __init__(self, encoder: nn.Module, heteroscedastic: bool = False, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.heteroscedastic = heteroscedastic
        width = encoder.out_features  # type: ignore[attr-defined]
        self.head = nn.Sequential(
            nn.Linear(width, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2 if heteroscedastic else 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = self.head(self.encoder(x))
        if self.heteroscedastic:
            mean, log_var = out[:, 0], out[:, 1].clamp(MIN_LOG_VARIANCE, MAX_LOG_VARIANCE)
            return mean, log_var
        return out[:, 0], None


# ---------------------------------------------------------------------------
# Shared training loop
# ---------------------------------------------------------------------------
class SequenceRulModel(RulModel):
    """One training loop for every architecture, with unit-grouped early stopping.

    Targets are scaled by the RUL cap so the loss is on a unit scale regardless
    of the cap chosen, and predictions are mapped back and clipped.
    """

    name = "sequence"

    def __init__(
        self,
        architecture: str = "lstm",
        heteroscedastic: bool = False,
        dropout: float = 0.2,
        seed: int | None = None,
        encoder_kwargs: dict | None = None,
        **train_kwargs,
    ) -> None:
        if architecture not in ENCODERS:
            raise KeyError(f"unknown architecture {architecture!r}; have {sorted(ENCODERS)}")
        self.architecture = architecture
        self.heteroscedastic = heteroscedastic
        self.dropout = dropout
        self.seed = seed
        self.encoder_kwargs = encoder_kwargs or {}
        self.train_config = TrainConfig(**train_kwargs)
        self.name = architecture
        self.net_: RulNet | None = None
        self.rul_cap_: int = 125
        self.history_: list[dict] = []
        self.best_epoch_: int = 0

    # -- plumbing -----------------------------------------------------------
    def _device(self) -> torch.device:
        return torch.device("cpu")

    def _build(self, n_features: int, length: int) -> RulNet:
        encoder = ENCODERS[self.architecture](
            n_features, length, dropout=self.dropout, **self.encoder_kwargs
        )
        return RulNet(encoder, heteroscedastic=self.heteroscedastic, dropout=self.dropout)

    @staticmethod
    def _loader(windows: WindowSet, cap: int, batch_size: int, shuffle: bool) -> DataLoader:
        x = torch.from_numpy(np.ascontiguousarray(windows.X))
        y = torch.from_numpy(np.asarray(windows.y, dtype="float32") / cap)
        return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)

    def _loss(self, mean: torch.Tensor, log_var: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor:
        if log_var is None:
            return nn.functional.mse_loss(mean, target)
        # Gaussian NLL: the variance head has to earn its width.
        return (0.5 * (log_var + (target - mean) ** 2 / log_var.exp())).mean()

    # -- fitting ------------------------------------------------------------
    def fit(self, ctx: FitContext) -> "SequenceRulModel":
        if ctx.train.y is None:
            raise ValueError("sequence models require training targets")
        seed = self.seed if self.seed is not None else ctx.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        if self.train_config.num_threads:
            torch.set_num_threads(self.train_config.num_threads)

        self.rul_cap_ = ctx.rul_cap
        length, n_features = ctx.train.X.shape[1], ctx.train.X.shape[2]
        self.net_ = self._build(n_features, length).to(self._device())
        optimiser = torch.optim.AdamW(
            self.net_.parameters(),
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
        )
        train_loader = self._loader(ctx.train, ctx.rul_cap, self.train_config.batch_size, True)
        val_loader = (
            self._loader(ctx.val, ctx.rul_cap, self.train_config.batch_size, False)
            if ctx.val is not None and len(ctx.val) > 0
            else None
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, self.train_config.epochs)
        )

        best_loss, best_state, since_improved = math.inf, None, 0
        for epoch in range(self.train_config.epochs):
            self.net_.train()
            total = 0.0
            for xb, yb in train_loader:
                optimiser.zero_grad(set_to_none=True)
                mean, log_var = self.net_(xb)
                loss = self._loss(mean, log_var, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), self.train_config.grad_clip)
                optimiser.step()
                total += loss.detach().item() * xb.shape[0]
            scheduler.step()
            train_loss = total / len(train_loader.dataset)

            val_loss = train_loss
            if val_loader is not None:
                val_loss = self._evaluate(val_loader)
            self.history_.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            if val_loss < best_loss - 1e-5:
                best_loss, since_improved = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
                self.best_epoch_ = epoch
            else:
                since_improved += 1
                if since_improved >= self.train_config.patience:
                    log.info("%s: early stop at epoch %d (best %d)", self.name, epoch, self.best_epoch_)
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        assert self.net_ is not None
        self.net_.eval()
        total = 0.0
        for xb, yb in loader:
            mean, log_var = self.net_(xb)
            total += self._loss(mean, log_var, yb).item() * xb.shape[0]
        return total / len(loader.dataset)

    # -- prediction ---------------------------------------------------------
    @torch.no_grad()
    def forward_pass(self, windows: WindowSet, train_mode: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        assert self.net_ is not None
        self.net_.train(train_mode)
        x = torch.from_numpy(np.ascontiguousarray(windows.X))
        means, log_vars = [], []
        for start in range(0, x.shape[0], 4096):
            mean, log_var = self.net_(x[start : start + 4096])
            means.append(mean.numpy())
            if log_var is not None:
                log_vars.append(log_var.numpy())
        mean = np.concatenate(means) * self.rul_cap_
        variance = (
            np.concatenate(log_vars) if log_vars else None
        )
        if variance is not None:
            variance = np.exp(variance) * (self.rul_cap_**2)
        return mean, variance

    def predict(self, windows: WindowSet) -> np.ndarray:
        mean, _ = self.forward_pass(windows)
        return self.clip(mean, self.rul_cap_)

    def predict_mean_variance(self, windows: WindowSet) -> tuple[np.ndarray, np.ndarray]:
        mean, variance = self.forward_pass(windows)
        if variance is None:
            raise RuntimeError(f"{self.name} was not trained heteroscedastically")
        return mean, variance

    def training_history(self):
        import pandas as pd

        return pd.DataFrame(self.history_)


@register("cnn")
def _cnn(**kwargs) -> SequenceRulModel:
    return SequenceRulModel(architecture="cnn", **kwargs)


@register("lstm")
def _lstm(**kwargs) -> SequenceRulModel:
    return SequenceRulModel(architecture="lstm", **kwargs)


@register("transformer")
def _transformer(**kwargs) -> SequenceRulModel:
    return SequenceRulModel(architecture="transformer", **kwargs)
