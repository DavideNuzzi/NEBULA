"""Core neural network modules for NEBULA."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2.0 * math.pi)


def standardize_shape(x: torch.Tensor) -> torch.Tensor:
    """Convert a 1D (F,) or 2D (T, F) tensor to (batch, time, features)."""
    if x.ndim == 1:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 2:
        return x.unsqueeze(0)
    return x


def pack_leading_dims(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
    """Flatten all leading dimensions except (time, features) into a single batch axis."""
    shape = x.shape
    return x.reshape(-1, *shape[-2:]), shape


def unpack_leading_dims(x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Restore leading dimensions packed by :func:`pack_leading_dims`."""
    return x.reshape(*shape[:-2], *x.shape[-2:])


def softclamp(x: torch.Tensor, low: float, high: float, beta: float = 1.0) -> torch.Tensor:
    """Smoothly clamp ``x`` toward ``[low, high]`` using softplus tails."""
    return x + F.softplus(beta * (low - x)) / beta - F.softplus(beta * (x - high)) / beta


class ResidualBlock(nn.Module):
    """Pre-expanded residual MLP block with LayerNorm and GELU activation."""

    def __init__(self, hidden_dim: int, expand_factor: int = 4):
        super().__init__()
        inner = hidden_dim * expand_factor
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, inner),
            nn.LayerNorm(inner),
            nn.GELU(),
            nn.Linear(inner, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GaussianLayer(nn.Module):
    """Diagonal Gaussian head with reparameterized sampling and smooth log-variance bounds."""

    def __init__(
        self,
        output_dim: int,
        *,
        logvar_lims: Tuple[float, float] = (-12.0, -3.0),
    ):
        super().__init__()
        self.output_dim = output_dim
        self.logvar_lims = logvar_lims
        self.mean_layer = nn.LazyLinear(output_dim)
        self.logvar_layer = nn.LazyLinear(output_dim)

    def get_params(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = self.mean_layer(h)
        logvar = softclamp(self.logvar_layer(h), *self.logvar_lims)
        return mu, logvar

    @staticmethod
    def sample(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.get_params(h)
        return self.sample(mu, logvar), mu, logvar

    @staticmethod
    def log_prob(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * ((z - mu).pow(2) * torch.exp(-logvar) + logvar + LOG2PI).sum(dim=-1)


class RecurrentEncoder(nn.Module):
    """Causal filtering encoder q_phi(z_t | x_{0:t}) built from a GRU, residual blocks, and Gaussian head."""

    def __init__(
        self,
        *,
        recurrent_module: nn.Module,
        body_module: nn.Module,
        gaussian_module: GaussianLayer,
    ):
        super().__init__()
        self.gaussian_module = gaussian_module
        self.latent_dim = gaussian_module.output_dim
        self.body_module = body_module
        self.recurrent_module = recurrent_module

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = standardize_shape(x)
        x_packed, input_shape = pack_leading_dims(x)
        h_rnn, _ = self.recurrent_module(x_packed)
        h_rnn = unpack_leading_dims(h_rnn, input_shape)
        h_body = self.body_module(h_rnn)
        return self.gaussian_module(h_body)

    def log_prob(self, z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return self.gaussian_module.log_prob(z, mu, logvar)


class Transition(nn.Module):
    """Markovian stochastic latent transition p_theta(z_t | z_{t-1}) with bounded residual drift."""

    def __init__(
        self,
        *,
        body_module: nn.Module,
        gaussian_module: GaussianLayer,
        residual_mode: str = "bounded",
        residual_scale: Optional[float] = None,
    ):
        super().__init__()
        self.body_module = body_module
        self.gaussian_module = gaussian_module
        self.latent_dim = gaussian_module.output_dim
        self.residual_mode = residual_mode

        if residual_mode == "bounded":
            if residual_scale is None:
                self.residual_scale = nn.Parameter(torch.tensor(0.1))
            else:
                self.residual_scale = residual_scale

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body_module(z)
        if self.residual_mode == "none":
            return self.gaussian_module(h)

        mu_delta, logvar = self.gaussian_module.get_params(h)
        if self.residual_mode == "bounded":
            mu = z + torch.tanh(mu_delta) * self.residual_scale
        elif self.residual_mode == "simple":
            mu = z + mu_delta
        else:
            raise ValueError(f"Unsupported residual_mode: {self.residual_mode!r}")

        z_next = self.gaussian_module.sample(mu, logvar)
        return z_next, mu, logvar

    def log_prob(self, z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return self.gaussian_module.log_prob(z, mu, logvar)


class RecurrentContinuousDecoder(nn.Module):
    """Recurrent observation model p_theta(x_t | z_{0:t}) with unit-variance Gaussian likelihood."""

    def __init__(
        self,
        *,
        recurrent_module: nn.Module,
        body_module: Optional[nn.Module],
        output_dim: int,
    ):
        super().__init__()
        self.recurrent_module = recurrent_module
        self.body_module = body_module
        self.decoder_head = nn.LazyLinear(output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = standardize_shape(z)
        z_packed, input_shape = pack_leading_dims(z)
        h, _ = self.recurrent_module(z_packed)
        h = unpack_leading_dims(h, input_shape)
        if self.body_module is not None:
            h = self.body_module(h)
        return self.decoder_head(h)

    @staticmethod
    def log_prob(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return -0.5 * (y_pred - y_true).pow(2).sum(dim=-1)


class RecurrentDiscreteDecoder(nn.Module):
    """Recurrent categorical decoder p_theta(y_t | z_{0:t}) for discrete behavioral states."""

    def __init__(
        self,
        *,
        recurrent_module: nn.Module,
        num_classes: int,
        body_module: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.recurrent_module = recurrent_module
        self.body_module = body_module
        self.num_classes = num_classes
        self.decoder_head = nn.LazyLinear(num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = standardize_shape(z)
        z_packed, input_shape = pack_leading_dims(z)
        h, _ = self.recurrent_module(z_packed)
        h = unpack_leading_dims(h, input_shape)
        if self.body_module is not None:
            h = self.body_module(h)
        return self.decoder_head(h)

    @staticmethod
    def log_prob(logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        log_prob_all = F.log_softmax(logits, dim=-1)
        y_true = standardize_shape(y_true)
        if logits.dim() == 4:
            y_true = y_true.unsqueeze(0).expand(logits.shape[0], -1, -1, -1)
        return log_prob_all.gather(dim=-1, index=y_true).squeeze(-1)
