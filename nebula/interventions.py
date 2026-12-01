"""In-silico interventions for NEBULA: latent manifold steering and closed-loop neuronal silencing."""

from __future__ import annotations

from os import PathLike
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from nebula.layers import ResidualBlock
from nebula.model import NEBULA


# --------------------------------------------------------------------------- #
#                           Latent Manifold Steering                          #
# --------------------------------------------------------------------------- #


class SteeringField(nn.Module):
    """Residual perturbation network u = T_psi(z_{t-1}, mu_t - z_{t-1}) for goal-directed steering."""

    def __init__(self, latent_dim: int = 3, hidden_dim: int = 32, num_blocks: int = 3):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(2 * latent_dim, hidden_dim)]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(hidden_dim, expand_factor=4))
        layers.append(nn.Linear(hidden_dim, latent_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, z_and_delta: torch.Tensor) -> torch.Tensor:
        return self.net(z_and_delta)

    def save(self, path: Union[str, PathLike]) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: Union[str, PathLike], map_location: str = "cpu") -> "SteeringField":
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
        self.net.load_state_dict(state_dict)
        return self


def _rollout_steered_train(
    model: NEBULA,
    steering: SteeringField,
    z_start: torch.Tensor,
    num_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if z_start.ndim == 1:
        z_start = z_start.unsqueeze(0)
    z_current = z_start.detach()

    z_seq, mu_seq, force_seq = [], [], []
    for _ in range(num_steps):
        z_trans, mu_next, _ = model.transition(z_current)
        mu_delta = (mu_next - z_current).detach()
        delta_steer = steering(torch.cat((z_current, mu_delta), dim=-1))

        z_next = z_trans + delta_steer
        mu_steered = mu_next + delta_steer

        force_seq.append(delta_steer)
        z_seq.append(z_next)
        mu_seq.append(mu_steered)
        z_current = z_next.detach()

    return (
        torch.stack(z_seq, dim=1),
        torch.stack(mu_seq, dim=1),
        torch.stack(force_seq, dim=1),
    )


def train_steering(
    model: NEBULA,
    steering: SteeringField,
    starting_points: torch.Tensor,
    target_behaviors: Sequence[int],
    *,
    num_classes: int = 8,
    iterations: int = 500,
    horizon: int = 256,
    batch_size: int = 128,
    lr: float = 1e-3,
    behavior_weight_max: float = 2.0,
    warmup_iters: int = 50,
    use_probs: bool = False,
    reset_each_batch: bool = True,
    show_progress: bool = True,
) -> Dict[str, List[float]]:
    """Optimize a :class:`SteeringField` while keeping the base NEBULA model frozen."""
    device = next(steering.parameters()).device
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    steering.train()

    optimizer = torch.optim.Adam(steering.parameters(), lr=lr)
    reward_vec = -torch.ones(num_classes, dtype=torch.float32, device=device)
    reward_vec[list(target_behaviors)] = 1.0
    reward_vec = reward_vec.view(1, -1)

    n_pts = starting_points.shape[0]
    idx = torch.randint(0, n_pts, (batch_size,), device=device)
    z_current = starting_points[idx].to(device).detach()

    hist: Dict[str, List[float]] = {"loss_behavior": [], "loss_sparsity": []}
    pbar = tqdm(range(iterations), disable=not show_progress)

    for step_idx in pbar:
        optimizer.zero_grad()
        if reset_each_batch:
            idx = torch.randint(0, n_pts, (batch_size,), device=device)
            z_current = starting_points[idx].to(device).detach()

        z_seq, _, force_seq = _rollout_steered_train(model, steering, z_current, horizon)
        logits = model.target_decoders["behavior"](z_seq).reshape(batch_size * horizon, -1)
        scores = torch.softmax(logits, dim=-1) if use_probs else logits
        loss_behavior = -(scores * reward_vec).mean()
        loss_sparsity = force_seq.abs().sum(dim=-1).mean()

        if step_idx + 1 < warmup_iters:
            loss = loss_sparsity
        else:
            lam = (step_idx + 1 - warmup_iters) / max(1, iterations - warmup_iters) * behavior_weight_max
            loss = lam * loss_behavior + loss_sparsity

        loss.backward()
        optimizer.step()

        hist["loss_behavior"].append(loss_behavior.item())
        hist["loss_sparsity"].append(loss_sparsity.item())
        if show_progress and (step_idx % 20 == 0 or step_idx == iterations - 1):
            pbar.set_postfix(beh=f"{loss_behavior.item():.3f}", l1=f"{loss_sparsity.item():.4f}")

    return hist


@torch.no_grad()
def generate_steered(
    model: NEBULA,
    steering: SteeringField,
    z0: torch.Tensor,
    num_steps: int,
) -> Dict[str, torch.Tensor]:
    """Run an autonomous steered rollout starting from latent state ``z0``."""
    model.eval()
    steering.eval()

    z_current = z0.unsqueeze(0) if z0.ndim == 1 else z0
    z_seq, mu_seq, force_seq = [], [], []

    for _ in range(num_steps):
        z_trans, mu_next, _ = model.transition(z_current)
        mu_delta = mu_next - z_current
        u = steering(torch.cat((z_current, mu_delta), dim=-1))
        z_next = z_trans + u
        mu_steered = mu_next + u
        z_seq.append(z_next)
        mu_seq.append(mu_steered)
        force_seq.append(u)
        z_current = z_next

    z_tensor = torch.cat(z_seq, dim=0)
    mu_tensor = torch.cat(mu_seq, dim=0)
    force_tensor = torch.cat(force_seq, dim=0)

    neural = model.target_decoders["neural"](z_tensor.unsqueeze(0)).squeeze(0)
    behavior_logits = model.target_decoders["behavior"](z_tensor.unsqueeze(0)).squeeze(0)
    behavior = behavior_logits.argmax(dim=-1)

    return {
        "z_sequence": z_tensor,
        "mu_sequence": mu_tensor,
        "steering_force": force_tensor,
        "neural": neural,
        "behavior_logits": behavior_logits,
        "behavior": behavior,
    }


# --------------------------------------------------------------------------- #
#                       Closed-Loop Virtual Silencing                         #
# --------------------------------------------------------------------------- #


class ClosedLoopStepper:
    """Single-step stateful runner carrying encoder and decoder GRU hidden states."""

    def __init__(self, model: NEBULA):
        self.model = model
        self.dec_neural = model.target_decoders["neural"]
        self.dec_behavior = model.target_decoders["behavior"]
        self.h_enc: Optional[torch.Tensor] = None
        self.h_neural: Optional[torch.Tensor] = None
        self.h_behavior: Optional[torch.Tensor] = None

    def encode_step(self, x: torch.Tensor, sample: bool = False) -> torch.Tensor:
        h, self.h_enc = self.model.encoder.recurrent_module(x[:, None, :], self.h_enc)
        mu, logvar = self.model.encoder.gaussian_module.get_params(
            self.model.encoder.body_module(h[:, 0, :])
        )
        if sample:
            return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return mu

    def decode_step(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hn, self.h_neural = self.dec_neural.recurrent_module(z[:, None, :], self.h_neural)
        hb, self.h_behavior = self.dec_behavior.recurrent_module(z[:, None, :], self.h_behavior)
        hn_out = self.dec_neural.body_module(hn[:, 0, :]) if self.dec_neural.body_module is not None else hn[:, 0, :]
        hb_out = self.dec_behavior.body_module(hb[:, 0, :]) if self.dec_behavior.body_module is not None else hb[:, 0, :]
        return self.dec_neural.decoder_head(hn_out), self.dec_behavior.decoder_head(hb_out)


@torch.no_grad()
def run_closed_loop_silencing(
    model: NEBULA,
    recording: torch.Tensor,
    silenced_indices: Sequence[int] = (),
    *,
    num_steps: int = 100,
    start_frame: int = 0,
    clamp_values: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Run the four-step closed-loop virtual neuron silencing protocol from a recorded frame.

    At each step: (1) sample ``z_tilde ~ p_theta(. | z)``, (2) decode neural activity
    ``x_hat`` and behavior ``y_hat``, (3) clamp silenced channels in ``x_hat`` to their
    1st-percentile empirical floor (or custom ``clamp_values``), and (4) re-encode the
    perturbed vector to update ``z`` via the causal encoder mean.
    """
    model.eval()
    device = next(model.parameters()).device
    rec = recording.to(device)

    if clamp_values is None:
        clamp_values = torch.quantile(rec, 0.01, dim=0)
    else:
        clamp_values = clamp_values.to(device)

    # Warm up causal encoder and decoder hidden states up to start_frame
    stepper = ClosedLoopStepper(model)
    z = None
    for t in range(start_frame + 1):
        z = stepper.encode_step(rec[t : t + 1])
        stepper.decode_step(z)

    mask = torch.zeros(rec.shape[1], dtype=torch.bool, device=device)
    if len(silenced_indices) > 0:
        mask[list(silenced_indices)] = True

    gen = torch.Generator(device=device).manual_seed(seed)
    latent_dim = z.shape[-1]

    z_hist, x_hist, y_hist = [], [], []
    for _ in range(num_steps):
        eps = torch.randn((1, latent_dim), device=device, generator=gen)
        _, mu_t, logvar_t = model.transition(z)
        z_tilde = mu_t + torch.exp(0.5 * logvar_t) * eps
        x_hat, y_logits = stepper.decode_step(z_tilde)
        x_clamped = torch.where(mask, clamp_values.unsqueeze(0), x_hat)
        z = stepper.encode_step(x_clamped)

        z_hist.append(z.squeeze(0))
        x_hist.append(x_hat.squeeze(0))
        y_hist.append(y_logits.argmax(dim=-1).squeeze(0))

    return {
        "z_sequence": torch.stack(z_hist, dim=0),
        "neural": torch.stack(x_hist, dim=0),
        "behavior": torch.stack(y_hist, dim=0),
    }
