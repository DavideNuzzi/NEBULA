"""NEBULA: Variational state-space model for unified neural and behavioral latent dynamics."""

from __future__ import annotations

import math
from os import PathLike
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from nebula.layers import (
    GaussianLayer,
    RecurrentContinuousDecoder,
    RecurrentDiscreteDecoder,
    RecurrentEncoder,
    ResidualBlock,
    Transition,
)


def _residual_mlp(hidden_dim: int, num_blocks: int, expand_factor: int = 4) -> nn.Sequential:
    layers: List[nn.Module] = [nn.LazyLinear(hidden_dim)]
    for _ in range(num_blocks):
        layers.append(ResidualBlock(hidden_dim, expand_factor=expand_factor))
    layers.append(nn.LayerNorm(hidden_dim))
    return nn.Sequential(*layers)


class NEBULA(nn.Module):
    """NEural and Behavioral modeling through Unified LAtent dynamics.

    Combines a causal recurrent filtering encoder ``q_phi(z_t | x_{0:t})``,
    a Markovian stochastic latent transition model ``p_theta(z_t | z_{t-1})``,
    and recurrent observation decoders for continuous neural traces and
    discrete behavioral states, trained via an importance-weighted variational
    bound (IWAE) with latent repulsion regularization.
    """

    def __init__(
        self,
        encoder: RecurrentEncoder,
        transition: Transition,
        target_decoders: Mapping[str, nn.Module],
        *,
        prior_weight: float = 1e-5,
        transition_weight: float = 1.0,
        repulsion_weight: float = 5.0,
        target_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.transition = transition
        self.target_decoders = nn.ModuleDict(target_decoders)

        self.prior_weight = prior_weight
        self.transition_weight = transition_weight
        self.repulsion_weight = repulsion_weight
        self.target_weights = (
            dict(target_weights)
            if target_weights is not None
            else {"neural": 1.0, "behavior": 5.0}
        )

    def forward(self, x: torch.Tensor, k_samples: int = 1) -> Dict[str, Any]:
        if x.ndim == 2:
            x = x.unsqueeze(0)

        x_tiled = x.unsqueeze(0).expand(k_samples, *x.shape).contiguous()
        z_enc, mu_enc, logvar_enc = self.encoder(x_tiled)
        z_trans, mu_trans, logvar_trans = self.transition(z_enc)
        target_preds = {name: dec(z_enc) for name, dec in self.target_decoders.items()}

        return {
            "z_enc": z_enc,
            "mu_enc": mu_enc,
            "logvar_enc": logvar_enc,
            "z_trans": z_trans,
            "mu_trans": mu_trans,
            "logvar_trans": logvar_trans,
            "target_preds": target_preds,
        }

    def compute_log_probs(
        self,
        forward_outs: Dict[str, Any],
        y_targets: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        z_enc = forward_outs["z_enc"]
        mu_enc = forward_outs["mu_enc"]
        logvar_enc = forward_outs["logvar_enc"]
        mu_trans = forward_outs["mu_trans"]
        logvar_trans = forward_outs["logvar_trans"]
        target_preds = forward_outs["target_preds"]

        log_q_z = self.encoder.log_prob(z_enc, mu_enc, logvar_enc)

        z0 = z_enc[..., 0, :]
        log_p_z0 = -0.5 * (z0.pow(2).sum(dim=-1) + z0.size(-1) * math.log(2.0 * math.pi))

        log_p_z_trans = self.transition.log_prob(
            z_enc[..., 1:, :],
            mu_trans[..., :-1, :],
            logvar_trans[..., :-1, :],
        )

        log_p_y = {
            name: self.target_decoders[name].log_prob(pred, y_targets[name]).mean(dim=-1)
            for name, pred in target_preds.items()
        }

        return {
            "log_q_z": log_q_z,
            "log_p_z0": log_p_z0,
            "log_p_z_trans": log_p_z_trans,
            "log_p_y_given_z_dict": log_p_y,
        }

    def step(
        self,
        batch: Dict[str, Any],
        k_samples: int = 5,
        *,
        transition_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        x = batch["neural"]
        y_targets = dict(batch["targets"])
        if "neural" in self.target_decoders and "neural" not in y_targets:
            y_targets["neural"] = x

        forward_outs = self.forward(x, k_samples=k_samples)
        log_probs = self.compute_log_probs(forward_outs, y_targets)

        log_q_z = log_probs["log_q_z"]
        log_p_z0 = log_probs["log_p_z0"]
        log_p_z_trans = log_probs["log_p_z_trans"]
        log_p_y = log_probs["log_p_y_given_z_dict"]

        log_w_prior = log_p_z0 - log_q_z[..., 0]
        log_w_trans = log_p_z_trans.mean(dim=-1) - log_q_z[..., 1:].mean(dim=-1)
        log_w_dec_total = sum(
            self.target_weights.get(name, 1.0) * val for name, val in log_p_y.items()
        )

        tw = self.transition_weight if transition_weight is None else transition_weight
        log_w = self.prior_weight * log_w_prior + tw * log_w_trans + log_w_dec_total

        log_w_max = log_w.max(dim=0, keepdim=True).values
        log_w_centered = log_w - log_w_max
        logsum = torch.logsumexp(log_w_centered, dim=0)
        iw_elbo = (logsum + log_w_max.squeeze(0) - math.log(log_w.size(0))).mean()
        loss_iwae = -iw_elbo

        # Repulsive regularization across timesteps within each window
        z_enc = forward_outs["z_enc"]
        k_dim, b_dim, t_dim, d_dim = z_enc.shape
        z_flat = z_enc.reshape(k_dim * b_dim, t_dim, d_dim)
        z_sq = z_flat.pow(2).sum(dim=2, keepdim=True)
        dist_sq = (z_sq - 2.0 * (z_flat @ z_flat.transpose(1, 2)) + z_sq.transpose(1, 2)).clamp_(min=0.0)
        dist_sq.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
        loss_repulsive = torch.exp(-dist_sq).mean()

        total_loss = loss_iwae + self.repulsion_weight * loss_repulsive

        with torch.no_grad():
            weights = torch.exp(log_w_centered - logsum.unsqueeze(0))
            iw_prior = (weights * log_w_prior).sum(dim=0).mean()
            iw_trans = (weights * log_w_trans).sum(dim=0).mean()
            iw_dec = {name: (weights * val).sum(dim=0).mean() for name, val in log_p_y.items()}

        return {
            "total_loss": total_loss,
            "iw_elbo": -iw_elbo.detach(),
            "loss_prior": -iw_prior.detach(),
            "loss_transition": -iw_trans.detach(),
            "loss_targets": {name: -val.detach() for name, val in iw_dec.items()},
            "loss_repulsive": loss_repulsive.detach(),
        }

    def fit(
        self,
        dataset,
        *,
        iterations: int = 2000,
        batch_size: int = 256,
        window_len: int = 128,
        k_samples: int = 5,
        transition_warmup: int = 500,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        optimizer: Optional[Optimizer] = None,
        show_progress: bool = True,
    ) -> Dict[str, List[float]]:
        """Train NEBULA with AdamW, cosine LR decay, and optional linear transition warm-up."""
        self.train()
        if optimizer is None:
            optimizer = AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=iterations)

        max_start = dataset.T - window_len
        if max_start <= 0:
            raise ValueError(f"window_len ({window_len}) must be smaller than dataset length ({dataset.T}).")

        history: Dict[str, List[float]] = {}
        pbar = tqdm(range(iterations), disable=not show_progress)

        for it in pbar:
            idxs = torch.randint(
                low=0, high=max_start, size=(batch_size,), device=dataset.device, dtype=torch.long
            )
            batch = dataset.gather(idxs, window_len)

            if transition_warmup > 0:
                tw = self.transition_weight * min(1.0, it / transition_warmup)
            else:
                tw = self.transition_weight

            optimizer.zero_grad()
            losses = self.step(batch, k_samples=k_samples, transition_weight=tw)
            losses["total_loss"].backward()
            optimizer.step()
            scheduler.step()

            for stat_name, stat_value in losses.items():
                if isinstance(stat_value, torch.Tensor):
                    history.setdefault(stat_name, []).append(stat_value.item())
                elif isinstance(stat_value, dict):
                    for key, val in stat_value.items():
                        history.setdefault(f"{stat_name}_{key}", []).append(val.item())

            if show_progress and (it % 25 == 0 or it == iterations - 1):
                pbar.set_postfix(
                    loss=f"{history['total_loss'][-1]:.3f}",
                    trans=f"{history['loss_transition'][-1]:.3f}",
                    rep=f"{history['loss_repulsive'][-1]:.4f}",
                )

        return history

    @torch.no_grad()
    def encode(self, neural_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a causal pass of the encoder over a recording ``(T, N)``."""
        self.eval()
        z, mu, logvar = self.encoder(neural_data)
        return z.squeeze(0), mu.squeeze(0), logvar.squeeze(0)

    @torch.no_grad()
    def decode(self, z_sequence: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Decode continuous neural traces and behavioral logits from a latent trajectory ``(T, D)``."""
        self.eval()
        z_in = z_sequence.unsqueeze(0) if z_sequence.ndim == 2 else z_sequence
        return {name: dec(z_in).squeeze(0) for name, dec in self.target_decoders.items()}

    @torch.no_grad()
    def generate(
        self,
        *,
        num_steps: int,
        x0: Optional[torch.Tensor] = None,
        z0: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Autoregressively sample a latent rollout and decode neural activity and behavior."""
        self.eval()
        if z0 is None:
            if x0 is None:
                raise ValueError("generate: provide either x0 or z0.")
            z_current, _, _ = self.encoder(x0.view(1, 1, 1, -1))
        else:
            z_current = z0

        if z_current.ndim == 2:
            z_current = z_current[-1, :]
        elif z_current.ndim == 3:
            z_current = z_current[-1, -1, :]
        elif z_current.ndim == 4:
            z_current = z_current[-1, -1, -1, :]
        z_current = z_current.view(1, -1)

        zs = [z_current]
        mu_seq = []
        logvar_seq = []

        for _ in range(num_steps):
            z_next, mu_next, logvar_next = self.transition(z_current)
            zs.append(z_next)
            mu_seq.append(mu_next)
            logvar_seq.append(logvar_next)
            z_current = z_next

        z_sequence = torch.cat(zs, dim=-2).squeeze()
        mu_sequence = torch.cat(mu_seq, dim=-2).squeeze()
        logvar_sequence = torch.cat(logvar_seq, dim=-2).squeeze()

        target_preds = {
            name: dec(z_sequence.unsqueeze(0)).squeeze(0)
            for name, dec in self.target_decoders.items()
        }

        return {
            "z_sequence": z_sequence,
            "mu_sequence": mu_sequence,
            "logvar_sequence": logvar_sequence,
            "target_preds": target_preds,
        }

    def initialize_lazy_layers(self, num_neurons: int) -> None:
        """Materialize LazyLinear parameters via a single dummy forward pass."""
        device = next(self.parameters()).device
        dummy_x = torch.zeros((1, 1, num_neurons), dtype=torch.float32, device=device)
        with torch.no_grad():
            dummy_z, _, _ = self.encoder(dummy_x)
            _ = self.transition(dummy_z)
            for dec in self.target_decoders.values():
                _ = dec(dummy_z)

    def summary(self, num_neurons: int) -> int:
        """Initialize lazy modules and print a parameter count summary."""
        self.initialize_lazy_layers(num_neurons)
        enc_n = sum(p.numel() for p in self.encoder.parameters())
        tr_n = sum(p.numel() for p in self.transition.parameters())
        dec_counts = {
            name: sum(p.numel() for p in dec.parameters())
            for name, dec in self.target_decoders.items()
        }
        total = enc_n + tr_n + sum(dec_counts.values())
        print(f"{'Module':<16}{'Parameters':>12}")
        print("-" * 28)
        print(f"{'Encoder':<16}{enc_n:>12,}")
        print(f"{'Transition':<16}{tr_n:>12,}")
        for name, cnt in dec_counts.items():
            print(f"{'Decoder:' + name:<16}{cnt:>12,}")
        print("-" * 28)
        print(f"{'Total':<16}{total:>12,}")
        return total

    def save(self, path: Union[str, PathLike]) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: Union[str, PathLike], map_location: str = "cpu") -> "NEBULA":
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
        # Support checkpoints saved with a CorruptedGRU wrapper (`encoder.recurrent_module.gru.*`)
        remapped = {
            k.replace("encoder.recurrent_module.gru.", "encoder.recurrent_module."): v
            for k, v in state_dict.items()
        }
        self.load_state_dict(remapped)
        return self


def build_nebula(
    num_neurons: int,
    num_classes: int = 8,
    *,
    latent_dim: int = 3,
    hidden_dim: int = 128,
    logvar_lims: Tuple[float, float] = (-12.0, -3.0),
    prior_weight: float = 1e-5,
    transition_weight: float = 1.0,
    repulsion_weight: float = 5.0,
    neural_weight: float = 1.0,
    behavior_weight: float = 5.0,
    device: Union[str, torch.device] = "cpu",
) -> NEBULA:
    """Construct the standard NEBULA architecture from the paper and initialize its parameters."""
    encoder = RecurrentEncoder(
        recurrent_module=nn.GRU(
            input_size=num_neurons, hidden_size=hidden_dim, num_layers=1, batch_first=True
        ),
        body_module=_residual_mlp(hidden_dim, num_blocks=3, expand_factor=4),
        gaussian_module=GaussianLayer(latent_dim, logvar_lims=logvar_lims),
    )

    transition = Transition(
        body_module=_residual_mlp(hidden_dim, num_blocks=3, expand_factor=4),
        gaussian_module=GaussianLayer(latent_dim, logvar_lims=logvar_lims),
        residual_mode="bounded",
    )

    decoder_neural = RecurrentContinuousDecoder(
        recurrent_module=nn.GRU(
            input_size=latent_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True
        ),
        body_module=_residual_mlp(hidden_dim, num_blocks=2, expand_factor=4),
        output_dim=num_neurons,
    )

    decoder_behavior = RecurrentDiscreteDecoder(
        recurrent_module=nn.GRU(
            input_size=latent_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True
        ),
        num_classes=num_classes,
    )

    model = NEBULA(
        encoder=encoder,
        transition=transition,
        target_decoders={"neural": decoder_neural, "behavior": decoder_behavior},
        prior_weight=prior_weight,
        transition_weight=transition_weight,
        repulsion_weight=repulsion_weight,
        target_weights={"neural": neural_weight, "behavior": behavior_weight},
    ).to(device)
    model.initialize_lazy_layers(num_neurons)
    return model
