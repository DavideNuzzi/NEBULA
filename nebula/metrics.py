"""Evaluation metrics for neural reconstruction and autonomous generative rollouts."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _to_numpy_1d(y) -> np.ndarray:
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    return np.squeeze(np.asarray(y)).astype(np.int64)


def compute_class_frequency(
    y,
    classes: Optional[Sequence[int]] = None,
    smoothing: Optional[float] = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute discrete behavioral state occupancy frequencies with optional additive smoothing."""
    y = _to_numpy_1d(y)
    if classes is None:
        classes = np.arange(int(y.max()) + 1)
    classes = np.asarray(classes, dtype=np.int64)
    n_classes = len(classes)
    bins = np.concatenate((classes, [n_classes + 1])) - 0.5
    counts, _ = np.histogram(y, bins=bins, density=False)
    if smoothing is None:
        smoothing = 1.0 / n_classes
    freq = (counts + smoothing) / (counts.sum() + smoothing * n_classes)
    return freq, bins


def class_frequency_kl_divergence(
    y_true,
    y_gen,
    classes: Sequence[int] = tuple(range(8)),
    smoothing: Optional[float] = None,
    base: float = 2.0,
) -> float:
    """Compute KL(p_true || p_gen) between behavioral state distributions."""
    f_true, _ = compute_class_frequency(y_true, classes=classes, smoothing=smoothing)
    f_gen, _ = compute_class_frequency(y_gen, classes=classes, smoothing=smoothing)
    mask = f_true > 0
    return float(np.sum(f_true[mask] * np.log(f_true[mask] / f_gen[mask])) / np.log(base))


def compute_transition_matrix(
    y,
    classes: Sequence[int] = tuple(range(8)),
    smoothing: float = 0.0,
) -> np.ndarray:
    """Row-stochastic frame-to-frame transition probability matrix (including self-transitions)."""
    y = _to_numpy_1d(y)
    classes = np.asarray(classes, dtype=np.int64)
    n_classes = len(classes)
    y_idx = np.searchsorted(classes, y)
    counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(counts, (y_idx[:-1], y_idx[1:]), 1)
    row_sums = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (counts.astype(np.float64) + smoothing) / (row_sums + smoothing * n_classes)


def compute_dwell_times(
    y,
    fps: float,
    num_states: int = 7,
    min_steps: int = 3,
) -> List[np.ndarray]:
    """Extract bout durations (in seconds) per state, excluding truncated boundary bouts."""
    y = _to_numpy_1d(y)
    starts = np.r_[0, np.flatnonzero(np.diff(y) != 0) + 1]
    labels = y[starts][1:-1]
    lengths = np.diff(np.r_[starts, len(y)])[1:-1]
    return [lengths[(labels == state) & (lengths >= min_steps)] / fps for state in range(num_states)]


def neural_r2(x_true: np.ndarray, x_pred: np.ndarray) -> float:
    """Variance-weighted R^2 pooled across all neurons and timesteps."""
    x_true = np.asarray(x_true, dtype=np.float64)
    x_pred = np.asarray(x_pred, dtype=np.float64)
    ss_res = np.sum((x_true - x_pred) ** 2)
    ss_tot = np.sum((x_true - x_true.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def balanced_accuracy(y_true, y_pred, num_states: int = 7) -> float:
    """Macro-averaged recall across annotated locomotor states (excluding 'no state')."""
    yt = _to_numpy_1d(y_true)
    yp = _to_numpy_1d(y_pred)
    recalls = []
    for c in range(num_states):
        mask = yt == c
        if mask.any():
            recalls.append(float((yp[mask] == c).mean()))
    return float(np.mean(recalls))


def functional_connectivity(x: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlation matrix across neurons (N, N)."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        fc = np.corrcoef(x.T)
    return np.nan_to_num(fc, nan=0.0)


def fc_correlation(fc_true: np.ndarray, fc_gen: np.ndarray) -> float:
    """Upper-triangular Pearson correlation r between two functional connectivity matrices."""
    iu = np.triu_indices(fc_true.shape[0], 1)
    return float(np.corrcoef(fc_true[iu], fc_gen[iu])[0, 1])


def fc_r2(fc_true: np.ndarray, fc_gen: np.ndarray) -> float:
    """Coefficient of determination R^2_FC over upper-triangular functional connectivity entries."""
    iu = np.triu_indices(fc_true.shape[0], 1)
    a, b = fc_true[iu], fc_gen[iu]
    return float(1.0 - np.sum((b - a) ** 2) / np.sum((a - a.mean()) ** 2))


def label_freqs_pseudocount(y, num_classes: int = 8, pseudocount: float = 0.0) -> np.ndarray:
    """Normalized state frequencies with optional additive pseudocount per class."""
    y = _to_numpy_1d(y)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64) + pseudocount
    return counts / counts.sum()


def kl_nats(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats over non-zero entries of p."""
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def datalen_window(total_frames: int, length: int, fold: int) -> Tuple[int, int]:
    """Deterministic contiguous training window [start, start + length) used in Fig. S8."""
    start = int(np.random.default_rng(1000 + length).integers(0, total_frames - length + 1, size=20)[fold])
    return start, start + length


def command_interneuron_tests(effects: Dict[Tuple[str, str], np.ndarray]) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Two-sided exact Wilcoxon signed-rank tests with Holm correction across command-neuron effects."""
    from scipy.stats import binomtest, wilcoxon

    results: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key, vals in effects.items():
        vals = np.asarray(vals, dtype=float)
        n_pos = int((vals > 0).sum())
        n_neg = int((vals < 0).sum())
        results[key] = {
            "median": float(np.median(vals)),
            "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "wilcoxon_W": float(wilcoxon(vals).statistic),
            "wilcoxon_p": float(wilcoxon(vals, method="exact").pvalue),
            "sign_p": float(binomtest(n_pos, int((vals != 0).sum())).pvalue),
        }

    pvals = np.array([res["wilcoxon_p"] for res in results.values()])
    order = np.argsort(pvals)
    holm = np.empty_like(pvals)
    holm[order] = np.minimum(1.0, np.maximum.accumulate((len(pvals) - np.arange(len(pvals))) * pvals[order]))
    for res, ph in zip(results.values(), holm):
        res["wilcoxon_p_holm"] = float(ph)
    return results
