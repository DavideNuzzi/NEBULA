"""Publication-quality plotting helpers for NEBULA trajectories, statistics, and virtual worms."""

from __future__ import annotations

import colorsys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.colors as mc
import matplotlib.lines as mlines
import numpy as np
import torch
from matplotlib import cm, colors as mcolors, pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.interpolate import interp1d
from scipy.stats import gaussian_kde

from nebula.data import BEHAVIOR_NAMES, FPS

BEHAVIOR_COLORS = [
    "#3D9ED6",  # forward
    "#E24A33",  # slow
    "#FBC15E",  # reverse 1
    "#8EBA42",  # reverse 2
    "#988ED5",  # reverse sus
    "#FFB5B8",  # dorsal turn
    "#B66213",  # ventral turn
    "#777777",  # no state
]

TRUE_GEN_COLORS = {"True": "#649bda", "Generated": "#e63946"}
TRUE_DEC_COLORS = ("#1A1A1A", "#2a78d6")
WORM_COLORS = ["#0072B2", "#E69F00", "#882255", "#56B4E9", "#A6611A"]


def apply_paper_style(font_size: float = 9.0) -> None:
    """Configure clean matplotlib defaults suitable for interactive notebooks and vector PDFs."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": font_size,
            "axes.labelsize": font_size + 1,
            "axes.titlesize": font_size + 1,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "legend.fontsize": font_size,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.2,
            "figure.dpi": 130,
        }
    )


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    hex_str = hex_str.lstrip("#")
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def mix_hex_colors(c1: str, c2: str, fac: float = 0.5) -> str:
    rgb1, rgb2 = hex_to_rgb(c1), hex_to_rgb(c2)
    mixed = [round(rgb1[i] + (rgb2[i] - rgb1[i]) * fac) for i in range(3)]
    return rgb_to_hex(*mixed)


def lighter(color: str, fac: float = 0.55) -> str:
    return mix_hex_colors(color, "#FFFFFF", fac=fac)


def darker(color: str, fac: float = 0.4) -> str:
    return mix_hex_colors(color, "#000000", fac=fac)


def adjust_lightness(color, amount: float = 0.5):
    try:
        c = mc.cnames[color]
    except Exception:
        c = color
    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(max(0.0, min(1.0, h)), max(0.0, min(1.0, amount * l)), max(0.0, min(1.0, s)))


def spatial_filter_mask(points: np.ndarray, radius: float = 0.1, return_mask: bool = False):
    """Greedily subsample points so kept points are separated by at least ``radius``."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float)
    tree = cKDTree(pts)
    keep_mask = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not keep_mask[i]:
            continue
        for idx in tree.query_ball_point(pts[i], radius + 1e-6):
            if idx != i:
                keep_mask[idx] = False
    return keep_mask if return_mask else pts[keep_mask]


def project_to_3d(z: np.ndarray) -> np.ndarray:
    """Return 2D/3D latents unchanged, or project higher-D latents onto their top 3 PCs."""
    z = np.asarray(z, dtype=float)
    if z.shape[1] > 3:
        centered = z - z.mean(axis=0)
        return centered @ np.linalg.svd(centered, full_matrices=False)[2][:3].T
    return z


def project_pair_same_axes(enc: np.ndarray, gen: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project encoded and generated latents into shared 3D coordinates (encoded PCs if D > 3)."""
    if enc.shape[1] <= 3:
        return enc, gen
    center = enc.mean(axis=0)
    basis = np.linalg.svd(enc - center, full_matrices=False)[2][:3].T
    return (enc - center) @ basis, (gen - center) @ basis


def _trajectory_2d(
    ax,
    z: np.ndarray,
    y: np.ndarray,
    colors: Sequence[str],
    markersize: float,
    marker_alpha: float,
    linewidth: float,
    line_alpha: float,
    marker_edge_width: float = 0.0,
) -> None:
    ends = list(np.flatnonzero(y[1:] != y[:-1])) + [len(y) - 1]
    prev = 0
    for ind in ends:
        c = colors[int(y[ind]) % len(colors)]
        seg = z[prev : ind + 1]
        if marker_alpha > 0 and markersize > 0:
            ax.plot(*seg.T, "o", color=c, markersize=markersize, alpha=marker_alpha, mew=marker_edge_width)
        if line_alpha > 0:
            ax.plot(*seg.T, "-", lw=linewidth, color=c, alpha=line_alpha)
            if ind < len(z) - 2:
                ax.plot(z[ind + 1 : ind + 3, 0], z[ind + 1 : ind + 3, 1], lw=linewidth, color=c, alpha=line_alpha)
        prev = ind


def plot_latent_trajectory(
    z_latent,
    label=None,
    *,
    ax=None,
    fig=None,
    figsize: Tuple[float, float] = (6.5, 5.5),
    colors: Optional[Sequence[str]] = None,
    cmap: str = "turbo",
    elev: float = 30,
    azim: float = 160,
    roll: float = 0,
    markersize: float = 1.5,
    marker_alpha: float = 0.8,
    linewidth: float = 0.5,
    line_alpha: float = 0.6,
    marker_edge_width: float = 0.0,
    label_name: Optional[str] = None,
    legend_label_names: Optional[Dict[int, str]] = None,
    show_legend: bool = True,
    show_colorbar: bool = True,
    axis_labels: Sequence[str] = ("Latent Dim 1", "Latent Dim 2", "Latent Dim 3"),
):
    """Plot a 2D or 3D latent trajectory colored by discrete states or continuous scalar values."""
    if isinstance(z_latent, torch.Tensor):
        z_latent = z_latent.detach().cpu().numpy()
    z_latent = np.squeeze(np.asarray(z_latent, dtype=float))
    if z_latent.shape[-1] > 3:
        z_latent = project_to_3d(z_latent)

    if label is None:
        label_arr = np.zeros(len(z_latent), dtype=np.int64)
    else:
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()
        label_arr = np.squeeze(np.asarray(label))

    colors = list(colors) if colors is not None else BEHAVIOR_COLORS
    is_discrete = np.issubdtype(label_arr.dtype, np.integer)

    if z_latent.shape[-1] == 2:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        elif fig is None:
            fig = ax.figure
        _trajectory_2d(
            ax, z_latent, label_arr.astype(int), colors, markersize, marker_alpha, linewidth, line_alpha, marker_edge_width
        )
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        return fig, ax

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection="3d")
        ax.view_init(elev=elev, azim=azim, roll=roll)
    elif fig is None:
        fig = ax.figure

    if is_discrete:
        ends = list(np.flatnonzero(label_arr[1:] != label_arr[:-1])) + [len(label_arr) - 1]
        prev = 0
        for ind in ends:
            lbl = int(label_arr[ind])
            c = colors[lbl % len(colors)]
            seg = z_latent[prev : ind + 1]
            if marker_alpha > 0 and markersize > 0:
                ax.plot(*seg.T, "o", color=c, markersize=markersize, alpha=marker_alpha, mew=marker_edge_width)
            if line_alpha > 0:
                ax.plot(*seg.T, "-", lw=linewidth, color=c, alpha=line_alpha)
                if ind < len(z_latent) - 2:
                    ax.plot(
                        [z_latent[ind + 1, 0], z_latent[ind + 2, 0]],
                        [z_latent[ind + 1, 1], z_latent[ind + 2, 1]],
                        [z_latent[ind + 1, 2], z_latent[ind + 2, 2]],
                        lw=linewidth,
                        color=c,
                        alpha=line_alpha,
                    )
            prev = ind

        if show_legend:
            unique_labels = np.unique(label_arr)
            handles = []
            names = []
            for lbl in unique_labels:
                c = colors[int(lbl) % len(colors)]
                handles.append(
                    mlines.Line2D([], [], color=c, linestyle="-", lw=max(1.2, linewidth * 2), marker=".", ms=max(4, markersize * 2))
                )
                if legend_label_names is not None:
                    names.append(legend_label_names.get(int(lbl), str(lbl)))
                elif int(lbl) < len(BEHAVIOR_NAMES):
                    names.append(BEHAVIOR_NAMES[int(lbl)])
                else:
                    names.append(str(lbl))
            ax.legend(handles=handles, labels=names, loc="center left", bbox_to_anchor=(1.05, 0.5), frameon=True, title=label_name)
    else:
        vmin, vmax = float(np.nanmin(label_arr)), float(np.nanmax(label_arr))
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        if marker_alpha > 0 and markersize > 0:
            ax.scatter(*z_latent.T, s=markersize, c=label_arr, alpha=marker_alpha, cmap=cmap, norm=norm)
        if line_alpha > 0:
            pts = z_latent.reshape(-1, 1, 3)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = Line3DCollection(segs, cmap=cmap, norm=norm, linewidth=linewidth, alpha=line_alpha)
            lc.set_array(label_arr[:-1])
            ax.add_collection(lc)
        if show_colorbar:
            sm = cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array(label_arr)
            fig.colorbar(sm, ax=ax, shrink=0.45, aspect=12, pad=0.1, label=label_name or "")

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_zlabel(axis_labels[2])
    return fig, ax


def plot_vector_field(
    x,
    field,
    *,
    ax=None,
    fig=None,
    figsize: Tuple[float, float] = (6.5, 5.5),
    cmap: str = "nipy_spectral",
    elev: float = 30,
    azim: float = 160,
    fixed_arrow_length: Optional[float] = 0.4,
    arrow_length_ratio: float = 1.5,
    show_colorbar: bool = True,
    axis_labels: Sequence[str] = ("Latent Dim 1", "Latent Dim 2", "Latent Dim 3"),
):
    """Plot a 3D transition-rate vector field colored by instantaneous drift magnitude."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(field, torch.Tensor):
        field = field.detach().cpu().numpy()
    x = np.squeeze(np.asarray(x, dtype=float))
    field = np.squeeze(np.asarray(field, dtype=float))

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection="3d")
        ax.view_init(elev=elev, azim=azim)
    elif fig is None:
        fig = ax.figure

    magnitudes = np.linalg.norm(field, axis=1)
    norm = mcolors.Normalize(vmin=float(magnitudes.min()), vmax=float(magnitudes.max()))
    arrow_colors = plt.get_cmap(cmap)(norm(magnitudes))

    arrows = field.copy()
    if fixed_arrow_length is not None:
        arrows = arrows / np.maximum(magnitudes[:, None], 1e-12) * fixed_arrow_length

    ax.quiver(*x.T, *arrows.T, arrow_length_ratio=arrow_length_ratio, pivot="tail", colors=arrow_colors, linewidths=1.0)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_zlabel(axis_labels[2])

    if show_colorbar:
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array(magnitudes)
        fig.colorbar(sm, ax=ax, shrink=0.45, aspect=12, pad=0.1, label="Magnitude")
    return fig, ax


class Arrow3D(FancyArrowPatch):
    """3D arrow artist used to render localized steering vectors."""

    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def plot_steering_arrows_3d(
    ax,
    positions: np.ndarray,
    forces: np.ndarray,
    *,
    threshold: float = 0.1,
    arrow_mag_fac: float = 2.0,
    correction_power: float = 0.5,
    stride: int = 5,
) -> None:
    """Overlay black-bordered white 3D steering arrows where ``||u|| > threshold``."""
    mags = np.linalg.norm(forces, axis=-1)
    max_mag = float(mags.max()) if len(mags) else 1.0
    for t in range(stride, len(mags), stride):
        mag = float(mags[t])
        if mag > threshold:
            scaled = (mag / max_mag) ** correction_power * max_mag
            start = positions[t]
            end = start + forces[t] / mag * scaled * arrow_mag_fac
            ms = scaled * 20.0
            ax.add_artist(
                Arrow3D([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                        mutation_scale=ms, linewidth=3.2, arrowstyle="-|>", color="k", shrinkA=0, shrinkB=0)
            )
            ax.add_artist(
                Arrow3D([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                        mutation_scale=ms, linewidth=1.4, arrowstyle="-|>", color="w", shrinkA=0, shrinkB=2)
            )


def plot_neural_raster(
    neural: np.ndarray,
    *,
    fps: float = FPS,
    tick_every_min: float = 2.0,
    cmap: str = "magma",
    vmin: float = 0.0,
    vmax: float = 2.0,
    figsize: Tuple[float, float] = (10, 2.5),
    ylabel: str = "Neuron",
    cbar_label: str = "Activity (ΔF/F)",
    ax=None,
):
    """Plot a (T, N) neural activity heatmap with neuron 0 at the bottom and time in minutes."""
    x = np.asarray(neural, dtype=float)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    im = ax.imshow(
        x.T,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="none",
    )
    total_min = len(x) / fps / 60.0
    mins = np.arange(0, total_min + 1e-9, tick_every_min)
    ax.set_xticks(mins * 60.0 * fps, [f"{m:g}" for m in mins])
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, shrink=0.85, aspect=14, pad=0.02, label=cbar_label)
    return fig, ax


def plot_frequency_comparison(
    freq_first,
    freq_second,
    *,
    names: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    labels: Tuple[str, str] = ("True", "Generated"),
    ax=None,
    figsize: Tuple[float, float] = (5.5, 3.8),
    bar_width: float = 0.38,
    hatch: str = "///",
    marker_size: float = 0.0,
    seed: int = 0,
    legend_loc: str = "upper right",
):
    """Compare two discrete state frequency distributions (single vector or ensemble of samples)."""
    F = [np.atleast_2d(np.asarray(f, dtype=float)) for f in (freq_first, freq_second)]
    n_classes = F[0].shape[1]
    names = list(names) if names is not None else BEHAVIOR_NAMES[:n_classes]
    colors = list(colors) if colors is not None else BEHAVIOR_COLORS[:n_classes]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    rng = np.random.default_rng(seed)
    k = np.arange(n_classes)

    def _bar_kw(idx: int, col: str) -> dict:
        if idx == 0:
            return dict(facecolor=lighter(col), edgecolor=col, hatch=hatch, linewidth=0)
        return dict(facecolor=col, edgecolor=col, linewidth=0)

    ax.grid(True, linestyle=":", alpha=0.5)
    for i, (Fi, off) in enumerate(zip(F, (-bar_width / 2, bar_width / 2))):
        many = len(Fi) > 1
        heights = np.median(Fi, axis=0) if many else Fi[0]
        for j in k:
            ax.bar(j + off, heights[j], width=bar_width, zorder=10, **_bar_kw(i, colors[j]))
        if many:
            lo, hi = np.percentile(Fi, 5, axis=0), np.percentile(Fi, 95, axis=0)
            for j in k:
                ax.errorbar(
                    j + off, heights[j],
                    yerr=[[heights[j] - lo[j]], [hi[j] - heights[j]]],
                    fmt="none", ecolor=darker(colors[j], 0.6), elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=12,
                )
            if marker_size > 0:
                jit = rng.uniform(-0.22, 0.22, len(Fi)) * bar_width
                for j in k:
                    ax.scatter(j + off + jit, Fi[:, j], s=marker_size, color=darker(colors[j], 0.6), linewidths=0, zorder=13)

    ax.set_xticks(k, names, rotation=90)
    ax.set_xlim(-0.6, n_classes - 0.4)
    ax.set_ylabel("Frequency")
    grey = BEHAVIOR_COLORS[-1]
    ax.legend(handles=[Patch(**_bar_kw(i, grey)) for i in range(2)], labels=list(labels), loc=legend_loc)
    return fig, ax


def plot_frequency_boxplot(
    freq_first,
    freq_second,
    *,
    names: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    labels: Tuple[str, str] = ("True", "Decoded"),
    ax=None,
    figsize: Tuple[float, float] = (5.5, 4.0),
    paired: bool = False,
    marker_size: float = 5.0,
    seed: int = 0,
):
    """Paired Tukey boxplots comparing state frequency distributions across folds or worms."""
    F = [np.atleast_2d(np.asarray(f, dtype=float)) for f in (freq_first, freq_second)]
    n_classes = F[0].shape[1]
    names = list(names) if names is not None else BEHAVIOR_NAMES[:n_classes]
    colors = list(colors) if colors is not None else BEHAVIOR_COLORS[:n_classes]
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    box_w, pair_gap, group_gap = 0.4, 0.12, 0.5
    pitch = 2 * box_w + pair_gap + group_gap
    x = np.arange(n_classes) * pitch
    half = (box_w + pair_gap) / 2
    rng = np.random.default_rng(seed)
    j0 = rng.uniform(-0.2, 0.2, len(F[0])) * box_w
    j1 = j0 if paired else rng.uniform(-0.2, 0.2, len(F[1])) * box_w

    def _box_kw(idx: int, col: str) -> dict:
        if idx == 0:
            return dict(facecolor=lighter(col), edgecolor=col, hatch="///", linewidth=0.9)
        return dict(facecolor=col, edgecolor=col, linewidth=0.9)

    ax.grid(True, linestyle=":", alpha=0.5)
    for i, (Fi, off, jit) in enumerate(zip(F, (-half, half), (j0, j1))):
        for j, xj in enumerate(x):
            line = dict(color=colors[j], linewidth=1.0)
            bp = ax.boxplot(
                Fi[:, j], positions=[xj + off], widths=box_w, patch_artist=True, showfliers=False,
                whis=1.5, medianprops=dict(color=colors[j] if i == 0 else "white", linewidth=1.5),
                whiskerprops=line, capprops=line, manage_ticks=False, zorder=10,
            )
            bp["boxes"][0].set(**_box_kw(i, colors[j]))
            ax.scatter(xj + off + jit, Fi[:, j], s=marker_size, color=darker(colors[j], 0.4), alpha=0.9, lw=0, zorder=13)
    if paired:
        for j, xj in enumerate(x):
            ax.plot(
                np.vstack([xj - half + j0, xj + half + j0]),
                np.vstack([F[0][:, j], F[1][:, j]]),
                color=darker(colors[j], 0.4), lw=0.6, alpha=0.5, zorder=12.5,
            )

    ax.set_xticks(x, names, rotation=90)
    ax.set_xlim(x[0] - pitch / 2, x[-1] + pitch / 2)
    ax.set_ylabel("Frequency")
    grey = BEHAVIOR_COLORS[-1]
    ax.legend(handles=[Patch(**_box_kw(i, grey)) for i in range(2)], labels=list(labels), loc="upper right")
    return fig, ax


def plot_transition_matrix(
    P: np.ndarray,
    *,
    ax,
    title: str = "",
    names: Sequence[str] = BEHAVIOR_NAMES,
    vmax: float = 0.12,
    min_annot: float = 0.0006,
    fontsize: float = 7.0,
):
    """Plot an 8x8 behavioral transition probability matrix (in %) with text annotations."""
    n = P.shape[0]
    im = ax.pcolormesh(
        np.arange(n + 1) - 0.5, np.arange(n + 1) - 0.5, np.ma.masked_invalid(P),
        cmap="magma", vmin=0.0, vmax=vmax, edgecolors="face", linewidth=0.3,
    )
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    cmap = im.cmap
    for i in range(n):
        for j in range(n):
            v = P[i, j]
            if np.isfinite(v) and v >= min_annot:
                ink = "k" if np.mean(cmap(min(v / vmax, 1.0))[:3]) > 0.5 else "w"
                ax.text(j, i, f"{100 * v:.1f}", ha="center", va="center", fontsize=fontsize, color=ink)
    ax.set_xticks(range(n), names, rotation=90)
    ax.set_yticks(range(n), names)
    ax.tick_params(length=0)
    ax.set_title(title)
    return im


def plot_split_violins(
    ax,
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
    positions: np.ndarray,
    *,
    left_color: str = TRUE_GEN_COLORS["True"],
    right_color: str = TRUE_GEN_COLORS["Generated"],
    width: float = 0.85,
    hatch_left: str = "///",
) -> None:
    """Draw paired asymmetric half-violins (left hatched, right solid) with median bars."""
    for data, side, face, edge, hatch in (
        (left, -1, lighter(left_color, 0.6), left_color, hatch_left),
        (right, 1, right_color, right_color, None),
    ):
        for vals, pos in zip(data, positions):
            body = ax.violinplot([vals], positions=[pos], widths=width, showextrema=False)["bodies"][0]
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.minimum(verts[:, 0], pos) if side < 0 else np.maximum(verts[:, 0], pos)
            body.set(facecolor=face, edgecolor=edge, linewidth=0.7, alpha=1.0, hatch=hatch)
            ax.plot(
                [pos, pos + side * width * 0.45],
                [np.median(vals)] * 2,
                color=edge if side < 0 else "white",
                lw=1.4,
                zorder=4,
            )


def plot_neural_ridge(
    x_rec: np.ndarray,
    x_dec: np.ndarray,
    channel_names: Sequence[str],
    show: Sequence[str],
    *,
    ax=None,
    figsize: Tuple[float, float] = (8.0, 6.5),
    separation_factor: float = 2.5,
    colors: Tuple[str, str] = TRUE_DEC_COLORS,
    labels: Tuple[str, str] = ("True", "Decoded"),
    fps: float = FPS,
    names_fontsize: float = 6.5,
):
    """Stacked ridge plot of recorded vs decoded traces (single model or 5th-95th ensemble band)."""
    x_rec = np.asarray(x_rec, dtype=float)
    X = np.asarray(x_dec, dtype=float)
    if X.ndim == 2:
        X = X[None]
    cols = [list(channel_names).index(n) for n in show]
    rec = x_rec[:, cols]
    med = np.median(X[:, :, cols], axis=0)
    lo, hi = (np.percentile(X[:, :, cols], [5, 95], axis=0) if len(X) > 1 else (None, None))
    t = np.arange(len(rec))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    sep = separation_factor * float(np.mean(np.percentile(rec, 90, axis=0) - np.percentile(rec, 10, axis=0)))
    band_col = lighter(colors[1], 0.45)

    for i in range(len(show)):
        off = -i * sep
        z = 10 + 4 * i
        top = np.maximum(rec[:, i], hi[:, i] if hi is not None else med[:, i])
        floor = min(rec[:, i].min(), (lo if lo is not None else med)[:, i].min()) + off
        ax.fill_between(t, floor, top + off, color="white", linewidth=0, zorder=z)
        if lo is not None:
            ax.fill_between(t, lo[:, i] + off, hi[:, i] + off, color=band_col, alpha=0.7, lw=0, zorder=z + 1)
        ax.plot(t, med[:, i] + off, color=colors[1], lw=1.0, zorder=z + 2)
        ax.plot(t, rec[:, i] + off, color=colors[0], lw=0.55, zorder=z + 3)

    yticks = np.median(rec, axis=0) - np.arange(len(show)) * sep
    ax.set_yticks(np.linspace(yticks[0], yticks[-1], len(yticks)), list(show), fontsize=names_fontsize)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, len(rec))
    mins = np.arange(0, len(rec) / fps / 60.0 + 1e-9, 2)
    ax.set_xticks(mins * 60.0 * fps, [f"{m:g}" for m in mins])
    ax.set_xlabel("Time (minutes)")

    handles = [
        mlines.Line2D([], [], color=colors[0], lw=1.5),
        (Patch(facecolor=band_col, alpha=0.7, lw=0), mlines.Line2D([], [], color=colors[1], lw=1.5))
        if lo is not None
        else mlines.Line2D([], [], color=colors[1], lw=1.5),
    ]
    ax.legend(handles=handles, labels=list(labels), loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    return fig, ax


def plot_neural_ridge_blocks(
    blocks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    channel_names: Sequence[str],
    show: Sequence[str],
    *,
    ax=None,
    figsize: Tuple[float, float] = (10.0, 6.0),
    gap_width: int = 55,
    separation_factor: float = 2.5,
    colors: Tuple[str, str] = TRUE_DEC_COLORS,
    labels: Tuple[str, str] = ("True", "Decoded"),
    fps: float = FPS,
    names_fontsize: float = 6.5,
):
    """Stacked ridge plot across sequential held-out blocks separated by hatched break bands."""
    cols = [list(channel_names).index(n) for n in show]
    segs = []
    centers = []
    tick_labels = []
    cursor = 0
    for frames, x, xh in blocks:
        t = cursor + np.arange(len(frames))
        segs.append((t, np.asarray(x, float)[:, cols], np.asarray(xh, float)[:, cols]))
        centers.append(0.5 * (t[0] + t[-1]))
        tick_labels.append(f"{frames[0] / fps / 60:.1f}-{(frames[-1] + 1) / fps / 60:.1f}")
        cursor = int(t[-1]) + 1 + gap_width

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    rec_all = np.concatenate([s[1] for s in segs])
    sep = separation_factor * float(np.mean(np.percentile(rec_all, 90, axis=0) - np.percentile(rec_all, 10, axis=0)))
    for i in range(len(show)):
        off = -i * sep
        z = 10 + 4 * i
        for t, rec, dec in segs:
            top = np.maximum(rec[:, i], dec[:, i])
            floor = min(rec[:, i].min(), dec[:, i].min()) + off
            ax.fill_between(t, floor, top + off, color="white", lw=0, zorder=z)
            ax.plot(t, dec[:, i] + off, color=colors[1], lw=0.85, zorder=z + 2)
            ax.plot(t, rec[:, i] + off, color=colors[0], lw=0.45, zorder=z + 3)

    for t, _, _ in segs[:-1]:
        x0, x1 = t[-1] + 0.5, t[-1] + 0.5 + gap_width
        ax.axvspan(x0, x1, facecolor="#cac8c3", edgecolor="#76756F", hatch="////", lw=0, zorder=1)

    yticks = np.median(rec_all, axis=0) - np.arange(len(show)) * sep
    ax.set_yticks(np.linspace(yticks[0], yticks[-1], len(yticks)), list(show), fontsize=names_fontsize)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(centers, tick_labels, rotation=90)
    ax.set_xlim(segs[0][0][0] - 1, segs[-1][0][-1] + 1)
    ax.set_xlabel("Time (minutes)")
    handles = [mlines.Line2D([], [], color=c, lw=1.5) for c in colors]
    ax.legend(handles=handles, labels=list(labels), loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    return fig, ax


def plot_worm(
    worm: np.ndarray,
    *,
    length: float = 1.0,
    upscale_factor: Optional[int] = None,
    skip_frames: Optional[int] = None,
    ax=None,
    figsize: Tuple[float, float] = (6.5, 5.0),
    colors="k",
    cmap: str = "viridis",
    axis_offset: float = 1.0,
    fill_alpha: float = 1.0,
    fps: float = 32.0,
    color_by_time: bool = False,
    show_colorbar: bool = False,
    use_grid: bool = True,
):
    """Render one worm posture ``(S, 2)`` or time trajectory ``(S, 2, T)`` as tapered body polygons."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if not isinstance(colors, list):
        colors = [colors]
    cmap_obj = plt.get_cmap(cmap)

    worm_x, worm_y = worm[:, 0], worm[:, 1]
    n_seg = worm.shape[0]
    thickness = (length / 20.0) * np.sin(np.arccos(np.linspace(-0.98, 0.98, n_seg)))
    if worm.ndim == 3:
        thickness = thickness[:, np.newaxis]

    abs_ang = np.arctan2(np.diff(worm_y, axis=0), np.diff(worm_x, axis=0))
    dtheta = np.diff(abs_ang, axis=0)
    dtheta[dtheta < -np.pi] += 2 * np.pi
    dtheta[dtheta > np.pi] -= 2 * np.pi
    theta = np.cumsum(np.concatenate([[abs_ang[0]], dtheta], axis=0), axis=0)
    mid = theta[:-1] + theta[1:]
    wrap = np.abs(theta[:-1] - theta[1:]) < np.pi
    mid = mid * wrap + (mid + 2 * np.pi) * (~wrap)
    angle = np.concatenate([[theta[0]], mid / 2.0, [theta[-1]]])

    dx, dy = -thickness * np.sin(angle), thickness * np.cos(angle)
    x_out = np.concatenate((worm_x + dx, np.flip(worm_x - dx, axis=0), (worm_x + dx)[0:1]), axis=0)
    y_out = np.concatenate((worm_y + dy, np.flip(worm_y - dy, axis=0), (worm_y + dy)[0:1]), axis=0)

    if skip_frames is not None and worm.ndim > 2 and skip_frames > 1:
        x_out = x_out[:, ::skip_frames]
        y_out = y_out[:, ::skip_frames]

    if upscale_factor is not None and upscale_factor != 1:
        s0 = np.linspace(0, 1, n_seg * 2 + 1)
        s1 = np.linspace(0, 1, int((n_seg * 2 + 1) * upscale_factor))
        x_out = interp1d(s0, x_out, kind="cubic", axis=0)(s1)
        y_out = interp1d(s0, y_out, kind="cubic", axis=0)(s1)

    if x_out.ndim == 1:
        x_out = x_out[:, np.newaxis]
        y_out = y_out[:, np.newaxis]

    n_steps = x_out.shape[1]
    verts = np.stack((x_out, y_out), axis=-1).transpose(1, 0, 2)
    facecolors = [
        cmap_obj(j / max(1, n_steps)) if color_by_time else colors[j % len(colors)]
        for j in range(n_steps)
    ]
    ax.add_collection(PolyCollection(verts, facecolors=facecolors, alpha=fill_alpha, linewidths=0, zorder=100))

    ax.set_xlim(float(worm[:, 0].min()) - axis_offset, float(worm[:, 0].max()) + axis_offset)
    ax.set_ylim(float(worm[:, 1].min()) - axis_offset, float(worm[:, 1].max()) + axis_offset)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    if use_grid:
        ax.grid(True, linestyle=":", alpha=0.5)
    if show_colorbar and color_by_time and worm.ndim == 3:
        times = np.arange(worm.shape[2]) / fps
        sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=float(times.max())))
        sm.set_array(times)
        fig.colorbar(sm, ax=ax, shrink=0.55, aspect=12, label="Time (s)")
    return fig, ax


def plot_worm_snapshot(
    worms: np.ndarray,
    *,
    length: float = 1.0,
    ax=None,
    figsize: Tuple[float, float] = (5.5, 4.0),
    colors: Optional[Sequence] = None,
    axis_offset: float = 1.0,
    fill_alpha: float = 1.0,
    use_grid: bool = True,
):
    """Render an ensemble snapshot of worms ``(S, 2, N_worms)`` as filled body polygons."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if colors is None:
        colors = [plt.get_cmap("managua")(v) for v in np.linspace(0, 1, 50) if v < 0.4 or v > 0.6]

    wx, wy = worms[:, 0], worms[:, 1]
    n_seg = worms.shape[0]
    thickness = (length / 20.0) * np.sin(np.arccos(np.linspace(-0.98, 0.98, n_seg)))
    if worms.ndim == 3:
        thickness = thickness[:, np.newaxis]

    abs_ang = np.arctan2(np.diff(wy, axis=0), np.diff(wx, axis=0))
    dtheta = np.diff(abs_ang, axis=0)
    dtheta[dtheta < -np.pi] += 2 * np.pi
    dtheta[dtheta > np.pi] -= 2 * np.pi
    theta = np.cumsum(np.concatenate([[abs_ang[0]], dtheta], axis=0), axis=0)
    mid = theta[:-1] + theta[1:]
    wrap = np.abs(theta[:-1] - theta[1:]) < np.pi
    mid = mid * wrap + (mid + 2 * np.pi) * (~wrap)
    angle = np.concatenate([[theta[0]], mid / 2.0, [theta[-1]]])

    dx, dy = -thickness * np.sin(angle), thickness * np.cos(angle)
    x_out = np.concatenate((wx + dx, np.flip(wx - dx, axis=0), (wx + dx)[0:1]), axis=0)
    y_out = np.concatenate((wy + dy, np.flip(wy - dy, axis=0), (wy + dy)[0:1]), axis=0)

    if x_out.ndim == 1:
        x_out = x_out[:, np.newaxis]
        y_out = y_out[:, np.newaxis]

    n_worms = x_out.shape[1]
    verts = np.stack((x_out, y_out), axis=-1).transpose(1, 0, 2)
    facecolors = [colors[i % len(colors)] for i in range(n_worms)]
    ax.add_collection(PolyCollection(verts, facecolors=facecolors, alpha=fill_alpha, linewidths=0, zorder=100))

    ax.set_xlim(float(worms[:, 0].min()) - axis_offset, float(worms[:, 0].max()) + axis_offset)
    ax.set_ylim(float(worms[:, 1].min()) - axis_offset, float(worms[:, 1].max()) + axis_offset)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    if use_grid:
        ax.grid(True, linestyle=":", alpha=0.5, zorder=-1)
    return fig, ax


def plot_silencing_matrix(
    ax,
    effects: np.ndarray,
    col_names: Sequence[str],
    bold_mask: np.ndarray,
    *,
    fontsize: float = 6.0,
    names_fontsize: float = 7.0,
    rotation: float = 90,
    cbar_label: str = "Change in time (points)",
):
    """Transposed silencing effect matrix (rows = 8 behaviors, cols = silenced conditions)."""
    E = 100.0 * np.asarray(effects, dtype=float).T
    vmax = float(np.abs(E).max())
    im = ax.imshow(E, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i, j in np.ndindex(E.shape):
        txt = f"{E[i, j]:+.0f}"
        ax.text(
            j, i, "0" if txt in ("+0", "-0") else txt,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold_mask[j, i] else "normal",
            color="white" if abs(E[i, j]) > 0.6 * vmax else "#1A1A1A",
        )
    ax.set_yticks(range(8), [n.capitalize() for n in BEHAVIOR_NAMES[:8]], fontsize=names_fontsize)
    ax.set_xticks(range(len(col_names)), col_names, fontsize=names_fontsize, rotation=rotation)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=names_fontsize)
    return im


def add_behavior_legend(target, present: Iterable[int] = range(8), extra=(), **kwargs):
    """Attach a horizontal or vertical behavioral-state color legend."""
    entries = [(BEHAVIOR_COLORS[k], BEHAVIOR_NAMES[k]) for k in present] + list(extra)
    handles = [mlines.Line2D([], [], color=c, marker="o", lw=1.2, ms=3.5) for c, _ in entries]
    return target.legend(handles, [lab for _, lab in entries], **kwargs)


def plot_manifold_grid(
    latents: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    titles: Optional[Sequence[str]] = None,
    *,
    ncols: int = 5,
    figsize: Optional[Tuple[float, float]] = None,
    colors: Optional[Sequence[str]] = None,
    elev: float = 30,
    azim: float = 160,
    markersize: float = 0.6,
    linewidth: float = 0.25,
    marker_alpha: float = 0.9,
    line_alpha: float = 0.85,
    limits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    nticks: int = 3,
    show_legend: bool = True,
):
    """Plot a grid of 2D or 3D manifolds sharing clean styling and optional common limits."""
    n = len(latents)
    nrows = int(np.ceil(n / ncols))
    if figsize is None:
        figsize = (2.7 * ncols, 2.5 * nrows)
    fig = plt.figure(figsize=figsize)
    axs = []
    for i, (z, y) in enumerate(zip(latents, labels)):
        z3 = project_to_3d(z)
        proj = "3d" if z3.shape[1] == 3 else None
        ax = fig.add_subplot(nrows, ncols, i + 1, projection=proj)
        if proj == "3d":
            ax.view_init(elev=elev, azim=azim)
        plot_latent_trajectory(
            z3, y, ax=ax, fig=fig, colors=colors, elev=elev, azim=azim,
            markersize=markersize, marker_alpha=marker_alpha, linewidth=linewidth, line_alpha=line_alpha,
            show_legend=False, axis_labels=("", "", ""),
        )
        lo, hi = (np.nanmin(z3, 0), np.nanmax(z3, 0)) if limits is None else limits[i]
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        if proj == "3d":
            ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
            ax.tick_params(labelsize=6, pad=-2)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_locator(MaxNLocator(nticks))
        else:
            ax.tick_params(labelsize=6)
            ax.xaxis.set_major_locator(MaxNLocator(nticks))
            ax.yaxis.set_major_locator(MaxNLocator(nticks))
        if titles is not None and i < len(titles):
            ax.set_title(titles[i], fontsize=8, pad=2)
        axs.append(ax)

    if show_legend:
        add_behavior_legend(fig, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.01), frameon=False, fontsize=7.5)
    fig.tight_layout(rect=[0, 0.03 if show_legend else 0, 1, 1])
    return fig, axs
