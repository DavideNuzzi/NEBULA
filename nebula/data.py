"""Dataset containers, C. elegans loader, and eigenworm kinematic reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.interpolate import interp1d
from torch.utils.data import Dataset

FPS = 3137.0 / 1080.0  # ~2.9046 Hz (18-minute Kato et al. 2015 worm 1 recording)

BEHAVIOR_DICT = {
    "fwd": 0,
    "slow": 1,
    "rev1": 2,
    "rev2": 3,
    "revsus": 4,
    "dt": 5,
    "vt": 6,
    "nostate": 7,
}

BEHAVIOR_NAMES = [
    "forward",
    "slow",
    "reverse 1",
    "reverse 2",
    "reverse sus",
    "dorsal turn",
    "ventral turn",
    "no state",
]

CORE_NEURONS = [
    "AIBL", "AIBR", "ALA", "AVAL", "AVAR", "AVBL", "AVER",
    "RID", "RIML", "RIMR", "RMED", "RMEL", "RMER", "VB01", "VB02",
]

SHARED_NEURONS_5WORMS = [
    "AIBL", "AIBR", "ALA", "ASKR", "AVAL", "AVAR", "AVBL", "AVBR",
    "AVEL", "AVER", "RIBL", "RID", "RIML", "RIMR", "RIVL", "RIVR",
    "RMED", "RMEL", "RMER", "SMDVR", "VB02",
]


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "empirical"


class Timeseries:
    """Thin tensor wrapper for continuous or discrete multivariate time series."""

    def __init__(self, data: Union[torch.Tensor, np.ndarray, List[Any]], name: str):
        if isinstance(data, list):
            data = np.asarray(data)
        if isinstance(data, np.ndarray):
            dtype = torch.float32 if data.dtype.kind == "f" else torch.long
            tensor = torch.tensor(data, dtype=dtype)
        elif isinstance(data, torch.Tensor):
            tensor = data
        else:
            raise TypeError(f"{name} must be a Tensor, ndarray, or list.")

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(1)
        elif tensor.ndim != 2:
            raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(tensor.shape)}.")

        self.data = tensor
        self.name = name
        self.channels = tensor.shape[1]
        self.dtype = "continuous" if tensor.is_floating_point() else "discrete"

    def to_(self, device: torch.device) -> "Timeseries":
        self.data = self.data.to(device, non_blocking=True)
        return self

    def __len__(self) -> int:
        return self.data.shape[0]

    def __repr__(self) -> str:
        return f"Timeseries(name={self.name!r}, dtype={self.dtype!r}, shape={tuple(self.data.shape)})"


class NeuralDataset(Dataset):
    """Stores aligned neural and behavioral time series and slices random windows for training."""

    def __init__(
        self,
        neural: Union[torch.Tensor, np.ndarray],
        target_labels: Dict[str, Union[torch.Tensor, np.ndarray]],
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.neural = Timeseries(neural, name="neural")
        self.target_labels = {name: Timeseries(arr, name) for name, arr in target_labels.items()}

        lengths = {len(self.neural), *(len(ts) for ts in self.target_labels.values())}
        if len(lengths) != 1:
            raise ValueError(f"All time series must share the same length, got {sorted(lengths)}.")
        self.T = len(self.neural)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.neural.to_(self.device)
        for ts in self.target_labels.values():
            ts.to_(self.device)

    @torch.no_grad()
    def gather(self, idxs: Union[List[int], torch.Tensor], window_len: int) -> Dict[str, Any]:
        if not isinstance(idxs, torch.Tensor):
            idxs = torch.as_tensor(idxs, dtype=torch.long, device=self.device)
        else:
            idxs = idxs.to(self.device, non_blocking=True)
        offsets = torch.arange(window_len, device=self.device)
        grid = idxs.unsqueeze(1) + offsets.unsqueeze(0)
        return {
            "neural": self.neural.data[grid],
            "targets": {name: ts.data[grid] for name, ts in self.target_labels.items()},
        }

    def __len__(self) -> int:
        return self.T

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "neural": self.neural.data[idx],
            "targets": {name: ts.data[idx] for name, ts in self.target_labels.items()},
        }

    def __repr__(self) -> str:
        targets = ", ".join(f"{k}:{tuple(v.data.shape)}" for k, v in self.target_labels.items())
        return f"NeuralDataset(T={self.T}, neural={tuple(self.neural.data.shape)}, targets={{{targets}}}, device={self.device})"


def load_celegans(
    worm: int = 1,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    standardize: bool = False,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[NeuralDataset, Dict[str, Any]]:
    """Load one of the five wild-type immobilized C. elegans recordings (Kato et al., 2015).

    Parameters
    ----------
    worm : int
        Worm index in ``1..5`` (``1`` is the primary worm used in the main figures).
    data_dir : path-like, optional
        Directory containing ``worm_{1..5}.npz``. Defaults to ``<repo>/data/empirical``.
    standardize : bool
        If True, z-score each neuron independently. Single-worm NEBULA uses raw ΔF/F (False).
    device : str or torch.device, optional
        Target device for tensors (defaults to CUDA if available, else CPU).

    Returns
    -------
    dataset : NeuralDataset
        Dataset with ``neural`` (T, N) and ``targets={'behavior': (T, 1)}``.
    meta : dict
        Dictionary with ``neuron_names``, ``behavior_names``, ``num_neurons``, ``num_classes``, ``fps``.
    """
    base = Path(data_dir) if data_dir is not None else _default_data_dir()
    path = base / f"worm_{worm}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Could not find empirical recording at {path}")

    raw = np.load(path, allow_pickle=True)
    neural = torch.as_tensor(raw["neural"], dtype=torch.float32)
    if standardize:
        neural = (neural - neural.mean(dim=0, keepdim=True)) / neural.std(dim=0, keepdim=True)
    behavior = torch.as_tensor(raw["behavior"], dtype=torch.long)

    dataset = NeuralDataset(
        neural=neural,
        target_labels={"behavior": behavior},
        device=device,
    )
    neuron_names = [str(n) for n in raw["neuron_names"]]
    meta = {
        "worm": worm,
        "neuron_names": neuron_names,
        "behavior_names": list(BEHAVIOR_NAMES),
        "behavior_map": {i: name for i, name in enumerate(BEHAVIOR_NAMES)},
        "num_neurons": int(neural.shape[1]),
        "num_classes": len(BEHAVIOR_NAMES),
        "fps": float(raw["fps"]) if "fps" in raw else FPS,
    }
    return dataset, meta


def load_eigenworms(data_dir: Optional[Union[str, Path]] = None) -> np.ndarray:
    """Load the Stephens et al. (2008) eigenworm basis vectors."""
    base = Path(data_dir) if data_dir is not None else _default_data_dir()
    return np.loadtxt(base / "eigenworms.txt")


# --------------------------------------------------------------------------- #
#                     Eigenworm Kinematic Reconstruction                      #
# --------------------------------------------------------------------------- #


def reconstruct_angles(eigenvectors: np.ndarray, eigenmodes: np.ndarray) -> np.ndarray:
    """Project time-varying eigenworm amplitudes back to body-segment tangent angles."""
    n_modes = eigenmodes.shape[1]
    return np.dot(eigenvectors[:, :n_modes], eigenmodes.T)


def compute_segment_positions(
    angles: np.ndarray,
    segment_length: float = 0.01,
    n_segments_target: Optional[int] = None,
) -> np.ndarray:
    """Integrate tangent angles into 2D centerline coordinates (time, segments, xy)."""
    num_segments, t_len = angles.shape
    positions = np.zeros((t_len, num_segments + 1, 2))

    for i in range(num_segments):
        positions[:, i + 1, 0] = positions[:, i, 0] - segment_length * np.cos(angles[i, :])
        positions[:, i + 1, 1] = positions[:, i, 1] - segment_length * np.sin(angles[i, :])

    if n_segments_target is not None:
        old_s = np.linspace(0.0, 1.0, num_segments + 1)
        new_s = np.linspace(0.0, 1.0, n_segments_target + 1)

        def _interp(arr: np.ndarray) -> np.ndarray:
            return interp1d(old_s, arr, kind="cubic", bounds_error=False, fill_value="extrapolate")(new_s)

        pos_x = np.apply_along_axis(_interp, axis=1, arr=positions[:, :, 0])
        pos_y = np.apply_along_axis(_interp, axis=1, arr=positions[:, :, 1])
        positions = np.stack([pos_x, pos_y], axis=-1)

    return positions


def position_to_kymogram(positions: np.ndarray) -> np.ndarray:
    """Convert 2D body-segment positions into relative inter-segment curvature angles (rad)."""
    t_len = positions.shape[0]
    n_angles = positions.shape[1] - 2
    angles = np.zeros((t_len, n_angles))

    for i in range(n_angles):
        prev_pt = positions[:, i, :]
        curr_pt = positions[:, i + 1, :]
        next_pt = positions[:, i + 2, :]
        v1 = prev_pt - curr_pt
        v2 = next_pt - curr_pt
        dot = np.einsum("ij,ij->i", v1, v2)
        det = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        angles[:, i] = np.arctan2(det, dot)

    return np.sign(angles) * (np.pi - np.abs(angles))


def behavior_to_kymogram(
    behavior: np.ndarray,
    fps: float,
    eigenvectors: np.ndarray,
    noise_std: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize smooth eigenworm amplitudes and curvature kymogram from discrete behavioral labels."""
    t_len = len(behavior)
    modes = np.zeros((t_len, 5))

    dphi_forward = (2.0 * np.pi * 0.57) / fps
    dphi_slow = (2.0 * np.pi * 0.30) / fps
    dphi_back = -(2.0 * np.pi * 0.50) / fps
    amplitude = 7.0
    phase_offset = np.pi / 2.0

    phi = 0.0
    for t in range(t_len):
        modes[t, 0] = amplitude * np.cos(phi)
        modes[t, 1] = amplitude * np.cos(phase_offset + phi)
        state = int(behavior[t])
        if state in (0, 5, 6):
            phi += dphi_forward
        elif state == 1:
            phi += dphi_slow
        elif state in (2, 3, 4):
            phi += dphi_back
        elif state == 7:
            continue
        if noise_std > 0:
            phi += np.random.randn() * noise_std

    modes[behavior == 5, 2] = -4.0
    modes[behavior == 6, 2] = 4.0

    w_frames = int(1.0 * fps)
    window = np.exp(-np.linspace(-3.0, 3.0, w_frames) ** 2)
    window /= window.sum()
    modes[:, 2] = np.convolve(modes[:, 2], window, mode="same")

    angles = reconstruct_angles(eigenvectors, modes)
    positions = compute_segment_positions(angles, n_segments_target=25)
    kymogram = position_to_kymogram(positions)
    return modes, kymogram
