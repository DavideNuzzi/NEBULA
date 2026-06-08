# lorenz_dataset.py
import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Union, Tuple


def _lorenz_rhs(t: float, x: np.ndarray,
                rho: float, sigma: float, beta: float) -> np.ndarray:
    """dx/dt for the classic Lorenz system."""
    return np.array([
        sigma * (x[1] - x[0]),
        x[0] * (rho - x[2]) - x[1],
        x[0] * x[1] - beta * x[2],
    ])


def simulate_lorenz(x0: np.ndarray,
                    t: np.ndarray,
                    rho: float = 28.0,
                    sigma: float = 10.0,
                    beta: float = 8.0/3.0) -> np.ndarray:

    sol = solve_ivp(
        fun=lambda _t, _x: _lorenz_rhs(_t, _x, rho, sigma, beta),
        t_span=(float(t[0]), float(t[-1])),
        y0=x0,
        t_eval=t,
        method="RK45",
    )
    return sol.y.T         


def get_lorenz_labels(x):
    
    labels = np.zeros(x.shape[0], dtype=np.int64)
    labels[x[:,0] > 0] = 1
    return labels