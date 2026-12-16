"""Numerical differentiation with explicit uncertainty about the method used."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def finite_difference(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Second-order central differences (np.gradient) on possibly non-uniform grids."""
    return np.gradient(x, t, axis=0, edge_order=2)


def auto_window(x: np.ndarray, order: int = 3, max_window: int = 31) -> int:
    """Largest odd Savitzky–Golay window whose smoothing residual stays at the estimated noise level.

    A wider window averages more noise away but adds bias where the signal curves; the residual
    ``x − smooth_w(x)`` grows past the noise level once bias dominates. The noise level comes from
    second differences (an upper bound for smooth signals), so on clean, densely sampled data a short
    window is chosen and on noisy data a long one.
    """
    x2 = x.reshape(len(x), -1)
    n = x2.shape[0]
    sig = np.maximum(noise_level(x2), 1e-12 * (np.std(x2, axis=0) + 1e-300))
    cap = min(max_window, n // 10 * 2 + 1, n - (1 - n % 2))
    best = order + 2 + (order + 1) % 2  # smallest odd window above the polynomial order
    for w in range(best, cap + 1, 2):
        r = np.sqrt(np.mean((x2 - savgol_filter(x2, window_length=w, polyorder=order, axis=0, mode="interp")) ** 2, axis=0))
        if np.all(r <= sig):
            best = w
        else:
            break
    return best


def savitzky_golay(x: np.ndarray, t: np.ndarray, window: int | None = None, order: int = 3) -> np.ndarray:
    """Smoothed derivative; requires (nearly) uniform sampling. ``window=None`` selects it from the data."""
    n = x.shape[0]
    dt = float(np.median(np.diff(t)))
    if window is None:
        window = auto_window(x, order)
    if window % 2 == 0:
        window += 1
    window = min(window, n - (1 - n % 2))
    if window <= order:
        return finite_difference(x, t)
    return savgol_filter(x, window_length=window, polyorder=order, deriv=1, delta=dt, axis=0, mode="interp")


def smooth(x: np.ndarray, window: int | None = None, order: int = 3) -> np.ndarray:
    n = x.shape[0]
    if window is None:
        window = auto_window(x, order)
    if window % 2 == 0:
        window += 1
    window = min(window, n - (1 - n % 2))
    if window <= order:
        return x
    return savgol_filter(x, window_length=window, polyorder=order, axis=0, mode="interp")


def derivative(x: np.ndarray, t: np.ndarray, method: str = "savgol") -> np.ndarray:
    if method == "finite_difference":
        return finite_difference(x, t)
    if method == "savgol":
        return savitzky_golay(x, t)
    raise ValueError(f"unknown differentiation method {method!r}")


def noise_level(x: np.ndarray) -> np.ndarray:
    """Robust noise estimate per column from second differences (MAD), assuming smooth signal."""
    d2 = np.diff(x, n=2, axis=0)
    return 1.4826 * np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0) / np.sqrt(6)
