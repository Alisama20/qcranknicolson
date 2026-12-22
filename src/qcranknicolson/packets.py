"""Initial states."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["gaussian_packet"]


def gaussian_packet(
    x: ArrayLike, center: float, width: float, momentum: float = 0.0, *, hbar: float = 1.0
) -> NDArray[np.complex128]:
    """Gaussian packet with unit probability.

    Parameters
    ----------
    x
        Positions of the grid, equally spaced.
    center
        Mean position.
    width
        Standard deviation of the position.
    momentum
        Mean momentum.
    hbar
        Reduced Planck constant in the units of the problem.
    """
    positions = np.asarray(x, dtype=np.float64)
    if not (np.isfinite(width) and width > 0):
        raise ValueError(f"width must be finite and positive, got {width}")
    distance = positions - center
    psi = np.exp(-((distance / (2 * width)) ** 2) + 1j * momentum * distance / hbar)
    norm = np.sum(np.abs(psi) ** 2) * (positions[1] - positions[0])
    if not norm > 0:
        raise ValueError("the packet is outside the grid")
    result: NDArray[np.complex128] = psi / np.sqrt(norm)
    return result
