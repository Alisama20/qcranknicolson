"""Hamiltonian of a particle on a line."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Hamiltonian", "Layers"]


class Layers:
    """Profile that is constant in each layer of a stack.

    It describes barriers, wells and heterostructures. The edges do not need to
    fall on the points of the grid: :class:`Hamiltonian` takes the average of
    the profile around each point, which keeps the error of second order.

    Parameters
    ----------
    edges
        Positions where the value changes, in increasing order.
    values
        Value in each layer, one more than ``edges``. The first and the last
        one extend to infinity.

    Examples
    --------
    A barrier of height 2 between 0 and 1:

    >>> barrier = Layers([0, 1], [0, 2, 0])
    >>> barrier([-0.5, 0.5, 1.5])
    array([0., 2., 0.])
    >>> float(barrier.mean(0.5, 1.5))
    1.0
    """

    def __init__(self, edges: ArrayLike, values: ArrayLike) -> None:
        self.edges = np.array(edges, dtype=np.float64)
        self.values = np.array(values, dtype=np.float64)
        if self.edges.ndim != 1 or not self.edges.size:
            raise ValueError("edges must be a list with one position or more")
        if self.values.shape != (self.edges.size + 1,):
            raise ValueError(
                f"{self.edges.size} edges need {self.edges.size + 1} values, got {self.values.size}"
            )
        if not (np.all(np.isfinite(self.edges)) and np.all(np.diff(self.edges) > 0)):
            raise ValueError("edges must be finite and increasing")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("values must be finite")

    def __repr__(self) -> str:
        return f"Layers({self.edges.tolist()}, {self.values.tolist()})"

    def __call__(self, x: ArrayLike) -> NDArray[np.float64]:
        """Value at each position."""
        result: NDArray[np.float64] = self.values[np.searchsorted(self.edges, x, side="right")]
        return result

    def mean(self, left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
        """Average between ``left`` and ``right``."""
        left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        first = np.searchsorted(self.edges, left, side="right")
        last = np.searchsorted(self.edges, right, side="left")
        average = (self._integral(right) - self._integral(left)) / (right - left)
        # Inside one layer the value is known, without the rounding of the integral.
        return np.where(first >= last, self.values[first], average)

    def _integral(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Integral from the first edge to ``x``."""
        edges, values = self.edges, self.values
        steps = np.concatenate([[0.0], np.cumsum(values[1:-1] * np.diff(edges))])
        inside = np.interp(x, edges, steps)
        before = values[0] * np.minimum(x - edges[0], 0)
        after = values[-1] * np.maximum(x - edges[-1], 0)
        total: NDArray[np.float64] = before + inside + after
        return total


Potential = ArrayLike | Layers | Callable[..., ArrayLike]
Mass = ArrayLike | Layers | Callable[[NDArray[np.float64]], ArrayLike]


class Hamiltonian:
    r"""Hamiltonian of one particle on a uniform grid.

    .. math::
        H = -\frac{\hbar^2}{2} \frac{d}{dx} \frac{1}{m(x)} \frac{d}{dx} + V(x, t)

    The derivatives are central differences of second order. This form of the
    kinetic term keeps the current continuous where the mass changes (BenDaniel
    and Duke, 1966).

    Parameters
    ----------
    x
        Positions of the grid, equally spaced.
    potential
        Potential energy: an array with one value per point, a :class:`Layers`
        or a function of ``x``. With ``time_dependent=True``, a function of
        ``x`` and the time.
    mass
        Mass of the particle: a number, an array with one value per point, a
        :class:`Layers` or a function of ``x``.
    hbar
        Reduced Planck constant in the units of the problem.
    time_dependent
        Whether ``potential`` depends on time.

    Attributes
    ----------
    hopping
        Kinetic coupling :math:`\hbar^2 / 2 m\,dx^2` of each pair of neighbours.
        The first and the last one couple the ends with the points outside.
    """

    def __init__(
        self,
        x: ArrayLike,
        potential: Potential,
        *,
        mass: Mass = 1.0,
        hbar: float = 1.0,
        time_dependent: bool = False,
    ) -> None:
        self.x = _uniform(x)
        self.dx = float((self.x[-1] - self.x[0]) / (self.x.size - 1))
        if not (np.isfinite(hbar) and hbar > 0):
            raise ValueError(f"hbar must be finite and positive, got {hbar}")
        if time_dependent and (not callable(potential) or isinstance(potential, Layers)):
            raise TypeError("a time-dependent potential must be a function of x and the time")
        self.hbar = float(hbar)
        self.time_dependent = time_dependent
        self._potential = potential
        self.hopping = self.hbar**2 / (2 * self._link_mass(mass) * self.dx**2)
        self._static = None if time_dependent else self._sample()

    def potential(self, time: float = 0.0) -> NDArray[np.float64]:
        """Potential energy at each point of the grid."""
        return self._sample(time) if self._static is None else self._static

    def diagonal(self, time: float = 0.0) -> NDArray[np.float64]:
        """Diagonal of the matrix of the Hamiltonian."""
        return self.potential(time) + self.hopping[:-1] + self.hopping[1:]

    def _sample(self, *time: float) -> NDArray[np.float64]:
        x, half = self.x, self.dx / 2
        if isinstance(self._potential, Layers):
            values = self._potential.mean(x - half, x + half)
        elif callable(self._potential):
            values = np.asarray(self._potential(x, *time), dtype=np.float64)
        else:
            values = np.asarray(self._potential, dtype=np.float64)
        if values.shape not in ((), x.shape):
            raise ValueError(f"the potential has shape {values.shape}, the grid has {x.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("the potential must be finite")
        return np.array(np.broadcast_to(values, x.shape))

    def _link_mass(self, mass: Mass) -> NDArray[np.float64]:
        """Average mass between each pair of neighbours, and outside the grid."""
        x = self.x
        if isinstance(mass, Layers):
            ends = np.concatenate([[x[0] - self.dx], x, [x[-1] + self.dx]])
            links = mass.mean(ends[:-1], ends[1:])
        elif callable(mass):
            middle = np.concatenate([x[:1], (x[1:] + x[:-1]) / 2, x[-1:]])
            links = np.asarray(mass(middle), dtype=np.float64)
        else:
            values = np.asarray(mass, dtype=np.float64)
            if values.shape not in ((), x.shape):
                raise ValueError(f"the mass has shape {values.shape}, the grid has {x.shape}")
            values = np.broadcast_to(values, x.shape)
            links = np.concatenate([values[:1], (values[1:] + values[:-1]) / 2, values[-1:]])
        links = np.array(np.broadcast_to(links, (x.size + 1,)))
        if not (np.all(np.isfinite(links)) and np.all(links > 0)):
            raise ValueError("the mass must be finite and positive")
        return links


def _uniform(x: ArrayLike) -> NDArray[np.float64]:
    """Copy of the positions, checked."""
    positions = np.array(x, dtype=np.float64)
    if positions.ndim != 1 or positions.size < 3:
        raise ValueError("x must be a list with 3 positions or more")
    steps = np.diff(positions)
    if not (np.all(np.isfinite(positions)) and np.all(steps > 0)):
        raise ValueError("x must be finite and increasing")
    if np.ptp(steps) > 1e-6 * steps.mean():
        raise ValueError("x must be equally spaced")
    return positions
