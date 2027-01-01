"""Atoms in three dimensions, as waves with angular momentum on a radial grid."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh, solveh_banded
from scipy.linalg.lapack import zgtsv

from qcranknicolson.pulses import HARTREE

__all__ = ["ATOMS", "Atom", "RadialGrid"]

Array = NDArray[np.float64]
Central = Callable[[Array], Array]
Waves = NDArray[np.complex128]

# Width of the layer that absorbs the electrons at the edge, and its constant (Manolopoulos, 2002).
LAYER = 65.0
_EDGE = 2.62206
# Size of the largest bound states that count. In hydrogen it is the level 8.
BOUND = 135.0
# The waves with more angular momentum do not come close to the nucleus.
_TUNED = 2


def _screened(charge: float, *numbers: float) -> Central:
    """Potential of an electron outside a closed shell (Tong and Lin, 2005)."""
    a, b, c, d, e, f = numbers

    def potential(r: Array) -> Array:
        cloud = a * np.exp(-b * r) + c * r * np.exp(-d * r) + e * np.exp(-f * r)
        return -(charge + cloud) / r

    return potential


@dataclass(frozen=True)
class RadialGrid:
    r"""Distances to the nucleus, dense close to it.

    The point :math:`j` is at :math:`r = b j - (b - a)\,w \tanh(j / w)`, so the
    spacing grows from :math:`a` at the nucleus to :math:`b` far from it.

    Attributes
    ----------
    r
        Distance of each point, in atomic units.
    spacing
        Local spacing :math:`dr/dj`.
    bend
        Potential that appears because the spacing changes.
    """

    r: Array
    spacing: Array
    bend: Array

    @classmethod
    def build(cls, radius: float, fine: float, coarse: float, width: float = 40.0) -> RadialGrid:
        """Grid up to ``radius``, with a spacing ``fine`` at the nucleus and ``coarse`` outside."""
        change = coarse - fine
        size = int((radius + change * width) / coarse) + 1
        j = np.arange(1, size + 1) / width
        sech, tanh = 1 / np.cosh(np.minimum(j, 300.0)) ** 2, np.tanh(j)
        r = width * (coarse * j - change * tanh)
        spacing = coarse - change * sech
        first = 2 * change / width * sech * tanh
        second = 2 * change / width**2 * sech * (sech - 2 * tanh**2)
        bend = (3 * first**2 - 2 * spacing * second) / (8 * spacing**4)
        return cls(r, spacing, bend)


class Atom:
    r"""One electron in a central potential.

    Distances are in Bohr radii and energies in hartrees. With more than one
    electron, the others only screen the nucleus: this is the *single active
    electron*.

    Parameters
    ----------
    potential
        A name of :data:`ATOMS`, or a function of the distance to the nucleus.
    momentum
        Angular momentum :math:`l` of the electron at the start. By default, the
        one of the outer shell of the atom, or 0.
    projection
        Projection :math:`m` along the field. It never changes.
    level
        How many states of the same :math:`l` are below. By default, the ones of
        the atom, or 0.

    Examples
    --------
    >>> print(f"{Atom('hydrogen').energy:.3f} eV")
    -13.606 eV
    """

    def __init__(
        self,
        potential: str | Central,
        *,
        momentum: int | None = None,
        projection: int = 0,
        level: int | None = None,
    ) -> None:
        shell = (0, 0)
        if isinstance(potential, str):
            if potential not in ATOMS:
                raise ValueError(f"the atom must be one of {', '.join(ATOMS)}, got {potential!r}")
            potential, *shell = ATOMS[potential]  # type: ignore[assignment]
        self.potential: Central = potential
        self.momentum = shell[0] if momentum is None else momentum
        self.level = shell[1] if level is None else level
        self.projection = abs(projection)
        if self.momentum < 0 or self.level < 0:
            raise ValueError("the angular momentum and the level must be 0 or more")
        if self.projection > self.momentum:
            raise ValueError(
                f"the projection cannot be larger than the angular momentum, {self.momentum}"
            )
        near = np.array([1e-6])
        self.charge = max(float(-(near * self.potential(near))[0]), 0.0)
        """Charge of the nucleus, from the potential very close to it."""
        self._fine: dict[int, tuple[Array, Array]] = {}
        self._shifts: dict[tuple[int, float, float], float] = {}

    @cached_property
    def energy(self) -> float:
        """Energy of the electron at the start, in eV."""
        energies, _ = self._levels(self.momentum)
        if energies.size <= self.level:
            raise ValueError("the potential has no such state")
        return float(energies[self.level]) * HARTREE

    def grid(self, radius: float, coarse: float = 0.25) -> RadialGrid:
        """Radial grid up to ``radius``, with a spacing ``coarse`` far from the nucleus."""
        return RadialGrid.build(radius, min(0.1, coarse), coarse)

    def walls(self, grid: RadialGrid, waves: int, *, absorb: bool = False) -> Waves:
        """Potential of each wave on the grid, with the centrifugal one and the absorbing layer."""
        number = np.arange(self.projection, self.projection + waves)
        walls = self._plain(grid, number).astype(np.complex128)
        for row in range(waves):
            if number[row] <= _TUNED:
                walls[row, 0] += self._shift(grid, int(number[row]))
        if not absorb:
            return walls
        depth = np.clip((grid.r - grid.r[-1]) / LAYER + 1, 0, 1 - 1e-6) * _EDGE
        drain = 4 / (_EDGE - depth) ** 2 + 4 / (_EDGE + depth) ** 2 - 8 / _EDGE**2
        return np.asarray(walls - 0.5j * (2 * np.pi / LAYER) ** 2 * drain)

    def states(
        self, grid: RadialGrid, momentum: int, size: int | None = None
    ) -> tuple[Array, Array]:
        """Energies and states of the bound electron, with one state per column."""
        count = grid.r.size if size is None else min(size, grid.r.size)
        walls = self._plain(grid, np.array([momentum]))[0, :count]
        if momentum <= _TUNED:
            walls[0] += self._shift(grid, momentum)
        return _bound_states(grid.spacing[:count], walls)

    def _plain(self, grid: RadialGrid, number: NDArray[np.int64]) -> Array:
        """Potential of each wave without the change at the first point."""
        spin = (number * (number + 1))[:, None] / (2 * grid.r**2)
        walls = self.potential(grid.r) + grid.bend + spin
        if not np.all(np.isfinite(walls)):
            raise ValueError("the potential must be finite out of the nucleus")
        return np.asarray(walls)

    def _levels(self, momentum: int) -> tuple[Array, Array]:
        """Energies and states with very close points at the nucleus."""
        if momentum not in self._fine:
            grid = RadialGrid.build(BOUND, min(0.02, 0.2 / max(self.charge, 1.0)), 0.25)
            walls = self._plain(grid, np.array([momentum]))[0]
            if momentum == 0:
                # The second derivative is not zero at the nucleus, where the scheme puts a zero.
                walls[0] -= self.charge / (12 * grid.spacing[0])
            self._fine[momentum] = _bound_states(grid.spacing, walls)
        return self._fine[momentum]

    def _shift(self, grid: RadialGrid, momentum: int) -> float:
        r"""Change of the potential at the first point that gives the right energy.

        A matrix :math:`H` plus :math:`x` in its first element has the energy
        :math:`E` when :math:`x = -1/[(H - E)^{-1}]_{11}`. The energy is the one
        that the same wave has with very close points, for the state that is
        nearest to the initial one.
        """
        key = (momentum, float(grid.r[0]), float(grid.spacing[-1]))
        if key not in self._shifts:
            energies, _ = self._levels(momentum)
            shift = 0.0
            if energies.size:
                energy = energies[np.argmin(np.abs(energies - self.energy / HARTREE))]
                count = int(np.searchsorted(grid.r, BOUND))
                walls = self._plain(grid, np.array([momentum]))[0, :count]
                first = np.zeros((1, count), dtype=np.complex128)
                first[0, 0] = 1
                shift = -1 / float(resolvent(grid, walls[None] - energy, first)[0, 0].real)
            self._shifts[key] = shift
        return self._shifts[key]


def _bound_states(spacing: Array, walls: Array) -> tuple[Array, Array]:
    """States with negative energy of a radial wave."""
    energies, states = eigh(kinetic(spacing) + np.diag(walls), subset_by_value=(-np.inf, 0.0))
    return energies, states


def kinetic(spacing: Array) -> Array:
    """Matrix of the radial kinetic energy, of fourth order (Numerov)."""
    size = spacing.size
    ones = np.ones(size - 1)
    second = np.diag(np.full(size, -2.0)) + np.diag(ones, 1) + np.diag(ones, -1)
    mass = np.stack([np.full(size, 1 / 12), np.full(size, 10 / 12)])
    return np.asarray(-0.5 * solveh_banded(mass, second) / spacing[:, None] / spacing)


def resolvent(grid: RadialGrid, walls: Waves, waves: Waves) -> Waves:
    """Solve ``(T + walls) x = waves`` for each wave, with the kinetic energy ``T``."""
    spacing = grid.spacing[: waves.shape[1]]
    mass, second = spacing * walls, np.broadcast_to(-0.5 / spacing, waves.shape)
    diagonal = np.asarray(10 / 12 * mass - 2 * second, dtype=np.complex128)
    lower = np.asarray(mass / 12 + second, dtype=np.complex128)
    upper = lower.copy()
    lower[:, -1], upper[:, 0] = 0, 0
    weighted = spacing * waves
    source = weighted * 10 / 12
    source[:, 1:] += weighted[:, :-1] / 12
    source[:, :-1] += weighted[:, 1:] / 12
    *_, found, _ = zgtsv(
        lower.ravel()[:-1], diagonal.ravel(), upper.ravel()[1:], source.ravel(), overwrite_b=True
    )
    return np.asarray(found.reshape(waves.shape))


ATOMS: dict[str, tuple[Central, int, int]] = {
    "hydrogen": (lambda r: -1 / r, 0, 0),
    "helium": (_screened(1, 1.231, 0.662, -1.325, 1.236, -0.231, 0.480), 0, 0),
    "neon": (_screened(1, 8.069, 2.148, -3.570, 1.986, 0.931, 0.602), 1, 0),
    "argon": (_screened(1, 16.039, 2.007, -25.543, 4.525, 0.961, 0.443), 1, 1),
    "xenon": (_screened(1, 51.356, 2.112, -99.927, 3.737, 1.644, 0.431), 1, 3),
}
"""Atoms ready to use: the potential, and the angular momentum and the level of the outer shell."""
