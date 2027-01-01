"""Atoms in a laser pulse."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcranknicolson import _waves
from qcranknicolson.atoms import BOUND, LAYER, Atom, RadialGrid, resolvent
from qcranknicolson.pulses import _LIGHT, FEMTOSECOND, HARTREE

__all__ = ["Light", "Shot", "shine"]

Array = NDArray[np.float64]
Waves = NDArray[np.complex128]

# The box and the number of waves grow when the last ones have this probability.
_TAIL = 1e-10


class Light(Protocol):
    """Any light that :func:`shine` can use: a :class:`Pulse` has all of this."""

    @property
    def start(self) -> float:
        """Time when it starts, in atomic units."""

    @property
    def end(self) -> float:
        """Time when it ends, in atomic units."""

    def field(self, times: ArrayLike, /) -> Array:
        """Electric field in atomic units."""


@dataclass(frozen=True)
class Shot:
    """Result of :func:`shine`.

    Attributes
    ----------
    times
        Time of each step, in fs.
    light
        Electric field of the light at each time, in atomic units.
    acceleration
        Mean acceleration of the electron along the field, in atomic units.
    inside
        Probability that the electron is still in the box at each time.
    ionization
        Probability that the electron has left the atom: it is not in any bound
        state of up to some 135 Bohr radii.
    survival
        Probability that the electron is in the state where it started.
    state
        Waves at the end, one row for each angular momentum.
    """

    times: Array
    light: Array
    acceleration: Array
    inside: Array
    ionization: float
    survival: float
    state: Waves = field(repr=False)
    atom: Atom = field(repr=False)
    grid: RadialGrid = field(repr=False)

    def harmonics(self) -> tuple[Array, Array]:
        r"""Light that the atom emits.

        Returns the energy of the photons, in eV, and the energy that one atom
        emits per unit of photon energy (Larmor),

        .. math:: S(\omega) = \frac{2}{3\pi c^3} \left|\int a(t)\,e^{i\omega t}\,dt\right|^2.
        """
        step = (self.times[1] - self.times[0]) * FEMTOSECOND
        signal = self.acceleration * np.hanning(self.times.size)
        spectrum = np.fft.rfft(signal) * step
        energies = 2 * np.pi * np.fft.rfftfreq(signal.size, step) * HARTREE
        return energies, 2 / (3 * np.pi * _LIGHT**3) * np.abs(spectrum) ** 2

    def bursts(self, low: float, high: float) -> Array:
        """Light that leaves the atom at each time, with photons between two energies.

        A filter that only lets the last harmonics through leaves one burst, or a
        few, of some 100 attoseconds. The edges of the filter are smooth: it lets
        everything through in the middle half.

        Parameters
        ----------
        low, high
            Energies of the photons, in eV.

        Returns
        -------
        numpy.ndarray
            Energy that one atom emits per unit of time at each of ``times``, in
            atomic units, without the oscillation of the light itself.
        """
        if not 0 <= low < high:
            raise ValueError("the energies must be positive, and the first one smaller")
        size = self.times.size
        step = (self.times[1] - self.times[0]) * FEMTOSECOND
        energies = 2 * np.pi * np.fft.fftfreq(size, step) * HARTREE
        place = np.clip((energies - low) / (high - low), 0, 1)
        filtered = np.sin(np.pi / 2 * np.minimum(1, 4 * np.minimum(place, 1 - place))) ** 2
        wave = np.fft.ifft(2 * filtered * np.fft.fft(self.acceleration * np.hanning(size)))
        return np.asarray(np.abs(wave) ** 2 / (3 * _LIGHT**3))

    def electrons(self, energies: ArrayLike, *, width: float = 0.1) -> Array:
        """Probability per eV that the electron leaves with each energy.

        It uses the window operator of Schafer and Kulander (1990) on the final
        state, so the box must still have all the electrons: give ``shine`` a
        radius that they cannot reach.

        Parameters
        ----------
        energies
            Energies of the electron, in eV.
        width
            Half width of each window, in eV.
        """
        lost = self.inside[0] - self.inside[-1]
        if lost > 1e-3 * max(self.ionization, 1e-12):
            raise ValueError(f"{lost:.1g} of the electrons left the box: use a larger radius")
        if not width > 0:
            raise ValueError(f"the width must be positive, got {width}")
        values, half = np.asarray(energies, dtype=np.float64) / HARTREE, width / HARTREE
        walls = self.atom.walls(self.grid, self.state.shape[0])
        found = np.empty(values.size)
        for k, energy in enumerate(values.ravel()):
            part = self.state
            for root in (half * np.exp(-0.25j * np.pi), -half * np.exp(-0.25j * np.pi)):
                part = half * resolvent(self.grid, walls - energy - root, part)
            found[k] = np.sum(np.abs(part) ** 2)
        return np.asarray(found.reshape(values.shape) * np.sqrt(2) / (np.pi * width))


def shine(
    atom: Atom,
    light: Light | Sequence[Light],
    *,
    radius: float = 200.0,
    dt: float = 0.1,
    spacing: float = 0.25,
) -> Shot:
    r"""Shine a laser pulse on an atom and follow its electron.

    The electron is a sum of waves with angular momentum :math:`l`, and each one
    obeys a Schrödinger equation in one dimension, the distance to the nucleus.
    The light only couples each wave with the next one. The number of waves and
    the part of the box in use grow with the electron.

    Parameters
    ----------
    atom
        Atom, and state of its electron before the light.
    light
        A :class:`Pulse`, or several that act together.
    radius
        Size of the box, in Bohr radii. The last 65 absorb the electrons that
        arrive there.
    dt
        Time step, in atomic units. The default is 0.0024 fs.
    spacing
        Distance between points far from the nucleus, in Bohr radii.

    Examples
    --------
    One photon of 30 eV is enough to take the electron from hydrogen:

    >>> from qcranknicolson import Atom, Pulse, shine
    >>> shot = shine(Atom("hydrogen"), Pulse(intensity=1e13, wavelength=41.3, duration=1))
    >>> print(f"{shot.ionization:.1e}")
    1.5e-03
    """
    lights = list(light) if isinstance(light, Sequence) else [light]
    if not lights:
        raise ValueError("there is no light")
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be finite and positive, got {dt}")
    if not 0 < spacing <= 1:
        raise ValueError(f"the spacing must be between 0 and 1, got {spacing}")
    if not radius >= LAYER + 20:
        raise ValueError(f"the radius must be {LAYER + 20:g} or more, got {radius}")

    start, end = min(one.start for one in lights), max(one.end for one in lights)
    steps = max(int(np.ceil((end - start) / dt)), 1)
    times = start + dt * np.arange(steps + 1)
    fields = np.sum([one.field(times) for one in lights], axis=0)
    middle = np.sum([one.field(times[:-1] + dt / 2) for one in lights], axis=0)

    grid = atom.grid(radius, spacing)
    mover = _Mover(atom, grid, dt)
    pull, inside = mover.run(middle)
    state = mover.state

    row = atom.momentum - atom.projection
    survival = abs(np.vdot(mover.first, state[row, : mover.first.size])) ** 2
    return Shot(
        times=times / FEMTOSECOND,
        light=fields,
        acceleration=-pull - fields * inside,
        inside=inside,
        ionization=float(1 - _bound(atom, grid, state)),
        survival=float(survival),
        state=state,
        atom=atom,
        grid=grid,
    )


def _bound_size(grid: RadialGrid) -> int:
    """Points for the bound states, without the layer that absorbs."""
    return int(np.searchsorted(grid.r, min(grid.r[-1] - LAYER, BOUND)))


def _bound(atom: Atom, grid: RadialGrid, state: Waves) -> float:
    """Probability that the electron is in any bound state."""
    size = _bound_size(grid)
    total = 0.0
    for row, wave in enumerate(state):
        if row and np.sum(np.abs(wave) ** 2) < 1e-12:
            continue
        _, states = atom.states(grid, atom.projection + row, size)
        if states.shape[1] == 0:
            break
        total += float(np.sum(np.abs(states.T @ wave[:size]) ** 2))
    return total


class _Mover:
    """Electron that advances in time, with more waves and points when it needs them."""

    def __init__(self, atom: Atom, grid: RadialGrid, dt: float) -> None:
        self.atom, self.grid, self.dt = atom, grid, dt
        size = _bound_size(grid)
        energies, states = atom.states(grid, atom.momentum, size)
        if energies.size <= atom.level:
            raise ValueError("the potential has no such state")
        row = atom.momentum - atom.projection
        self.first: Array = states[:, atom.level]
        if np.sum(self.first[-20:] ** 2) > 1e-8:
            raise ValueError("the initial state does not fit in the box: use a larger radius")
        self.parts: Array = np.zeros((4, size, 4 * (row // 8 + 1)))
        self.parts[2 * (row % 2), :, row // 2] = self.first
        self.reach = 1.0
        r = grid.r
        self.slope = (atom.potential(r * (1 + 1e-4)) - atom.potential(r * (1 - 1e-4))) / (2e-4 * r)

    @property
    def state(self) -> Waves:
        """Waves in all the box, one row for each angular momentum."""
        _, size, pairs = self.parts.shape
        state = np.zeros((2 * pairs, self.grid.r.size), dtype=np.complex128)
        state[0::2, :size] = (self.parts[0] + 1j * self.parts[1]).T
        state[1::2, :size] = (self.parts[2] + 1j * self.parts[3]).T
        return state

    def run(self, field: Array) -> Array:
        """Advance with the electric field in the middle of each step.

        Returns the mean slope of the potential along the field and the
        probability that is in the box, at the start and after each step.
        """
        out = np.empty((2, field.size + 1))
        out[:, 0] = 0.0, 1.0
        done = 0
        while True:
            _, size, pairs = self.parts.shape
            r, m = self.grid.r[:size], self.atom.projection
            number = np.arange(m, m + 2 * pairs, dtype=np.float64)
            links = np.sqrt(((number + 1) ** 2 - m**2) / ((2 * number + 1) * (2 * number + 3)))
            # An electron at r with the momentum p has an angular momentum below r p.
            top = np.minimum(4 + (self.reach * r / 2).astype(np.int64), pairs)
            far = _TAIL if size < self.grid.r.size else 1.0
            done = _waves.advance(
                self.parts, done, field, self.dt, self._factors(top), links, r,
                self.grid.spacing[:size], self.slope[:size], top, far, _TAIL, out,
            )  # fmt: skip
            if done == field.size:
                return out
            below, last = _waves.edge(self.parts, top)
            if below > _TAIL:
                self.reach *= 1.25
            points = min(size + 100, self.grid.r.size) if far < 1 else size
            larger = np.zeros((4, points, pairs + 4 * (last > _TAIL)))
            larger[:, :size, :pairs] = self.parts
            self.parts = larger

    def _factors(self, top: NDArray[np.int64]) -> Array:
        """Factors of the matrix of one step without light (Thomas).

        Each wave starts at the first point where ``top`` includes it.
        """
        _, size, pairs = self.parts.shape
        spacing, half = self.grid.spacing[:size], 0.5j * self.dt
        walls = self.atom.walls(self.grid, 2 * pairs, absorb=True)[:, :size].T
        mass, second = spacing[:, None] * (1 + half * walls), -half / (2 * spacing[:, None])
        diagonal, side = 10 / 12 * mass - 2 * second, mass / 12 + second
        inverse, after = np.empty_like(side), np.zeros_like(side)
        used = np.arange(2 * pairs) // 2 < top[:, None]
        for j in range(size):
            inverse[j] = 1 / (diagonal[j] - (side[j - 1] * after[j - 1] if j else 0))
            if j < size - 1:
                after[j] = side[j + 1] * inverse[j] * used[j]
        before = np.zeros_like(side)
        before[1:] = side[:-1] * inverse[1:] * used[:-1]
        parts = [f(x) for x in (inverse, before, after) for f in (np.real, np.imag)]
        return np.ascontiguousarray([[x[:, odd::2] for x in parts] for odd in (0, 1)])
