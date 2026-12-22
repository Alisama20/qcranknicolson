"""Evolution in time with the Crank-Nicolson method."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg.lapack import zgttrf, zgttrs

from qcranknicolson.hamiltonian import Hamiltonian

__all__ = ["Evolution", "evolve"]

# Largest value of the initial state at an open end, relative to its maximum.
_EDGE_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Evolution:
    """States saved by :func:`evolve`.

    Attributes
    ----------
    times
        Time of each saved state.
    states
        Saved states, with the time along the first axis.
    left, right
        Probability that has left through each end of the grid at each time.
        They are zero with closed ends.
    """

    times: NDArray[np.float64]
    states: NDArray[np.complex128]
    left: NDArray[np.float64]
    right: NDArray[np.float64]

    @property
    def final(self) -> NDArray[np.complex128]:
        """State at the last time."""
        state: NDArray[np.complex128] = self.states[-1]
        return state

    @property
    def density(self) -> NDArray[np.float64]:
        """Probability density of each saved state."""
        return np.abs(self.states) ** 2


def evolve(
    hamiltonian: Hamiltonian,
    psi: ArrayLike,
    dt: float,
    steps: int,
    *,
    ends: Literal["open", "closed"] = "open",
    save_every: int | None = None,
    start: float = 0.0,
) -> Evolution:
    r"""Evolve a state in time.

    Each step solves a tridiagonal system,

    .. math::
        \left(1 + \frac{i\,dt}{2\hbar} H\right) \psi(t + dt)
        = \left(1 - \frac{i\,dt}{2\hbar} H\right) \psi(t),

    which conserves the probability for any ``dt``. The error is of second
    order in ``dt`` and in the spacing of the grid.

    Parameters
    ----------
    hamiltonian
        System to evolve.
    psi
        Initial state. It is not normalised.
    dt
        Time step. With closed ends, a negative value evolves backwards.
    steps
        Number of steps.
    ends
        With ``"open"``, the line continues beyond both ends of the grid with
        the potential and the mass of the last point, and waves leave without
        any reflection. The state must start inside the grid. With
        ``"closed"``, there is a hard wall one point beyond each end.
    save_every
        Save one state every this many steps, plus the initial one. By default
        only the initial and final states are saved.
    start
        Initial time, for time-dependent potentials.
    """
    interval = steps if save_every is None else save_every
    if steps < 1:
        raise ValueError(f"steps must be 1 or more, got {steps}")
    if interval < 1 or steps % interval:
        raise ValueError(f"save_every must divide the number of steps, got {interval} and {steps}")
    if ends not in ("open", "closed"):
        raise ValueError(f'ends must be "open" or "closed", got {ends!r}')

    stepper = Stepper(hamiltonian, psi, dt, steps, open_ends=ends == "open", start=start)
    saved = steps // interval + 1
    states = np.empty((saved, hamiltonian.x.size), dtype=np.complex128)
    lost = np.zeros((saved, 2))
    states[0] = stepper.state
    for index in range(1, saved):
        for _ in range(interval):
            stepper.step()
        states[index], lost[index] = stepper.state, stepper.lost
    times = start + dt * interval * np.arange(saved)
    return Evolution(times, states, lost[:, 0], lost[:, 1])


class Stepper:
    """State that advances one time step at a time."""

    def __init__(
        self,
        hamiltonian: Hamiltonian,
        psi: ArrayLike,
        dt: float,
        steps: int,
        *,
        open_ends: bool,
        start: float = 0.0,
    ) -> None:
        if not np.isfinite(dt) or dt == 0:
            raise ValueError(f"dt must be finite and not zero, got {dt}")
        if open_ends and dt < 0:
            raise ValueError("the evolution backwards in time needs closed ends")
        self.hamiltonian = hamiltonian
        self.state = np.array(psi, dtype=np.complex128)
        if self.state.shape != hamiltonian.x.shape:
            raise ValueError(
                f"the state has shape {self.state.shape}, the grid has {hamiltonian.x.shape}"
            )
        if not np.all(np.isfinite(self.state)):
            raise ValueError("the state must be finite")
        self.lost = np.zeros(2)
        self._dt, self._time = dt, start
        self._rate = dt / (2 * hamiltonian.hbar)
        potential = hamiltonian.potential(start + dt / 2)
        self._outside = potential[[0, -1]]
        self._ends: tuple[OpenEnd, ...] = ()
        if open_ends:
            size = np.abs(self.state)
            if max(size[0], size[-1]) > _EDGE_TOLERANCE * size.max():
                raise ValueError("with open ends the state must vanish at both ends of the grid")
            self._ends = tuple(
                OpenEnd(self._rate * hamiltonian.hopping[i], self._rate * potential[i], steps)
                for i in (0, -1)
            )
        self._factors = self._factorise(potential)

    def step(self) -> None:
        """Advance one time step."""
        if self.hamiltonian.time_dependent:
            potential = self.hamiltonian.potential(self._time + self._dt / 2)
            if self._ends and not np.allclose(potential[[0, -1]], self._outside, atol=1e-12):
                raise ValueError("with open ends the potential cannot change at the ends")
            self._factors = self._factorise(potential)

        old = self.state
        incoming = [end.memory(old[i]) for i, end in zip((0, -1), self._ends, strict=False)]
        source = 2 * old
        for i, end, memory in zip((0, -1), self._ends, incoming, strict=False):
            source[i] += 1j * end.coupling * memory
        total, _ = zgttrs(*self._factors, source)  # psi(t + dt) + psi(t)
        self.state = total - old
        self._time += self._dt
        for i, end, memory in zip((0, -1), self._ends, incoming, strict=False):
            outside = end.response * total[i] + memory
            current = end.coupling * (np.conj(total[i]) * outside).imag
            self.lost[i] += current * self.hamiltonian.dx

    def clear(self, region: NDArray[np.bool_]) -> None:
        """Remove the state from a region that contains the right end, and from beyond it."""
        self.state = np.where(region, 0, self.state)
        self.lost[1] = 0
        self._ends[1].forget()

    def _factorise(self, potential: NDArray[np.float64]) -> tuple[NDArray[np.complex128], ...]:
        hopping = self.hamiltonian.hopping
        diagonal = 1 + 1j * self._rate * (potential + hopping[:-1] + hopping[1:])
        for i, end in zip((0, -1), self._ends, strict=False):
            diagonal[i] -= 1j * end.coupling * end.response
        neighbours = -1j * self._rate * hopping[1:-1]
        *factors, _ = zgttrf(neighbours, diagonal, neighbours)
        return tuple(factors)


class OpenEnd:
    r"""End of the grid that lets waves out without reflection.

    Outside, the state follows the same equations with a constant potential.
    There, the sum of two consecutive steps at the first point outside is a
    convolution of the history of the last point inside,

    .. math:: \psi^{n+1}_{J+1} + \psi^n_{J+1} = \sum_k b_k\,\psi^{n+1-k}_J,

    with the coefficients of :func:`outgoing_kernel`. The condition is exact for
    the discrete equations (Arnold, 1998; Ehrhardt and Arnold, 2001).
    """

    def __init__(self, coupling: float, potential: float, steps: int) -> None:
        kernel = outgoing_kernel(coupling, potential, steps + 2)
        self.coupling = coupling
        self.response = kernel[0]
        # The unknown of each step is the sum of the new state and the old one.
        weights = kernel[1:].copy()
        weights[0] -= kernel[0]
        self._weights = weights[::-1]
        self._history = np.zeros(steps + 1, dtype=np.complex128)
        self._count = 0

    def memory(self, value: complex) -> complex:
        """Contribution of the past to the next step. ``value`` is the state at the end."""
        self._history[self._count] = value
        self._count += 1
        past = np.dot(self._weights[-self._count :], self._history[: self._count])
        return complex(past)

    def forget(self) -> None:
        """Start again with no wave outside."""
        self._count = 0


def outgoing_kernel(coupling: float, potential: float, size: int) -> NDArray[np.complex128]:
    r"""First coefficients of the convolution at an open end.

    ``coupling`` and ``potential`` are the hopping and the potential outside,
    times :math:`dt / 2\hbar`. With :math:`w` the shift of one time step, the
    waves outside decay as :math:`\nu(w)`, where

    .. math::
        \nu + \frac{1}{\nu} = 2 + \frac{V}{t}
            - \frac{2 i \hbar}{t\,dt}\,\frac{1 - w}{1 + w}.

    The result is the power series of :math:`(1 + w)\,\nu(w) = p + \bar p w -
    \sqrt{Q(w)}`, with :math:`Q` a polynomial of degree 2. The factor
    :math:`1 + w` makes the coefficients decay.
    """
    p = (2 + potential / coupling - 1j / coupling) / 2
    q0, q1, q2 = p**2 - 1, 2 * (abs(p) ** 2 - 1), np.conj(p) ** 2 - 1
    root = np.empty(size, dtype=np.complex128)
    root[0] = np.sqrt(q0)
    if abs(p - root[0]) > 1:  # the wave outside must decay
        root[0] = -root[0]
    root[1] = q1 / (2 * root[0])
    # From 2 Q S' = Q' S, with S the square root of Q.
    for n in range(1, size - 1):
        root[n + 1] = (q1 * (1 - 2 * n) * root[n] + q2 * (4 - 2 * n) * root[n - 1]) / (
            2 * q0 * (n + 1)
        )
    kernel = -root
    kernel[0] += p
    kernel[1] += np.conj(p)
    return kernel
