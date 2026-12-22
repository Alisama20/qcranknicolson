"""Repeated measurements of the position."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcranknicolson.evolution import Stepper
from qcranknicolson.hamiltonian import Hamiltonian

__all__ = ["Detection", "first_detection"]


@dataclass(frozen=True)
class Detection:
    """Result of :func:`first_detection`.

    Attributes
    ----------
    times
        Time of each measurement.
    probabilities
        Probability that the detector finds the particle for the first time in
        each measurement.
    """

    times: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    @property
    def total(self) -> float:
        """Probability that the detector ever finds the particle."""
        return float(self.probabilities.sum())


def first_detection(
    hamiltonian: Hamiltonian,
    psi: ArrayLike,
    dt: float,
    *,
    detector: float,
    every: int,
    measurements: int,
) -> Detection:
    """Follow a particle while a detector looks for it at regular intervals.

    Each measurement tells whether the particle is at ``detector`` or further
    to the right. If it is not there, the state loses that part and evolves
    until the next measurement. Frequent measurements keep the particle out of
    the detector, which is the quantum Zeno effect.

    The probabilities are computed from the state, without random numbers. The
    ends of the grid are open.

    Parameters
    ----------
    hamiltonian
        System to evolve.
    psi
        Initial state, with unit probability.
    dt
        Time step.
    detector
        Position where the detector starts. It extends to infinity.
    every
        Number of time steps between measurements.
    measurements
        Number of measurements.
    """
    x = hamiltonian.x
    if every < 1 or measurements < 1:
        raise ValueError(
            f"every and measurements must be 1 or more, got {every} and {measurements}"
        )
    if not x[0] < detector <= x[-1]:
        raise ValueError(f"the detector must be inside the grid, got {detector}")
    region = x >= detector
    stepper = Stepper(hamiltonian, psi, dt, every * measurements, open_ends=True)
    probabilities = np.empty(measurements)
    for index in range(measurements):
        for _ in range(every):
            stepper.step()
        seen = np.sum(np.abs(stepper.state[region]) ** 2) * hamiltonian.dx
        probabilities[index] = seen + stepper.lost[1]
        stepper.clear(region)
    times = np.arange(1, measurements + 1, dtype=np.float64) * dt * every
    return Detection(times, probabilities)
