"""Scattering of plane waves, without evolution in time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcranknicolson.hamiltonian import Hamiltonian

__all__ = ["Scattering", "scattering", "scattering_state"]


@dataclass(frozen=True)
class Scattering:
    """Result of :func:`scattering`.

    Attributes
    ----------
    energies
        Energy of each incident wave.
    transmission, reflection
        Fraction of the current that crosses and that comes back. They add up
        to one.
    """

    energies: NDArray[np.float64]
    transmission: NDArray[np.float64]
    reflection: NDArray[np.float64]


def scattering(hamiltonian: Hamiltonian, energies: ArrayLike) -> Scattering:
    """Transmission and reflection of waves that arrive from the left.

    The potential and the mass keep their last value beyond each end of the
    grid, and they can be different on each side. The result is that of the
    same discrete equations that :func:`~qcranknicolson.evolve` solves, so it
    equals the limit of a long packet. The error is of second order in the
    spacing of the grid.

    Parameters
    ----------
    hamiltonian
        System with a potential that does not depend on time.
    energies
        Energies of the incident waves, above the potential on the left.

    Examples
    --------
    A barrier twice as high as the energy:

    >>> import numpy as np
    >>> from qcranknicolson import Hamiltonian, Layers
    >>> x = np.linspace(-1, 2, 3001)
    >>> result = scattering(Hamiltonian(x, Layers([0, 1], [0, 2, 0])), 1.0)
    >>> print(f"{result.transmission:.4f}")
    0.2108
    """
    values = np.asarray(energies, dtype=np.float64)
    incident, reflected, flux, exponent, _ = _solve(hamiltonian, np.atleast_1d(values))
    size = np.abs(incident) ** 2
    transmission = (flux / size * np.exp(-2 * exponent)).reshape(values.shape)
    reflection = (np.abs(reflected) ** 2 / size).reshape(values.shape)
    return Scattering(values, transmission, reflection)


def scattering_state(hamiltonian: Hamiltonian, energy: float) -> NDArray[np.complex128]:
    """State of a wave that arrives from the left with amplitude one."""
    incident, _, _, _, state = _solve(hamiltonian, np.array([energy], dtype=np.float64), keep=True)
    result: NDArray[np.complex128] = state[:, 0] / incident[0]
    return result


def _solve(
    hamiltonian: Hamiltonian, energies: NDArray[np.float64], *, keep: bool = False
) -> tuple[
    NDArray[np.complex128],
    NDArray[np.complex128],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.complex128],
]:
    """Go from the transmitted wave to the incident one, for all the energies at once.

    In this direction the solution grows inside a barrier, which is stable.
    """
    if hamiltonian.time_dependent:
        raise ValueError("the potential must not depend on time")
    hopping, potential = hamiltonian.hopping, hamiltonian.potential()
    left, right = (potential[0], hopping[0]), (potential[-1], hopping[-1])
    if not np.all(energies > left[0]):
        raise ValueError(f"the energies must be above the potential on the left, {left[0]:g}")
    if not np.all(energies < min(left[0] + 4 * left[1], right[0] + 4 * right[1])):
        raise ValueError("the grid is too coarse for these energies: use more points")

    size = potential.size
    states = np.empty((size if keep else 0, energies.size), dtype=np.complex128)
    exponent = np.zeros(energies.size)
    outgoing, incoming = _factor(energies, *right), _factor(energies, *left)
    here = np.ones(energies.size, dtype=np.complex128)
    after = outgoing.copy()
    for j in range(size - 1, -1, -1):
        if keep:
            states[j] = here
        diagonal = potential[j] + hopping[j] + hopping[j + 1] - energies
        here, after = (diagonal * here - hopping[j + 1] * after) / hopping[j], here
        large = np.abs(here)
        if large.max() > 1e100:
            here, after = here / large, after / large
            exponent += np.log(large)
            if keep:
                states[j:] /= large
    # The incident and the reflected wave are the two solutions on the left.
    back = 1 / incoming
    incident = (here - after * incoming) / (back - incoming)
    reflected = (after * back - here) / (back - incoming)
    flux = right[1] * outgoing.imag / (left[1] * incoming.imag)
    return incident, reflected, flux, exponent, states


def _factor(
    energies: NDArray[np.float64], potential: float, hopping: float
) -> NDArray[np.complex128]:
    """Ratio between consecutive points of a wave that moves or decays to the right."""
    cosine = 1 - (energies - potential) / (2 * hopping) + 0j
    root = np.sqrt(cosine**2 - 1)
    factor = np.where(np.abs(cosine.real) < 1, cosine + 1j * np.abs(root), cosine - root)
    return np.asarray(factor, dtype=np.complex128)
