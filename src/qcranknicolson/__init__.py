"""Crank-Nicolson solver for the Schrödinger equation in one dimension."""

from qcranknicolson.evolution import Evolution, evolve
from qcranknicolson.hamiltonian import Hamiltonian, Layers
from qcranknicolson.packets import gaussian_packet
from qcranknicolson.scattering import Scattering, scattering, scattering_state

__version__ = "0.1.0"

__all__ = [
    "Evolution",
    "Hamiltonian",
    "Layers",
    "Scattering",
    "evolve",
    "gaussian_packet",
    "scattering",
    "scattering_state",
]
