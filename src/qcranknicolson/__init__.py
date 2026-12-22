"""Crank-Nicolson solver for the Schrödinger equation in one dimension."""

from qcranknicolson.evolution import Evolution, evolve
from qcranknicolson.hamiltonian import Hamiltonian, Layers
from qcranknicolson.measurement import Detection, first_detection
from qcranknicolson.packets import gaussian_packet
from qcranknicolson.scattering import Scattering, scattering, scattering_state

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "Evolution",
    "Hamiltonian",
    "Layers",
    "Scattering",
    "evolve",
    "first_detection",
    "gaussian_packet",
    "scattering",
    "scattering_state",
]
