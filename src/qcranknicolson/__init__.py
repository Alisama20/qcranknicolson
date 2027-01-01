"""Atoms in laser pulses, and scattering and tunnelling, with the Crank-Nicolson method."""

from qcranknicolson.atoms import ATOMS, Atom
from qcranknicolson.evolution import Evolution, evolve
from qcranknicolson.hamiltonian import Hamiltonian, Layers
from qcranknicolson.laser import Shot, shine
from qcranknicolson.measurement import Detection, first_detection
from qcranknicolson.packets import gaussian_packet
from qcranknicolson.pulses import Pulse
from qcranknicolson.scattering import Scattering, scattering, scattering_state

__version__ = "0.2.0"

__all__ = [
    "ATOMS",
    "Atom",
    "Detection",
    "Evolution",
    "Hamiltonian",
    "Layers",
    "Pulse",
    "Scattering",
    "Shot",
    "evolve",
    "first_detection",
    "gaussian_packet",
    "scattering",
    "scattering_state",
    "shine",
]
