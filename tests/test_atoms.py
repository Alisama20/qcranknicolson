import numpy as np
import pytest

from qcranknicolson import ATOMS, Atom
from qcranknicolson.atoms import RadialGrid
from qcranknicolson.pulses import HARTREE

# NIST, in eV. Without the spin of the electron, a shell p has the mean of its two levels.
MEASURED = {
    "hydrogen": 13.598,
    "helium": 24.587,
    "neon": 21.565 + 0.097 / 3,
    "argon": 15.760 + 0.178 / 3,
    "xenon": 12.130 + 1.306 / 3,
}


def test_grid():
    grid = RadialGrid.build(150, 0.05, 0.25)
    place = np.arange(1, grid.r.size + 1)
    np.testing.assert_allclose(np.gradient(grid.r, place)[1:-1], grid.spacing[1:-1], rtol=5e-3)
    assert grid.r[0] == pytest.approx(0.05, rel=1e-2)
    assert grid.spacing[-1] == pytest.approx(0.25, rel=1e-6)
    assert abs(grid.r[-1] - 150) < 0.3


@pytest.mark.parametrize("momentum", [0, 1, 2, 3])
def test_levels_of_hydrogen(momentum):
    atom = Atom("hydrogen")
    energies, _ = atom.states(atom.grid(120), momentum)
    level = np.arange(momentum + 1, 6)
    np.testing.assert_allclose(energies[: level.size], -1 / (2 * level**2), rtol=2e-5)


def test_states_are_orthogonal():
    atom = Atom("hydrogen")
    _, states = atom.states(atom.grid(80), 1)
    np.testing.assert_allclose(states.T @ states, np.eye(states.shape[1]), atol=1e-12)


@pytest.mark.parametrize("name", ATOMS)
def test_ionization_energy(name):
    # The potentials come from a density functional, and that of xenon has the energy of the level
    # that is lower.
    assert -Atom(name).energy == pytest.approx(MEASURED[name], abs=0.5 if name == "xenon" else 0.06)


@pytest.mark.parametrize("name", ATOMS)
@pytest.mark.parametrize("coarse", [0.2, 0.35])
def test_energy_does_not_depend_on_the_grid(name, coarse):
    atom = Atom(name)
    energies, _ = atom.states(atom.grid(80, coarse), atom.momentum)
    nearest = energies[np.argmin(abs(energies - atom.energy / HARTREE))]
    assert nearest * HARTREE == pytest.approx(atom.energy, abs=2e-3)


def test_own_potential():
    # The levels of a Coulomb potential with an inverse square are known.
    extra = 0.3
    atom = Atom(lambda r: -1 / r + extra / r**2, momentum=1)
    momentum = -0.5 + np.sqrt(1.5**2 + 2 * extra)
    assert atom.energy == pytest.approx(-HARTREE / (2 * (momentum + 1) ** 2), rel=1e-4)


def test_ion_of_helium():
    assert Atom(lambda r: -2 / r).energy == pytest.approx(-2 * HARTREE, rel=1e-4)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"potential": "iron"}, "must be one of hydrogen, helium"),
        ({"potential": "hydrogen", "momentum": -1}, "must be 0 or more"),
        ({"potential": "hydrogen", "projection": 1}, "cannot be larger"),
        ({"potential": "helium", "level": -1}, "must be 0 or more"),
    ],
)
def test_wrong_atoms(arguments, message):
    with pytest.raises(ValueError, match=message):
        Atom(**arguments)


def test_state_that_does_not_exist():
    with pytest.raises(ValueError, match="no such state"):
        _ = Atom(lambda r: -np.exp(-r), level=3).energy


def test_infinite_potential():
    with pytest.raises(ValueError, match="must be finite"):
        _ = Atom(lambda r: np.where(r < 1, np.inf, -1 / r)).energy
