import numpy as np
import pytest

from qcranknicolson import (
    Hamiltonian,
    Layers,
    evolve,
    gaussian_packet,
    scattering,
    scattering_state,
)


def barrier_transmission(energy, height, width):
    """Exact transmission of a rectangular barrier, with hbar = mass = 1."""
    inside = np.sqrt(2 * (energy - height) + 0j)
    ratio = height**2 * np.sin(inside * width) ** 2 / (4 * energy * (energy - height))
    return (1 / (1 + ratio)).real


@pytest.mark.parametrize("shift", [0.0, 0.0037], ids=["on the grid", "between points"])
def test_barrier_has_an_error_of_second_order(shift):
    energies = np.linspace(0.3, 9.7, 40)

    def error(points):
        x = np.linspace(-1, 2, points)
        result = scattering(Hamiltonian(x, Layers([shift, 1 + shift], [0, 5, 0])), energies)
        return np.abs(result.transmission - barrier_transmission(energies, 5, 1)).max()

    # Between the points, the error also depends on where the edges fall.
    assert error(3001) < 2e-6
    assert error(301) / error(3001) == pytest.approx(100, rel=0.05 if shift == 0 else 0.95)


def test_current_is_conserved():
    x = np.linspace(-1, 4, 501)
    hamiltonian = Hamiltonian(
        x, Layers([0, 1, 2, 3], [0, 5, 1, 4, -1]), mass=Layers([0, 3], [1, 0.5, 2])
    )
    result = scattering(hamiltonian, np.linspace(0.01, 20, 200))
    np.testing.assert_allclose(result.transmission + result.reflection, 1, atol=1e-11)


def test_step_between_two_materials():
    # Matching psi and psi' / m on both sides gives 4 v1 v2 / (v1 + v2)^2.
    x = np.linspace(-0.5, 0.5, 2001)
    energies = np.array([1.5, 3.0, 8.0])
    hamiltonian = Hamiltonian(x, Layers([0], [0, 1]), mass=Layers([0], [0.5, 2.0]))
    before, after = np.sqrt(2 * energies / 0.5), np.sqrt(2 * (energies - 1) / 2.0)
    expected = 4 * before * after / (before + after) ** 2
    np.testing.assert_allclose(scattering(hamiltonian, energies).transmission, expected, atol=1e-5)


def test_nothing_crosses_below_a_step():
    x = np.linspace(-1, 1, 201)
    result = scattering(Hamiltonian(x, Layers([0], [0, 2])), [0.5, 1.9])
    np.testing.assert_array_equal(result.transmission, 0)
    np.testing.assert_allclose(result.reflection, 1, atol=1e-12)


def test_eckart_barrier():
    # Landau and Lifshitz, problem 4 of section 25, for V0 / cosh(x)^2.
    x = np.linspace(-18, 18, 7201)
    energies = np.array([0.5, 1.0, 2.0, 3.0])
    result = scattering(Hamiltonian(x, 2 / np.cosh(x) ** 2), energies)
    rise = np.sinh(np.pi * np.sqrt(2 * energies)) ** 2
    expected = rise / (rise + np.cosh(np.pi / 2 * np.sqrt(8 * 2 - 1)) ** 2)
    np.testing.assert_allclose(result.transmission, expected, atol=2e-5)


def test_well_without_reflection():
    # -n (n + 1) / (2 cosh(x)^2) reflects nothing at any energy, here with n = 2.
    x = np.linspace(-18, 18, 7201)
    result = scattering(Hamiltonian(x, -3 / np.cosh(x) ** 2), np.array([0.1, 1.0, 4.0]))
    assert result.reflection.max() < 1e-8


def test_very_thick_barriers():
    # The amplitude grows by a factor 1e19 in the first one and 1e434 in the second.
    x = np.linspace(-1, 21, 22001)
    hamiltonian = Hamiltonian(x, Layers([0, 20], [0, 3, 0]))
    expected = barrier_transmission(0.6, 3, 20)
    assert scattering(hamiltonian, 0.6).transmission == pytest.approx(expected, rel=1e-4)
    thick = Hamiltonian(np.linspace(-1, 501, 5021), Layers([0, 500], [0, 3, 0]))
    result = scattering(thick, 1.0)
    assert result.transmission == 0
    assert result.reflection == pytest.approx(1)
    assert np.abs(scattering_state(thick, 1.0)).max() < 2.001


def test_packet_transmits_the_average_of_its_waves():
    # The two calculations share the discrete equations, so they agree far
    # beyond the error of the grid. What is left is the tail still inside.
    x = np.linspace(-14, 6, 1001)
    hamiltonian = Hamiltonian(x, Layers([0, 1], [0, 3, 0]))
    psi = gaussian_packet(x, -7, 1, 3)
    result = evolve(hamiltonian, psi, 0.01, 6000)

    size = 2**16
    weights = np.abs(np.fft.fft(psi, size)) ** 2
    angles = 2 * np.pi * np.fft.fftfreq(size)
    forward = (angles > 0) & (weights > 1e-20 * weights.max())
    energies = 2 * hamiltonian.hopping[0] * (1 - np.cos(angles[forward]))
    waves = scattering(hamiltonian, energies).transmission
    average = np.sum(weights[forward] * waves) / weights.sum()
    assert result.right[-1] == pytest.approx(average, abs=1e-6)


def test_a_trapped_state_decays_with_the_width_of_the_resonance():
    x = np.linspace(-3, 7, 1001)
    hamiltonian = Hamiltonian(x, Layers([0, 1, 2.4, 3.4], [0, 6, 0, 6, 0]))
    energies = np.linspace(1.2, 1.3, 10001)
    transmission = scattering(hamiltonian, energies).transmission
    above = energies[transmission > 0.5]
    assert energies[0] < above[0] < above[-1] < energies[-1]
    width = above[-1] - above[0]

    # By the first time saved, the parts of the state with other energies are gone.
    psi = np.where((x > 0) & (x < 3.4), np.exp(-((x - 1.7) ** 2)), 0)
    result = evolve(hamiltonian, psi, 0.02, 10000, save_every=5000)
    left = np.sum(result.density, axis=1)
    rate = np.log(left[1] / left[2]) / (result.times[2] - result.times[1])
    # The peak is a Lorentzian up to corrections of relative size width / energy.
    assert rate == pytest.approx(width, rel=0.01)


def test_scattering_state_is_a_plane_wave_without_potential():
    x = np.linspace(0, 5, 501)
    state = scattering_state(Hamiltonian(x, 0.0), 2.0)
    np.testing.assert_allclose(np.abs(state), 1, atol=1e-11)
    # Central differences: sin(k dx / 2) = dx sqrt(E / 2).
    wavenumber = 2 / 0.01 * np.arcsin(0.01 * np.sqrt(2.0 / 2))
    np.testing.assert_allclose(state, state[0] * np.exp(1j * wavenumber * x), atol=1e-10)


def test_scattering_state_carries_the_transmitted_wave():
    x = np.linspace(-2, 3, 1001)
    hamiltonian = Hamiltonian(x, Layers([0, 1], [0, 3, 0]))
    state = scattering_state(hamiltonian, 2.0)
    transmission = scattering(hamiltonian, 2.0).transmission
    np.testing.assert_allclose(np.abs(state[x > 1.1]) ** 2, transmission, rtol=1e-10)


def test_result_does_not_depend_on_the_units():
    # An electron in eV, nm and fs, and the same problem in natural units.
    hbar, mass = 0.6582119569, 0.067 * 5.685630
    x = np.linspace(-5, 10, 1501)
    unit = hbar**2 / mass  # energy for a length of 1 nm
    energies = np.linspace(0.05, 0.6, 20)
    electron = Hamiltonian(x, Layers([0, 5], [0, 0.3, 0]), mass=mass, hbar=hbar)
    natural = Hamiltonian(x, Layers([0, 5], [0, 0.3 / unit, 0]))
    np.testing.assert_allclose(
        scattering(electron, energies).transmission,
        scattering(natural, energies / unit).transmission,
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    ("energy", "message"),
    [(0.0, "above the potential on the left"), (1e6, "the grid is too coarse")],
)
def test_energies_out_of_range_are_rejected(energy, message):
    with pytest.raises(ValueError, match=message):
        scattering(Hamiltonian(np.linspace(0, 1, 11), 0.0), energy)


def test_time_dependent_potentials_are_rejected():
    hamiltonian = Hamiltonian(np.linspace(0, 1, 11), lambda x, t: x * t, time_dependent=True)
    with pytest.raises(ValueError, match="must not depend on time"):
        scattering(hamiltonian, 1.0)
