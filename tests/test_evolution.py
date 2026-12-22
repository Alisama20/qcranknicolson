import numpy as np
import pytest

from qcranknicolson import Hamiltonian, Layers, evolve, gaussian_packet


def probability(states, dx):
    return np.sum(np.abs(states) ** 2, axis=-1) * dx


def free_packet(x, t, *, width, momentum):
    """Exact evolution of a packet that starts at 0, with hbar = mass = 1."""
    spread = 1 + 1j * t / (2 * width**2)
    exponent = -((x - momentum * t) ** 2) / (4 * width**2 * spread)
    phase = momentum * x - momentum**2 * t / 2
    return np.exp(exponent + 1j * phase) / ((2 * np.pi * width**2) ** 0.25 * np.sqrt(spread))


def test_free_packet_has_an_error_of_second_order():
    def error(points, steps):
        x = np.linspace(-15, 20, points)
        psi = gaussian_packet(x, 0, 1, 2)
        final = evolve(Hamiltonian(x, 0.0), psi, 2 / steps, steps).final
        return np.sqrt(probability(final - free_packet(x, 2, width=1, momentum=2), x[1] - x[0]))

    order = np.log2(error(1401, 200) / error(2801, 400))
    assert order == pytest.approx(2, abs=0.05)
    assert error(2801, 400) < 2e-3


def test_closed_ends_conserve_the_probability_for_any_time_step():
    x = np.linspace(-10, 10, 401)
    psi = gaussian_packet(x, -3, 1, 2)
    hamiltonian = Hamiltonian(x, Layers([0, 1], [0, 3, 0]))
    result = evolve(hamiltonian, psi, 0.5, 1000, ends="closed", save_every=100)
    np.testing.assert_allclose(probability(result.states, hamiltonian.dx), 1, rtol=1e-11)
    assert not result.left.any()
    assert not result.right.any()


def test_closed_ends_can_go_back_in_time():
    x = np.linspace(-10, 10, 401)
    psi = gaussian_packet(x, -3, 1, 2)
    hamiltonian = Hamiltonian(x, Layers([0, 1], [0, 3, 0]))
    there = evolve(hamiltonian, psi, 0.01, 500, ends="closed").final
    back = evolve(hamiltonian, there, -0.01, 500, ends="closed").final
    np.testing.assert_allclose(back, psi, atol=1e-11)


@pytest.mark.parametrize("dt", [0.004, 0.05])
def test_open_ends_match_a_line_ten_times_longer(dt):
    # A different potential and mass on each side. The packet does not reach
    # the walls of the long line, so the two results differ only in rounding.
    potential, mass = Layers([0, 1], [0, 3, -1]), Layers([0.5], [1, 0.6])
    x = np.linspace(-10, 10, 801)
    psi = gaussian_packet(x, -3, 0.7, 2.4)
    steps = round(8 / dt)
    short = evolve(Hamiltonian(x, potential, mass=mass), psi, dt, steps, save_every=steps // 10)

    long_x = np.linspace(-100, 100, 8001)
    middle = slice(3600, 4401)
    start = np.zeros(long_x.size, dtype=complex)
    start[middle] = psi
    hamiltonian = Hamiltonian(long_x, potential, mass=mass)
    long = evolve(hamiltonian, start, dt, steps, ends="closed", save_every=steps // 10)

    np.testing.assert_allclose(short.states, long.states[:, middle], atol=1e-10)
    density = long.density * hamiltonian.dx
    np.testing.assert_allclose(short.left, density[:, :3600].sum(axis=1), atol=1e-10)
    np.testing.assert_allclose(short.right, density[:, 4401:].sum(axis=1), atol=1e-10)


def test_open_ends_let_everything_out():
    x = np.linspace(-6, 6, 601)
    psi = gaussian_packet(x, 0, 0.8, 4)
    result = evolve(Hamiltonian(x, 0.0), psi, 0.01, 1000, save_every=10)
    total = probability(result.states, x[1] - x[0]) + result.left + result.right
    np.testing.assert_allclose(total, 1, atol=1e-11)
    assert probability(result.final, x[1] - x[0]) < 1e-5
    assert result.right[-1] > 0.9999


def test_oscillator_with_a_periodic_force_follows_the_classical_path():
    # Force cos(2 t): x'' = -x + cos(2 t), at rest in 0, gives (cos t - cos 2t) / 3.
    def error(points, steps):
        x = np.linspace(-10, 10, points)
        hamiltonian = Hamiltonian(x, lambda x, t: x**2 / 2 - x * np.cos(2 * t), time_dependent=True)
        psi = gaussian_packet(x, 0, np.sqrt(0.5))
        final = evolve(hamiltonian, psi, 3 / steps, steps, ends="closed").final
        mean = np.sum(x * np.abs(final) ** 2) * hamiltonian.dx
        return abs(mean - (np.cos(3) - np.cos(6)) / 3)

    order = np.log2(error(201, 100) / error(401, 200))
    assert order == pytest.approx(2, abs=0.1)


def test_the_start_time_shifts_a_time_dependent_potential():
    x = np.linspace(-10, 10, 201)
    psi = gaussian_packet(x, 0, 1)
    moving = Hamiltonian(x, lambda x, t: x * t, time_dependent=True)
    whole = evolve(moving, psi, 0.01, 100, ends="closed", save_every=50)
    second = evolve(moving, whole.states[1], 0.01, 50, ends="closed", start=0.5)
    np.testing.assert_allclose(second.final, whole.final, atol=1e-13)
    np.testing.assert_allclose(second.times, [0.5, 1.0])


X = np.linspace(-10, 10, 201)
PACKET = gaussian_packet(X, 0, 1, 1)


@pytest.mark.parametrize(
    ("psi", "options", "message"),
    [
        (PACKET, {"dt": 0.0}, "dt must be finite and not zero"),
        (PACKET, {"dt": -0.1}, "backwards in time needs closed ends"),
        (PACKET, {"steps": 0}, "steps must be 1 or more"),
        (PACKET, {"save_every": 3}, "save_every must divide"),
        (PACKET, {"ends": "periodic"}, 'ends must be "open" or "closed"'),
        (PACKET[1:], {}, "the state has shape"),
        (PACKET * np.nan, {}, "the state must be finite"),
        (np.ones(201), {}, "must vanish at both ends"),
    ],
)
def test_bad_input_is_rejected(psi, options, message):
    with pytest.raises(ValueError, match=message):
        evolve(Hamiltonian(X, 0.0), psi, **{"dt": 0.1, "steps": 10, **options})


def test_the_potential_cannot_change_at_an_open_end():
    hamiltonian = Hamiltonian(X, lambda x, t: x * t, time_dependent=True)
    with pytest.raises(ValueError, match="cannot change at the ends"):
        evolve(hamiltonian, PACKET, 0.1, 10)


def test_packet_input_is_checked():
    with pytest.raises(ValueError, match="width must be finite and positive"):
        gaussian_packet(X, 0, 0)
    with pytest.raises(ValueError, match="outside the grid"):
        gaussian_packet(X, 1000, 1)


def test_packet_has_the_requested_moments():
    psi = gaussian_packet(X, 1.5, 0.8, 3.0, hbar=2.0)
    density = np.abs(psi) ** 2 * 0.1
    assert density.sum() == pytest.approx(1)
    assert np.sum(X * density) == pytest.approx(1.5)
    assert np.sqrt(np.sum((X - 1.5) ** 2 * density)) == pytest.approx(0.8)
    # The phase advances momentum * dx / hbar per point.
    assert np.angle(psi[101] / psi[100]) == pytest.approx(3.0 * 0.1 / 2.0)
