import numpy as np
import pytest

from qcranknicolson import Hamiltonian, Layers, evolve, first_detection, gaussian_packet

X = np.linspace(-10, 5, 601)
SYSTEM = Hamiltonian(X, Layers([0, 1], [0, 3, 0]))
PACKET = gaussian_packet(X, -4, 0.7, 2.4)


def test_one_measurement_sees_what_is_beyond_the_detector():
    result = first_detection(SYSTEM, PACKET, 0.01, detector=1.0, every=500, measurements=1)
    plain = evolve(SYSTEM, PACKET, 0.01, 500)
    beyond = np.sum(np.abs(plain.final[X >= 1.0]) ** 2) * SYSTEM.dx + plain.right[-1]
    assert result.total == pytest.approx(beyond, abs=1e-14)
    np.testing.assert_allclose(result.times, [5.0])


def test_projections_match_a_line_ten_times_longer():
    # The projection removes the wave that had left through the right end, but
    # not the one on the left. The long line keeps both inside.
    result = first_detection(SYSTEM, PACKET, 0.02, detector=1.0, every=25, measurements=16)
    x = np.linspace(-77.5, 72.5, 6001)
    system = Hamiltonian(x, Layers([0, 1], [0, 3, 0]))
    state = np.zeros(x.size, dtype=complex)
    state[2700:3301] = PACKET
    expected = []
    for _ in range(16):
        state = evolve(system, state, 0.02, 25, ends="closed").final
        expected.append(np.sum(np.abs(state[x >= 1.0 - 1e-9]) ** 2) * system.dx)
        state[x >= 1.0 - 1e-9] = 0
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-10)


def test_frequent_measurements_keep_the_particle_out():
    totals = [
        first_detection(
            SYSTEM, PACKET, 0.005, detector=1.0, every=every, measurements=1600 // every
        ).total
        for every in (800, 40, 8, 1)
    ]
    assert totals == sorted(totals, reverse=True)
    assert totals[-1] < totals[0] / 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"every": 0}, "must be 1 or more"),
        ({"measurements": 0}, "must be 1 or more"),
        ({"detector": 100.0}, "inside the grid"),
    ],
)
def test_bad_input_is_rejected(options, message):
    arguments = {"detector": 1.0, "every": 10, "measurements": 2, **options}
    with pytest.raises(ValueError, match=message):
        first_detection(SYSTEM, PACKET, 0.01, **arguments)
