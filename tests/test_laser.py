from dataclasses import dataclass

import numpy as np
import pytest

from qcranknicolson import Atom, Pulse, shine
from qcranknicolson.pulses import FEMTOSECOND, HARTREE

LIGHT = 137.035999177


@pytest.fixture(scope="module")
def hydrogen():
    return Atom("hydrogen")


@pytest.fixture(scope="module")
def flash(hydrogen):
    """One photon of 30 eV takes the electron."""
    return shine(hydrogen, Pulse(1e13, 41.328, 1), dt=0.05)


@dataclass(frozen=True)
class Constant:
    """Field that grows smoothly and then stays."""

    strength: float
    end: float
    start: float = 0.0

    def field(self, times):
        part = np.clip(np.asarray(times) / 30, 0, 1)
        return self.strength * np.sin(np.pi * part / 2) ** 2


def exact_cross_section(energy):
    """One photon in hydrogen (Stobbe, 1930), in atomic units."""
    ratio = 1 / np.sqrt(2 * energy - 1)
    front = 2**9 * np.pi**2 / (3 * LIGHT) * (0.5 / energy) ** 4
    return front * np.exp(-4 * ratio * np.arctan(1 / ratio)) / (1 - np.exp(-2 * np.pi * ratio))


def mean_position(shot):
    """Mean position along the field from the waves at the end."""
    number = np.arange(shot.state.shape[0] - 1)
    links = (number + 1) / np.sqrt((2 * number + 1) * (2 * number + 3))
    both = np.sum((shot.state[:-1].conj() * shot.state[1:]).real * shot.grid.r, axis=1)
    return 2 * np.sum(links * both)


@pytest.mark.parametrize("energy", [20.0, 45.0])
def test_one_photon(hydrogen, energy):
    pulse = Pulse(1e12, 1239.842 / energy, 1.5)
    shot = shine(hydrogen, pulse, dt=0.05, radius=120)
    times = np.linspace(pulse.start, pulse.end, 20001)
    fluence = np.sum(pulse.field(times) ** 2) * (times[1] - times[0]) * LIGHT / (4 * np.pi)
    photons = fluence / pulse.frequency
    expected = exact_cross_section(pulse.frequency)
    assert shot.ionization / photons == pytest.approx(expected, rel=4e-3)


@pytest.mark.parametrize(("strength", "rate"), [(0.08, 4.5397e-3), (0.1, 1.45e-2)])
def test_constant_field(hydrogen, strength, rate):
    # Scrinzi, Phys. Rev. A 61, 041402 (2000).
    shot = shine(hydrogen, Constant(strength, 200.0), radius=100)
    late = slice(int(0.7 * shot.times.size), None)
    slope = np.polyfit(shot.times[late] * FEMTOSECOND, np.log(shot.inside[late]), 1)[0]
    assert -slope == pytest.approx(rate, rel=1e-2)


def test_without_light(hydrogen):
    shot = shine(hydrogen, Constant(0.0, 20.0))
    assert shot.ionization == pytest.approx(0, abs=1e-12)
    assert shot.survival == pytest.approx(1, abs=1e-12)
    np.testing.assert_allclose(shot.acceleration, 0, atol=1e-12)


def test_probability_is_conserved(flash):
    np.testing.assert_allclose(flash.inside, 1, atol=1e-10)
    assert flash.survival + flash.ionization <= 1 + 1e-10


def test_acceleration_gives_the_position(flash):
    step = (flash.times[1] - flash.times[0]) * FEMTOSECOND
    speed = np.cumsum((flash.acceleration[1:] + flash.acceleration[:-1]) / 2) * step
    position = np.sum(speed) * step - speed[-1] * step / 2
    assert position == pytest.approx(mean_position(flash), rel=2e-2)


def test_energy_of_the_electrons(flash):
    energies = np.arange(0.5, 60, 0.25)
    found = flash.electrons(energies, width=0.25)
    assert np.sum(found) * 0.25 == pytest.approx(flash.ionization, rel=2e-2)
    # The photon gives 30 eV and the atom keeps 13.6. Slower electrons are more likely.
    assert energies[np.argmax(found)] == pytest.approx(30 - 13.6, abs=0.5)
    assert flash.electrons(16.4).shape == ()


def test_light_of_a_fast_field():
    # The field moves an electron that is almost free, and that emits at the same frequency.
    atom = Atom(lambda r: -1 / r, level=2)
    pulse = Pulse(1e12, 30, 1)
    shot = shine(atom, pulse, dt=0.05, radius=130)
    middle = slice(shot.times.size // 4, 3 * shot.times.size // 4)
    np.testing.assert_allclose(
        shot.acceleration[middle], -shot.light[middle], atol=0.02 * pulse.amplitude
    )
    energies, emitted = shot.harmonics()
    assert energies[np.argmax(emitted)] == pytest.approx(pulse.photon, rel=0.03)
    signal = (shot.acceleration * np.hanning(shot.times.size)) ** 2
    step = (shot.times[1] - shot.times[0]) * FEMTOSECOND
    # Larmor: the power is 2 a^2 / 3 c^3.
    total = np.sum(emitted) * (energies[1] - energies[0]) / HARTREE
    assert total == pytest.approx(2 / (3 * LIGHT**3) * np.sum(signal) * step, rel=1e-3)


def test_bursts(flash):
    energies, emitted = flash.harmonics()
    step = (flash.times[1] - flash.times[0]) * FEMTOSECOND
    # The filter is flat between 20 and 40 eV, and there is no light outside.
    total = np.sum(flash.bursts(10, 50)) * step
    assert total == pytest.approx(np.sum(emitted) * energies[1] / HARTREE, rel=1e-3)
    assert abs(flash.times[np.argmax(flash.bursts(10, 50))]) < 0.1


@pytest.mark.parametrize("edges", [(-1, 5), (20, 10)])
def test_wrong_filter(flash, edges):
    with pytest.raises(ValueError, match="must be positive"):
        flash.bursts(*edges)


def test_result_does_not_depend_on_the_box(flash, hydrogen):
    pulse = Pulse(1e13, 41.328, 1)
    small = shine(hydrogen, pulse, dt=0.05, radius=100)
    assert small.inside[-1] < 0.9999 < flash.inside[-1]
    assert small.ionization == pytest.approx(flash.ionization, rel=2e-3)
    assert small.survival == pytest.approx(flash.survival, rel=1e-6)
    signal = np.abs(flash.acceleration).max()
    np.testing.assert_allclose(small.acceleration, flash.acceleration, atol=2e-4 * signal)


def test_error_is_of_second_order(hydrogen):
    pulse = Pulse(1e14, 200, 0.5)
    found = [shine(hydrogen, pulse, dt=dt, radius=90).survival for dt in (0.2, 0.1, 0.05)]
    assert np.log2((found[0] - found[1]) / (found[1] - found[2])) == pytest.approx(2, abs=0.15)


def test_two_pulses(hydrogen):
    one = shine(hydrogen, Pulse(4e12, 41.328, 1))
    both = shine(hydrogen, [Pulse(1e12, 41.328, 1), Pulse(1e12, 41.328, 1)])
    assert both.ionization == pytest.approx(one.ionization, rel=1e-9)
    apart = shine(hydrogen, [Pulse(1e12, 41.328, 1), Pulse(1e12, 41.328, 1, delay=6)])
    assert apart.times[-1] > both.times[-1] + 5
    assert apart.ionization < 0.6 * both.ionization


def test_orbital_along_the_field_is_easier():
    pulse = Pulse(2e14, 400, 1)
    along, across = (
        shine(Atom("argon", projection=m), pulse, radius=100).ionization for m in (0, 1)
    )
    assert along > 3 * across > 0


def test_electrons_that_left_the_box(hydrogen):
    shot = shine(hydrogen, Pulse(1e13, 41.328, 1, shape="gaussian"), radius=85)
    with pytest.raises(ValueError, match="left the box"):
        shot.electrons([10.0])


def test_wrong_window(flash):
    with pytest.raises(ValueError, match="width must be positive"):
        flash.electrons([10.0], width=0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"light": []}, "no light"),
        ({"dt": 0}, "dt must be finite"),
        ({"spacing": 2}, "spacing must be"),
        ({"radius": 50}, "radius must be 85"),
        ({"atom": Atom(lambda r: -np.exp(-r), level=3)}, "no such state"),
        ({"atom": Atom("hydrogen", level=3), "radius": 100}, "does not fit"),
    ],
)
def test_wrong_arguments(hydrogen, change, message):
    with pytest.raises(ValueError, match=message):
        shine(**({"atom": hydrogen, "light": Pulse(1e13, 41.328, 1)} | change))
