import numpy as np
import pytest

from qcranknicolson import Pulse
from qcranknicolson.pulses import FEMTOSECOND

SHAPES = ("cos2", "gaussian")


def times(pulse, size=40001):
    return np.linspace(pulse.start, pulse.end, size)


@pytest.mark.parametrize("shape", SHAPES)
def test_field_is_minus_the_derivative_of_the_vector_potential(shape):
    pulse = Pulse(1e14, 800, 5, phase=0.7, delay=3, shape=shape)
    t = times(pulse)
    slope = np.gradient(pulse.vector_potential(t), t)
    # The Gaussian is cut, so it ends with a small step.
    np.testing.assert_allclose(pulse.field(t)[2:-2], -slope[2:-2], atol=1e-4 * pulse.amplitude)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("phase", [0.0, 1.0])
def test_field_adds_up_to_zero(shape, phase):
    pulse = Pulse(1e14, 800, 3, phase=phase, shape=shape)
    t = times(pulse)
    assert abs(np.sum(pulse.field(t)) * (t[1] - t[0])) < 1e-4 * pulse.amplitude / pulse.frequency


@pytest.mark.parametrize("shape", SHAPES)
def test_duration_is_the_width_of_the_intensity(shape):
    # Without a carrier the field would be the envelope, so the peaks of a short wave show it.
    pulse = Pulse(1e14, 10, 20, shape=shape)
    t = times(pulse, 400001)
    intensity = pulse.field(t) ** 2
    above = t[intensity > intensity.max() / 2]
    assert (above[-1] - above[0]) / FEMTOSECOND == pytest.approx(20, abs=0.05)


def test_units():
    pulse = Pulse(intensity=1e14, wavelength=800, duration=5)
    assert pulse.photon == pytest.approx(1.5498, abs=1e-4)
    # 9.337e-14 I (W/cm2) lambda^2 (um2), in eV.
    assert pulse.quiver == pytest.approx(9.337 * 0.64, rel=1e-3)
    assert pulse.amplitude == pytest.approx(0.05338, rel=1e-4)


def test_field_is_zero_outside():
    pulse = Pulse(1e14, 800, 5, delay=10)
    assert np.all(pulse.field([pulse.start - 1, pulse.end + 1]) == 0)
    assert (pulse.start + pulse.end) / 2 == pytest.approx(10 * FEMTOSECOND)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"intensity": 0}, "intensity must be finite"),
        ({"wavelength": -1}, "wavelength must be finite"),
        ({"duration": np.inf}, "duration must be finite"),
        ({"phase": np.nan}, "phase and the delay"),
        ({"shape": "square"}, "shape must be"),
    ],
)
def test_wrong_pulses(change, message):
    with pytest.raises(ValueError, match=message):
        Pulse(**({"intensity": 1e14, "wavelength": 800, "duration": 5} | change))
