"""Laser pulses, in the units of a laboratory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["FEMTOSECOND", "HARTREE", "Pulse"]

FEMTOSECOND = 41.341373336
"""One femtosecond in atomic units of time."""

HARTREE = 27.211386246
"""One atomic unit of energy, in eV."""

_INTENSITY = 3.509445e16  # W/cm2 of a wave whose field is one atomic unit
_LIGHT = 137.035999177  # speed of light in atomic units
_NANOMETRE = 18.897261246  # in atomic units of length


@dataclass(frozen=True)
class Pulse:
    r"""Laser pulse with linear polarisation.

    The vector potential is

    .. math:: A(t) = -\frac{E_0}{\omega}\,f(t)\,\sin(\omega t + \phi)

    and the electric field is :math:`-dA/dt`, so the field adds up to zero over
    the pulse, as it does in any real one.

    Parameters
    ----------
    intensity
        Peak intensity, in W/cm².
    wavelength
        Wavelength of the carrier, in nm.
    duration
        Width of the intensity at half its maximum, in fs.
    phase
        Phase :math:`\phi` between the carrier and the envelope, in radians.
        With 0, the field has its maximum at the centre of the pulse.
    delay
        Time of the centre of the pulse, in fs.
    shape
        Envelope :math:`f`: ``"cos2"``, which is zero beyond 1.37 times the
        duration from the centre, or ``"gaussian"``, cut at 3 times.

    Examples
    --------
    >>> pulse = Pulse(intensity=1e14, wavelength=800, duration=6)
    >>> print(f"{pulse.photon:.2f} eV, {pulse.quiver:.2f} eV")
    1.55 eV, 5.98 eV
    """

    intensity: float
    wavelength: float
    duration: float
    phase: float = 0.0
    delay: float = 0.0
    shape: Literal["cos2", "gaussian"] = "cos2"

    def __post_init__(self) -> None:
        for name in ("intensity", "wavelength", "duration"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"the {name} must be finite and positive, got {value}")
        if not (np.isfinite(self.phase) and np.isfinite(self.delay)):
            raise ValueError("the phase and the delay must be finite")
        if self.shape not in ("cos2", "gaussian"):
            raise ValueError(f'the shape must be "cos2" or "gaussian", got {self.shape!r}')

    @property
    def amplitude(self) -> float:
        """Peak of the electric field, in atomic units."""
        return float(np.sqrt(self.intensity / _INTENSITY))

    @property
    def frequency(self) -> float:
        """Angular frequency of the carrier, in atomic units."""
        return 2 * np.pi * _LIGHT / (self.wavelength * _NANOMETRE)

    @property
    def photon(self) -> float:
        """Energy of one photon, in eV."""
        return self.frequency * HARTREE

    @property
    def quiver(self) -> float:
        """Mean energy of a free electron that moves with the field, in eV."""
        return (self.amplitude / (2 * self.frequency)) ** 2 * HARTREE

    @property
    def start(self) -> float:
        """Time when the pulse starts, in atomic units."""
        return self.delay * FEMTOSECOND - self._half

    @property
    def end(self) -> float:
        """Time when the pulse ends, in atomic units."""
        return self.delay * FEMTOSECOND + self._half

    def vector_potential(self, times: ArrayLike) -> NDArray[np.float64]:
        """Vector potential, with the times and the result in atomic units."""
        envelope, _, angle = self._parts(times)
        return -self.amplitude / self.frequency * envelope * np.sin(angle)

    def field(self, times: ArrayLike) -> NDArray[np.float64]:
        """Electric field, with the times and the result in atomic units."""
        envelope, slope, angle = self._parts(times)
        return self.amplitude * (envelope * np.cos(angle) + slope / self.frequency * np.sin(angle))

    @property
    def _half(self) -> float:
        """Half of the time that the pulse lasts."""
        factor = 3.0 if self.shape == "gaussian" else np.pi / (4 * np.arccos(0.5**0.25))
        return float(factor * self.duration * FEMTOSECOND)

    def _parts(
        self, times: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Envelope, its slope and the phase of the carrier."""
        t = np.asarray(times, dtype=np.float64) - self.delay * FEMTOSECOND
        half = self._half
        if self.shape == "gaussian":
            rate = 4 * np.log(2) / (self.duration * FEMTOSECOND) ** 2
            envelope = np.exp(-rate * t**2 / 2)
            slope = -rate * t * envelope
        else:
            angle = np.pi * t / (2 * half)
            envelope, slope = np.cos(angle) ** 2, -np.pi / (2 * half) * np.sin(2 * angle)
        inside = np.abs(t) < half
        return envelope * inside, slope * inside, self.frequency * t + self.phase
