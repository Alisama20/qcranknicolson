"""Hydrogen in two kinds of light where the answer is known.

1. One photon takes the electron. Stobbe found the exact formula in 1930.
2. A constant field takes it slowly. The rates of Scrinzi (2000) are the most precise ones, and the
   table of Bauer and Koval (2006) has them next to those of their program, Qprop.

It takes less than a minute.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Atom, Pulse, shine
from qcranknicolson.pulses import FEMTOSECOND, HARTREE

IMAGES = Path(__file__).parent.parent / "docs" / "images"
BLUE, ORANGE = "#2a78d6", "#eb6834"
LIGHT = 137.035999177
MEGABARN = 28.0028521  # one squared Bohr radius
PHOTONS = (14.5, 16, 18, 21, 25, 30, 37, 45, 55, 70)  # eV
# Field, rate by Scrinzi and rate by Qprop, in atomic units.
RATES = ((0.06, 5.1508e-4, 5.1509e-4), (0.08, 4.5397e-3, 4.5396e-3), (0.1, 1.45e-2, 1.42e-2))


@dataclass(frozen=True)
class Constant:
    """Field that grows smoothly and then stays."""

    strength: float
    start: float = 0.0
    end: float = 300.0

    def field(self, times):
        """Field at each time, in atomic units."""
        part = np.clip(np.asarray(times) / 40, 0, 1)
        return self.strength * np.sin(np.pi * part / 2) ** 2


def stobbe(energy):
    """Exact cross-section for one photon, in megabarns."""
    photon = np.asarray(energy) / HARTREE
    ratio = 1 / np.sqrt(2 * photon - 1)
    front = 2**9 * np.pi**2 / (3 * LIGHT) * (0.5 / photon) ** 4 * MEGABARN
    return front * np.exp(-4 * ratio * np.arctan(1 / ratio)) / (1 - np.exp(-2 * np.pi * ratio))


def cross_section(energy):
    """Cross-section from the ionization by a weak pulse."""
    # Close to the threshold the pulse is longer, so that all its photons have enough energy.
    pulse = Pulse(1e11, 1239.841984 / energy, 8 if energy < 18 else 3)
    shot = shine(Atom("hydrogen"), pulse, dt=0.03)
    times = np.linspace(pulse.start, pulse.end, 100001)
    photons = np.trapezoid(pulse.field(times) ** 2, times) * LIGHT / (4 * np.pi) / pulse.frequency
    return shot.ionization / photons * MEGABARN


def rate(strength):
    """Ionization rate, from the decay of the probability in the box."""
    shot = shine(Atom("hydrogen"), Constant(strength), radius=120, dt=0.03)
    late = shot.times > 0.7 * shot.times[-1]
    return -np.polyfit(shot.times[late] * FEMTOSECOND, np.log(shot.inside[late]), 1)[0]


def main():
    fields = (0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11)
    with ProcessPoolExecutor(8) as pool:
        found = np.array(list(pool.map(cross_section, PHOTONS)))
        rates = np.array(list(pool.map(rate, fields)))
    exact = stobbe(PHOTONS)
    print("photon (eV), cross-section (Mb), exact, error (%)")
    for row in zip(PHOTONS, found, exact, 100 * (found / exact - 1), strict=True):
        print("{:5.1f}  {:.4f}  {:.4f}  {:+.2f}".format(*row))
    print("field, rate, Scrinzi, error (%), error of Qprop (%)")
    for strength, known, other in RATES:
        value = rates[fields.index(strength)]
        errors = 100 * (value / known - 1), 100 * (other / known - 1)
        print(f"{strength}  {value:.4e}  {known:.4e}  {errors[0]:+.2f}  {errors[1]:+.2f}")

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    fine = np.linspace(13.61, 75, 400)
    axes[0].plot(fine, stobbe(fine), color=ORANGE, label="exact formula (Stobbe, 1930)")
    axes[0].plot(PHOTONS, found, "o", color=BLUE, markersize=5, label="this package")
    axes[0].set(xlabel="photon energy (eV)", ylabel="cross-section (Mb)", ylim=0)
    axes[0].set_title("One photon")
    axes[1].semilogy(fields, rates, "o", color=BLUE, markersize=5, label="this package")
    axes[1].semilogy(
        [row[0] for row in RATES], [row[1] for row in RATES], "x", color=ORANGE, markersize=11,
        label="Scrinzi (2000)",
    )  # fmt: skip
    axes[1].set(xlabel="electric field (atomic units)", ylabel="ionization rate (atomic units)")
    axes[1].set_title("Constant field")
    for axis in axes:
        axis.legend(frameon=False)
    figure.savefig(IMAGES / "known_results.png", dpi=150)


if __name__ == "__main__":
    main()
