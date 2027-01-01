"""Energies of the electrons that leave hydrogen with more photons than they need.

Writes ``electrons.png``. It takes less than a minute.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Atom, Pulse, shine

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    hydrogen = Atom("hydrogen")
    pulse = Pulse(intensity=5e13, wavelength=400, duration=10)
    shot = shine(hydrogen, pulse, radius=900)
    energies = np.arange(0.2, 12, 0.05)
    found = shot.electrons(energies, width=0.05)
    print(f"ionization {shot.ionization:.2e}, in the spectrum {np.sum(found) * 0.05:.2e}")

    figure, axis = plt.subplots(figsize=(7.5, 3.9), layout="constrained")
    axis.semilogy(energies, found, color="#2a78d6", linewidth=1.3)
    for photons in range(5, 9):
        place = photons * pulse.photon + hydrogen.energy - pulse.quiver
        axis.axvline(place, color="black", linewidth=0.8, linestyle=":")
        axis.annotate(f"{photons} photons", (place + 0.1, found.max() * 1.6), fontsize=8)
    axis.set(xlabel="energy of the electron (eV)", ylabel="probability per eV")
    axis.set_ylim(found.max() * 1e-7, found.max() * 5)
    figure.savefig(IMAGES / "electrons.png", dpi=150)


if __name__ == "__main__":
    main()
