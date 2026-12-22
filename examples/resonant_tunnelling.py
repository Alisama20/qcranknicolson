"""Resonant tunnelling of an electron through two AlGaAs barriers in GaAs.

Writes ``resonant_tunnelling.png``. Units are eV, nm and fs.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Hamiltonian, Layers, evolve, scattering, scattering_state

IMAGES = Path(__file__).parents[1] / "docs" / "images"
HBAR = 0.6582119569  # eV fs
ELECTRON_MASS = 5.685630  # eV fs^2 / nm^2
# Al(0.3)Ga(0.7)As in GaAs: conduction band offset and effective masses.
OFFSET, GAAS, ALGAAS = 0.23, 0.067 * ELECTRON_MASS, 0.092 * ELECTRON_MASS
EDGES = [0, 4, 10, 14]  # nm


def main():
    x = np.linspace(-20, 34, 1081)
    band = Layers(EDGES, [0, OFFSET, 0, OFFSET, 0])
    mass = Layers(EDGES, [GAAS, ALGAAS, GAAS, ALGAAS, GAAS])
    device = Hamiltonian(x, band, mass=mass, hbar=HBAR)
    same_mass = Hamiltonian(x, band, mass=GAAS, hbar=HBAR)

    energies = np.linspace(0.005, 0.3, 40001)
    transmission = scattering(device, energies).transmission
    low = energies < 0.15
    above = energies[low & (transmission > 0.5)]
    level, width = energies[low][transmission[low].argmax()], above[-1] - above[0]
    lifetime = HBAR / width
    print(f"resonance at {1e3 * level:.1f} meV, width {1e3 * width:.3f} meV")

    # An electron that starts in the well, in the state of the resonance.
    trapped = np.where((x > EDGES[0]) & (x < EDGES[-1]), scattering_state(device, level), 0)
    trapped = trapped / np.sqrt(np.sum(np.abs(trapped) ** 2) * device.dx)
    result = evolve(device, trapped, dt=1.0, steps=6000, save_every=100)
    inside = np.sum(result.density[:, (x > EDGES[0]) & (x < EDGES[-1])], axis=1) * device.dx
    fit = np.polyfit(result.times[10:], np.log(inside[10:]), 1)
    print(f"lifetime {-1 / fit[0]:.0f} fs, from the width {lifetime:.0f} fs")

    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    fine = np.linspace(x[0], x[-1], 5401)
    axes[0].fill_between(fine, 1e3 * band(fine), color="black", alpha=0.15, linewidth=0)
    density = np.abs(scattering_state(device, level)) ** 2
    axes[0].plot(x, 1e3 * level + 120 * density / density.max(), color="#0072B2")
    axes[0].axhline(1e3 * level, color="#0072B2", linewidth=0.8, linestyle=":")
    axes[0].set(xlabel="x (nm)", ylabel="energy (meV)", ylim=(0, 260))
    axes[0].set_title("Band edge and density at the resonance")

    axes[1].semilogy(1e3 * energies, transmission, color="#0072B2", label="mass of each layer")
    axes[1].semilogy(
        1e3 * energies,
        scattering(same_mass, energies).transmission,
        color="#D55E00",
        linestyle="--",
        label="mass of GaAs everywhere",
    )
    axes[1].set(xlabel="energy (meV)", ylabel="transmission", ylim=(1e-7, 3))
    axes[1].set_title("Transmission")
    axes[1].legend(frameon=False, loc="lower right")

    axes[2].semilogy(result.times / 1e3, inside, "o", ms=4, color="#0072B2", label="evolution")
    axes[2].semilogy(
        result.times / 1e3,
        inside[0] * np.exp(-result.times / lifetime),
        color="black",
        linewidth=1,
        label=r"$e^{-\Gamma t/\hbar}$, from the width",
    )
    axes[2].set(xlabel="time (ps)", ylabel="probability in the device")
    axes[2].set_title("Escape of an electron from the well")
    axes[2].legend(frameon=False)
    figure.savefig(IMAGES / "resonant_tunnelling.png", dpi=150)


if __name__ == "__main__":
    main()
