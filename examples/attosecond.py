"""Attosecond pulses from neon in an infrared pulse of 4 fs.

Writes ``attosecond.png``. It takes some 20 seconds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Atom, Pulse, shine

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def main():
    neon = Atom("neon")
    pulse = Pulse(intensity=4e14, wavelength=800, duration=4)
    shot = shine(neon, pulse, dt=0.05)
    energies, emitted = shot.harmonics()
    # An electron that comes back brings at most 3.17 times its mean energy in the field.
    limit = -neon.energy + 3.17 * pulse.quiver
    low, high = limit - 5, limit + 25
    burst = shot.bursts(low, high)
    above = shot.times[burst > burst.max() / 2]
    print(f"ionization {shot.ionization:.4f}, limit {limit:.1f} eV")
    print(f"burst of {1e3 * (above[-1] - above[0]):.0f} attoseconds")

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    shown = energies < 140
    axes[0].semilogy(energies[shown], emitted[shown] / emitted.max(), color=BLUE, linewidth=1)
    axes[0].axvline(limit, color="black", linewidth=1, linestyle="--")
    label = f"ionization energy + 3.17 $U_p$\n= {limit:.0f} eV"
    axes[0].annotate(label, (limit - 2, 1e-3), ha="right", fontsize=9)
    axes[0].axvspan(low, high, color=ORANGE, alpha=0.15, linewidth=0)
    axes[0].annotate("filter", (high - 2, 1e-16), ha="right", fontsize=9, color="#a33f14")
    axes[0].set(xlabel="photon energy (eV)", ylabel="emitted light (relative)", ylim=(1e-17, 3))
    axes[0].set_title("Light that neon emits")

    for (start, end), color, label in (
        ((40, 70), GREEN, "photons of 40 to 70 eV"),
        ((low, high), ORANGE, f"photons of {low:.0f} to {high:.0f} eV"),
    ):
        light = shot.bursts(start, end)
        axes[1].fill_between(shot.times, light / light.max(), color=color, alpha=0.6, label=label)
    axes[1].plot(
        shot.times, 0.5 + 0.5 * shot.light / np.abs(shot.light).max(), color="black",
        linewidth=1, label="field of the infrared pulse",
    )  # fmt: skip
    axes[1].set(xlabel="time (fs)", ylabel="relative", xlim=(-4, 4), ylim=(0, 1.45))
    axes[1].set_title("The same light in time")
    axes[1].legend(loc="upper right", fontsize=9, frameon=False)
    figure.savefig(IMAGES / "attosecond.png", dpi=150)


if __name__ == "__main__":
    main()
