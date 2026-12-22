"""Transmission of a packet through a rectangular barrier, against the exact result.

Writes ``tunnelling.png`` and ``tunnelling.gif``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from qcranknicolson import Hamiltonian, Layers, evolve, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"
MOMENTUM, ENERGY = 3.0, 4.5


def exact_transmission(k, height):
    """Transmission of a plane wave through a barrier between 0 and 1."""
    energy = k**2 / 2
    inside = np.sqrt(2 * (energy - height) + 0j)
    # sinc is sin(pi x) / (pi x), finite when the energy equals the height.
    wave = np.sinc(inside / np.pi) ** 2
    return 1 / (1 + height**2 * wave.real / (2 * energy))


def draw_transmission():
    x = np.linspace(-60, 10, 7001)
    psi = gaussian_packet(x, center=-30, width=5.0, momentum=MOMENTUM)
    k = np.linspace(2, 4, 4001)
    weights = np.exp(-2 * (5.0 * (k - MOMENTUM)) ** 2)
    weights /= weights.sum()

    heights = ENERGY * np.linspace(0.1, 2, 20)
    measured = []
    for height in heights:
        barrier = Layers([0, 1], [0, height, 0])
        measured.append(evolve(Hamiltonian(x, barrier), psi, dt=0.02, steps=2500).right[-1])
    exact = [np.sum(weights * exact_transmission(k, height)) for height in heights]
    difference = np.abs(np.subtract(measured, exact)).max()
    print(f"largest difference with the exact transmission: {difference:.1e}")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    result = evolve(
        Hamiltonian(x, Layers([0, 1], [0, ENERGY, 0])), psi, dt=0.02, steps=1000, save_every=500
    )
    for density, time, color in zip(
        result.density, result.times, ("#999999", "#0072B2", "#D55E00"), strict=True
    ):
        left.plot(x, density, color=color, label=f"t = {time:.0f}")
    left.axvspan(0, 1, color="black", alpha=0.15, linewidth=0)
    left.set(xlim=(-60, 10), xlabel="x", ylabel=r"$|\psi|^2$")
    left.set_title("Barrier as high as the mean energy")
    left.legend(frameon=False)

    fine = ENERGY * np.linspace(0.02, 2.05, 300)
    curve = [np.sum(weights * exact_transmission(k, height)) for height in fine]
    right.plot(fine / ENERGY, curve, color="black", linewidth=1, label="exact")
    right.plot(heights / ENERGY, measured, "o", color="#D55E00", label="qcranknicolson")
    right.set(xlabel="barrier height / mean energy", ylabel="transmission", ylim=(0, 1.05))
    right.set_title("Transmission of the packet")
    right.legend(frameon=False)
    figure.savefig(IMAGES / "tunnelling.png", dpi=150)


def draw_animation():
    x = np.linspace(-12, 12, 1201)
    psi = gaussian_packet(x, center=-6, width=1.0, momentum=MOMENTUM)
    result = evolve(
        Hamiltonian(x, Layers([0, 1], [0, ENERGY, 0])), psi, dt=0.01, steps=804, save_every=12
    )
    figure, axis = plt.subplots(figsize=(5, 3), layout="constrained")
    axis.axvspan(0, 1, color="black", alpha=0.15, linewidth=0)
    (line,) = axis.plot(x, result.density[0], color="#0072B2")
    texts = [
        axis.text(0.02, 0.92, "", transform=axis.transAxes),
        axis.text(0.98, 0.92, "", transform=axis.transAxes, ha="right"),
    ]
    axis.set(xlim=(-12, 12), ylim=(0, 0.85), xlabel="x", ylabel=r"$|\psi|^2$")

    def update(index):
        line.set_ydata(result.density[index])
        texts[0].set_text(f"out: {result.left[index]:.2f}")
        texts[1].set_text(f"out: {result.right[index]:.2f}")
        return (line, *texts)

    animation = FuncAnimation(figure, update, frames=result.times.size)
    animation.save(IMAGES / "tunnelling.gif", writer=PillowWriter(fps=15), dpi=80)


if __name__ == "__main__":
    draw_transmission()
    draw_animation()
