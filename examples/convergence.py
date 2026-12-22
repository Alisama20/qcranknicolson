"""Error of a free packet against the grid, and what each kind of end sends back.

Writes ``convergence.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Hamiltonian, evolve, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def exact(x, t):
    """Free packet that starts at 0 with unit width and momentum 2."""
    spread = 1 + 0.5j * t
    packet = np.exp(-((x - 2 * t) ** 2) / (4 * spread) + 2j * (x - t))
    return packet / ((2 * np.pi) ** 0.25 * np.sqrt(spread))


def main():
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    spacings, errors = [], []
    for points in (351, 701, 1401, 2801, 5601):
        x = np.linspace(-15, 20, points)
        dx = x[1] - x[0]
        steps = round(2 / dx)
        final = evolve(Hamiltonian(x, 0.0), gaussian_packet(x, 0, 1, 2), 2 / steps, steps).final
        spacings.append(dx)
        errors.append(np.sqrt(np.sum(np.abs(final - exact(x, 2)) ** 2) * dx))
    print("measured order:", np.round(np.log2(np.divide(errors[:-1], errors[1:])), 2))
    left.loglog(spacings, errors, "o", color="#0072B2", label="error at t = 2")
    guide = errors[-1] * (np.array(spacings) / spacings[-1]) ** 2
    left.loglog(spacings, guide, color="black", linewidth=1, label="second order")
    left.set(xlabel="dx = dt", ylabel="error")
    left.set_title("Free packet")
    left.legend(frameon=False)

    # The same packet in a short grid and in a line that it never fills.
    x, long_x = np.linspace(-12, 12, 1201), np.linspace(-120, 120, 12001)
    start = np.zeros(long_x.size, dtype=complex)
    start[5400:6601] = gaussian_packet(x, 0, 1, 3)
    options = {"dt": 0.01, "steps": 1500, "save_every": 10}
    reference = evolve(Hamiltonian(long_x, 0.0), start, ends="closed", **options)
    for ends, color, label in (("closed", "#D55E00", "hard walls"), ("open", "#0072B2", "open")):
        result = evolve(Hamiltonian(x, 0.0), start[5400:6601], ends=ends, **options)
        difference = result.states - reference.states[:, 5400:6601]
        error = np.sqrt(np.sum(np.abs(difference) ** 2, axis=1) * 0.02)
        right.semilogy(result.times[1:], error[1:], color=color, label=label)
        print(f"{label}: {error.max():.1e}")
    right.set(xlabel="time", ylabel="difference", ylim=(1e-17, 10))
    right.set_title("Difference with a line ten times longer")
    right.legend(frameon=False, loc="center right")
    figure.savefig(IMAGES / "convergence.png", dpi=150)


if __name__ == "__main__":
    main()
