"""A detector that looks for a particle too often does not find it.

Writes ``measurements.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qcranknicolson import Hamiltonian, first_detection, gaussian_packet

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def detect(interval):
    """Send a free packet to a detector at x = 0 that looks every ``interval``.

    The mean energy of the packet is 1, so the time is in units of hbar / energy.
    """
    momentum = np.sqrt(2)
    x = np.linspace(-17, 3, 1401)
    psi = gaussian_packet(x, center=-8, width=1.4, momentum=momentum)
    every = round(interval / 0.005)
    return first_detection(
        Hamiltonian(x, 0.0),
        psi,
        dt=interval / every,
        detector=0.0,
        every=every,
        measurements=round(20 / interval),
    )


def main():
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for interval, color in ((2.0, "#999999"), (0.5, "#0072B2"), (0.1, "#D55E00")):
        result = detect(interval)
        times = np.concatenate([[0], result.times])
        left.stairs(result.probabilities / interval, times, color=color, label=f"every {interval}")
    left.set(xlim=(0, 14), xlabel="time", ylabel="probability per unit of time")
    left.set_title("First detection of the particle")
    left.legend(frameon=False)

    intervals = 20 / np.array([4, 6, 10, 16, 25, 40, 64, 100, 160, 200])
    totals = [detect(interval).total for interval in intervals]
    right.semilogx(intervals, totals, "o-", color="#0072B2")
    right.set(xlabel=r"time between measurements ($\hbar$ / energy)", ylim=(0, 1.05))
    right.set(ylabel="probability")
    right.set_title("Probability that the detector ever finds it")
    print("detected:", np.round(totals, 3))
    figure.savefig(IMAGES / "measurements.png", dpi=150)


if __name__ == "__main__":
    main()
