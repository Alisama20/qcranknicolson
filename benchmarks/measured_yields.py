"""Ions of hydrogen, argon and xenon in pulses of 5.5 fs, against measurements.

W. C. Wallace et al., Phys. Rev. Lett. 117, 053001 (2016), https://arxiv.org/abs/1601.04379. Pulses
of 800 nm go through a thin beam of atoms, and a detector counts the ions. The points and their
errors come from the vector figures of the preprint, in ``data/wallace_2016.csv``. The same reading
gives their table of krypton, which they also printed, within 0.3 %.

Theory and measurement share one free number for each gas: how many ions the detector counts.

It takes some 7 minutes with 8 cores, and saves each pulse in ``measured_yields.json``.
"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from qcranknicolson import Atom, Pulse, shine

HERE = Path(__file__).parent
RESULTS = Path(__file__).with_suffix(".json")
IMAGES = HERE.parent / "docs" / "images"
COLORS = {"hydrogen": "#2a78d6", "argon": "#eb6834", "xenon": "#1baf7a"}
INTENSITIES = {
    "hydrogen": np.geomspace(0.3, 6, 20),
    "argon": np.geomspace(0.6, 6, 16),
    "xenon": np.geomspace(0.3, 6, 18),
}
PHASES = (0.0, 90.0)  # the laser does not control it, and the ionization repeats every 180


def ionize(name, projection, intensity, phase):
    """Ionization by one pulse. The intensity is in 1e14 W/cm2 and the phase in degrees."""
    pulse = Pulse(intensity * 1e14, 800, 5.5, phase=np.radians(phase))
    return shine(Atom(name, projection=projection), pulse).ionization


def compute():
    """Ionization of all the pulses, with the ones that are already saved."""
    done = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    jobs = {}
    for name, values in INTENSITIES.items():
        for projection in (0,) if name == "hydrogen" else (0, 1):
            for intensity in np.round(values, 4).tolist():
                for phase in PHASES:
                    jobs[f"{name} {projection} {intensity} {phase}"] = (
                        name, projection, intensity, phase,
                    )  # fmt: skip
    with ProcessPoolExecutor(8) as pool:
        waiting = {pool.submit(ionize, *job): key for key, job in jobs.items() if key not in done}
        for future in as_completed(waiting):
            done[waiting[future]] = future.result()
            RESULTS.write_text(json.dumps(dict(sorted(done.items())), indent=0))
    return {
        (name, projection): np.array(
            [
                np.mean([done[f"{name} {projection} {value} {phase}"] for phase in PHASES])
                for value in np.round(INTENSITIES[name], 4).tolist()
            ]
        )
        for name, projection in {job[:2] for job in jobs.values()}
    }


def focus(name, probability):
    """Yield of a laser beam with a Gaussian profile, which has all the intensities below its peak.

    In a thin beam of atoms, the area with an intensity between I and I + dI goes as dI / I.
    """
    places, logs = np.log(INTENSITIES[name]), np.log(probability)
    curve = CubicSpline(places, logs)
    fine = np.linspace(places[0] - 2, places[-1], 4001)
    straight = logs[0] + curve(places[0], 1) * (fine - places[0])
    values = np.exp(np.where(fine < places[0], straight, curve(np.maximum(fine, places[0]))))
    total = np.append(0, np.cumsum((values[1:] + values[:-1]) / 2) * (fine[1] - fine[0]))
    return lambda intensity: np.interp(np.log(intensity), fine, total)


def compare(theory, intensity, measured, error):
    """Fit the number of ions, and return it with the ratio of theory and measurement."""
    fit = least_squares(
        lambda scale: (np.exp(scale[0]) * theory(intensity) - measured) / error,
        [np.log(np.median(measured / theory(intensity)))],
    )
    return np.exp(fit.x[0]), np.exp(fit.x[0]) * theory(intensity) / measured


def main():
    data = np.genfromtxt(HERE / "data" / "wallace_2016.csv", delimiter=",", names=True)
    found = compute()
    intensity = data["intensity"]
    figure, axes = plt.subplots(
        2, 3, figsize=(12, 5.6), layout="constrained", sharex=True, height_ratios=(2, 1)
    )
    fine = np.geomspace(1.2, 5, 200)
    for column, (name, color) in enumerate(COLORS.items()):
        theory = focus(name, found[name, 0])
        measured, error = data[name], data[f"{name}_error"]
        scale, ratio = compare(theory, intensity, measured, error)
        theirs = data[f"{name}_theory"]
        their_ratio = theirs / measured
        their_ratio = their_ratio / np.average(their_ratio, weights=(measured / error) ** 2)
        _, between = compare(theory, intensity, theirs, 0.01 * theirs)
        line = [f"{name}: {100 * np.std(ratio):.1f} % from the measurement"]
        line.append(f"their simulation {100 * np.std(their_ratio):.1f} %")
        line.append(f"{100 * np.std(between):.1f} % between both")
        if name != "hydrogen":
            # All the electrons of the shell: two along the field, and four across.
            stay = (1 - found[name, 0]) ** 2 * (1 - found[name, 1]) ** 4
            _, shell = compare(focus(name, 1 - stay), intensity, measured, error)
            line.append(f"with the six electrons {100 * np.std(shell):.1f} %")
        print(", ".join(line))

        top, bottom = axes[:, column]
        top.errorbar(intensity, measured / scale, error / scale, fmt="o", color="black",
                     markersize=3.5, linewidth=1, label="measured")  # fmt: skip
        top.loglog(fine, theory(fine), color=color, linewidth=1.8, label="this package")
        top.set_title(name)
        top.legend(frameon=False)
        bottom.axhline(0, color="black", linewidth=0.8)
        bottom.plot(intensity, 100 * (their_ratio - 1), color="#8a8a8a", linewidth=1.2,
                    label="their simulation")  # fmt: skip
        bottom.errorbar(intensity, 100 * (ratio - 1), 100 * error / measured, fmt="o", color=color,
                        markersize=3.5, linewidth=1, label="this package")  # fmt: skip
        bottom.set(ylim=(-38, 38), xlabel="peak intensity (10¹⁴ W/cm²)")
        bottom.set_xticks([1.5, 2, 3, 4, 5])
        bottom.xaxis.set_major_formatter(ScalarFormatter())
        bottom.xaxis.minorticks_off()
    axes[0, 0].set_ylabel("ionization, mean in the focus")
    axes[1, 0].set_ylabel("difference with\nthe measurement (%)")
    axes[1, 2].legend(frameon=False, ncols=2, fontsize=9, loc="lower left")
    figure.savefig(IMAGES / "measured_yields.png", dpi=150)


if __name__ == "__main__":
    main()
