# qcranknicolson

[![CI](https://github.com/Alisama20/qcranknicolson/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/qcranknicolson/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qcranknicolson)](https://pypi.org/project/qcranknicolson/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Quantum mechanics in time, with the Crank-Nicolson method:

- **Atoms in laser pulses, in three dimensions.** Ionization, harmonics, attosecond pulses, and the energies of the electrons. Hydrogen, helium, neon, argon and xenon, or your own potential.
- **Scattering and tunnelling in one dimension.** Waves leave the grid without reflection, and the mass can change with the position, as in semiconductor heterostructures.
- **Repeated measurements** of the position, and the quantum Zeno effect.

![Light that neon emits in an infrared pulse, and the same light in time](docs/images/attosecond.png)

*Neon in an infrared pulse of 4 fs. Left: it emits light with up to 60 times the energy of the photons of the laser, and then the spectrum falls where the theory says. Right: with a filter for the last part (orange), the light is one pulse of 275 attoseconds. The Nobel Prize in Physics of 2023 was for making pulses like this one.*

## Installation

```bash
pip install qcranknicolson
```

## Atoms in a laser

Intensity in W/cm², wavelength in nm and time in fs:

```python
from qcranknicolson import Atom, Pulse, shine

pulse = Pulse(intensity=2e14, wavelength=800, duration=5.5)
shot = shine(Atom("argon"), pulse)  # some 10 seconds

shot.ionization  # probability that the electron leaves: 0.050
energies, light = shot.harmonics()  # spectrum of the light that the atom emits
shot.bursts(40, 60)  # the same light in time, only photons from 40 to 60 eV
```

Two pulses at the same time, or one after the other:

```python
shine(Atom("helium"), [Pulse(1e12, 30, 1), Pulse(1e13, 800, 10, delay=5)])
```

The energies of the electrons need a box that keeps all of them:

```python
shot = shine(Atom("hydrogen"), Pulse(5e13, 400, 10), radius=900)
shot.electrons([1.3, 4.4, 7.4])  # probability per eV at these energies
```

`Atom` also takes any function of the distance to the nucleus, such as `Atom(lambda r: -2 / r)` for the ion of helium.

### Against measurements

Wallace et al. [1] counted the ions of three gases in pulses of 5.5 fs. They calibrated the intensity with their simulation of hydrogen, and I use it as it is. The only free number for each gas is how many ions the detector counts.

![Ions of hydrogen, argon and xenon against the intensity, measured and calculated](docs/images/measured_yields.png)

| Difference with the measurement | This package | Their simulation |
|---|---|---|
| Hydrogen | 3.9 % | 4.8 % |
| Argon | 4.3 % | 12.4 % |
| Xenon | 4.0 % | 6.0 % |

*Typical difference (root mean square) over the 37 intensities of each gas. Their simulation also solves the Schrödinger equation with one active electron.*

For hydrogen, both calculations agree within 1.5 %. Most points have errors between 0.4 and 2 %, so for argon and xenon a part of the difference is real. One electron is not the whole atom: I start from the orbital that points along the field, and if I count the six electrons of the outer shell as independent, the difference grows to 6.1 % in argon and 13.5 % in xenon.

### Against exact results

![Cross-section of hydrogen for one photon, and ionization rate in a constant field](docs/images/known_results.png)

| Hydrogen | This package | Reference |
|---|---|---|
| Cross-section for one photon of 30 eV (Mb) | 0.7047 | 0.7048, exact formula [2] |
| The same, from 14.5 to 70 eV | within 0.3 % | |
| Rate in a constant field of 0.06 a.u. | 5.152 × 10⁻⁴ | 5.1508 × 10⁻⁴ [3] |
| 0.08 a.u. | 4.541 × 10⁻³ | 4.5397 × 10⁻³ [3] |
| 0.1 a.u. | 1.454 × 10⁻² | 1.45 × 10⁻² [3] |

The scripts are in [`benchmarks/`](benchmarks).

### Energies of the electrons

![Spectrum of the electrons of hydrogen in a pulse of 400 nm](docs/images/electrons.png)

*Hydrogen needs five photons of 400 nm to lose its electron, and it also takes six, seven or eight. Dotted lines: energy of the photons minus the one that the atom keeps, with the field at the peak of the pulse. Most electrons leave with a weaker field and have a little more.* [`electrons.py`](examples/electrons.py)

## Scattering and tunnelling

<img align="right" width="380" alt="A packet hits a barrier and its two parts leave the grid" src="docs/images/tunnelling.gif">

A Gaussian packet hits a barrier as high as its mean energy:

```python
import numpy as np
from qcranknicolson import Hamiltonian, Layers, evolve, gaussian_packet

x = np.linspace(-12, 12, 1201)
barrier = Layers(edges=[0, 1], values=[0, 4.5, 0])
system = Hamiltonian(x, barrier)
psi = gaussian_packet(x, center=-6, width=1.0, momentum=3.0)
result = evolve(system, psi, dt=0.01, steps=2000)

result.right[-1]  # probability that crossed: 0.373
result.left[-1]  # probability that came back: 0.627
```

<br clear="right">

The transmission of plane waves, without evolving in time:

```python
from qcranknicolson import scattering

energies = np.linspace(0.1, 20, 500)
transmission = scattering(system, energies).transmission
```

A detector that looks for the particle beyond the barrier every 0.5 units of time:

```python
from qcranknicolson import first_detection

found = first_detection(system, psi, dt=0.01, detector=1.0, every=50, measurements=40)
found.total  # 0.341
```

The potential can be an array, a function of `x`, a function of `x` and the time, or a stack of `Layers`. Units are natural by default (`hbar = mass = 1`). Pass `mass` and `hbar` to use any others, such as eV, nm and fs.

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Tunnelling** ([`tunnelling.py`](examples/tunnelling.py)). The transmission of a packet agrees with the exact result to 2e-5.

![Packet before, during and after the barrier, and transmission against barrier height](docs/images/tunnelling.png)

**Resonant tunnelling diode** ([`resonant_tunnelling.py`](examples/resonant_tunnelling.py)). An electron crosses two AlGaAs barriers when its energy matches the level between them. The mass of each material moves the resonance by 5 meV. The lifetime of the level is 872 fs from the evolution and 875 fs from the width of the resonance.

![Band edge, transmission against energy, and escape of an electron from the well](docs/images/resonant_tunnelling.png)

**Repeated measurements** ([`measurements.py`](examples/measurements.py)). A free particle flies towards a detector. The more often the detector looks, the less likely it is to find it.

![Probability of the first detection against time, and total probability against the interval](docs/images/measurements.png)

**Error** ([`convergence.py`](examples/convergence.py)). It is of second order in the grid and the time step. Open ends add only rounding error.

![Error of a free packet, and difference with a longer line for open and closed ends](docs/images/convergence.png)

### Validation

| Check | Reference | Agreement |
|---|---|---|
| Free packet | closed form | measured order within 0.05 |
| Oscillator pushed by a periodic force | classical trajectory | measured order within 0.1 |
| Open ends, with a different potential and mass on each side | line ten times longer | 1e-10 |
| Rectangular barrier | closed form | 2e-6, second order |
| Barrier $1/\cosh^2 x$ | closed form | 2e-5 |
| Well $-3/\cosh^2 x$ | no reflection | 1e-8 |
| Step between two materials | closed form | 1e-5 |
| Transmission of a packet | average of its plane waves | 1e-6 |
| Decay of a trapped state | width of the resonance | 1 % |

These are the tolerances of the tests, which run on Linux, macOS and Windows.

## How it works

Each step solves a tridiagonal system:

```math
\left(1 + \frac{i\,dt}{2\hbar}H\right)\psi(t + dt) = \left(1 - \frac{i\,dt}{2\hbar}H\right)\psi(t)
```

This conserves the probability for any `dt`. At an open end, the last point also needs the wave outside. The equations outside have an exact solution in terms of the history of that point, so the condition is a convolution in time with no parameters.

An atom is many equations of this kind, one for each angular momentum, and the light couples each one with the next.

[`docs/method.md`](docs/method.md) has the derivations, and how to choose the grid and the time step.

## Limitations

- In an atom only one electron moves, and the others screen the nucleus. There is no second ionization.
- The light has linear polarisation, and its wavelength is much longer than the atom.
- On a line there is one particle. For packets in two and three dimensions, or condensates, see [qfsplitstep](https://github.com/Alisama20/qfsplitstep).
- With open ends, the potential is constant beyond the grid and the state must start inside it.
- Each step reads the history of the ends, so the time grows with the square of the number of steps. With 2,000 points, 10,000 steps take under a second and 20,000 take a few.

## References

1. W. C. Wallace et al., *Precise and accurate measurements of strong-field photoionization and a transferable laser intensity calibration standard*, [Phys. Rev. Lett. 117, 053001](https://doi.org/10.1103/PhysRevLett.117.053001) (2016), [arXiv:1601.04379](https://arxiv.org/abs/1601.04379).
2. M. Stobbe, *Zur Quantenmechanik photoelektrischer Prozesse*, [Ann. Phys. 399, 661](https://doi.org/10.1002/andp.19303990604) (1930).
3. A. Scrinzi, *Ionization of multielectron atoms by strong static electric fields*, [Phys. Rev. A 61, 041402](https://doi.org/10.1103/PhysRevA.61.041402) (2000), from the table of D. Bauer and P. Koval, *Qprop: A Schrödinger-solver for intense laser-atom interaction*, [Comput. Phys. Commun. 174, 396](https://doi.org/10.1016/j.cpc.2005.11.001) (2006).

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Physics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
