# qcranknicolson

[![CI](https://github.com/Alisama20/qcranknicolson/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/qcranknicolson/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qcranknicolson)](https://pypi.org/project/qcranknicolson/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="380" alt="A packet hits a barrier and its two parts leave the grid" src="docs/images/tunnelling.gif">

A small Python library for quantum scattering and tunnelling in one dimension. It solves the Schrödinger equation with the Crank-Nicolson method.

- **Open ends.** Waves leave the grid without reflection, and there is no absorbing layer to tune.
- **Mass that depends on position**, for semiconductor heterostructures.
- **Transmission and reflection** of any potential, directly from the energy.
- **Repeated measurements** of the position, and the quantum Zeno effect.

It only needs NumPy and SciPy. The tests compare every solver with results known in closed form.

<br clear="right">

## Installation

```bash
pip install qcranknicolson
```

## Quick start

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

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Tunnelling** ([`tunnelling.py`](examples/tunnelling.py)). The transmission of a packet agrees with the exact result to 2e-5.

![Packet before, during and after the barrier, and transmission against barrier height](docs/images/tunnelling.png)

**Resonant tunnelling diode** ([`resonant_tunnelling.py`](examples/resonant_tunnelling.py)). An electron crosses two AlGaAs barriers when its energy matches the level between them. The mass of each material moves the resonance by 5 meV. The lifetime of the level is 872 fs from the evolution and 875 fs from the width of the resonance.

![Band edge, transmission against energy, and escape of an electron from the well](docs/images/resonant_tunnelling.png)

**Repeated measurements** ([`measurements.py`](examples/measurements.py)). A free particle flies towards a detector. The more often the detector looks, the less likely it is to find it.

![Probability of the first detection against time, and total probability against the interval](docs/images/measurements.png)

**Error** ([`convergence.py`](examples/convergence.py)). It is of second order in the grid and the time step. Open ends add only rounding error.

![Error of a free packet, and difference with a longer line for open and closed ends](docs/images/convergence.png)

## Validation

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

These are the tolerances of the test suite, which runs on Linux, macOS and Windows.

## How it works

Each step solves a tridiagonal system:

```math
\left(1 + \frac{i\,dt}{2\hbar}H\right)\psi(t + dt) = \left(1 - \frac{i\,dt}{2\hbar}H\right)\psi(t)
```

This conserves the probability for any `dt`. At an open end, the last point also needs the wave outside. The equations outside have an exact solution in terms of the history of that point, so the condition is a convolution in time with no parameters.

[`docs/method.md`](docs/method.md) has the derivation, and how to choose the grid and the time step.

## Limitations

- One particle in one dimension. For two and three dimensions, or condensates, see [qfsplitstep](https://github.com/Alisama20/qfsplitstep).
- With open ends, the potential is constant beyond the grid and the state must start inside it.
- Each step reads the history of the ends, so the time grows with the square of the number of steps. With 2,000 points, 10,000 steps take under a second and 20,000 take a few.

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Physics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
