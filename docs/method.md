# Method

## Equation

The library solves the Schrödinger equation of one particle on a line,

```math
i\hbar\,\frac{\partial\psi}{\partial t} = H\psi, \qquad
H = -\frac{\hbar^2}{2}\,\frac{\partial}{\partial x}\,\frac{1}{m(x)}\,\frac{\partial}{\partial x} + V(x, t).
```

With the mass between the two derivatives, $`\psi`$ and $`\psi'/m`$ are continuous where the material changes, so the current is conserved [1].

## Grid

On points separated by $`\Delta x`$, the Hamiltonian is a tridiagonal matrix:

```math
(H\psi)_j = -t_{j-1/2}\,\psi_{j-1} + \left(t_{j-1/2} + t_{j+1/2} + V_j\right)\psi_j - t_{j+1/2}\,\psi_{j+1},
\qquad t_{j+1/2} = \frac{\hbar^2}{2\,m_{j+1/2}\,\Delta x^2}.
```

$`m_{j+1/2}`$ is the average mass between the two points. For a `Layers`, $`V_j`$ is the average of the potential in the cell around the point. The edges of a barrier can then fall anywhere and the error is still of second order.

On the grid, a free wave of wavenumber $`k`$ has the energy

```math
E = 2t\,(1 - \cos k\Delta x) = \frac{\hbar^2k^2}{2m}\left(1 - \frac{k^2\Delta x^2}{12} + \dots\right).
```

With 20 points per wavelength this error is 0.8 %. With 4 points it is 19 %.

## Time step

The Crank-Nicolson method [2] takes the average of the two ends of the step:

```math
\psi^{n+1} = \left(1 + \frac{i\,\Delta t}{2\hbar}H\right)^{-1}\left(1 - \frac{i\,\Delta t}{2\hbar}H\right)\psi^n.
```

This is the Cayley form of the exponential. It is unitary, so the probability is conserved for any $`\Delta t`$. The library solves for $`\chi = \psi^{n+1} + \psi^n`$, which needs one tridiagonal system per step:

```math
\left(1 + \frac{i\,\Delta t}{2\hbar}H\right)\chi = 2\psi^n, \qquad \psi^{n+1} = \chi - \psi^n.
```

LAPACK factorises the matrix once and reuses it, unless the potential depends on time. In that case $`V`$ is taken in the middle of the step.

The phase of a wave of energy $`E`$ is wrong by $`(E\Delta t/\hbar)^3/12`$ per step. Keep $`E\Delta t/\hbar`$ below 0.1 or so, with $`E`$ the largest energy that matters.

## Open ends

Outside the grid the potential is constant and there is no particle at the start. The equations outside can then be solved exactly, and what remains is a condition on the last point [3, 4].

Let $`w`$ be the shift of one time step. The sum $`\hat\psi_j(w) = \sum_n \psi_j^n\,w^n`$ turns the equations outside into a recurrence in $`j`$. Its solution that decays is $`\hat\psi_{j+1} = \nu(w)\,\hat\psi_j`$, with

```math
\nu + \frac{1}{\nu} = 2 + \frac{V}{t} - \frac{2i\hbar}{t\,\Delta t}\,\frac{1 - w}{1 + w}.
```

Multiplied by $`1 + w`$, the solution is a polynomial minus the square root of a polynomial of degree 2:

```math
(1 + w)\,\nu(w) = p + \bar p\,w - \sqrt{Q(w)}, \qquad Q(w) = (p + \bar p\,w)^2 - (1 + w)^2, \qquad
p = 1 + \frac{V}{2t} - \frac{i\hbar}{t\,\Delta t}.
```

The coefficients $`b_k`$ of its power series follow from a recurrence of three terms, because $`S = \sqrt Q`$ satisfies $`2QS' = Q'S`$. In time, the product with this series is a convolution:

```math
\psi^{n+1}_{J+1} + \psi^n_{J+1} = \sum_{k=0}^{n+1} b_k\,\psi^{n+1-k}_J.
```

The left side is just what the last row of the system needs. The factor $`1 + w`$ matters: with it, $`b_k`$ decays as $`k^{-3/2}`$, and without it the coefficients oscillate and do not decay.

Nothing is approximated here beyond the grid itself. The result is that of an infinite line with the same $`\Delta x`$ and $`\Delta t`$, up to rounding. The price is that each step reads the whole history of the two end points, so the time grows with the square of the number of steps. Up to some $`10^4`$ steps, this costs less than the tridiagonal system.

The probability that crosses an end in one step comes from the same numbers,

```math
\Delta P = \frac{\Delta t\,\Delta x}{2\hbar}\,t\;\mathrm{Im}\left(\bar\chi_J\,\chi_{J+1}\right),
```

and what is inside plus what has left adds up to the initial probability.

The state must start inside the grid. Whatever part of a packet lies beyond the ends is lost.

## Plane waves

`scattering` solves $`H\psi = E\psi`$ on the same grid. It starts from the transmitted wave on the right and goes to the left with

```math
t_{j-1/2}\,\psi_{j-1} = \left(t_{j-1/2} + t_{j+1/2} + V_j - E\right)\psi_j - t_{j+1/2}\,\psi_{j+1}.
```

Inside a barrier the solution grows in this direction, so the recurrence is stable. The state is rescaled when it becomes large, and transmissions of $`10^{-300}`$ are not a problem. On the left, the solution is split into the incident and the reflected wave.

Both calculations use the same matrix. The transmission of a packet is therefore the average of the transmission of its waves, whatever the grid. The tests use this.

## Measurements

A detector covers everything to the right of a point and looks for the particle every $`\tau`$. The probability that it finds the particle is the integral of $`|\psi|^2`$ in that region and beyond the right end. If it finds nothing, that part of the state becomes zero and the evolution goes on. `first_detection` keeps the state without normalising it, so each probability already includes that the particle was not found before.

When $`\tau`$ is much shorter than $`\hbar/E`$, the detector reflects the particle [5]. This is the quantum Zeno effect.

## References

1. D. J. BenDaniel and C. B. Duke, *Space-charge effects on electron tunneling*, Phys. Rev. 152, 683 (1966).
2. A. Goldberg, H. M. Schey and J. L. Schwartz, *Computer-generated motion pictures of one-dimensional quantum-mechanical transmission and reflection phenomena*, Am. J. Phys. 35, 177 (1967).
3. A. Arnold, *Numerically absorbing boundary conditions for quantum evolution equations*, VLSI Design 6, 313 (1998).
4. M. Ehrhardt and A. Arnold, *Discrete transparent boundary conditions for the Schrödinger equation*, Riv. Mat. Univ. Parma (6) 4*, 57 (2001).
5. G. R. Allcock, *The time of arrival in quantum mechanics III. The measurement ensemble*, Ann. Phys. 53, 311 (1969).
