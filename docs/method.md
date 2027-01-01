# Method

The first part is about one particle on a line, and the second one about [atoms in a laser pulse](#atoms-in-a-laser-pulse).

## Equation

On a line, the library solves the Schrödinger equation of one particle,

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

## Atoms in a laser pulse

This part uses atomic units: $`\hbar = m = e = 1`$.

### Waves

One electron moves in the potential $`V(r)`$ of the nucleus and the other electrons, and in the electric field $`E(t)`$ of the light along $`z`$. The wavelength is much longer than the atom, so the field is the same everywhere:

```math
i\,\frac{\partial\psi}{\partial t} = \left(-\frac{1}{2}\nabla^2 + V(r) + E(t)\,z\right)\psi, \qquad
\psi = \sum_l \frac{u_l(r, t)}{r}\,Y_{lm}(\theta, \varphi).
```

Each $`u_l`$ obeys an equation in one dimension, and the light couples it with $`u_{l \pm 1}`$:

```math
i\,\frac{\partial u_l}{\partial t} = \left(-\frac{1}{2}\frac{\partial^2}{\partial r^2} + \frac{l(l+1)}{2r^2} + V(r)\right)u_l
+ r\,E(t)\left(c_l\,u_{l+1} + c_{l-1}\,u_{l-1}\right), \qquad
c_l = \sqrt{\frac{(l+1)^2 - m^2}{(2l+1)(2l+3)}}.
```

$`m`$ never changes, because the light has linear polarisation.

### Time step

Each step has three parts: half of the light, the atom, and the other half of the light [6]. The error is of second order.

- **The atom** takes one step of Crank and Nicolson for each $`l`$.
- **The light** couples $`l`$ with $`l+1`$. First all the pairs that start at an even $`l`$, and then the ones that start at an odd one. Each pair turns by the angle $`r\,E\,c_l\,\Delta t / 2`$, which has a closed form.

All the parts are unitary, so the probability only changes at the edge of the box.

The phase of a wave of energy $`E`$ is wrong by $`(E\Delta t)^3/12`$ per step, as on the line. With the default step of 0.1, the ionization in a pulse of 400 nm has an error of 0.3 %. For photons or electrons of more than 50 eV use 0.05 or less.

### Grid

The wave changes fast close to the nucleus and slowly far from it, so the spacing grows from 0.1 to 0.25 Bohr radii. With $`r(j)`$ for the point $`j`$, $`J = dr/dj`$ and $`\varphi = \sqrt{J}\,u`$, the equation has the same shape in $`j`$, and a small potential that comes from the change of spacing:

```math
-\frac{1}{2}\frac{\partial^2 u}{\partial r^2} \;\longrightarrow\;
-\frac{1}{2}\,\frac{1}{J}\frac{\partial^2}{\partial j^2}\frac{1}{J}\,\varphi + \frac{3J'^2 - 2JJ''}{8J^4}\,\varphi.
```

The second derivative is the one of Numerov, of fourth order: $`M^{-1}D`$, with $`1, -2, 1`$ in each row of $`D`$ and $`1/12, 10/12, 1/12`$ in each row of $`M`$. After a product with $`M`$ the system is still tridiagonal.

The potential $`-Z/r`$ is infinite at the nucleus, and there this grid alone gives the first level of hydrogen with an error of 0.6 %. That looks small, but the ionization in a pulse of 400 nm is then wrong by 11 %. So I change the potential at the first point by $`x`$, to have exactly the right energy $`E`$:

```math
x = -\frac{1}{\left[(H - E)^{-1}\right]_{11}}.
```

$`E`$ comes from one calculation with much closer points. With this change for $`l`$ = 0, 1 and 2, one grid is enough for hydrogen and for xenon: the ionization of the three atoms that I tried is the same, within 0.03 %, as with a first spacing of 0.01 or 0.02.

### Size

The box starts small, and it grows when the electron reaches its edge. So does the number of waves. An electron at $`r`$ with the momentum $`p`$ cannot have $`l`$ larger than $`rp`$, so close to the nucleus only the first waves are computed.

In the last 65 Bohr radii an imaginary potential absorbs the electron, with the shape that does not transmit anything [7]. It reflects 1 % of the electrons of 0.1 eV, and less than one in a thousand of those with more than 0.2 eV.

### Results

- **Ionization:** one minus the probability of all the bound states of up to 135 Bohr radii. In hydrogen this is the level 8.
- **Light:** the electron emits as its mean acceleration, $`\langle -\partial V/\partial z \rangle - E`$. Its spectrum has the harmonics of the laser. They end close to $`I_p + 3.17\,U_p`$, with the ionization energy $`I_p`$ and the mean energy $`U_p`$ of a free electron in the field: this is the largest energy that an electron brings when it comes back to the atom [8].
- **Electrons:** the probability of each energy comes from a window operator on the final state [9],

```math
P(E) = \left\langle\psi\,\middle|\,\frac{\gamma^4}{(H - E)^4 + \gamma^4}\,\middle|\,\psi\right\rangle.
```

### Atoms with more electrons

Only the outer electron moves. The others screen the nucleus, with the potential of Tong and Lin for helium, neon, argon and xenon [10]:

```math
V(r) = -\frac{1 + a_1 e^{-a_2 r} + a_3\,r\,e^{-a_4 r} + a_5 e^{-a_6 r}}{r}.
```

By default it starts in the outer shell with $`m = 0`$, which points along the field and is the first one to leave.

This leaves out everything that two electrons do together, such as the second ionization and the resonances where both are excited.

## References

1. D. J. BenDaniel and C. B. Duke, *Space-charge effects on electron tunneling*, Phys. Rev. 152, 683 (1966).
2. A. Goldberg, H. M. Schey and J. L. Schwartz, *Computer-generated motion pictures of one-dimensional quantum-mechanical transmission and reflection phenomena*, Am. J. Phys. 35, 177 (1967).
3. A. Arnold, *Numerically absorbing boundary conditions for quantum evolution equations*, VLSI Design 6, 313 (1998).
4. M. Ehrhardt and A. Arnold, *Discrete transparent boundary conditions for the Schrödinger equation*, Riv. Mat. Univ. Parma (6) 4*, 57 (2001).
5. G. R. Allcock, *The time of arrival in quantum mechanics III. The measurement ensemble*, Ann. Phys. 53, 311 (1969).
6. M. R. Hermann and J. A. Fleck, *Split-operator spectral method for solving the time-dependent Schrödinger equation in spherical coordinates*, Phys. Rev. A 38, 6000 (1988).
7. D. E. Manolopoulos, *Derivation and reflection properties of a transmission-free absorbing potential*, J. Chem. Phys. 117, 9552 (2002).
8. P. B. Corkum, *Plasma perspective on strong field multiphoton ionization*, Phys. Rev. Lett. 71, 1994 (1993).
9. K. J. Schafer and K. C. Kulander, *Energy analysis of time-dependent wave functions: Application to above-threshold ionization*, Phys. Rev. A 42, 5794 (1990).
10. X. M. Tong and C. D. Lin, *Empirical formula for static field ionization rates of atoms and molecules by lasers in the barrier-suppression regime*, J. Phys. B 38, 2593 (2005).
