"""Time steps of an atom in a laser, compiled with numba.

The waves are in an array ``z[part, point, pair]``. The parts are the real and
the imaginary part of the waves with an even place, and then those of the waves
with an odd one. All the loops over the pairs are the inner ones, so the
processor works on several waves at once.

A wave with a high angular momentum does not come close to the nucleus:
``top[point]`` is the number of pairs that are not zero at each point.
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True, fastmath={"contract", "nsz"})
def free(z, first, factors, spacing, top, work):
    """One time step of the atom alone, with the method of Crank and Nicolson."""
    points = z.shape[1]
    re, im, yr, yi = z[first], z[first + 1], work[0], work[1]
    ar, ai, br = factors[0], factors[1], factors[2]
    bi, cr, ci = factors[3], factors[4], factors[5]
    for j in range(points):
        low = spacing[j - 1] / 6 if j else 0.0
        high = spacing[j + 1] / 6 if j < points - 1 else 0.0
        centre, b, t = spacing[j] * 10 / 6, max(j - 1, 0), min(j + 1, points - 1)
        for p in range(top[j]):
            sr = low * re[b, p] + centre * re[j, p] + high * re[t, p]
            si = low * im[b, p] + centre * im[j, p] + high * im[t, p]
            ur, ui = yr[b, p], yi[b, p]
            yr[j, p] = ar[j, p] * sr - ai[j, p] * si - br[j, p] * ur + bi[j, p] * ui
            yi[j, p] = ar[j, p] * si + ai[j, p] * sr - br[j, p] * ui - bi[j, p] * ur
    for j in range(points - 1, -1, -1):
        t = min(j + 1, points - 1)
        for p in range(top[j]):
            ur, ui = yr[t, p], yi[t, p]
            yr[j, p] += -cr[j, p] * ur + ci[j, p] * ui
            yi[j, p] += -cr[j, p] * ui - ci[j, p] * ur
            re[j, p], im[j, p] = yr[j, p] - re[j, p], yi[j, p] - im[j, p]


@numba.njit(cache=True, fastmath={"contract", "nsz"})
def lift(z, odd, angle, links, r, top):
    """Electric field on the pairs of waves that start at ``odd``."""
    lr, li, hr, hi = (z[2], z[3], z[0], z[1]) if odd else (z[0], z[1], z[2], z[3])
    for j in range(z.shape[1]):
        for p in range(top[j] - odd):
            # Tangent of half of the angle. The next term is smaller than the error of the step.
            x = angle * links[2 * p + odd] * r[j] / 2
            x *= 1 + x**2 / 3
            scale = 1 / (1 + x**2)
            cosine, sine = (1 - x**2) * scale, 2 * x * scale
            ur, ui, vr, vi = lr[j, p], li[j, p], hr[j, p + odd], hi[j, p + odd]
            lr[j, p], li[j, p] = cosine * ur + sine * vi, cosine * ui - sine * vr
            hr[j, p + odd], hi[j, p + odd] = cosine * vr + sine * ui, cosine * vi - sine * ur


@numba.njit(cache=True, fastmath={"contract", "nsz", "reassoc"})
def total(z, start, top):
    """Probability in the points from ``start``."""
    found = 0.0
    for k in range(4):
        for j in range(start, z.shape[1]):
            for p in range(top[j]):
                found += z[k, j, p] ** 2
    return found


@numba.njit(cache=True)
def edge(z, top):
    """Probability in the last pair of each point, where there are more waves, and in the others."""
    below, last = 0.0, 0.0
    for j in range(z.shape[1]):
        here = 0.0
        for k in range(4):
            here += z[k, j, top[j] - 1] ** 2
        if top[j] == z.shape[2]:
            last += here
        else:
            below += here
    return below, last


@numba.njit(cache=True, fastmath={"contract", "nsz", "reassoc"})
def pull(z, links, slope, top):
    """Mean slope of the potential along the field."""
    found = 0.0
    for j in range(z.shape[1]):
        here = 0.0
        for p in range(top[j]):
            here += links[2 * p] * (z[0, j, p] * z[2, j, p] + z[1, j, p] * z[3, j, p])
        for p in range(top[j] - 1):
            here += links[2 * p + 1] * (z[2, j, p] * z[0, j, p + 1] + z[3, j, p] * z[1, j, p + 1])
        found += slope[j] * here
    return 2 * found


@numba.njit(cache=True)
def advance(z, done, field, dt, factors, links, r, spacing, slope, top, far, tail, out):
    """Time steps until the light ends or the electron reaches the last waves or points.

    Returns the number of steps that are done. ``out`` gets the slope of the
    potential and the probability in the box after each one.
    """
    work = np.zeros((2, z.shape[1], z.shape[2]))
    for k in range(done, field.size):
        angle = field[k] * dt / 2
        lift(z, 0, angle, links, r, top)
        lift(z, 1, angle, links, r, top)
        free(z, 0, factors[0], spacing, top, work)
        free(z, 2, factors[1], spacing, top, work)
        lift(z, 1, angle, links, r, top)
        lift(z, 0, angle, links, r, top)
        out[0, k + 1] = pull(z, links, slope, top)
        out[1, k + 1] = total(z, 0, top)
        if max(edge(z, top)) > tail or total(z, z.shape[1] - 20, top) > far:
            return k + 1
    return field.size
