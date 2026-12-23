#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Finite checks for the viscosity estimates in Theorem 3 (R16).

Run with Python 3.10 or newer: python3 visc_check.py
Only the standard library is used. The unit-grid maxima are computed exactly
from cell averages. The phase tests use complex floating-point arithmetic
and are diagnostics on a finite sample, not proofs of asymptotic estimates.
"""

import cmath
from fractions import Fraction as Q
from math import comb, pi, prod, sin, sqrt


RHO = Q(1, 2)
TOL = 1e-11


def check(condition, detail):
    """Keep checks active even when Python is run with -O."""
    if not condition:
        raise AssertionError(detail)


def advance(profile, scale):
    """One half-Courant Euler step on unit cells, doubling the denominator."""
    # Values outside the recorded cells are zero on the left and one on
    # the right. Each step extends the possible defect by one cell.
    return [a + b for a, b in zip([0] + profile, profile + [scale])]


def branch_maximum(left, right, n, a, b):
    """Integrate the front defect and maximize it over offsets in [a,b]."""
    def value(y):
        s = y + n * RHO
        total = Q(0)
        for i, (u, v) in enumerate(zip(left, right)):
            average = ((1 - y) * u + y * v) / (1 << n)
            length = min(1, max(0, s - i))  # on the left of the true front
            total += length * average + (1 - length) * (1 - average)
        return total

    # No edge lies strictly between a+n/2 and b+n/2. Both the cell
    # averages and the lengths are affine, so three samples determine F.
    midpoint = (a + b) / 2
    lo, mid, hi = map(value, (a, midpoint, b))
    check(lo == hi and mid > lo, ("branch symmetry or curvature", n, a, b))
    return midpoint, mid


def exact_checks():
    print("Exact Euler checks on unit cells, nu = 1/2")
    # Initial profiles for fronts at the two edges of the first cell.
    left, right = [1], [0]
    indices = set(range(1, 65)) | {128, 256, 512}
    samples = {}
    for n in range(1, 2 * max(indices) + 1):
        left = advance(left, 1 << (n - 1))
        right = advance(right, 1 << (n - 1))
        if n == 1:
            for a in (Q(0), RHO):
                y, error = branch_maximum(left, right, n, a, a + RHO)
                check((y, error) == (a + Q(1, 4), Q(9, 16)), ("one step", a))
            print("  n = 1: maximum 9/16 at offsets 1/4 and 3/4")
        j = n // 2
        if n % 2 == 0 and j in indices:
            y, error = branch_maximum(left, right, n, Q(0), Q(1))
            expected = (j + RHO) * comb(2 * j, j) / 4**j
            check((y, error) == (RHO, expected), ("central binomial", j))
            samples[j] = error
    check(samples.keys() == indices, "missing even-step check")
    print("  n = 2j: maximum (j + 1/2) binom(2j,j) / 4^j at offset 1/2")
    print(f"  j = 1..64, 128, 256, 512 ({len(samples)} exact comparisons)")
    print("Numerical illustration of the 3/8 coefficient")
    print("    j    sqrt(pi*j) E(1) - j")
    for j in (4, 16, 64, 256, 512):
        print(f"  {j:3}    {sqrt(pi * j) * float(samples[j]) - j:.9f}")


def edge_law(widths, phase, split, steps):
    """Forward Euler law of X-s on the line, without reducing X modulo m."""
    m = len(widths)
    cells = [widths[(phase + i) % m] for i in range(len(steps) + 1)]
    mass = [1 - split, split]
    for nu in steps:
        updated = [Q(0)] * (len(mass) + 1)
        for i, p in enumerate(mass):
            move = p * nu / cells[i]
            updated[i] += p - move
            updated[i + 1] += move
        mass = updated
    x = -split * cells[0] - sum(steps)
    points = [x]
    for w in cells:
        points.append(points[-1] + w)
    check(min(mass) >= 0 and sum(mass) == 1, "invalid edge law")
    check(sum(p * x for p, x in zip(mass, points)) == 0, "incorrect drift")
    return [(float(p), float(x)) for p, x in zip(mass, points)]


def twisted(widths, theta, steps):
    """Apply the Euler generating factors P_nu(A_theta) to the identity."""
    m = len(widths)
    matrix = [[complex(i == j) for j in range(m)] for i in range(m)]
    moves = [float(RHO / w) for w in widths]
    phases = [cmath.exp(1j * theta * float(w)) for w in widths]
    for nu in steps:
        t = float(nu / RHO)
        rows = []
        for i, (p, phase) in enumerate(zip(moves, phases)):
            # For m = 1, holding and advancing contribute to the same entry.
            pairs = zip(matrix[i], matrix[(i + 1) % m])
            rows.append([(1 - t) * x + t * ((1 - p) * x + p * phase * y)
                         for x, y in pairs])
        matrix = rows
    return matrix


def check_contraction(widths, theta):
    """Use the explicit two-path lower bound for the row norm deficit."""
    m = len(widths)
    lap = prod(RHO / w for w in widths)
    p = lap**2
    q = lap * (1 - RHO / max(widths))**m
    delta = float(2 * p * q / (p + q))
    d = sin(m * theta / 2)**2
    power = twisted(widths, theta, (RHO,) * (2 * m))
    norm = max(sum(map(abs, row)) for row in power)
    check(norm <= 1 - delta * d + TOL, ("two laps", widths, theta, norm))
    if d < 1e-25:
        check(abs(norm - 1) <= TOL, ("resonance", widths, theta, norm))


def phase_checks():
    patterns = [(Q(1),), (RHO, Q(3, 2)), (RHO, RHO, Q(2)),
                (RHO, Q(5, 4), Q(3, 4), Q(3, 2))]
    schedules = [(RHO,) * 7, (RHO, Q(1, 10)) * 6,
                 (Q(1, 8), RHO, Q(1, 3), Q(1, 4)) * 3]
    splits = (Q(0), Q(2, 5), Q(1))
    print(f"Complex phase diagnostics, absolute tolerance {TOL:.0e}")
    print("  rho = 1/2. Schedules: (1/2) x 7, (1/2,1/10) x 6,")
    print("  (1/8,1/2,1/3,1/4) x 3. All phases, y/w = 0, 2/5, 1.")
    print("  theta = 2*pi*r/(16*m), r = -32..32, plus +/-1/37")
    print("  Compare H_theta with the edge law on the line.")
    print("  m   widths                  two-lap bounds   characteristic functions")
    total = 0
    bounds = 0
    for widths in patterns:
        m = len(widths)
        check(sum(widths) == m and min(widths) >= RHO, ("pattern", widths))
        angles = [2 * pi * r / (16 * m) for r in range(-32, 33)]
        angles.extend((-1 / 37, 1 / 37))
        for theta in angles:
            check_contraction(widths, theta)
        count = 0
        for steps in schedules:
            check(0 < min(steps) <= max(steps) <= RHO, ("schedule", steps))
            laws = {(i, t): edge_law(widths, i, t, steps)
                    for i in range(m) for t in splits}
            for theta in angles:
                # H_theta applied to the constant vector, then the initial split.
                values = [sum(row) for row in twisted(widths, theta, steps)]
                for (i, t), law in laws.items():
                    w = widths[i]
                    s = float(t * w + sum(steps))
                    phase = cmath.exp(1j * theta * float(w))
                    psi = cmath.exp(-1j * theta * s) * (
                        float(1 - t) * values[i] + float(t) * phase * values[(i + 1) % m])
                    direct = sum(p * cmath.exp(1j * theta * x) for p, x in law)
                    check(abs(psi - direct) <= TOL, ("phase", widths, steps, i, t, theta))
                    count += 1
        pattern = ",".join(map(str, widths))
        print(f"  {m}   {pattern:<22}  {len(angles):>5}            {count:>5}")
        total += count
        bounds += len(angles)
    print(f"  Total                       {bounds:>5}            {total:>5}")


if __name__ == "__main__":
    exact_checks()
    phase_checks()
    print("All finite checks passed.")
