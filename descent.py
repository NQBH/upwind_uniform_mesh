# SPDX-License-Identifier: MIT
"""Exact finite checks of the centred-block descent in Theorem 1(b).

Run with Python 3.10 or later, with assertions enabled. All legal choices of
moving side and width are explored for each constructed block. Equal states
are visited once per law and winning branch. These tests are not a proof.
"""

from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import accumulate, product
from math import comb

if not __debug__:
    raise SystemExit("Run without -O so that the checks are enabled.")

ZERO, ONE = Q(0), Q(1)


class Law:
    """Finite trial count distribution and two independent error calculations."""

    def __init__(self, rho, weights):
        assert 0 < rho < 1 and sum(weights.values()) == 1
        assert min(weights) >= 0 and min(weights.values()) > 0
        self.rho, self.weights = rho, weights
        self.sigma = rho * sum(k * p for k, p in weights.items())

    @cache
    def crossings(self, width):
        p = self.rho / width
        return tuple(sum(mass * comb(k, z) * p**z * (1 - p)**(k - z)
                         for k, mass in self.weights.items() if k >= z)
                     for z in range(max(self.weights) + 1))

    def winners(self):
        k = int(self.sigma)
        r = self.sigma - k
        p = self.crossings(ONE)
        scores = {k + 1: (1 - r)**2 * p[k], k + 2: r**2 * p[k + 1]}
        return [n for n in scores if scores[n] == max(scores.values())]

    @cache
    def error(self, a, y):
        """Backward edge walk for E|X-s|, including starts in interior cells."""
        x = tuple(accumulate(a, initial=ZERO))
        s = y + self.sigma
        assert min(a) >= self.rho and 0 <= y < s <= x[-1]
        i = next(i for i in range(len(a)) if x[i + 1] > y)
        right = (y - x[i]) / a[i]
        payoff = [abs(t - s) for t in x]
        rates = [self.rho / width for width in a]
        value = ZERO
        for k in range(max(self.weights) + 1):
            if k in self.weights:
                value += self.weights[k] * ((1 - right) * payoff[i] + right * payoff[i + 1])
            # At the last edge the payoff is affine on every continuation.
            payoff = [v + p * (w - v) for v, w, p in zip(payoff, payoff[1:], rates)] + [
                payoff[-1] + self.rho
            ]
        return value

    @staticmethod
    def trial(profile, rates):
        """Forward update of the cell averages with zero left boundary."""
        return [v + p * (left - v)
                for v, left, p in zip(profile, [ZERO] + profile, rates)]

    @cache
    def tangent(self, a, u, i):
        """Differentiate the integrated cell profile in a[i] at fixed u."""
        lengths = list(a)
        lengths[-1] -= sum(a) - self.sigma - u
        rates = [self.rho / width for width in a]
        profile = [1 - u / a[0]] + [ONE] * (len(a) - 1)
        gradient = [ZERO] * len(a)
        if i == 0:
            gradient[0] = u / a[0]**2
        value = slope = ZERO
        for k in range(max(self.weights) + 1):
            if k in self.weights:
                weight = 2 * self.weights[k]
                value += weight * sum(t * p for t, p in zip(lengths, profile))
                # The terminal offset grows at unit speed with the width.
                integral = sum(t * g for t, g in zip(lengths, gradient))
                slope += weight * (integral + profile[i] - profile[-1])
            updated = self.trial(profile, rates)
            gradient = self.trial(gradient, rates)
            gradient[i] -= (updated[i] - profile[i]) / a[i]
            profile = updated
        return value, slope

    @cache
    def entry(self, a, u):
        """Last row of Phi(D)(I-uD)De from the forward cell recurrence."""
        profile = [(1 - u / a[0]) / a[0], u / (a[0] * a[1])] + [ZERO] * (len(a) - 2)
        rates = [self.rho / width for width in a]
        value = ZERO
        for k in range(max(self.weights) + 1):
            if k in self.weights:
                value += self.weights[k] * profile[-1]
            profile = self.trial(profile, rates)
        return value


class Descent:
    def __init__(self, law, n, counts):
        self.law, self.n, self.counts = law, n, counts
        self.b = law.sigma / (n - 2)
        assert n > 2 and self.b > 1 and max(law.weights) >= n - 1
        self.minimum = law.error((self.b,) * n, self.b)

    @cache
    def uniform(self, length):
        """Compare at the same offset b and target b+sigma throughout."""
        b, s = self.b, self.b + self.law.sigma
        c = self.n * b / length
        widths = {b, (b + c) / 2, c}
        widths.update(s / k for k in range(1, self.n) if b <= s / k <= c)
        previous = self.minimum
        for t in sorted(widths):
            p = self.law.crossings(t)
            right = b / t
            f = sum(mass * ((1 - right) * abs(z * t - s) + right * abs((z + 1) * t - s))
                    for z, mass in enumerate(p))
            assert f == self.law.error((t,) * self.n, b) >= previous
            previous = f
        assert previous == self.law.error((c,) * length, b)
        self.counts["uniform comparisons with c > b"] += int(c > b)
        return previous

    def finish(self, a, u, v):
        b = self.b
        value = self.law.error(a, u)
        if not u:
            a, u = (b,) + a, b
            assert self.law.error(a, u) == value
            self.counts["left pads"] += 1
        if not v:
            a, v = a + (b,), b
            assert self.law.error(a, u) == value
            self.counts["right pads"] += 1
        assert u == v == b and sum(a) == self.n * b and len(a) <= self.n
        level = self.uniform(len(a))
        assert value >= level >= self.minimum
        assert (value == level) == (min(a) == max(a))
        assert (value == self.minimum) == (a == (b,) * self.n)
        self.counts["terminal states"] += 1
        self.counts["short padded lists"] += int(len(a) < self.n)

    @cache
    def visit(self, a, offsets, floors):
        """Exhaust all admissible moves from one fitted configuration."""
        b, j = self.b, len(a)
        u, v = offsets
        assert floors[0] <= u <= a[0] and floors[1] <= v <= a[-1]
        assert sum(a) == self.law.sigma + u + v and min(a) >= self.law.rho
        assert j + floors.count(ZERO) <= self.n
        before = self.law.error(a, u)
        assert before == self.law.error(a[::-1], v)
        if offsets == floors:
            self.finish(a, u, v)
            return 0

        assert sum(a) > (self.n - floors.count(ZERO)) * b >= j * b
        large = [side for side in (0, 1) if offsets[side] > b]
        sides = large or [side for side in (0, 1) if offsets[side] > floors[side]]
        widest = [i for i, w in enumerate(a) if w == max(a)]
        longest = 0
        for side in sides:
            # Orient the move so that the right offset changes.
            fixed, moving = offsets[1 - side], offsets[side]
            oriented = a if side else a[::-1]
            for i in ([side * (j - 1)] if large else widest):
                width = a[i]
                excess = moving - floors[side]
                assert width > b and width > moving
                delta = min(excess, width - b)
                reduced = width - delta
                new_a = a[:i] + (reduced,) + a[i + 1:]
                new_offsets = (fixed, moving - delta) if side else (moving - delta, fixed)
                assert delta > 0 and (reduced == b or delta == excess)
                after = self.law.error(new_a, new_offsets[0])

                # The final node in the derivative is the original width.
                # In the finite difference it is the reduced width, by (6).
                assert fixed > 0 or j < self.n
                cell_value, slope = self.law.tangent(oriented, fixed, i if side else j - 1 - i)
                diagonal = self.law.entry(oriented + (width,), fixed)
                secant = self.law.entry(oriented + (reduced,), fixed)
                assert before == cell_value
                assert slope == 2 * (width - moving) * diagonal > 0
                assert before - after == 2 * delta * (width - moving) * secant > 0
                self.counts["moves checked"] += 1
                self.counts["moves with zero fixed offset"] += int(not fixed)
                self.counts["moves with tied widest choices"] += int(not large and len(widest) > 1)
                self.counts["width reaches b first"] += int(delta < excess)
                self.counts["offset reaches floor first"] += int(reduced > b)
                self.counts["simultaneous stops"] += int(delta == excess and reduced == b)
                longest = max(longest, 1 + self.visit(new_a, new_offsets, floors))
        assert 1 <= longest <= j + 2
        return longest

    def block(self, w):
        n, b, s = self.n, self.b, self.law.sigma
        mean = sum(w) / n
        d = (sum(w) - s) / 2
        assert len(w) == n and mean >= 1 and min(w) >= self.law.rho
        value = self.law.error(w, d)
        if mean <= b:
            optimum = (mean,) * n
            lower = self.law.error(optimum, d)
            self.counts["at transition"] += int(mean == b)
            self.counts["below transition"] += int(mean < b)
        else:
            optimum = (d,) + (b,) * (n - 2) + (d,)
            lower = self.minimum
            x = tuple(accumulate(w, initial=ZERO))
            left = sum(t <= d for t in x[1:])
            right = sum(t >= d + s for t in x[:-1])
            a = w[left:n - right]
            u, v = d - x[left], x[n - right] - (d + s)
            assert 0 <= u < a[0] and 0 <= v < a[-1]
            assert value == self.law.error(a, u)
            floors = (ZERO if left else b, ZERO if right else b)
            moves = self.visit(a, (u, v), floors)
            assert (value == lower) == (not moves and left == right == 1 and a == (b,) * (n - 2))
            self.counts["above transition"] += 1
            self.counts["single retained cell"] += int(len(a) == 1)
            self.counts["several cells removed on one side"] += int(max(left, right) > 1)
            self.counts["strict without a move"] += int(not moves and value > lower)
            self.counts["longest descent"] = max(self.counts["longest descent"], moves)
        assert value >= lower and (value == lower) == (w == optimum)
        self.counts["equality blocks"] += int(value == lower)
        self.counts["blocks with a trial-floor width"] += int(self.law.rho in w)
        self.counts["blocks checked"] += 1

    def examples(self):
        """Prescribe the overlap geometry, including exact and near contacts."""
        n, b, rho = self.n, self.b, self.law.rho
        eps = Q(1, 10**9)
        for t in (b - eps, b, b + eps):
            d = (n * t - self.law.sigma) / 2
            yield (t,) * n
            yield (rho,) + (t,) * (n - 2) + (2 * t - rho,)
            yield (d,) + (b,) * (n - 2) + (d,)

        # Split the unused length at either end into cells. The retained
        # lengths fill the open path exactly before adding offsets u and v.
        cuts = {(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (2, 2), (n - 1, 0), (n - 2, 1)}
        for left, right in sorted(cuts):
            j = n - left - right
            if j < 1:
                continue
            d = (max(left, right) + 2) * b
            choices = (ZERO, b / 2, b, 3 * b / 2)
            for u, v in product(choices if left else (d,), choices if right else (d,)):
                prefix = (rho,) * (left - 1) + (d - u - (left - 1) * rho,) if left else ()
                suffix = (d - v - (right - 1) * rho,) + (rho,) * (right - 1) if right else ()
                flat = (self.law.sigma / j,) * j
                skew = (rho,) * (j - 1) + (self.law.sigma - (j - 1) * rho,)
                for lengths in (flat, skew):
                    if min(lengths) <= 0:
                        continue
                    a = list(lengths)
                    a[0] += u
                    a[-1] += v
                    w = prefix + tuple(a) + suffix
                    if min(w) >= rho:
                        yield w


def main():
    laws = [
        Law(Q(1, 2), {5: ONE}),                  # tied N = 3, 4
        Law(Q(1, 2), {9: ONE}),                  # tied N = 5, 6
        Law(Q(9, 10), {0: Q(1, 18), 3: Q(17, 18)}),  # max K = N - 1
        Law(Q(2, 3), {0: Q(1, 4), 10: Q(3, 4)}),     # integer travel, gaps in K
    ]
    counts = Counter()
    for law in laws:
        print(f"rho = {law.rho}, sigma = {law.sigma}, winning N = {law.winners()}")
        for n in law.winners():
            check = Descent(law, n, counts)
            for w in sorted(set(check.examples())):
                check.block(w)
    assert all(v > 0 for v in counts.values())
    for key, value in sorted(counts.items()):
        print(f"{key} = {value}")
    print("All rational descent checks passed.")


if __name__ == "__main__":
    main()
