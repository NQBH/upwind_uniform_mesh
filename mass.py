# SPDX-License-Identifier: MIT
"""Exact checks for the explicit Euler sufficient coefficient in Theorem 2(b)."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement

if not __debug__:
    raise SystemExit("Run with assertions enabled.")

def check(steps):
    p = [Q(1)]
    for v in steps:
        p = [(1-v)*a + v*b for a,b in zip(p+[0], [0]+p)]
    sigma = sum(steps)
    assert sum(p)==1 and min(p)>0 and sum(i*x for i,x in enumerate(p))==sigma
    assert all(b*b >= a*c for a,b,c in zip(p,p[1:],p[2:]))
    mode_height = max(p)
    assert mode_height**2 * (12*sigma+1) >= 1
    floor = int(sigma)
    r = sigma-floor
    gains = [(1-r)**2*p[floor], r**2*p[floor+1]]
    g = max(gains)/4
    for k in [floor,floor+1]:
        if abs(k-sigma) <= Q(1,2):
            assert 3*p[k] >= mode_height
            assert 16*g >= p[k]
    assert g*g * 48**2 * (12*sigma+1) >= 1
    W2 = 16*sigma+4
    uniform_error = sum(abs(i-sigma)*a for i,a in enumerate(p))+2*g
    assert 16*uniform_error**2 <= W2
    for i,gain in enumerate(gains):
        if gain != max(gains):
            continue
        N = floor+1+i
        y = (N-sigma)/2
        assert 0 < y < 1 and p[N-1]*min(y,1-y)**2 == g
        r0 = g/(8*N)
        alpha = g/64
        chi = alpha*r0**2/W2
        eps = chi/4
        assert eps*N*W2 <= r0 and chi*r0 <= alpha/2 and (2+chi*r0)*eps <= chi
        coeff = g**4/(2**21*N*W2)
        assert coeff == alpha*eps*N/2
        assert coeff >= 1/(2**55*(sigma+2)**4)
    return gains[0]==gains[1], r==0, r==Q(1,2)

def main():
    params = (Q(1,10),Q(1,4),Q(1,2),Q(3,4),Q(9,10))
    cases = [c for m in range(1,10) for c in combinations_with_replacement(params,m)]
    # Additional schedules with probabilities near both endpoints or long travel.
    control = [(v,)*m for v in (Q(1,1000), Q(999,1000), Q(1,2)) for m in (2,11,48,100)]
    counts = [0,0,0]
    for steps in cases+control:
        counts = [t+f for t,f in zip(counts,check(steps))]
    print("Bernoulli multisets over five probabilities, lengths 1 through 9:",len(cases))
    print("Additional endpoint or longer schedules:", len(control))
    print("Tied winners, integer means, half-integer means:", *counts)
    print("All exact mass and coefficient checks passed.")

if __name__ == '__main__':
    main()
