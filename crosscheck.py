# SPDX-License-Identifier: MIT
"""Compare cell-average and edge implementations, using exact values only."""
from fractions import Fraction as Q
from comparisons import worst
from numerics import norm
from blocks import centered,law
if not __debug__:
    raise SystemExit("Assertions are required.")

def main():
    a,b = Q(5,4),Q(3,4)
    half = Q(1,2)
    widths = [Q(6,5),Q(4,5)]
    unit = [Q(1)]
    cases = [([a,b,a,b],b,1), ([a,a,b,b],b,1), (unit,half,200),
             (widths,half,200), (unit,Q(1),100), (widths,Q(4,5),125)]
    for mesh,step,n in cases:
        left = worst(mesh,[step]*n)
        right = norm(mesh,step,n)
        assert isinstance(left,Q) and isinstance(right,Q) and left==right
    print("Exact equality of the two error computations for all six examples.")
    gamma = [Q(0)]*5+[Q(1)]
    travel,p,base,winners = law(half,gamma)
    assert travel==Q(5,2) and winners==[3,4] and base==Q(125,128)
    for edge in [Q(5,4),Q(7,4)]:
        assert centered([edge,a,a,edge],travel,half,gamma)==Q(648,625)
    print("Tied branches 3 and 4. Unit value 125/128. Plateau 648/625.")

if __name__=='__main__':
    main()
