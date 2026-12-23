# SPDX-License-Identifier: MIT
"""Rational checks of the explicit Euler examples. Python 3.10 or later."""
from fractions import Fraction as Q
from math import pi,sqrt
from itertools import accumulate
if not __debug__:raise SystemExit('Assertions required')
I=Q(1)
def launch(widths,p0,nu):
    # An edge jump passes to the right, with overflow discarded at a
    # prescribed absorbing cutoff outside the shortfall calculation.
    out=[];move=0
    for p,w in zip(p0,widths):
        x=p*nu/w
        out.append(p-x+move);move=x
    return out
def norm(mesh,nu,steps):
    # Initial jump at either edge. Sum exact quadratic shortfalls.
    # Q inputs give rational results. Float inputs are diagnostics.
    s=nu*steps; ans=0
    for i,h in enumerate(mesh):
        n=int((h+s)/min(mesh))+4
        w=[mesh[(i+r)%len(mesh)] for r in range(n)]
        A=[0,*accumulate(w)]
        l=[h/h]+[0]*(n-1); r=[0,h/h]+[0]*(n-2)
        for _ in range(steps):l=launch(w,l,nu);r=launch(w,r,nu)
        assert A[-2]>s+h
        z=0
        for a,b in zip(A,A[1:]):
            lo,hi=max(0,a-s),min(h,b-s)
            if lo<=hi:
                def F(y):
                    return 2*sum((s+y-x)*(v+(u-v)*y/h) for x,v,u in zip(A,l,r) if x<=a)
                vals=[F(lo),F(hi)]
                q=sum((u-v)/h for x,v,u in zip(A,l,r) if x<=a)
                B=sum(v+(s-x)*(u-v)/h for x,v,u in zip(A,l,r) if x<=a)
                if q<0 and lo<-B/(2*q)<hi:vals.append(F(-B/(2*q)))
                ans=max(ans,*vals)
    return ans
def numbers():
    w=[Q(6,5),Q(4,5)]
    for nu,n in [(Q(1,2),200),(Q(4,5),125)]:
        E=norm(w,nu,n)
        U=norm([I],Q(1,2) if n==200 else I,200 if n==200 else 100)
        print('Exact EE, irregular steps',n,'E, U, E/U, % premium, leading term',
              *(f'{float(x):.10f}' for x in [E,U,E/U,100*(E/U-1),sqrt(2*100*(1.04-float(nu))/pi)]))
        if n==125:assert U==Q(1,2) and Q(3952054141,10**9)<E<Q(3952054142,10**9)

        if n==200:
            assert Q(5893092715,10**9)<E<Q(5893092717,10**9)
            assert Q(5663022139,10**9)<U<Q(5663022141,10**9)
    for w,exact in [([Q(5,4),Q(3,4)]*2,Q(16,25)), ([Q(5,4)]*2+[Q(3,4)]*2,Q(147,200))]:
        assert norm(w,Q(3,4),1)==exact
        print('One step, period four',exact)
if __name__=='__main__':
    numbers()
