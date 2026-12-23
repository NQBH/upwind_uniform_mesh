# SPDX-License-Identifier: MIT
"""Exact probes of centered-block assertions and the stability proof, Python 3.10+.
Seeded shape tests with an exact equality check. Fractions throughout.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate
from math import comb
from random import Random

if not __debug__: raise SystemExit("Enable assertions.")
R=Random(23312026)
one=Q(1)
def centered(a,s,rho,g):
    y=(sum(a)-s)/2
    assert y>=0
    x=[0,*accumulate(a)]
    J=next(i for i,v in enumerate(x[1:]) if v>=y)
    p=[Q(0)]*len(x)
    p[J+1]=(y-x[J])/a[J];p[J]=1-p[J+1]
    ans=Q(0)
    for k,h in enumerate(g):
        ans+=2*h*sum(t*max(0,y+s-d) for t,d in zip(p,x))
        for i in range(len(a)-1,-1,-1):
            z=p[i]*rho/a[i]
            p[i]-=z;p[i+1]+=z
    assert sum(p)==1 and min(p)>=0
    return ans
def mass(b,i,rho,g):
    return sum(h*comb(k,i)*(rho/b)**i*(1-rho/b)**(k-i)
               for k,h in enumerate(g) if k>=i)
def law(rho,g):
    s=rho*sum(k*v for k,v in enumerate(g))
    k=int(s);r=s-k
    p=[mass(one,i,rho,g) for i in range(len(g)+1)]
    b0=(1-r)**2*p[k]
    b1=r*r*p[k+1]
    v=sum(t*abs(i-s) for i,t in enumerate(p))+max(b0,b1)/2
    return s,p,v,[n for n,h in [(k+1,b0),(k+2,b1)] if h==max(b0,b1)]
def check(rho,g,tally):
    s,p,E,choices=law(rho,g)
    if len(choices)==2:tally['ties']+=1
    for n in choices:
        y=(n-s)/2; e=min(y,1-y)
        w=p[n-1]*e**2
        assert 0<y<1 and centered([one]*n,s,rho,g)==E
        W=2+8*s; r=w/(8*n); alpha=w/64; chi=alpha*(r/W)**2; eps=chi/4
        assert w**4/(2**21*n*W**2)==alpha*eps*n/2
        assert eps*n*W**2<=r and chi*r<=alpha/2 and (2+chi*r)*eps<=chi
        for B in [max(rho,1-2*r),one,1+2*r]:
            t=(n*B-s)/2
            p0=mass(B,n-1,rho,g);p1=mass(B,n,rho,g)
            assert t>=e/2 and B-t>=e/2 and p0>=p[n-1]/2
            assert 2*(1-t/B)*(p0*t/B+p1*(1-t/B))>=alpha
            assert (e/2)**2*p0/B**3>=alpha
        Aset={Q(n),n+Q(1,9),Q(4*n)}
        if n>2:
            C=n*s/(n-2); Aset.update((C,(C+n)/2,C+Q(1,11)))
        for A in sorted(Aset):
            d=(A-s)/2; large=d>A/n
            b=s/(n-2) if large else A/n
            val=centered([b]*n,s,rho,g)
            assert (val>E if A>n else val==E)
            if large:assert centered([d]+[b]*(n-2)+[d],s,rho,g)==val
            for shape in range(4):
                coeff=[R.randrange(9) for _ in range(n)]
                if shape==0 and n>=3:coeff[0]=coeff[-1]=0
                if shape==1:coeff=[1]+[0]*(n-1)
                if shape==2:coeff=[0]*(n-1)+[1]
                if sum(coeff)==0:coeff[n//2]=1
                a=[rho+(A-n*rho)*k/sum(coeff) for k in coeff]
                assert sum(a)==A and min(a)>=rho
                F=centered(a,s,rho,g)
                assert F>=val,(a,rho,g,s,F,val)
                winner = [d]+[b]*(n-2)+[d] if large else [b]*n
                assert (F==val)==(a==winner)
                if A==n and any(x!=1 for x in a):assert F>E
                tally['lists']+=1
                tally['surplus']+=int(A>n)
                tally['beyond switch']+=int(large)
                tally['at switch']+=int(d==A/n)
                tally['both ends below offset']+=int(d>max(a[0],a[-1]))
                tally['saturated']+=int(min(a)==rho)
                tally['one cell']+=int(n==1)
                tally['two cells']+=int(n==2)
if __name__=="__main__":
    T=Counter()
    for rho in [Q(1,10),Q(1,3),Q(1,2),Q(3,4),Q(99,100)]:
        for k in range(1,10):
            check(rho,[Q(0)]*k+[one],T)
        for _ in range(30):
            h=[R.randrange(6) if R.randrange(3) else 0 for _ in range(10)]
            h[-1]=R.randrange(1,5)
            check(rho,[Q(u,sum(h)) for u in h],T)
    print('Count laws: 195')
    for key in sorted(T):print(key,T[key])
    print('All centered minimum and local constant checks passed.')
