"""Independent mesh and front tests. Python >=3.10, standard library, no manuscript solvers.
All forward profiles use cell averages. Both sides of the L1 integral are used.
Fractions or scaled integers until decimal display or Gaussian diagnostics.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import accumulate, product
from math import comb, lcm, factorial, sqrt, pi
if not __debug__:
    raise SystemExit("Tests require assertions.")
O=Q(1)
H=O/2

def edges(w):
    return [0,*accumulate(w)]

def cut(x,a,b):  # length to the left of x inside [a,b]
    return max(0,min(x,b)-a)

def error(grid,U,s):
    E=0
    for a,b,u in zip(grid,grid[1:],U):
        z=cut(s,a,b)
        E+=z*u+(b-a-z)*(1-u)
    return E

def centred(w,rho,law,s,tail=O):
    # The exact jump at y starts in the given block. k extra cells contain
    # its full defect after k trials, even for the last starting cell.
    y=(sum(w)-s)/2
    assert y>=0 and min(w)>=rho and tail>=rho
    widths=tuple(w)+(tail,)*max(law)
    grid=edges(widths)
    U=[1-cut(y,a,b)/(b-a) for a,b in zip(grid,grid[1:])]
    total=0
    C=[rho/w for w in widths]
    for k in range(max(law)+1):
        if k in law:
            total+=law[k]*error(grid,U,y+s)
        U=[v+c*(u-v) for u,v,c in zip([0]+U,U,C)]
    return total

def block_tests():
    tally=Counter()
    laws=[(H,{k:O}) for k in range(1,8)]
    laws.extend([(H,{0:H,7:H}),(H,{1:H,7:H}),(3*O/4,{4:O}),
                 (3*O/4,{0:O/3,5:2*O/3})])
    for rho,law in laws:
        assert sum(law.values())==1
        s=sum(k*p*rho for k,p in law.items())
        k=int(s);r=s-k
        def mass(t):
            return sum(h*comb(n,t)*rho**t*(1-rho)**(n-t)
                       for n,h in law.items() if n>=t)
        scores={k+1:(1-r)**2*mass(k),k+2:r*r*mass(k+1)}
        pure=sum(abs(t-s)*mass(t) for t in range(max(law)+1))+max(scores.values())/2
        alphabet=[a for a in (H,3*O/4,O,3*O/2,2*O,3*O) if a>=rho]
        for n,score in scores.items():
            if score!=max(scores.values()):continue
            assert centred([O]*n,rho,law,s)==pure
            tally['winning branches']+=1
            tally['winning branches from ties']+=int(len(set(scores.values()))==1)
            minima={}
            for w in product(alphabet,repeat=n):
                A=sum(w)
                if A<n:continue
                d=(A-s)/2
                if A not in minima:
                    b=A/n if d<=A/n else s/(n-2)
                    opt=(b,)*n if d<=A/n else (d,)+(b,)*(n-2)+(d,)
                    G=centred([b]*n,rho,law,s)
                    assert sum(opt)==A and centred(opt,rho,law,s,tail=rho)==G
                    assert (G==pure if A==n else G>pure)
                    minima[A]=opt,G
                    tally['constructed optimizers']+=1
                opt,G=minima[A]
                F=centred(w,rho,law,s)
                assert F>=G and ((F==G)==(w==opt)),(rho,law,w,F,opt,G)
                assert (F==pure)==(w==(O,)*n)
                tally['lists']+=1
                tally['matches equality']+=int(F==G)
                tally['beyond transition']+=int(d>A/n)
                tally['at transition']+=int(d==A/n)
                tally['saturated']+=int(min(w)==rho)
                tally['neither end fits']+=int(d>max(w[0],w[-1]))
                tally['single positive overlap']+=int(sum(b>d and a<d+s for a,b in zip(edges(w),edges(w)[1:]))==1)
    print('Count laws',len(laws))
    for key in sorted(tally):print(key,tally[key])

def worst(pattern,steps):
    # Two cell-average initial conditions at the edges of the first cell.
    # Propagation is by the lower bidiagonal FV stencil, with a common
    # integer denominator. Interpolate the integral at three points per piece.
    ans=0
    for phase,w0 in enumerate(pattern):
        widths=[pattern[(phase+j)%len(pattern)] for j in range(len(steps)+1)]
        x=edges(widths)
        s=sum(steps)
        assert max(steps)<=min(widths) and x[-1]>=s+w0
        U=[1]*len(widths);V=[0]+U[1:];scale=1
        stencil={}
        for nu in steps:
            if nu not in stencil:
                p=[nu/w for w in widths]
                D=lcm(*(t.denominator for t in p))
                stencil[nu]=D,[int(t*D) for t in p]
            D,C=stencil[nu]
            for X in [U,V]:
                for j in range(len(widths)-1,-1,-1):
                    X[j]=(D-C[j])*X[j]+(X[j-1] if j else 0)*C[j]
            scale*=D
        def value(y):
            t=y/w0
            return error(x,[((1-t)*a+t*b)/scale for a,b in zip(U,V)],s+y)
        cuts=[0]+[q-s for q in x if s<q<s+w0]+[w0]
        for a,b in zip(cuts,cuts[1:]):
            lo,mid,hi=value(a),value((a+b)/2),value(b)
            A=2*(lo+hi-2*mid);B=hi-lo-A
            ans=max(ans,lo,hi)
            if A<0 and 0<-B/(2*A)<1:
                ans=max(ans,lo-B**2/(4*A))
    return ans

def norm_tests():
    a,b=5*O/4,3*O/4
    assert worst([a,b]*2,[b])==Q(16,25)
    assert worst([a,a,b,b],[b])==Q(147,200)
    print('Orders, one step:',Q(16,25),Q(147,200))
    v=[6*O/5,4*O/5]
    for n,nu in [(200,H),(125,4*O/5)]:
        U=worst([O],[H]*200 if n==200 else [O]*100)
        E=worst(v,[nu]*n)
        expected=(5663,5893) if n==200 else (500,3952)
        assert (round(1000*U),round(1000*E))==expected
        print('Euler table, unit, alternating, ratio, leading',*(f'{float(t):.10f}' for t in
             [U,E,E/U,sqrt(200*(1.04-float(nu))/pi)]))
    print('Oscillating steps: pairs, travel, norm, Gaussian, difference, scaled difference')
    pattern=[H,3*H,O]
    for k in [1,4,16,64,256]:
        steps=[H,O/10]*k;s=sum(steps)
        E=worst(pattern,steps)
        V=s*sum(w*w for w in pattern)/3-sum(t*t for t in steps)
        approx=sqrt(2*V/pi)
        print(k,s,*(f'{float(z):.9f}' for z in [E,approx,E-approx,sqrt(s)*(E-approx)]))
    for m in [1,2,5,10,25,64]:
        assert worst([O],[H]*(2*m))==(m+H)*comb(2*m,m)/4**m
    print('Central binomial checks 6')


def stability_tests():
    # One full nonconstant period per width word. Check both constants.
    t=0
    for m in range(2,7):
        for w in product([H,O,3*H],repeat=m):
            if sum(w)!=m or min(w)==O:continue
            V=sum((x-1)**2 for x in w)/m
            for steps in [[H],[O/4,H],[H]*4,[H]*7]:
                s=sum(steps)
                p=[O]
                for v in steps:
                    p=[(1-v)*i+v*j for i,j in zip(p+[0],[0]+p)]
                k=int(s);r=s-k
                scores=[(1-r)**2*p[k],r*r*p[k+1]]
                U=worst([O],steps);E=worst(w,steps)
                assert U==sum(u*abs(i-s) for i,u in enumerate(p))+max(scores)/2
                g=max(scores)/4
                for j,z in enumerate(scores):
                    if z!=max(scores):continue
                    N=k+1+j
                    assert E-U>=V*g**4/(2**21*N*(2+8*s)**2)>0
                assert E-U>=V/(2**55*(s+2)**4)>V/(2**67*(s+3)**11)
                t+=1
    print('Periodic mesh-schedule pairs',t)
    # A signed maximizer with negative uncorrected sum, using multiplicities.
    # nu=rho=3/4, N=2, p1=3/4, d*=3/8.
    g=Q(3,4)*Q(3,8)**2
    r0=g/16
    eps=g/256*(r0/8)**2
    a=O/8;delta=eps*a*a/2
    n=1+int(8/eps/a)
    y=(a+2*delta)/n
    lo=-a-delta
    # Deviations (lo,a,lo,y,...,y). Three types of windows up to reversal.
    assert 2*lo+a+n*y==0 and O+lo>3*O/4
    L=lambda i,j:i+j+eps*(i*i+j*j)
    assert L(a,lo)>max(L(lo,y),L(y,y))>0 and lo+a<0
    print('Negative-S1 maximizer, exact period',n+3,'S1',lo+a)

def ceiling():
    a=Q(569840290998053,10**15);b=a+Q(1,10**15)
    assert a**3<(1-a)**2 and b**3>(1-b)**2
    # Positive Taylor series for exp. Tail after degree 17 bounded
    # by first missing term times 1/(1-b/19).
    T=lambda x:sum(x**i/factorial(i) for i in range(18))
    P=lambda x:2*x*x-x**3+x**4/2
    lower=P(a)/(T(b)+b**18/factorial(18)/(1-b/19))
    upper=P(b)/T(a)
    assert Q(29249089379412,10**14)<lower<upper<Q(29249089379413,10**14)
    print('Ceiling strictly between 0.29249089379412 and 0.29249089379413')
if __name__=='__main__':
    norm_tests()
    ceiling()
    block_tests()
    stability_tests()
    print('All checks passed.')

