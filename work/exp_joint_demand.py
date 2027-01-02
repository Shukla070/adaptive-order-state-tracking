"""Can one representation give every token of a group its cheapest Householder count at once? (PLAN, 25 December)

rank(rho(g) - I) = dim - (1/ord g) * sum_k chi(g^k), summed over the irreducible real representations in rho. For each group,
all faithful sums of up to three irreducibles are listed; adding more only raises the rank. CPU, seconds.
Only representations of the group itself are considered. A layer can do better: see exp_cover_demand.py (26 December).
    python work/exp_joint_demand.py
"""
import itertools
from itertools import permutations
def comp(p,q): return tuple(p[i] for i in q)           # p after q
def ctype(p):
    s=set();t=[]
    for i in range(len(p)):
        if i in s: continue
        c=0;j=i
        while j not in s: s.add(j);j=p[j];c+=1
        t.append(c)
    return tuple(sorted(t,reverse=True))
def powers(p):
    e=tuple(range(len(p)));o=[e];x=p
    while x!=e: o.append(x);x=comp(p,x)
    return o
sgn=lambda p:(-1)**sum(c-1 for c in ctype(p))
fix=lambda p:sum(i==v for i,v in enumerate(p))
# numerically build irreps as matrices is unnecessary: use characters
def tab(name):
    if name=="S4":
        G=list(permutations(range(4)))
        two={(1,1,1,1):2,(2,1,1):0,(2,2):2,(3,1):-1,(4,):0}
        I={"sign":sgn,"dim2":lambda p:two[ctype(p)],"std":lambda p:fix(p)-1,"cube":lambda p:(fix(p)-1)*sgn(p)}
    if name=="S5":
        G=list(permutations(range(5)))
        def pairs(p): return sum(1 for a,b in itertools.combinations(range(5),2) if {p[a],p[b]}=={a,b})
        five=lambda p:pairs(p)-fix(p)
        def ext(p): x=fix(p)-1; y=fix(comp(p,p))-1; return (x*x-y)//2
        I={"sign":sgn,"std":lambda p:fix(p)-1,"std*s":lambda p:(fix(p)-1)*sgn(p),"five":five,"five*s":lambda p:five(p)*sgn(p),"six":ext}
    if name=="A5":
        G=[p for p in permutations(range(5)) if sgn(p)==1]
        r5=5**.5; c0=(1,2,3,4,0); conj={comp(comp(h,c0),tuple(sorted(range(5),key=lambda i:h[i]))) for h in G}
        gold=lambda p:(1+r5)/2 if p in conj else (1-r5)/2          # the two classes of 5-cycles
        def ico(p,s=1):
            t=ctype(p); return {(1,1,1,1,1):3,(2,2,1):-1,(3,1,1):0}.get(t) if t!=(5,) else (gold(p) if s==1 else 1-gold(p))
        I={"ico":ico,"ico'":lambda p:ico(p,-1),"std":lambda p:fix(p)-1,"five":lambda p:{(1,1,1,1,1):5,(2,2,1):1,(3,1,1):-1,(5,):0}[ctype(p)]}
    if name=="S3":
        G=list(permutations(range(3))); I={"sign":sgn,"std":lambda p:fix(p)-1}
    if name=="V4":
        G=[(0,1,2,3),(1,0,2,3),(0,1,3,2),(1,0,3,2)]
        a=lambda p:-1 if p[0]==1 else 1; b=lambda p:-1 if p[2]==3 else 1
        I={"x":a,"y":b,"xy":lambda p:a(p)*b(p)}
    return G,I
out={}
for n in ("S3","V4","S4","A5","S5"):
    G,I=tab(n)
    # sanity: irreducible norms
    for k,c in I.items(): assert abs(sum(c(g)**2 for g in G)-len(G))<1e-9,(n,k)     # irreducible
    e=G[0]; cls={}
    for g in G: cls.setdefault(ctype(g) if n!="V4" else g,g)
    cls={k:g for k,g in cls.items() if g!=e}
    rk=lambda c,g:round(c(e)-sum(c(x) for x in powers(g))/len(powers(g)),6)
    print("==",n); res={}
    for r in range(1,4):
        for S in itertools.combinations(I,r):
            if any(all(I[k](g)==I[k](e) for k in S) for g in G if g!=e): continue   # not faithful
            res["+".join(S)]={k:int(sum(rk(I[s],g) for s in S)) for k,g in cls.items()}
    mn={k:min(v[k] for v in res.values()) for k in cls}
    par=[(s,v) for s,v in res.items() if not any(all(w[k]<=v[k] for k in cls) and w!=v for w in res.values())]
    print(" per-element minimum",mn); [print("  best",s,v) for s,v in par]
    print(" one representation reaches every minimum:",any(v==mn for v in res.values())," worst case b(G) =",min(max(v.values()) for v in res.values()))
    out[n]=(any(v==mn for v in res.values()),min(max(v.values()) for v in res.values()))
assert out=={"S3":(True,2),"V4":(False,2),"S4":(False,2),"A5":(True,2),"S5":(True,4)}
print("as recorded in PLAN: OK")
