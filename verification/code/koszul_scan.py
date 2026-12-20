#!/usr/bin/env python3
"""Multi-factor Koszul-flattening scan for T (10x10x16). For u=(u1,u2,u3), -n_j<=u_j<=n_j-1, the map
 L^{|u1|}A (x) L^{|u2|}B (x) L^{|u3|}C -> L^{|u1+1|}A (x) L^{|u2+1|}B (x) L^{|u3+1|}C
(negative u_j: contraction on the dual exterior power) has rank <= prod_j binom(n_j-1,f(u_j)) * R(T), f(u)=u (u>=0), -u-1 (u<0).
Ranks are computed modulo 2^31-1 and 1000003 (a lower bound for the rank over Q).  Only candidates whose dimension ceiling
min(source,target)/multiplier exceeds 16 and whose larger side is <= LIMIT are computed.   usage: python3 koszul_scan.py [LIMIT]"""
import sys
from itertools import combinations, product
from math import comb, ceil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import tensor
DIMS=(10,10,16)
def f(u): return u if u>=0 else -u-1
def fa(u,x,I):
    if u>=0:
        if x in I: return None
        return tuple(sorted(I+(x,))),(-1)**sum(1 for i in I if i>x)
    if x not in I: return None
    p=I.index(x); return I[:p]+I[p+1:],(-1)**p
def rank_mod(rows,q):
    piv={};rk=0
    for src in rows:
        row={j:v%q for j,v in src.items() if v%q}
        while row:
            j=min(row)
            if j in piv:
                pr=piv[j];fc=row[j]
                for k,v in pr.items():
                    nv=(row.get(k,0)-fc*v)%q
                    if nv: row[k]=nv
                    else: row.pop(k,None)
            else:
                inv=pow(row[j],-1,q); piv[j]={k:v*inv%q for k,v in row.items()}; rk+=1; break
    return rk
def build(T,us):
    S=[list(combinations(range(n),abs(u))) for n,u in zip(DIMS,us)]
    G=[list(combinations(range(n),abs(u+1))) for n,u in zip(DIMS,us)]
    src=list(product(*S)); tidx={J:k for k,J in enumerate(product(*G))}
    nz=[(a,b,c,T[a][b][c]) for a in range(10) for b in range(10) for c in range(16) if T[a][b][c]]
    rows=[]
    for I in src:
        row={}
        for a,b,c,v in nz:
            out=[];s=1
            for u,x,Ii in zip(us,(a,b,c),I):
                r=fa(u,x,Ii)
                if r is None: break
                out.append(r[0]); s*=r[1]
            else:
                k=tidx[tuple(out)]; row[k]=row.get(k,0)+v*s
        rows.append(row)
    return rows
def main():
    LIMIT=int(sys.argv[1]) if len(sys.argv)>1 else 9000
    T=tensor(); res=[]
    for us in product(*(range(-n,n) for n in DIMS)):
        sd=td=mu=1
        for n,u in zip(DIMS,us):
            sd*=comb(n,abs(u)); td*=comb(n,abs(u+1)); mu*=comb(n-1,f(u))
        ceil_=min(sd,td)/mu
        if ceil_>16 and max(sd,td)<=LIMIT:
            rk=max(rank_mod(build(T,us),q) for q in (2**31-1,1000003))
            res.append((ceil(rk/mu),rk,mu,us,sd,td,round(ceil_,2)))
    res.sort(reverse=True)
    print("size limit:",LIMIT,"| candidates computed:",len(res))
    print("(bound, rank, multiplier, u, source dim, target dim, dimension ceiling)")
    for r in res[:8]: print(r)
    print("best bound in the scanned family:",res[0][0] if res else None,"| number of candidates reaching it:",sum(1 for r in res if r[0]==res[0][0]))
if __name__=="__main__": main()
