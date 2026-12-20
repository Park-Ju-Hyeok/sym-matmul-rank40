#!/usr/bin/env python3
"""Can any multi-Koszul flattening of T (10x10x16) in the family of koszul_scan.py give the bound 19?
A bound ceil(rank/multiplier) >= 19 needs rank/multiplier > 18, hence dimension ceiling min(source,target)/multiplier > 18.
This script enumerates ALL index triples u with -n_j <= u_j <= n_j-1 (no size limit) with ceiling > 18, computes each rank modulo 2^31-1
and 1000003 and reports the largest rank/multiplier.  (A rank modulo a prime is a lower bound for the rank over Q; the two primes agree everywhere.)"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from koszul_scan import *
T=tensor(); out=[]; disagree=0; maxside=0
for us in product(*(range(-n,n) for n in DIMS)):
    sd=td=mu=1
    for n,u in zip(DIMS,us):
        sd*=comb(n,abs(u)); td*=comb(n,abs(u+1)); mu*=comb(n-1,f(u))
    ce=min(sd,td)/mu
    if ce>18:
        maxside=max(maxside,sd,td); R=build(T,us); a,b=rank_mod(R,2**31-1),rank_mod(R,1000003)
        disagree+=(a!=b); out.append((max(a,b)/mu,max(a,b),mu,us,round(ce,2)))
out.sort(reverse=True)
print("candidates with dimension ceiling > 18:",len(out),"| largest matrix side among them:",maxside,"| disagreements between the two primes:",disagree)
print("largest rank/multiplier:",out[0][0],"at u =",out[0][3],"| bound 19 would need > 18")
print("best bound over all of them:",-(-out[0][1]//out[0][2]))
sys.exit(0 if out[0][0]<=18 else 1)
