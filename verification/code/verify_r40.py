#!/usr/bin/env python3
"""Exact check of the rank-40 decomposition (data/symsym_r40.json) against T built from the definition AB."""
import json, sys
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import tensor
d=json.load(open(Path(__file__).resolve().parents[2]/"data"/"symsym_r40.json"))
U,V,W=([[F(s) for s in row] for row in d[k]] for k in "UVW")   # rows = terms
R=len(U); T=tensor(); bad=0
for a in range(10):
    for b in range(10):
        for c in range(16):
            if sum(U[t][a]*V[t][b]*W[t][c] for t in range(R))!=T[a][b][c]: bad+=1
print("terms:",R,"| coefficient identities checked: 1600 | failures:",bad)
print("all coefficients integers:",all(x.denominator==1 for M in (U,V,W) for r in M for x in r))
print("nonzeros U,V,W:",[sum(1 for r in M for x in r if x) for M in (U,V,W)])
sys.exit(0 if bad==0 and R==40 else 1)
