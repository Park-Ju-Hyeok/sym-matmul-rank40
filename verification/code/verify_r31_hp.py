#!/usr/bin/env python3
"""High-precision check of the 31-term decomposition data/symsym_r31_Z3_hp.json (needs mpmath).
Recomputes max |sum_t U[t][a] V[t][b] W[t][c] - T[a][b][c]| over all 1600 entries in 100-digit arithmetic, T built from the definition.
This is a numerical verification to ~1e-90, NOT an exact (rational) certificate."""
import json, sys
from pathlib import Path
import mpmath as mp
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import tensor
mp.mp.dps=100
d=json.load(open(Path(__file__).resolve().parents[2]/"data"/"symsym_r31_Z3_hp.json"))
U,V,W=([[mp.mpf(s) for s in row] for row in d[k]] for k in "UVW"); R=len(U); T=tensor()
mx=max(abs(mp.fsum(U[t][a]*V[t][b]*W[t][c] for t in range(R))-T[a][b][c]) for a in range(10) for b in range(10) for c in range(16))
big=max(abs(x) for M in (U,V,W) for row in M for x in row)
print("terms:",R,"| max abs residual over 1600 entries:",mp.nstr(mx,4),"| largest |coefficient|:",mp.nstr(big,4))
sys.exit(0 if R==31 and mx<mp.mpf(10)**-85 else 1)
