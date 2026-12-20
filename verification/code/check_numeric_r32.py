#!/usr/bin/env python3
"""Residual of the floating-point 32-term decomposition (data/symsym_r32_numeric.json). NOT an exact certificate (needs numpy)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import tensor
d=json.load(open(Path(__file__).resolve().parents[2]/"data"/"symsym_r32_numeric.json"))
U,V,W=(np.array(d[k]) for k in "UVW")
res=np.einsum('ta,tb,tc->abc',U,V,W)-np.array(tensor(),float)
print("terms:",d["rank"],"| max abs residual: %.2e"%abs(res).max(),"| Frobenius: %.2e"%np.linalg.norm(res),"| max |coefficient|: %.2f"%max(abs(U).max(),abs(V).max(),abs(W).max()))
