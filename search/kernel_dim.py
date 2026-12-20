#!/usr/bin/env python3
"""Dimension of the kernel of the Jacobian of (U,V,W) -> sum_t u_t (x) v_t (x) w_t at a numerical 32-term solution (needs numpy).
Gauge directions: 64 per-term scalings + 16 from GL_4 (automorphisms of T) = 80;  usage: python3 kernel_dim.py [json]"""
import json, sys
from pathlib import Path
import numpy as np
f=sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).resolve().parents[1]/"data"/"symsym_r32_numeric.json")
d=json.load(open(f)); U,V,W=(np.array(d[k]).T for k in "UVW"); r=U.shape[1]
J=np.zeros((1600,36*r))
for a in range(10):
    for b in range(10):
        for c in range(16):
            row=a*160+b*16+c
            J[row,a*r:(a+1)*r]=V[b]*W[c]; J[row,10*r+b*r:10*r+(b+1)*r]=U[a]*W[c]; J[row,20*r+c*r:20*r+(c+1)*r]=U[a]*V[b]
s=np.linalg.svd(J,compute_uv=False); rk=(s>1e-7*s[0]).sum()
print("terms",r,"| variables",36*r,"| rank J",rk,"| kernel dim",36*r-rk,"| gauge dim 80 (64 scalings + 16 GL4)")
