#!/usr/bin/env python3
"""Strassen (x) Strassen (49 products) for <4,4,4>, restricted to symmetric inputs, equals T exactly (needs numpy)."""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import tensor, symm
U=np.array([[1,0,0,1],[0,0,1,1],[1,0,0,0],[0,0,0,1],[1,1,0,0],[-1,0,1,0],[0,1,0,-1]])
V=np.array([[1,0,0,1],[1,0,0,0],[0,1,0,-1],[-1,0,1,0],[0,0,0,1],[1,1,0,0],[0,0,1,1]])
Wc=np.array([[1,0,0,1],[0,0,1,-1],[0,1,0,1],[1,0,1,0],[-1,1,0,0],[0,0,0,1],[1,0,0,0]])
rng=np.random.default_rng(0); a=rng.integers(-5,5,4); b=rng.integers(-5,5,4)
assert (((U@a)*(V@b))@Wc==(a.reshape(2,2)@b.reshape(2,2)).reshape(4)).all()
ix=lambda I,i,J,j:(2*I+i)*4+(2*J+j)
U4=np.zeros((49,16),int);V4=np.zeros((49,16),int);W4=np.zeros((49,16),int)
for r in range(7):
    for s in range(7):
        t=7*r+s
        for I,J,i,j in itertools.product(range(2),repeat=4):
            k=ix(I,i,J,j)
            U4[t,k]=U[r][2*I+J]*U[s][2*i+j]; V4[t,k]=V[r][2*I+J]*V[s][2*i+j]; W4[t,k]=Wc[r][2*I+J]*Wc[s][2*i+j]
for _ in range(100):
    A=rng.integers(-9,9,(4,4));B=rng.integers(-9,9,(4,4))
    assert (((U4@A.reshape(16))*(V4@B.reshape(16)))@W4==(A@B).reshape(16)).all()
S=[np.array(symm(k)).reshape(16) for k in range(10)]
Us=np.array([[U4[t]@S[a] for a in range(10)] for t in range(49)]).T
Vs=np.array([[V4[t]@S[b] for b in range(10)] for t in range(49)]).T
ok=(np.einsum('ar,br,cr->abc',Us,Vs,W4.T)==np.array(tensor())).all()
print("Strassen x Strassen (49 terms) restricted to Sym4 x Sym4 equals T exactly:",ok)
sys.exit(0 if ok else 1)
