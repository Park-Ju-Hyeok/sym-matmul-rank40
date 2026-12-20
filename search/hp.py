import numpy as np, mpmath as mp, time, sys
from equiv import *
mp.mp.dps=90
G=gen_group(GROUPS["V4"]); f=9; P,r=build(G,f,0)
z=np.load("zero_red_z.npy"); free=np.load("zero_red_free.npy")
# full var -> reduced column (P has exactly one 1 per row for free orbits)
assert (np.count_nonzero(P,axis=1)==1).all()
colmap=np.argmax(P!=0,axis=1)
zm=[mp.mpf(float(v)) for v in z]
Tq=ssym.tensor()
def full(zm): return [zm[c] for c in colmap]
def residual(zm):
    x=full(zm); U=[[x[a*r+t] for t in range(r)] for a in range(10)]; V=[[x[10*r+b*r+t] for t in range(r)] for b in range(10)]; W=[[x[20*r+c*r+t] for t in range(r)] for c in range(16)]
    out=[]
    for a in range(10):
        for b in range(10):
            ub=[U[a][t]*V[b][t] for t in range(r)]
            for c in range(16):
                out.append(mp.fsum(ub[t]*W[c][t] for t in range(r))-Tq[a][b][c])
    return out
idx=np.where(free)[0]; t0=time.time()
for it in range(12):
    res=residual(zm); mx=max(abs(v) for v in res)
    print(it,"max residual",mp.nstr(mx,5),f"{time.time()-t0:.0f}s",flush=True)
    if mx<mp.mpf(10)**(-80): break
    J=(jac(np.array([float(v) for v in full(zm)]),r)@P)[:,idx]
    rd=np.array([float(v) for v in res]); dz=np.linalg.lstsq(J,-rd,rcond=1e-12)[0]
    for k,i in enumerate(idx): zm[i]+=mp.mpf(float(dz[k]))
import pickle; pickle.dump([str(v) for v in zm],open("hp_z.pkl","wb"))
