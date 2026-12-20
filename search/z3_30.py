import numpy as np, time
from lmpen import *
G=gen_group(GROUPS["Z3"]); P,r=build(G,10,1)
x=np.load("cur_s9_31.npy"); z=np.linalg.lstsq(P,x,rcond=None)[0]; z=lm_pen(P,r,z,maxit=60)
print("start r",r,"err",errz(P,r,z),"nvar",len(z),flush=True)
nfix=len(z)-360; sl=slice(360,len(z)); P0,r0=build(G,10,0)
rng=np.random.default_rng(5); t0=time.time(); found=False
for trial in range(6):
    zz=z+(0.1*rng.standard_normal(len(z)) if trial else 0); zz=lm_pen(P,r,zz,maxit=80)
    for lam in (1e-3,1e-2,1e-1,1.0,10.0):
        zz=lm_pen(P,r,zz,sl,lam,maxit=50)
        if np.linalg.norm(zz[sl])<1e-3: break
    print(f" trial {trial} lam {lam} |fixed|={np.linalg.norm(zz[sl]):.1e} err={errz(P,r,zz):.1e} t={time.time()-t0:.0f}s",flush=True)
    if np.linalg.norm(zz[sl])<1e-3:
        z0=lm_pen(P0,r0,zz[:360],maxit=100); e=errz(P0,r0,z0); print("  after drop r=30 err",e)
        if e<1e-9: np.save("z3_30.npy",P0@z0); print("FOUND Z3 r=30"); found=True; break
    if time.time()-t0>240: break
