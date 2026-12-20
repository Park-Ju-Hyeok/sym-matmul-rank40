import numpy as np, sys, time, glob, re
from kill import *
seed=int(sys.argv[1]); budget=float(sys.argv[2]); rng=np.random.default_rng(seed)
files=sorted(glob.glob(f"cur_s{seed}_*.npy"),key=lambda f:int(re.findall(r'_(\d+)\.npy',f)[0]))
if files:
    x=np.load(files[0]); r=int(re.findall(r'_(\d+)\.npy',files[0])[0])
else:
    U,V,W=load40(); r=40; x=pack(U,V,W)+0.05*rng.standard_normal(40*36); x=lm(x,r,maxit=60)
print("start r",r,"err",err(x,r),flush=True)
t0=time.time(); fails=0
while time.time()-t0<budget:
    t=int(rng.integers(r)); xx=x.copy(); ok=False
    for lam in (3e-3,3e-2,3e-1):
        xx=lm(xx,r,pen=t,lam=lam,maxit=40)
        U_,V_,W_=unpack(xx,r); nt=np.linalg.norm(U_[:,t])*np.linalg.norm(V_[:,t])*np.linalg.norm(W_[:,t])
        if nt<1e-6: break
    if nt<1e-6:
        y,r2=drop(xx,r,t); y=lm(y,r2,maxit=100); e=err(y,r2)
        if e<1e-9:
            x,r=y,r2; fails=0
            import os
            for f in glob.glob(f"cur_s{seed}_*.npy"): os.remove(f)
            np.save(f"cur_s{seed}_{r}.npy",x)
            print(f"rank {r} err {e:.1e} maxabs {abs(x).max():.1f} t={time.time()-t0:.0f}s",flush=True); continue
    fails+=1
    if fails%5==0:
        xp=lm(x+0.15*rng.standard_normal(len(x)),r,maxit=150)
        if err(xp,r)<1e-9: x=xp
    print(f" fail term {t} (r={r}) err {err(xx,r):.1e} nt {nt:.1e} fails={fails} t={time.time()-t0:.0f}s",flush=True)
