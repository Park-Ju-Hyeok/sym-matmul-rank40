import numpy as np, sys, time, glob
from equiv import *
name=sys.argv[1]; budget=float(sys.argv[2]); seed=int(sys.argv[3]); rng=np.random.default_rng(seed)
G=gen_group(GROUPS[name]); m=len(G)
def lm_pen(P,r,z,sl=None,lam=0.0,maxit=60):
    def res(z):
        U,V,W=unpack(P@z,r); f=(np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
        if sl is not None: f=np.concatenate([f,np.sqrt(lam)*z[sl]])
        return f
    mu=1e-2; f=res(z); e=f@f
    for it in range(maxit):
        J=jac(P@z,r)@P
        if sl is not None:
            Pn=np.zeros((len(z[sl]),len(z))); Pn[np.arange(len(z[sl])),np.arange(sl.start,sl.stop)]=np.sqrt(lam); J=np.vstack([J,Pn])
        g=J.T@f; H=J.T@J; ok=False
        for _ in range(12):
            dz=np.linalg.solve(H+mu*np.eye(len(z)),-g); zn=z+dz; fn=res(zn); en=fn@fn
            if en<e: z,f,e=zn,fn,en; mu=max(mu/3,1e-12); ok=True; break
            mu*=4
        if not ok or e<1e-26: break
    return z
def errz(P,r,z):
    U,V,W=unpack(P@z,r); return np.linalg.norm((np.einsum('ar,br,cr->abc',U,V,W)-T).ravel())
files=sorted(glob.glob(f"eqcur_{name}_s{seed}_*.npy"))
if files:
    z=np.load(files[-1]); f=len(z)//36
else:
    x=np.load(sys.argv[4]); f=len(x)//0 if False else 10
    P,r=build(G,f,0); z=np.linalg.lstsq(P,x,rcond=None)[0]; z=lm_pen(P,r,z+0.05*rng.standard_normal(len(z)),maxit=60)
P,r=build(G,f,0); print("start f",f,"r",r,"err",errz(P,r,z),flush=True)
t0=time.time(); fails=0
while time.time()-t0<budget:
    o=int(rng.integers(f)); zz=z.copy(); sl=slice(o*36,(o+1)*36); done=False
    for lam in (3e-3,3e-2,3e-1,1.0):
        zz=lm_pen(P,r,zz,sl,lam,maxit=40)
        if np.linalg.norm(zz[sl])<1e-3: break
    if np.linalg.norm(zz[sl])<1e-3:
        z2=np.delete(zz,np.arange(o*36,(o+1)*36)); f2=f-1; P2,r2=build(G,f2,0); z2=lm_pen(P2,r2,z2,maxit=100); e=errz(P2,r2,z2)
        if e<1e-9:
            z,f,P,r=z2,f2,P2,r2; fails=0; np.save(f"eqcur_{name}_s{seed}_{f:02d}.npy",z); np.save(f"eqfull_{name}_r{r}.npy",P@z)
            print(f"FOUND r={r} (f={f}) err {e:.1e} maxabs {abs(P@z).max():.1f} t={time.time()-t0:.0f}s",flush=True); continue
    fails+=1; print(f" fail orbit {o} (r={r}) err {errz(P,r,zz):.1e} fails={fails} t={time.time()-t0:.0f}s",flush=True)
