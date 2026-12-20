import numpy as np
from equiv import *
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
