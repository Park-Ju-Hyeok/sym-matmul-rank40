import numpy as np, sys, time
from scipy.optimize import least_squares
import ssym
T=np.array(ssym.tensor(),dtype=float)
def run(r,seed,maxit=300):
    rng=np.random.default_rng(seed)
    x0=rng.standard_normal(r*36)*0.5
    def unpack(x):
        U=x[:r*10].reshape(10,r);V=x[r*10:r*20].reshape(10,r);W=x[r*20:].reshape(16,r);return U,V,W
    def res(x):
        U,V,W=unpack(x); return (np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
    def jac(x):
        U,V,W=unpack(x)
        J=np.zeros((1600,r*36))
        # d/dU[a',r]
        Jp=np.einsum('br,cr->bcr',V,W)  # (10,16,r)
        for a in range(10):
            J[(a*160):(a+1)*160, a*r:(a+1)*r]=Jp.reshape(160,r)
        Jv=np.einsum('ar,cr->acr',U,W)
        for b in range(10):
            idx=np.array([[a*160+b*16+c for c in range(16)] for a in range(10)]).ravel()
            J[idx, r*10+b*r:r*10+(b+1)*r]=Jv.reshape(160,r)
        Jw=np.einsum('ar,br->abr',U,V)
        for c in range(16):
            idx=np.array([[a*160+b*16+c for b in range(10)] for a in range(10)]).ravel()
            J[idx, r*20+c*r:r*20+(c+1)*r]=Jw.reshape(100,r)
        return J
    x=x0; lam=1e-1; reg=1e-4
    f=res(x); e=f@f
    for it in range(maxit):
        J=jac(x); g=J.T@f; H=J.T@J
        while True:
            try: dx=np.linalg.solve(H+lam*np.eye(len(x)),-g)
            except Exception: lam*=10; continue
            xn=x+dx; fn=res(xn); en=fn@fn
            if en<e: x,f,e=xn,fn,en; lam=max(lam/3,1e-12); break
            lam*=4
            if lam>1e8: break
        if lam>1e8 or e<1e-24: break
    return np.sqrt(e),x
if __name__=="__main__":
    r=int(sys.argv[1]); n=int(sys.argv[2])
    for seed in range(n):
        t=time.time(); e,x=run(r,seed,int(sys.argv[3]) if len(sys.argv)>3 else 300)
        print(r,seed,"err",e,"maxabs",abs(x).max(),f"{time.time()-t:.0f}s",flush=True)
        if e<1e-9: np.save(f"sol_{r}_{seed}.npy",x)
