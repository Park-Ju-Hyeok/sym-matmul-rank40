import numpy as np, json, sys, time
from fractions import Fraction
import ssym
T=np.array(ssym.tensor(),dtype=float)
def load40():
    d=json.load(open(__import__("pathlib").Path(__file__).resolve().parents[1]/"data"/"symsym_r40.json"))
    f=lambda M:np.array([[float(Fraction(s)) for s in r] for r in M]).T  # (dim,r)
    return f(d["U"]),f(d["V"]),f(d["W"])
def pack(U,V,W): return np.concatenate([U.ravel(),V.ravel(),W.ravel()])
def unpack(x,r): return x[:r*10].reshape(10,r),x[r*10:r*20].reshape(10,r),x[r*20:].reshape(16,r)
def jac(x,r):
    U,V,W=unpack(x,r); J=np.zeros((1600,r*36))
    Jp=np.einsum('br,cr->bcr',V,W).reshape(160,r)
    for a in range(10): J[a*160:(a+1)*160,a*r:(a+1)*r]=Jp
    Jv=np.einsum('ar,cr->acr',U,W)
    for b in range(10):
        idx=(np.arange(10)[:,None]*160+b*16+np.arange(16)[None,:]).ravel()
        J[idx,r*10+b*r:r*10+(b+1)*r]=Jv.reshape(160,r)
    Jw=np.einsum('ar,br->abr',U,V)
    for c in range(16):
        idx=(np.arange(10)[:,None]*160+np.arange(10)[None,:]*16+c).ravel()
        J[idx,r*20+c*r:r*20+(c+1)*r]=Jw.reshape(100,r)
    return J
def lm(x,r,pen=None,lam=0.0,maxit=100,tol=1e-26):
    # pen: term index with penalty lam*(|u|^2+|v|^2+|w|^2)
    def idxs(t): return np.concatenate([np.arange(10)*r+t,r*10+np.arange(10)*r+t,r*20+np.arange(16)*r+t])
    def res(x):
        U,V,W=unpack(x,r); f=(np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
        if pen is not None: f=np.concatenate([f,np.sqrt(lam)*x[idxs(pen)]])
        return f
    def jc(x):
        J=jac(x,r)
        if pen is not None:
            P=np.zeros((36,r*36)); P[np.arange(36),idxs(pen)]=np.sqrt(lam); J=np.vstack([J,P])
        return J
    mu=1e-3; f=res(x); e=f@f
    for it in range(maxit):
        J=jc(x); g=J.T@f; H=J.T@J
        ok=False
        for _ in range(12):
            dx=np.linalg.solve(H+mu*np.eye(len(x)),-g); xn=x+dx; fn=res(xn); en=fn@fn
            if en<e: x,f,e=xn,fn,en; mu=max(mu/3,1e-12); ok=True; break
            mu*=4
        if not ok or e<tol: break
    return x
def err(x,r):
    U,V,W=unpack(x,r); return np.linalg.norm((np.einsum('ar,br,cr->abc',U,V,W)-T).ravel())
def drop(x,r,t):
    U,V,W=unpack(x,r); k=[i for i in range(r) if i!=t]; return pack(U[:,k],V[:,k],W[:,k]),r-1
if __name__=="__main__":
    seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
    U,V,W=load40(); r=40
    # random gauge perturbation: random per-term balanced scaling + noise
    x=pack(U,V,W)+0.05*rng.standard_normal(40*36)
    x=lm(x,r,maxit=60); print("start err",err(x,r),flush=True)
    t0=time.time()
    for t in rng.permutation(r)[:int(sys.argv[2])]:
        xx=x.copy()
        for lam in (1e-3,1e-2,1e-1,1):
            xx=lm(xx,r,pen=t,lam=lam,maxit=40)
            U_,V_,W_=unpack(xx,r); nt=np.linalg.norm(U_[:,t])*np.linalg.norm(V_[:,t])*np.linalg.norm(W_[:,t])
            print(f" term {t} lam {lam} err {err(xx,r):.2e} termnorm {nt:.2e} t={time.time()-t0:.0f}s",flush=True)
        if nt<1e-3:
            y,r2=drop(xx,r,t); y=lm(y,r2,maxit=100); e=err(y,r2); print("  after drop: err",e)
            if e<1e-8: np.save(f"sol_{r2}_s{seed}.npy",y); print("FOUND rank",r2)
