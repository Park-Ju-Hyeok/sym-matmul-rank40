import numpy as np, sys, time
from kill import *
r=32; n=r*36
def lm_mask(x,free,maxit=40):
    # free: boolean mask of variables that may move; others fixed at current value
    x=x.copy()
    def res(x):
        U,V,W=unpack(x,r); return (np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
    mu=1e-6; f=res(x); e=f@f; idx=np.where(free)[0]
    for it in range(maxit):
        J=jac(x,r)[:,idx]; g=J.T@f; H=J.T@J; ok=False
        for _ in range(10):
            dx=np.linalg.solve(H+mu*np.eye(len(idx)),-g); xn=x.copy(); xn[idx]+=dx; fn=res(xn); en=fn@fn
            if en<e: x,f,e=xn,fn,en; mu=max(mu/3,1e-14); ok=True; break
            mu*=4
        if not ok or e<1e-26: break
    return x,np.sqrt(e)
def greedy(x,budget,seed=0):
    rng=np.random.default_rng(seed)
    free=np.ones(n,bool); t0=time.time(); frozen=0
    batch=8; cand_fail=set()
    while time.time()-t0<budget:
        order=[i for i in np.argsort(abs(x)) if free[i] and i not in cand_fail]
        if not order: break
        b=order[:batch]
        y=x.copy(); y[b]=0; f2=free.copy(); f2[b]=False
        y,e=lm_mask(y,f2)
        if e<1e-11:
            x,free=y,f2; frozen+=len(b); batch=min(batch*2,64)
            print(f"froze {frozen} zeros, err {e:.1e}, batch {batch}, t={time.time()-t0:.0f}s",flush=True)
        else:
            if batch>1: batch=max(1,batch//2)
            else: cand_fail.add(b[0])
    return x,free
if __name__=="__main__":
    x=np.load("cur_s1_32.npy"); x=lm(x,r,maxit=200)
    x,free=greedy(x,float(sys.argv[1]))
    np.save("zero32.npy",x); np.save("zero32_free.npy",free)
    print("zeros:",(~free).sum(),"nonzeros:",(abs(x)>1e-9).sum(),"err",err(x,r))
