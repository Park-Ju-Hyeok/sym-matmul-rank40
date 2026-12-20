import numpy as np, sys, time
from kill import *
r=32; x=np.load("cur_s1_32.npy")
x=lm(x,r,maxit=100); print("polished err",err(x,r),flush=True)
def lm_w(x,r,wts,lam,mask=None,maxit=25):
    n=len(x)
    def res(x):
        U,V,W=unpack(x,r); f=(np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
        return np.concatenate([f,np.sqrt(lam*wts)*x])
    mu=1e-3; f=res(x); e=f@f
    P=np.diag(np.sqrt(lam*wts))
    for it in range(maxit):
        J=np.vstack([jac(x,r),P]); 
        if mask is not None: J=J*mask[None,:]
        g=J.T@f; H=J.T@J; ok=False
        for _ in range(12):
            dx=np.linalg.solve(H+mu*np.eye(n),-g); xn=x+dx; fn=res(xn); en=fn@fn
            if en<e: x,f,e=xn,fn,en; mu=max(mu/3,1e-12); ok=True; break
            mu*=4
        if not ok: break
    return x
t0=time.time(); eps=1.0
for rd in range(40):
    w=1/(np.abs(x)+eps); w=w/w.max()*1.0
    x=lm_w(x,r,w,lam=1e-3*(1+rd/5))
    eps=max(eps*0.8,1e-3)
    nz=(np.abs(x)>1e-4).sum()
    if rd%5==4: print(rd,"err",f"{err(x,r):.2e}","nonzeros",nz,"of",len(x),f"{time.time()-t0:.0f}s",flush=True)
    if time.time()-t0>240: break
np.save("sparse32.npy",x)
mask=(np.abs(x)>1e-4)
y=x*mask; y=lm(y,r,maxit=50) # note: no mask in this lm; check separately
print("after thresholding+refit: err",err(x*mask,r))
