import numpy as np, sys, time, glob
from equiv import *
G=gen_group(GROUPS["V4"]); f=9; P,r=build(G,f,0)
def res(z):
    U,V,W=unpack(P@z,r); return (np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
def lm_m(z,free,maxit=40):
    z=z.copy(); idx=np.where(free)[0]; mu=1e-6; fr=res(z); e=fr@fr
    for it in range(maxit):
        J=(jac(P@z,r)@P)[:,idx]; g=J.T@fr; H=J.T@J; ok=False
        for _ in range(10):
            dz=np.linalg.solve(H+mu*np.eye(len(idx)),-g); zn=z.copy(); zn[idx]+=dz; fn=res(zn); en=fn@fn
            if en<e: z,fr,e=zn,fn,en; mu=max(mu/3,1e-14); ok=True; break
            mu*=4
        if not ok or e<1e-26: break
    return z,np.sqrt(e)
x=np.load(sorted(glob.glob("eq_V4_36_*.npy"))[0]); z=np.linalg.lstsq(P,x,rcond=None)[0]; z,e=lm_m(z,np.ones(len(z),bool),100)
J=jac(P@z,r)@P; s=np.linalg.svd(J,compute_uv=False); k=len(z)-(s>1e-7*s[0]).sum()
print("reduced vars",len(z),"err",e,"kernel dim",k,"(per-orbit scalings: 18)",flush=True)
free=np.ones(len(z),bool); t0=time.time(); batch=8; failed=set(); budget=float(sys.argv[1])
while time.time()-t0<budget:
    order=[i for i in np.argsort(abs(z)) if free[i] and i not in failed]
    if not order: break
    b=order[:batch]; y=z.copy(); y[b]=0; f2=free.copy(); f2[b]=False; y,e=lm_m(y,f2)
    if e<1e-11: z,free=y,f2; batch=min(batch*2,32); print(f"zeros {(~free).sum()} err {e:.1e} t={time.time()-t0:.0f}s",flush=True)
    else:
        if batch>1: batch//=2
        else: failed.add(b[0])
np.save("zero_red_z.npy",z); np.save("zero_red_free.npy",free)
J=(jac(P@z,r)@P)[:,free]; s=np.linalg.svd(J,compute_uv=False); print("final zeros",(~free).sum(),"free vars",free.sum(),"kernel of remaining",free.sum()-(s>1e-7*s[0]).sum(),"err",np.linalg.norm(res(z)))
