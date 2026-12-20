import numpy as np, sys, time, json
from fractions import Fraction as F
from equiv import *
name,f,fixed,fn,budget=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],float(sys.argv[5])
G=gen_group(GROUPS[name]); P,r=build(G,f,fixed)
def res(z):
    U,V,W=unpack(P@z,r); return (np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
def lm_m(z,free,maxit=40):
    z=z.copy(); idx=np.where(free)[0]; mu=1e-6; fr=res(z); e=fr@fr
    for it in range(maxit):
        J=(jac(P@z,r)@P)[:,idx]; g=J.T@fr; H=J.T@J; ok=False
        for _ in range(10):
            dz=np.linalg.solve(H+mu*np.eye(len(idx)),-g); zn=z.copy(); zn[idx]+=dz; fnn=res(zn); en=fnn@fnn
            if en<e: z,fr,e=zn,fnn,en; mu=max(mu/3,1e-14); ok=True; break
            mu*=4
        if not ok or e<1e-26: break
    return z,np.sqrt(e)
x=np.load(fn); z=np.linalg.lstsq(P,x,rcond=None)[0]; z,e=lm_m(z,np.ones(len(z),bool),100)
J=jac(P@z,r)@P; s=np.linalg.svd(J,compute_uv=False); print(name,"r",r,"vars",len(z),"err %.1e"%e,"kernel dim",len(z)-(s>1e-7*s[0]).sum(),flush=True)
free=np.ones(len(z),bool); t0=time.time(); batch=8; failed=set()
while time.time()-t0<budget:
    order=[i for i in np.argsort(abs(z)) if free[i] and i not in failed]
    if not order: break
    b=order[:batch]; y=z.copy(); y[b]=0; f2=free.copy(); f2[b]=False; y,e=lm_m(y,f2)
    if e<1e-11: z,free=y,f2; batch=min(batch*2,32)
    else:
        if batch>1: batch//=2
        else: failed.add(b[0])
J=(jac(P@z,r)@P)[:,free]; s=np.linalg.svd(J,compute_uv=False)
print("zeros",(~free).sum(),"free",free.sum(),"remaining kernel",free.sum()-(s>1e-7*s[0]).sum(),"err %.1e"%np.linalg.norm(res(z)),flush=True)
U,V,W=unpack(P@z,r); U=U.copy();V=V.copy();W=W.copy()
for t in range(r):
    for M in (U,V):
        i=np.argmax(abs(M[:,t])); sc=M[i,t]; M[:,t]/=sc; W[:,t]*=sc
for den in (12,60,2000):
    worst=0; R=[]
    for M in (U,V,W):
        Rm=np.empty(M.shape,dtype=object)
        for idx,v in np.ndenumerate(M):
            fr=F(float(v)).limit_denominator(den); worst=max(worst,abs(float(fr)-v)); Rm[idx]=fr
        R.append(Rm)
    Tq=ssym.tensor(); bad=sum(1 for a in range(10) for b in range(10) for c in range(16) if sum(R[0][a,t]*R[1][b,t]*R[2][c,t] for t in range(r))!=Tq[a][b][c])
    print(f" den<={den}: worst rounding {worst:.1e}, identity failures {bad}/1600")
    if bad==0:
        json.dump({"U":[[str(R[0][a,t]) for a in range(10)] for t in range(r)],"V":[[str(R[1][b,t]) for b in range(10)] for t in range(r)],"W":[[str(R[2][c,t]) for c in range(16)] for t in range(r)]},open(f"exact_{name}_{r}.json","w")); print("EXACT FOUND"); break
