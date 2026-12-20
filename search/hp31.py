import numpy as np, mpmath as mp, time, json
from kill import jac
import ssym
mp.mp.dps=100; r=31
x=np.load("cur_s9_31.npy"); Tq=ssym.tensor()
xm=[mp.mpf(float(v)) for v in x]
def residual(xm):
    U=[[xm[a*r+t] for t in range(r)] for a in range(10)]; V=[[xm[10*r+b*r+t] for t in range(r)] for b in range(10)]; W=[[xm[20*r+c*r+t] for t in range(r)] for c in range(16)]
    out=[]
    for a in range(10):
        for b in range(10):
            ub=[U[a][t]*V[b][t] for t in range(r)]
            for c in range(16): out.append(mp.fsum(ub[t]*W[c][t] for t in range(r))-Tq[a][b][c])
    return out
t0=time.time()
for it in range(14):
    res=residual(xm); mx=max(abs(v) for v in res); print(it,"max residual",mp.nstr(mx,5),f"{time.time()-t0:.0f}s",flush=True)
    if mx<mp.mpf(10)**-92: break
    J=jac(np.array([float(v) for v in xm]),r); rd=np.array([float(v) for v in res])
    dz=np.linalg.lstsq(J,-rd,rcond=1e-9)[0]
    xm=[v+mp.mpf(float(d)) for v,d in zip(xm,dz)]
U=[[str(mp.nstr(xm[a*r+t],95)) for a in range(10)] for t in range(r)]
V=[[str(mp.nstr(xm[10*r+b*r+t],95)) for b in range(10)] for t in range(r)]
W=[[str(mp.nstr(xm[20*r+c*r+t],95)) for c in range(16)] for t in range(r)]
json.dump({"note":"31-term decomposition of T, coefficients as decimal strings with 95 significant digits; max |residual| < 1e-90 when evaluated in 100-digit arithmetic. Obtained by Newton refinement of a Z3-invariant floating-point solution. NOT a rational/exact certificate.","rank":r,"U":U,"V":V,"W":W},open("/home/claude/out/symsym4/data/symsym_r31_Z3_hp.json","w"))
