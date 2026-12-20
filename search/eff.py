import numpy as np, sys, time
from equiv import *
name,f,fixed,starts,budget,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6])
G=gen_group(GROUPS[name]); P,r=build(G,f,fixed); rng=np.random.default_rng(seed); t0=time.time(); best=99; n_ok=0
print(name,"f",f,"fixed",fixed,"r",r,"nvar",P.shape[1],flush=True)
for s in range(starts):
    z=rng.standard_normal(P.shape[1])*0.5; z,e=lm_red(P,r,z)
    if e<1e-9:
        x=P@z; U,V,W=unpack(x,r); nrm=[np.linalg.norm(U[:,t])*np.linalg.norm(V[:,t])*np.linalg.norm(W[:,t]) for t in range(r)]
        van=sum(1 for v in nrm if v<1e-6); n_ok+=1; best=min(best,r-van)
        print(f" start {s}: solved, vanished terms {van} -> effective rank {r-van}",flush=True)
        if r-van<=30: np.save(f"eff_{name}_{r-van}_{s}.npy",x)
    if time.time()-t0>budget: break
print(" solved",n_ok,"of",s+1,"| best effective rank",best if n_ok else None)
