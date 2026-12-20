import numpy as np, mpmath as mp, pickle
from equiv import *
mp.mp.dps=88
G=gen_group(GROUPS["V4"]); P,r=build(G,9,0); colmap=np.argmax(P!=0,axis=1)
zm=[mp.mpf(s) for s in pickle.load(open("hp_z.pkl","rb"))]
x=[zm[c] for c in colmap]
cols={"U":[[x[a*r+t] for a in range(10)] for t in range(r)],"V":[[x[10*r+b*r+t] for b in range(10)] for t in range(r)],"W":[[x[20*r+c*r+t] for c in range(16)] for t in range(r)]}
# distinct invariant ratios (within-vector), keep ~ 25 distinct values
seen=[]; 
for name,L in cols.items():
    for t,col in enumerate(L[:9]):   # one representative per orbit
        nz=[i for i in range(len(col)) if abs(col[i])>mp.mpf(10)**-20]
        i0=max(nz,key=lambda i:abs(col[i]))
        for j in nz:
            if j==i0: continue
            q=col[j]/col[i0]
            if not any(abs(q-s[0])<mp.mpf(10)**-30 or abs(q+s[0])<mp.mpf(10)**-30 for s in seen): seen.append((q,name,t,j,i0))
print("distinct ratios:",len(seen))
res={}
for q,name,t,j,i0 in seen[:40]:
    found=None
    for deg in range(1,13):
        p=mp.findpoly(q,deg,maxcoeff=10**5,tol=mp.mpf(10)**-60)
        if p: found=(deg,p); break
    res.setdefault(found[0] if found else 0,[]).append((name,t,j,i0,mp.nstr(q,12),found[1] if found else None))
for k in sorted(res): print("degree",k,"count",len(res[k]),"example",res[k][0])
