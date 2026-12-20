import numpy as np, mpmath as mp
from equiv import *
G=gen_group(GROUPS["V4"]); P,r=build(G,9,0)
z=np.load("zero_red_z.npy"); x=P@z; U,V,W=unpack(x,r)
mp.mp.dps=15
def ratios(M):
    out=[]
    for t in range(M.shape[1]):
        col=M[:,t]; nz=np.where(abs(col)>1e-8)[0]
        if len(nz)<2: continue
        i0=nz[np.argmax(abs(col[nz]))]
        for j in nz:
            if j!=i0: out.append(col[j]/col[i0])
    return out
for name,M in (("U",U),("V",V),("W",W)):
    rs=ratios(M); cnt={1:0,2:0,3:0,4:0,0:0}; ex=[]
    for v in rs:
        found=0
        for deg in (1,2,3,4):
            p=mp.findpoly(v,deg,maxcoeff=60,tol=1e-9)
            if p: found=deg; 
            if p: 
                if len(ex)<6: ex.append((round(float(v),6),p))
                break
        cnt[found]+=1
    print(name,"ratios:",len(rs),"identified by degree (0=none):",cnt)
    print("   examples:",ex[:4])
