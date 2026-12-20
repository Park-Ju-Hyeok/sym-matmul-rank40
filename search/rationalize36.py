import numpy as np, json
from fractions import Fraction as F
from equiv import *
G=gen_group(GROUPS["V4"]); f=9; P,r=build(G,f,0)
z=np.load("zero_red_z.npy"); free=np.load("zero_red_free.npy")
x=P@z; U,V,W=unpack(x,r); U=U.copy();V=V.copy();W=W.copy()
# gauge: per term, scale u and v so that their largest-|entry| equals 1 (sign positive); move scale to w
for t in range(r):
    for M in (U,V):
        i=np.argmax(abs(M[:,t])); s=M[i,t]; M[:,t]/=s; W[:,t]*=s
allv=np.concatenate([U.ravel(),V.ravel(),W.ravel()])
print("max |coef| after normalization:",abs(allv).max().round(3),"nonzeros U,V,W:",[(abs(M)>1e-9).sum() for M in (U,V,W)])
def rat(v,den=2000):
    fr=F(v).limit_denominator(den); return fr,abs(float(fr)-v)
bad=0; worst=0; dens=[]
Rs=[]
for M in (U,V,W):
    Rm=[]
    for v in M.ravel():
        fr,d=rat(v); worst=max(worst,d); dens.append(fr.denominator); Rm.append(fr)
    Rs.append(np.array(Rm,dtype=object).reshape(M.shape))
print("worst rounding distance:",worst,"| max denominator:",max(dens),"| #entries with den>1:",sum(1 for d in dens if d>1))
Ur,Vr,Wr=Rs
Tq=ssym.tensor(); badc=0
for a in range(10):
    for b in range(10):
        for c in range(16):
            if sum(Ur[a,t]*Vr[b,t]*Wr[c,t] for t in range(r))!=Tq[a][b][c]: badc+=1
print("exact identity failures with rounded rationals (of 1600):",badc)
if badc==0:
    json.dump({"U":[[str(Ur[a,t]) for a in range(10)] for t in range(r)],"V":[[str(Vr[b,t]) for b in range(10)] for t in range(r)],"W":[[str(Wr[c,t]) for c in range(16)] for t in range(r)]},open("symsym_r36_exact.json","w")); print("SAVED exact rank-36 decomposition")
