from fractions import Fraction as F
from itertools import combinations, product
from math import comb, ceil
import sys
SYM=[(i,j) for i in range(4) for j in range(i,4)]
def symm(k):
    M=[[0]*4 for _ in range(4)]
    i,j=SYM[k]; M[i][j]=1; M[j][i]=1; return M
def tensor():
    T=[[[0]*16 for _ in range(10)] for _ in range(10)]
    for a in range(10):
        A=symm(a)
        for b in range(10):
            B=symm(b)
            for i in range(4):
                for j in range(4):
                    T[a][b][4*i+j]=sum(A[i][k]*B[k][j] for k in range(4))
    return T
DIMS=(10,10,16)
def f(u): return u if u>=0 else -u-1
def fa(n,u,x,I):
    if u>=0:
        if x in I: return None
        return tuple(sorted(I+(x,))), (-1)**sum(1 for i in I if i>x)
    if x not in I: return None
    p=I.index(x); return I[:p]+I[p+1:], (-1)**p
def rank_mod(rows,q):
    piv={};rk=0
    for src in rows:
        row={j:v%q for j,v in src.items() if v%q}
        while row:
            j=min(row)
            if j in piv:
                pr=piv[j];fc=row[j]
                for k,v in pr.items():
                    nv=(row.get(k,0)-fc*v)%q
                    if nv: row[k]=nv
                    else: row.pop(k,None)
            else:
                inv=pow(row[j],-1,q); piv[j]={k:v*inv%q for k,v in row.items()}; rk+=1; break
    return rk
def build(T,dims,us):
    S=[list(combinations(range(n),abs(u))) for n,u in zip(dims,us)]
    G=[list(combinations(range(n),abs(u+1))) for n,u in zip(dims,us)]
    src=list(product(*S)); tidx={J:k for k,J in enumerate(product(*G))}
    nz=[(a,b,c,T[a][b][c]) for a in range(dims[0]) for b in range(dims[1]) for c in range(dims[2]) if T[a][b][c]]
    rows=[]
    for I in src:
        row={}
        for a,b,c,v in nz:
            out=[];s=1
            for n,u,x,Ii in zip(dims,us,(a,b,c),I):
                r=fa(n,u,x,Ii)
                if r is None: break
                out.append(r[0]); s*=r[1]
            else:
                k=tidx[tuple(out)]; row[k]=row.get(k,0)+v*s
        rows.append(row)
    return rows
if __name__=="__main__":
    T=tensor(); dims=DIMS
    LIM=int(sys.argv[1]) if len(sys.argv)>1 else 3000
    res=[]
    for us in product(*(range(-n,n) for n in dims)):
        sd=td=mu=1
        for n,u in zip(dims,us):
            sd*=comb(n,abs(u)); td*=comb(n,abs(u+1)); mu*=comb(n-1,f(u))
        ceil_=min(sd,td)/mu
        if ceil_>16 and max(sd,td)<=LIM:
            rows=build(T,dims,us)
            rk=max(rank_mod(rows,q) for q in (2**31-1,1000003))
            res.append((ceil(rk/mu),rk,mu,us,sd,td,ceil_))
    res.sort(reverse=True)
    print("candidates:",len(res))
    for r in res[:10]: print(r)
