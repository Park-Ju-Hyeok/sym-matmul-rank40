import numpy as np, sys, time, itertools
import ssym
from kill import jac, T, unpack, pack
SYM=ssym.SYM; sidx={p:k for k,p in enumerate(SYM)}
def permA(s):  # perm of the 10 sym coordinates
    return [sidx[tuple(sorted((s[i],s[j])))] for (i,j) in SYM]
def permC(s): return [4*s[i]+s[j] for i in range(4) for j in range(4)]
def compose(p,q): return [p[q[i]] for i in range(len(p))]
def gen_group(gens):
    G={tuple(range(4))}; fr=list(G)
    while fr:
        g=fr.pop()
        for h in gens:
            k=tuple(h[g[i]] for i in range(4))
            if k not in G: G.add(k); fr.append(k)
    return sorted(G)
def rho(perm,x):  # (rho x)[perm[a]] = x[a]
    y=np.zeros_like(x); y[perm]=x; return y
# check invariance of T
for s in itertools.permutations(range(4)):
    pa=permA(s); pc=permC(s)
    Tp=np.zeros_like(T); 
    Tp[np.ix_(pa,pa,pc)]=T
    assert np.allclose(Tp,T)
def build(G,f,fixed):
    """f free orbits (|G| terms each), fixed = number of G-invariant terms. returns P (r*36 x nvar), r"""
    m=len(G); r=m*f+fixed
    # coordinate-orbit bases for invariant vectors
    def inv_basis(perms,n):
        seen=set(); B=[]
        for i in range(n):
            if i in seen: continue
            orb={p[i] for p in perms}; seen|=orb; v=np.zeros(n); v[list(orb)]=1; B.append(v)
        return np.array(B)
    PA=[permA(g) for g in G]; PC=[permC(g) for g in G]
    BA=inv_basis(PA,10); BC=inv_basis(PC,16)
    cols=[]; nv=f*36+fixed*(len(BA)*2+len(BC))
    P=np.zeros((r*36,nv)); c0=0; t=0
    def setcol(t,part,vec_col_fn,c): pass
    # variable layout of full x: U (10,r) flat, V (10,r), W (16,r)
    def Uidx(a,t): return a*r+t
    def Vidx(b,t): return 10*r+b*r+t
    def Widx(c,t): return 20*r+c*r+t
    for o in range(f):
        for part,(n,idxf,perms) in enumerate(((10,Uidx,PA),(10,Vidx,PA),(16,Widx,PC))):
            for k in range(n):
                e=np.zeros(n); e[k]=1
                for gi,pm in enumerate(perms):
                    y=rho(pm,e)
                    for a in np.nonzero(y)[0]: P[idxf(a,o*m+gi),c0]=y[a]
                c0+=1
    for q in range(fixed):
        tt=m*f+q
        for (idxf,B) in ((Uidx,BA),(Vidx,BA),(Widx,BC)):
            for vec in B:
                for a in np.nonzero(vec)[0]: P[idxf(a,tt),c0]=vec[a]
                c0+=1
    assert c0==nv
    return P,r
def lm_red(P,r,z,maxit=300):
    def full(z): return P@z
    def res(z):
        U,V,W=unpack(full(z),r); return (np.einsum('ar,br,cr->abc',U,V,W)-T).ravel()
    mu=1e-1; f=res(z); e=f@f
    for it in range(maxit):
        J=jac(full(z),r)@P; g=J.T@f; H=J.T@J; ok=False
        for _ in range(12):
            dz=np.linalg.solve(H+mu*np.eye(len(z)),-g); zn=z+dz; fn=res(zn); en=fn@fn
            if en<e: z,f,e=zn,fn,en; mu=max(mu/3,1e-12); ok=True; break
            mu*=4
        if not ok or e<1e-26: break
    return z,np.sqrt(e)
GROUPS={"V4":[(1,0,3,2),(2,3,0,1)],"Z4":[(1,2,3,0)],"Z3":[(1,2,0,3)],"Z2a":[(1,0,3,2)],"Z2b":[(1,0,2,3)],"S3":[(1,2,0,3),(1,0,2,3)],"A4":[(1,2,0,3),(1,0,3,2)]}
if __name__=="__main__":
    name=sys.argv[1]; f=int(sys.argv[2]); fixed=int(sys.argv[3]); starts=int(sys.argv[4]); budget=float(sys.argv[5])
    G=gen_group(GROUPS[name]); P,r=build(G,f,fixed); print(name,"|G|",len(G),"r",r,"nvar",P.shape[1],flush=True)
    rng=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 0); t0=time.time()
    for s in range(starts):
        z=rng.standard_normal(P.shape[1])*0.5; z,e=lm_red(P,r,z)
        print(" start",s,"err %.2e"%e,"maxabs %.2f"%abs(P@z).max(),f"{time.time()-t0:.0f}s",flush=True)
        if e<1e-9: np.save(f"eq_{name}_{r}_{s}.npy",P@z); print("FOUND",name,r)
        if time.time()-t0>budget: break
