"""T(A,B)=AB for symmetric 4x4 A,B (10 x 10 x 16), built from the definition. Standard library only.
A = sum_a x[a] S_a, B = sum_b y[b] S_b, S_(i,j)=E_ij+E_ji (i<j), S_(i,i)=E_ii, pairs in row-major order i<=j.
Output coordinate c = 4*i + j of (AB)_ij."""
SYM=[(i,j) for i in range(4) for j in range(i,4)]
def symm(k):
    M=[[0]*4 for _ in range(4)]; i,j=SYM[k]; M[i][j]=1; M[j][i]=1; return M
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
