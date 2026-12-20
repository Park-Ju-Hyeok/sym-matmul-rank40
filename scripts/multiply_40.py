#!/usr/bin/env python3
"""Minimal usage example: multiply two symmetric 4x4 matrices with 40 products (exact rational arithmetic)."""
import json
from fractions import Fraction as F
from pathlib import Path
SY = [(i, j) for i in range(4) for j in range(i, 4)]
d = json.load(open(Path(__file__).resolve().parents[1] / "data" / "symsym_r40.json"))
U, V, W = ([[F(s) for s in row] for row in d[k]] for k in "UVW")      # rows = terms (40 x 10, 40 x 10, 40 x 16)
def sym(c):
    M = [[F(0)] * 4 for _ in range(4)]
    for v, (i, j) in zip(c, SY): M[i][j] = M[j][i] = v
    return M
def multiply_40(x, y):
    out = [F(0)] * 16
    for t in range(40):
        p = sum(U[t][a] * x[a] for a in range(10)) * sum(V[t][b] * y[b] for b in range(10))   # the t-th product
        for c in range(16): out[c] += p * W[t][c]
    return out
x = [F(1), F(2), F(-3), F(0), F(5), F(1, 2), F(4), F(-1), F(2), F(7)]       # coordinates of A (10)
y = [F(i + 1) for i in range(10)]                                          # coordinates of B (10)
C = multiply_40(x, y); A, B = sym(x), sym(y)
ref = [sum(A[i][k] * B[k][j] for k in range(4)) for i in range(4) for j in range(4)]
print("C (40 products):", [str(v) for v in C])
print("equals A@B:", C == ref)
