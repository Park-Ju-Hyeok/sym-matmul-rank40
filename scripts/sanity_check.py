#!/usr/bin/env python3
"""Floating-point sanity check (NOT a certificate; see verification/code/verify_r40.py).

Applies the stored rank-40 algorithm to random real symmetric matrices with ordinary floats and compares with A@B.
Also prints multiplication counts: 40 (this algorithm) versus 49 (Strassen x Strassen restricted, Proposition 3) versus 64 (schoolbook 4x4).
"""
import json, random
from pathlib import Path
from fractions import Fraction
d = json.load(open(Path(__file__).resolve().parents[1] / "data" / "symsym_r40.json"))
U, V, W = ([[float(Fraction(s)) for s in row] for row in d[k]] for k in "UVW")
SY = [(i, j) for i in range(4) for j in range(i, 4)]
rnd = random.Random(1); worst = 0.0
for _ in range(1000):
    x = [rnd.uniform(-1, 1) for _ in range(10)]; y = [rnd.uniform(-1, 1) for _ in range(10)]
    A = [[0.0] * 4 for _ in range(4)]; B = [[0.0] * 4 for _ in range(4)]
    for v, (i, j) in zip(x, SY): A[i][j] = A[j][i] = v
    for v, (i, j) in zip(y, SY): B[i][j] = B[j][i] = v
    C = [sum(A[i][k] * B[k][j] for k in range(4)) for i in range(4) for j in range(4)]
    out = [0.0] * 16
    for t in range(40):
        p = sum(U[t][a] * x[a] for a in range(10)) * sum(V[t][b] * y[b] for b in range(10))
        for c in range(16): out[c] += p * W[t][c]
    worst = max(worst, max(abs(o - e) for o, e in zip(out, C)))
print(f"worst abs error over 1000 random float products: {worst:.2e}")
print("multiplications: 40 (this algorithm) | 49 (Strassen x Strassen restricted, Proposition 3) | 64 (schoolbook 4x4)")
