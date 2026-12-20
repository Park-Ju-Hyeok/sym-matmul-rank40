# How the bounds were found (2026-12-19/20) — including dead ends

Everything below was done on one CPU core, interactively; times are rough.

## 1. Literature
Searches for the tensor rank of `Sym₄ × Sym₄ → M₄` found nothing for this format. A 48-multiplication algorithm for general 4×4 matrices exists (arXiv:2506.13242, read from title/abstract only); restricting it would give R ≤ 48. Not compared further.

## 2. Exact upper bounds
- Restricting Strassen⊗Strassen gives 49 (verified, `strassen49.py`); no term vanishes and no two terms can be merged.
- **Construction of 40:** `A = Σ c_k(A) v_k v_kᵀ` for the ten vectors `e_i`, `e_i+e_j` (a ℤ-basis of Sym₄), and `AB = Σ c_k(A) v_k (B v_k)ᵀ` for symmetric `B`: 10 × 4 products. Integer coefficients, verified (`verify_r40.py`).

## 3. Lower bounds
Flattening ranks (10, 10, 16) give 16. Multi-factor Koszul flattenings: u = (9,5,0) gives rank 2160, multiplier 126, bound 18. The scan of all candidates with ceiling > 16 and side ≤ 9000 (208) gives 18 at best; all 112 candidates with ceiling > 18 (side ≤ 3360) have rank/multiplier ≤ 17.5, so 19 is impossible in this family (mod-prime ranks).

## 4. Numerical search below 40
1. Random-start Levenberg–Marquardt does not even find rank 40 or 48 in a few hundred iterations (residual 1e-3…1e-2).
2. Warm start from the exact 40-term solution + penalty on one term + deletion: 40 → 32 within ~5 min (seed 1), 40 → 33 → 32 (seed 2); both then stall at 32 (≥ 9 further minutes of attempts with perturbation moves). Jacobian kernel dimensions 96 / 102 against gauge 80 (64 scalings + 16 from GL₄).
3. Sparsification (reweighted ℓ1: 65 zeros of 1152, residual 2e-3 after truncation; greedy zero forcing: 22 zeros in 250 s): no rational point.
4. Symmetric searches (permutation matrices are automorphisms of `T`; term set invariant under H ≤ S₄):
   V₄ — r = 40 and 36 found (2 of 35 starts for 36), r = 32 not found in 43 starts, orbit elimination from 40 failed 39 times;
   Z₄ — r = 32 found (12 starts); Z₃ — r = 32 found (9 starts) with a vanished invariant term → **31 terms** (residual 5.6e-14, max coefficient 3.39, kernel 95 vs gauge 78).
   Attempts at 28–30 terms with Z₃/Z₄ (8–12 starts each) ended with residual 0.06–0.4; deleting the remaining invariant term of the 31-term solution failed (residual ≈ 0.9); extra invariant terms (Z₃ with 4 or 5 of them, 9/5 and 8/8 variants): no effective rank below 31.
5. Exactification attempts: greedy zero forcing at V₄-36 (34 zeros, kernel = 18 scalings, isolated point), Z₄-32 (28 zeros, kernel 16 = scalings), Z₃-31 (10 zeros): rounding to rationals with denominator ≤ 2000 failed in all cases. A 90-digit Newton refinement of the V₄-36 point (residual 5e-89) and `findpoly` on 40 coordinate ratios (degree ≤ 12, height ≤ 1e5) identified only the ratio −1.
6. **High-precision 31-term data:** 100-digit Newton refinement of the Z₃ 31-term solution converges to residual < 1e-100 (data stored to 95 digits, verified < 1e-90 by `verify_r31_hp.py`).

## 5. Dead ends / lessons
- Random starts are far too weak below r ≈ 48 on one core; every success here came from a warm start from the exact 40-term solution or from a symmetry-reduced random start.
- Greedy zero forcing lands on generic isolated algebraic points of high degree, not on rational ones.
- Convergence of an overdetermined Gauss–Newton iteration to 1e-100 is strong evidence of an exact real solution, but it is not a proof.
