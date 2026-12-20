# Changelog

## 0.1.0 — 2026-12-20
First version.
- **R(T) ≤ 40** with integer coefficients (`data/symsym_r40.json`), from `AB = Σ c_k(A) v_k (B v_k)ᵀ`; exact check `verification/code/verify_r40.py` (1600/1600 identities). Earlier restriction of Strassen⊗Strassen: R ≤ 49.
- **R(T) ≥ 18** from the multi-factor Koszul flattening u = (9,5,0) (rank 2160 mod 2³¹−1 and mod 1000003, multiplier 126); exhaustive check that no multi-Koszul flattening of the family gives 19 (`koszul_exhaustive19.py`).
- **Numerical R ≤ 31** [N]: Z₃-invariant 31-term decomposition, residual < 1e-90 (`data/symsym_r31_Z3_hp.json`, `verify_r31_hp.py`); further floating-point solutions with 32 (two unconstrained runs, one Z₄-invariant) and 36 (V₄-invariant) terms. No exact (rational) certificate below 40; exactification attempts documented in the paper (Section 5) and in `verification/report_search_2026-12-20.md`.
- Layout, README, CITATION, license and integrity files follow the layout of `skew-sym-matmul-rank24` v0.3.0. No DOI assigned yet.
