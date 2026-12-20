# Verification artifacts

Scripts are in `code/`, run logs in `logs/`, the history of the search (incl. dead ends) in `report_search_2026-12-20.md`.
Run everything: `bash verification/run_all.sh` (about 2 minutes). `verify_r40.py`, `koszul_scan.py`, `koszul_exhaustive19.py` need only the Python standard library;
`strassen49.py` and `check_numeric_r32.py` need `numpy`, `verify_r31_hp.py` needs `mpmath` (all optional).

## What was re-run (2026-12-20 KST = 2026-12-19T19:26Z, see `logs/environment.txt`; Python 3.12.3) — all reproduced

| Script | Result | Log |
|---|---|---|
| `verify_r40.py` | rank-40 decomposition (`data/symsym_r40.json`): 1600/1600 coefficient identities exact over ℚ (all coefficients are integers, so valid over every commutative ring); nonzeros 88 / 64 / 64 in `U` / `V` / `W` | `logs/verify_r40_py.log` |
| `strassen49.py` (numpy) | Strassen⊗Strassen (49 products) restricted to Sym₄×Sym₄ equals `T` exactly | `logs/strassen49_py.log` |
| `koszul_scan.py 9000` | multi-Koszul flattenings with dimension ceiling > 16 and larger side ≤ 9000: 208 candidates, best bound **18**, reached by 96 of them (e.g. u = (9,5,0): 2520 × 3360, rank 2160 mod 2³¹−1 and mod 1000003, multiplier 126, 17·126 = 2142 < 2160) | `logs/koszul_scan_py_9000.log` |
| `koszul_exhaustive19.py` | all 112 index triples with ceiling > 18 (the only ones that could give 19; larger side ≤ 3360): largest rank/multiplier **17.5** (u = (9,6,0) and duals), so no bound 19 in this family; the two primes agree everywhere | `logs/koszul_exhaustive19_py.log` |
| `verify_r31_hp.py` (mpmath) | 31-term decomposition (`data/symsym_r31_Z3_hp.json`): max residual over 1600 entries 9.7e-94 in 100-digit arithmetic, largest coefficient 3.39 — **numerical [N], not an exact certificate** | `logs/verify_r31_hp_py.log` |
| `check_numeric_r32.py` (numpy) | floating-point 32-term solution: max residual 1.7e-14, largest coefficient 3.68 — not a certificate | `logs/check_numeric_r32_py.log` |
| `../scripts/sanity_check.py` | floating-point check of the 40-term algorithm (worst error ~1e-15) — **not** a certificate | `logs/sanity_check_py.log` |

`verify_r40.py`, `koszul_scan.py` and `koszul_exhaustive19.py` build `T` from the definition `A·B` (`common.py`); none reads a coefficient from the search code.

## What was NOT re-run / not claimed

- The search in `../search/` (penalty elimination, symmetric searches, sparsification, high-precision refinement). It was run interactively on 2026-12-19/20 on one CPU core; its intermediate state files are not archived, so it is a record, not a one-command reproduction (`descend.py` is seeded and reproduces the beginning of the descent from `data/symsym_r40.json`).
- Any **exact (rational) decomposition with fewer than 40 terms**: none obtained. The numerical 31- and 32-term solutions have irrational-looking coefficients; sparsification and rounding failed; the isolated V₄ 36-term point was refined to 90 digits and is not algebraic of degree ≤ 12 with height ≤ 10⁵ in the tested coordinates.
- A rigorous existence proof (e.g. interval Newton–Kantorovich) for the 31-term solution: not done. So R ≤ 31 is [N], valid only as "numerically verified", and is not claimed over ℚ.
- Exact ranks over ℚ of the Koszul flattenings: only ranks modulo two primes were computed (a rank modulo a prime is a lower bound for the rank over ℚ, so the bound 18 is valid; the exhaustive check "no bound 19" is modulo primes only).
- Comparison with the literature for this tensor format: **not done**. The 48-multiplication algorithm for general 4×4 matrices (arXiv:2506.13242) was cited from its title and abstract only.
- Lower bounds above 18 by methods other than multi-Koszul flattenings (Young flattenings etc.).

## To finish

1. Obtain an exact decomposition with fewer than 40 terms (a structured, small-height point of the numerical solution families; other subgroups, other fields such as ℚ(√2), ℚ(√6)).
2. Rigorous existence proof for the 31-term solution, so that [N] becomes a theorem over ℝ.
3. Literature search for the best known rank of `Sym(4) × Sym(4) → M₄` and related structured formats.
4. Lower bounds above 18 (Young flattenings).
5. Archive the search state or turn `search/` into a seeded one-command pipeline.
