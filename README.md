# Bounds on the Tensor Rank of 4×4 Symmetric × Symmetric Matrix Multiplication: 18 ≤ R ≤ 40

**Author:** Park JuHyeok ([ORCID 0009-0003-7180-273X](https://orcid.org/0009-0003-7180-273X))  
**Status:** working draft · first version 2026-12-20  
**Paper:** [`paper/main.pdf`](paper/main.pdf) (source: [`paper/main.tex`](paper/main.tex))

## Abstract

Let `A` and `B` be 4×4 symmetric matrices (10 free entries each). The bilinear map `T(A,B) = AB` takes values in all of `M₄` (16 dimensions; unlike the skew×symmetric case there is no trace constraint).
We give an explicit decomposition of `T` into **40 rank-one terms with integer coefficients**, i.e. an algorithm computing `AB` with 40 non-scalar multiplications valid over every commutative ring:

```math
\bigl(AB\bigr)_c=\sum_{t=1}^{40}\Bigl(\sum_a U_{ta}x_a\Bigr)\Bigl(\sum_b V_{tb}y_b\Bigr)W_{tc},\qquad c=4i+j ,
```

coming from `AB = Σ_k c_k(A) v_k (B v_k)ᵀ` for symmetric `B`. A multi-factor Koszul-flattening computation gives `R(T) ≥ 18`. A numerical search finds decompositions with fewer terms (down to **31**, verified to 90 digits) that we could not turn into exact certificates.

## Main results

| | |
|---|---|
| Tensor | `T : Sym(4) × Sym(4) → M₄`, size 10 × 10 × 16 |
| Upper bound | **R(T) ≤ 40**, exact integer certificate: [`data/symsym_r40.json`](data/symsym_r40.json) |
| Lower bound | **R(T) ≥ 18** (multi-factor Koszul flattening Λ⁹A⊗Λ⁵B → Λ¹⁰A⊗Λ⁶B⊗C, 2520 × 3360, rank 2160 mod 2³¹−1 and mod 1000003, rank-one multiplier 126, 17·126 = 2142 < 2160, so ⌈2160/126⌉ = 18). All 112 multi-Koszul candidates that could give 19 have rank/multiplier ≤ 17.5, so this family gives no 19 |
| Earlier upper bound | R ≤ 49 by restricting Strassen⊗Strassen (verified; superseded) |
| Numerical (new, [N]) | **R(T) ≤ 31 over ℝ/ℂ, numerically**: a Z₃-invariant 31-term decomposition, residual < 1e-90 in 100-digit arithmetic: [`data/symsym_r31_Z3_hp.json`](data/symsym_r31_Z3_hp.json). Not a proof, not over ℚ |
| Other numerical solutions | floating-point: 32 terms without symmetry (two runs), 32 terms Z₄-invariant, 36 terms V₄-invariant, 31 terms Z₃-invariant ([`data/`](data/)); residual ≲ 1e-14 |
| Exactification (not achieved) | greedy zero forcing and rounding to rationals (denominator ≤ 2000) failed; the isolated V₄ 36-term point is not algebraic of degree ≤ 12 and height ≤ 1e5 in the tested coordinates |

The data file `symsym_r40.json` holds `U` (40×10), `V` (40×10), `W` (40×16) with **rows = terms**, as fraction strings (all integers). The numerical files hold floats, the `_hp` file 95-digit decimal strings.
Conventions: `A = Σ x_a S_a`, `B = Σ y_b S_b` with `S_(i,j) = E_ij + E_ji` (`i<j`), `S_(i,i) = E_ii`, pairs in row-major order `i ≤ j`; output entry `(AB)_ij` has index `4i+j`.

## Proof status — read this first

| Tag | Meaning | Where it applies |
|---|---|---|
| **[E]** | exact computer verification (rational arithmetic, or rank modulo primes where stated), reproducible with the Python standard library | R ≤ 40 over ℤ (1600/1600 identities); R ≤ 49 (numpy); multi-Koszul ranks mod 2³¹−1 and mod 1000003 ⇒ R ≥ 18; exhaustive check that no multi-Koszul flattening gives 19 (mod primes) |
| **[A]** | analytic argument written in the paper | the 40-term identity; multi-factor flattening inequality (Lemma 5) |
| **[N]** | high-precision numerical verification of an explicit decomposition: strong evidence, not a proof | 31-term decomposition (Proposition 7), residual < 1e-90, `verification/code/verify_r31_hp.py` |
| **[H]** | heuristic / exploratory, no claim depends on it | the search (`search/`); floating-point 31/32/36-term solutions; Jacobian kernel dimensions; failed exactification attempts |
| **[Open]** | not checked | an exact (rational) decomposition with fewer than 40 terms; a rigorous existence proof for the 31-term solution; comparison with the literature for this format (the reported 48-multiplication algorithm for general 4×4 matrices was not re-verified); lower bounds above 18 by other methods (Young flattenings); exact ranks over ℚ of the Koszul flattenings (only mod primes) |

Reproduction status: every script in `verification/code/` was run (Python 3.12.3, 2026-12-20 KST) and passes; logs are in `verification/logs/`.
**The search that found the numerical solutions is not a push-button pipeline** (its intermediate state is not archived); the certificate (`R ≤ 40`) and the bound `R ≥ 18` are what is reproducible exactly.
This is not a machine-checked formal proof, and I have **not** checked how these numbers compare with the literature for this format. Open items are in Section 6 of the paper.

## Repository layout

```
paper/main.tex                 LaTeX source
paper/main.pdf                 compiled paper
data/symsym_r40.json           the exact 40-term decomposition (integers)
data/symsym_r31_Z3_hp.json     31-term decomposition, 95 digits (numerical [N])
data/symsym_r3*_*numeric*.json floating-point decompositions (31, 32, 36 terms; not certificates)
scripts/sanity_check.py        floating-point sanity check (not a certificate)
scripts/multiply_40.py         usage example: A@B with 40 products (exact)
verification/code/             verification scripts (standard library; some need numpy / mpmath)
verification/logs/             run logs and environment
verification/run_all.sh        re-run everything (about 2 minutes)
verification/README.md         what was re-run / not re-run
verification/report_search_2026-12-20.md   how the numbers were found, incl. dead ends
search/                        exploratory search scripts (numpy / mpmath; not push-button), search/README.md lists every script
```

## Reproduce

```bash
# build the paper
cd paper && latexmk -pdf main.tex

# verify everything (stdlib for the core checks; numpy / mpmath optional)
bash verification/run_all.sh

# or one at a time
python3 verification/code/verify_r40.py               # R <= 40, 1600 exact identities
python3 verification/code/koszul_scan.py 9000         # R >= 18 (best bound of the scan)
python3 verification/code/koszul_exhaustive19.py      # no multi-Koszul flattening gives 19
python3 verification/code/verify_r31_hp.py            # 31-term decomposition, 100-digit residual (needs mpmath)

# use the algorithm
python3 scripts/multiply_40.py
```

`scripts/sanity_check.py` uses ordinary floating point; it is **not** a certificate. The certificate is `verify_r40.py`, which builds `T` directly from
the definition `AB` and checks all 1600 coefficient identities exactly.

## Citation

See [`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository* button). No Zenodo DOI has been assigned to this repository yet:

> Park JuHyeok. *Bounds on the tensor rank of 4×4 symmetric × symmetric matrix multiplication: 18 ≤ R ≤ 40* (v0.1.0, working draft). 2026.

## AI-assistance statement

This work was produced with substantial AI assistance. The construction of the 40-term identity, the Koszul-flattening scans, the numerical and symmetry-constrained searches, the
high-precision refinements, the verification scripts, the LaTeX note and this repository's structure were prepared with Claude (Anthropic). The author takes responsibility for the contents.
The paper has **not been peer reviewed**; the [E] claims rest on short scripts that readers should re-run, the [N] and [H] claims are numerical evidence only. Errors are possible — please open an issue if you find one.

## License

- **Code** (`scripts/`, `verification/code/`, `search/`): MIT — see [`LICENSE`](LICENSE).
- **Paper text** (`paper/`): CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/ (share and adapt with attribution to Park JuHyeok).
- **Data** (`data/`): CC0 / public domain (lists of numbers).

## Integrity

`CHECKSUMS.sha256` lists SHA-256 digests of the compiled paper, the data files and the verification scripts. Verify with `sha256sum -c CHECKSUMS.sha256` (Linux/macOS) or
`Get-FileHash paper\main.pdf -Algorithm SHA256` (PowerShell).
