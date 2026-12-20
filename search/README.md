# Search scripts (exploratory record, not a push-button pipeline)

All scripts need `numpy` (the `hp*.py`/`alg_id.py` ones also `mpmath`) and import `ssym.py` (builds `T` from the definition `AB`) and `kill.py` (Jacobian, LM helpers).
Run them from this directory. Intermediate state files (`cur_s*_*.npy`, `zero_red_z.npy`, `eq_*.npy`, ...) are **not archived**; the final solutions are in `../data/`.
Everything here is [H] (heuristic / numerical) except where a script reads a file in `../data/` and checks it (those checks live in `../verification/code/`).

| Script | What it does | Outcome (details in `../verification/report_search_2026-12-20.md`) |
|---|---|---|
| `ssym.py` | the tensor `T` (10×10×16) from the definition, helper routines (Koszul scan, rank mod p) | – |
| `lm.py` | Levenberg–Marquardt from random starts at a fixed rank | random starts failed already at r = 40, 48 (residual 1e-3…1e-2 after 300–800 iterations) |
| `kill.py`, `descend.py` | penalty elimination of one term at a time, starting from `../data/symsym_r40.json` | 40 → 32 (seed 1), 40 → 33 → 32 (seed 2); plateau at 32; seeded (`python3 descend.py <seed> <seconds>`) |
| `kernel_dim.py` | rank / kernel dimension of the Jacobian at a stored 32-term solution | kernel 96 and 102 (gauge 80) |
| `sparsify.py`, `zero.py` | reweighted-ℓ1 sparsification; greedy zero forcing | 65 resp. 22 zeros out of 1152 in the available time; no rational point |
| `equiv.py`, `equiv_descend.py`, `lmpen.py` | decompositions whose term set is invariant under a subgroup H ≤ S₄ (permutation matrices act by automorphisms of `T`); random starts and orbit elimination | V₄: r = 40 and 36 found, 32 not; Z₄: r = 32 found; Z₃: r = 32 found, one invariant term vanishes → 31 |
| `eff.py` | Z₃ random starts with extra invariant terms, counts vanished terms | no effective rank below 31 found |
| `z3_30.py` | penalty deletion of the invariant term of the 31-term Z₃ solution | residual ≈ 0.9 every time (term essential) |
| `zero_red.py`, `pipeline.py`, `rationalize36.py` | zero forcing in the reduced variables, scaling normalization, rounding to rationals | 34 / 28 / 10 zeros; rounding to denominators ≤ 2000 failed (0 of 1600 identities) |
| `hp.py`, `hp_id.py`, `alg_id.py` | 90-digit Newton refinement of the isolated V₄ 36-term point; `findpoly` / `mpmath.findpoly` on coordinate ratios | residual 5e-89; no polynomial of degree ≤ 12, height ≤ 1e5 (only the ratio −1) |
| `hp31.py` | 100-digit Newton refinement of the Z₃-invariant 31-term solution; writes `../data/symsym_r31_Z3_hp.json` | residual < 1e-100 (stored data < 1e-90 after rounding to 95 digits) |
