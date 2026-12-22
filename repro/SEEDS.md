# Random seeds and determinism

Every stochastic step is seeded. `PYTHONHASHSEED=0` is set in the container; the scripts do not
depend on hash ordering, but it is pinned for strictness.

| Script | Seed | Stochastic elements |
|---|---|---|
| `synthetic/scp_synthetic.py` | `SEED = 7`; per-DGP `7 + 1000*i + r`; placebo `7 + 50 + r` | DGP realizations (16/DGP), B=40 circular-shift surrogates |
| `replication/scp_full_us.py` | `default_rng(7)` | B=60 surrogates, phase randomization, block shuffle, 300-draw ρ bootstrap |
| `analysis/fix2_auc_ci.py` | `default_rng(7)` | 1000-draw moving-block bootstrap (12- and 24-window blocks) |
| `analysis/fix3_alignment.py` | `default_rng(7)`; regimes `1000+s`, `2000+i` | random innovation bases, stability-enforced regime draws |
| `analysis/fix4_coupling_frozen.py` | `default_rng(7)` | joint row permutation, B=60 surrogates |
| `analysis/fix7_wn.py` | `default_rng(7)` | 200 reps/ratio, B=60 surrogates |
| `analysis/fix11_event_base_rate.py` | none | every circular offset is enumerated |
| `analysis/fix12_residualization_size.py` | `default_rng([7, N, 100φ])` | 200 AR(1) panels per cell, 40 surrogates |
| `analysis/fix13_rho_factors.py` | `default_rng(7)` | 400 random sets of loadings per case; population values, no estimation |
| `analysis/fix8_portfolio.py` | none | fully deterministic (no sampling) |

**Verified determinism.** Re-running `fix2_auc_ci.py`, `fix3_alignment.py`, `fix8_portfolio.py`, and
`fix4_coupling_frozen.py` reproduces byte-identical JSON (SHA-256 compared). `scp_synthetic.py` and
`fix7_wn.py` are seeded identically and are deterministic by construction but are slower
(~5 minutes and ~30 seconds respectively); both, and `fix11` and `fix12`, were rerun on Windows with
Python 3.13.14 for version 1.1 and matched byte for byte.

**Not bit-reproducible by design.** `replication/scp_full_us.py` re-downloads prices; a later pull
yields a different snapshot (adjusted prices and the current-membership survivor filter both drift).
That run is reported in the paper as *corroboration*, never as the canonical headline.
