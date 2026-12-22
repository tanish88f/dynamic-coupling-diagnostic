#!/usr/bin/env python3
"""
Fix 4 — coupling-frozen surrogate.

Adds a third surrogate to disentangle what the hardened localization test controls:
  - phase-randomized : destroys ALL cross-asset structure (per-column phase randomization)
  - block-shuffle    : permutes 10-day blocks -> destroys long-range order but PRESERVES
                       within-block (<=10 day) dynamics, incl. lag-1 autocorr and short-lag coupling
  - coupling-frozen  : a single joint permutation of the panel's time rows (applied identically
                       to every column) -> preserves the contemporaneous covariance Sigma_X exactly
                       while destroying ALL serial dependence (own-lag AND cross-lag coupling)

Real and the two existing placebos are read from the saved bundle (us_full_bundle.npz);
coupling-frozen is computed fresh with the frozen composite. Writes results/fix4_surrogates.json.
"""
import json, os, numpy as np
import composite as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
d = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
R = d["R"]; rng = np.random.default_rng(7)

def rate_from(ac, ptl):
    z = C.causal_z(ac); _, s = C.hard_sys(z, ptl); return float(s.mean())

real_rate = float(d["sysr"].mean())
phase_rate = rate_from(d["ac_p"], d["ptl_p"])
block_rate = rate_from(d["ac_b"], d["ptl_b"])

# coupling-frozen: one joint permutation of the rows (preserves Sigma_X exactly)
perm = rng.permutation(R.shape[0])
Rcf = R[perm]
Fcf, _ = C.series(Rcf, residualize=True, do_perm=True, rng=rng, nsur=60)
cf_rate = rate_from(Fcf["ac"], Fcf["ptl"])

# verify Sigma_X preservation (global covariance is permutation invariant)
sigma_err = float(np.max(np.abs(np.cov(R.T) - np.cov(Rcf.T))))

out = {
    "surrogates": [
        {"name": "real", "rate": round(real_rate, 3), "preserves": "everything (observed panel)"},
        {"name": "phase-randomized", "rate": round(phase_rate, 3),
         "preserves": "per-column marginal autocovariance; destroys all cross-asset structure"},
        {"name": "block-shuffle (L=10)", "rate": round(block_rate, 3),
         "preserves": "within-block (<=10 day) dynamics: short-lag autocorr AND coupling; destroys long-range order"},
        {"name": "coupling-frozen", "rate": round(cf_rate, 3),
         "preserves": "contemporaneous covariance Sigma_X exactly; destroys ALL serial dependence (own-lag and cross-lag)"},
    ],
    "sigma_X_max_abs_error_coupling_frozen": sigma_err,
    "interpretation": (
        "If coupling-frozen ~ 0 while block-shuffle ~ real, the leakage is driven by preserved "
        "SHORT-RANGE DYNAMICS (the 10-day blocks retain real lag-structure), not by contemporaneous "
        "coupling; the surrogate then controls the coupling-without-dynamics null. If coupling-frozen "
        "~ block-shuffle, the test does not control contemporaneous coupling."),
}
with open(os.path.join(ROOT, "results", "fix4_surrogates.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=2)
print(f"real={real_rate:.3f}  phase-rand={phase_rate:.3f}  block-shuffle={block_rate:.3f}  coupling-frozen={cf_rate:.3f}")
print(f"Sigma_X preserved by coupling-frozen (max|cov diff|) = {sigma_err:.2e}")
print("wrote results/fix4_surrogates.json")
