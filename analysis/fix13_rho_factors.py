#!/usr/bin/env python3
"""
What does the mechanism statistic rho respond to?

Theorem 4 puts rho near 1 when one factor drives the panel. The "coupling" processes of
synthetic/scp_synthetic.py are not feedback models: they are several slowing baskets of assets. This
script computes the exact population value of rho for a panel of K equally strong slowing baskets, in
the standardized units the diagnostic uses, with the generator's own constants (N = 60, basket
variance 1, noise 0.15). No estimation error is involved. It also compares rho for one factor with the
bound of Theorem 4.

Runs in a few seconds; writes results/fix13_rho_factors.json.
"""
import json
import os

import numpy as np

import composite as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
N, NOISE, PHI, DRAWS, SEED = 60, 0.15, 0.97, 400, 7
KS = (1, 2, 3, 4, 6, 8, 12)


def operator(common, noise_var, standardize=True):
    """B = Cov(dX, X) Cov(X)^-1 for X = AR(1) factors with covariance `common` plus white noise."""
    cov = common + noise_var * np.eye(len(common))
    if standardize:
        d = 1 / np.sqrt(np.diag(cov))
        common, cov = common * np.outer(d, d), cov * np.outer(d, d)
    return PHI * common @ np.linalg.inv(cov) - np.eye(len(common))


def baskets(rng, k):
    """k unit directions orthogonal to the equal-weight market, drawn as in the synthetic harness."""
    v = rng.standard_normal((k, N))
    v -= v.mean(1, keepdims=True)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for k in KS:
        r = []
        for _ in range(DRAWS):
            m = baskets(rng, k)
            r.append(C.rhoB(operator(m.T @ m, NOISE ** 2)))
        q = np.percentile(r, [10, 50, 90])
        rows.append({"K": k, "p10": round(float(q[0]), 3), "median": round(float(q[1]), 3), "p90": round(float(q[2]), 3)})
        print(f"K={k:>2d}  rho median {q[1]:+.3f}  [{q[0]:+.3f}, {q[2]:+.3f}]")
    raw, std, gap = [], [], []
    for _ in range(DRAWS):
        b = rng.uniform(0.4, 1.2, N)                       # loadings of the harness's common-factor process
        share = float((b ** 2).max() / (b @ b))
        raw.append(C.rhoB(operator(np.outer(b, b), NOISE ** 2, standardize=False)))
        std.append(C.rhoB(operator(np.outer(b, b), NOISE ** 2)))
        a = (1 - 2 * share) * (1 - share) ** 2
        gap.append(raw[-1] - 2 * a ** 0.5 / (1 + a))
    print(f"one market-wide factor: smallest rho {min(raw):.4f} raw, {min(std):.4f} standardized; "
          f"smallest margin over the bound {min(gap):.4f}")
    out = {"N": N, "noise_sd": NOISE, "phi": PHI, "draws": DRAWS, "seed": SEED,
           "by_number_of_baskets": rows,
           "one_market_factor": {"rho_min_raw_units": round(float(min(raw)), 4),
                                 "rho_min_standardized": round(float(min(std)), 4),
                                 "smallest_margin_over_bound": round(float(min(gap)), 4)}}
    with open(os.path.join(ROOT, "results", "fix13_rho_factors.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
