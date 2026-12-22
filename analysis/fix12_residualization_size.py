#!/usr/bin/env python3
"""
Size of the localization test when the panel is residualized before it is shifted.

Theorem 3 gives size alpha when the surrogates are circular shifts of independent columns. The
pipeline shifts *residualized* columns. Subtracting the fitted market component ties the columns
together by one linear constraint, and independent shifts break that constraint, so the shifted
panels are not draws from the same law as the observed one even when the raw columns are independent.

This script feeds independent AR(1) columns (so every rejection is a false positive) through

  released  : residualize, standardize, then shift; reference mode held fixed (the released pipeline)
  corrected : shift the raw columns, then residualize, standardize and refit everything on each draw

at W = 120 for several N. The corrected order satisfies the hypotheses of Theorem 3 up to the
wrap-around of a circular shift. About a minute; no market data.
Writes results/fix12_residualization_size.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import composite as C  # noqa: E402

W, NSUR, NREP, SEED = 120, 40, 200, 7
NS, PHIS = (12, 24, 36, 48, 60), (0.0, 0.3, 0.8)


def shift(X, rng):
    n = X.shape[1]
    return X[(np.arange(W)[:, None] - rng.integers(1, W, n)) % W, np.arange(n)]


def ref_mode(Xs):
    return np.linalg.eigh(C.sym(np.corrcoef(Xs.T)))[1][:, -1]


def statistic(raw):
    Xs = C._std(C.resid(raw))
    return C.tlB(C.fitB(Xs), ref_mode(Xs))


def rejects(raw, rng):
    Xs = C._std(C.resid(raw))
    bq = ref_mode(Xs)
    t0 = C.tlB(C.fitB(Xs), bq)
    rel = sum(C.tlB(C.fitB(shift(Xs, rng)), bq) >= t0 for _ in range(NSUR)) / NSUR
    cor = sum(statistic(shift(raw, rng)) >= t0 for _ in range(NSUR)) / NSUR
    return rel < C.ALPHA, cor < C.ALPHA


def main():
    rows = []
    for n in NS:
        for phi in PHIS:
            rng = np.random.default_rng([SEED, n, int(100 * phi)])
            hits = np.zeros(2)
            for _ in range(NREP):
                e = rng.standard_normal((W + 60, n))
                X = np.zeros_like(e)
                for t in range(1, len(e)):
                    X[t] = phi * X[t - 1] + e[t]
                hits += rejects(X[60:], rng)
            rows.append({"N": n, "W_over_N": round(W / n, 2), "phi": phi,
                         "released": float(round(hits[0] / NREP, 3)),
                         "corrected": float(round(hits[1] / NREP, 3))})
            print(rows[-1], flush=True)
    out = {"W": W, "surrogates": NSUR, "replications": NREP, "seed": SEED, "alpha": C.ALPHA,
           "panel": "independent AR(1) columns, so every rejection is a false positive", "rows": rows}
    with open(os.path.join(ROOT, "results", "fix12_residualization_size.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
