#!/usr/bin/env python3
"""
What does the shift test do on independent columns that are persistent but not circular?

Theorem 4 needs a window whose law is unchanged by circular shifts of its columns. A stationary AR(1) window is
not such a column: the wrap-around puts the last day next to the first. This script feeds independent
columns, so every rejection is a false alarm, through

  correlation : two columns, statistic |sample correlation|, plain circular shifts
  released    : 62 columns, the released localization statistic in the released order
  refit       : 62 columns, shift the raw columns, then residualize, standardize and refit on each draw

at W = 120 for persistence up to a random walk. About five minutes; no market data.
Writes results/size_persistence.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import diagnostic as C  # noqa: E402
import size_order  # noqa: E402

W, N, SEED = 120, 62, 7
PHIS = (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)


def columns(phi, n, rng, burn=500):
    """n independent AR(1) columns (a random walk at phi = 1), last W days."""
    x = rng.standard_normal((W + burn, n))
    for t in range(1, W + burn):
        x[t] += phi * x[t - 1]
    return x[burn:]


def rejects_correlation(phi, rng, nsur=99):
    x = columns(phi, 2, rng)
    t0 = abs(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    ge = sum(abs(np.corrcoef(x[:, 0], np.roll(x[:, 1], k))[0, 1]) >= t0 for k in rng.integers(0, W, nsur))
    return (1 + ge) / (nsur + 1) <= C.ALPHA


def main():
    rows = []
    for phi in PHIS:
        rng = np.random.default_rng([SEED, int(100 * phi)])
        corr = sum(rejects_correlation(phi, rng) for _ in range(2000)) / 2000
        hits = np.zeros(2)
        for _ in range(size_order.NREP):
            hits += size_order.rejects(columns(phi, N, rng), rng)
        rows.append({"phi": phi, "correlation": round(float(corr), 3),
                     "released": round(float(hits[0] / size_order.NREP), 3),
                     "refit": round(float(hits[1] / size_order.NREP), 3)})
        print(rows[-1], flush=True)
    out = {"W": W, "N": N, "seed": SEED, "alpha": C.ALPHA,
           "replications": {"correlation": 2000, "pipeline": size_order.NREP},
           "surrogates": {"correlation": 99, "pipeline": size_order.NSUR},
           "panel": "independent AR(1) columns (random walk at phi = 1), so every rejection is a false alarm",
           "rows": rows}
    with open(os.path.join(ROOT, "results", "size_persistence.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
