"""How small can the mechanism statistic be under one common factor?

Theorem 5(c) gives loadings (M, 1, 0, ..., 0) whose value of rho tends to sqrt((N-2)/(2(N-1))). This script
looks for smaller values by local searches from random loadings, using the exact population formula. It is a
search, not a proof. A few seconds; writes results/rho_search.json.
"""
import json
import os

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES, STARTS, SEED = (3, 5, 10, 20), 40, 7


def rho(logb):
    """Population rho of the one-factor model with loadings exp(logb): Corr(b^2, v^2) for the leading v."""
    b = np.exp(np.clip(logb, -14.0, 14.0))
    H = np.outer(b, b) - np.diag(b ** 2)
    x, y = b ** 2, np.linalg.eigh(H)[1][:, -1] ** 2
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt((x @ x) * (y @ y))
    return 1.0 if den < 1e-12 else float(x @ y / den)


def main():
    rng = np.random.default_rng(SEED)
    out = {"starts": STARTS, "seed": SEED, "sizes": []}
    for n in SIZES:
        best = 1.0
        for _ in range(STARTS):
            z0 = rng.standard_normal(n) * rng.uniform(0.5, 4.0)
            res = minimize(rho, z0, method="Nelder-Mead", options={"maxiter": 600 * n, "xatol": 1e-9, "fatol": 1e-12})
            best = min(best, res.fun)
        u = 1e6 + 1e-6
        spike = float(np.sqrt((n - 2) * u ** 2 / (2 * ((n - 1) * u ** 2 - 2 * n))))
        out["sizes"].append({"N": n, "smallest_found": round(best, 4), "value_of_theorem_5c": round(spike, 4)})
        print(f"N={n:3d}  smallest found {best:.4f}   sqrt((N-2)/(2(N-1))) = {spike:.4f}")
    with open(os.path.join(HERE, "..", "results", "rho_search.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
