#!/usr/bin/env python3
"""
Fix 7 — operator estimation noise as a function of W/N (Proposition 1 identifiability margin).

At N=62, for W/N in {1.5, 1.9, 2.5, 4.0} we measure, over many synthetic windows with KNOWN
(D, C): (a) the relative operator-norm error ||C_hat - C||_op/||C||_op of the diagnostic's
operator fit; (b) the attenuation of the coupling content t_l (1 - mean t_l_hat / t_l_true);
(c) the surrogate localization false-positive rate under a NO-coupling (C=0) null, which should
stay near the nominal 5% because the surrogate test is adaptive (it calibrates against the same
noisy operator). Writes results/fix7_wn.json.
"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
import composite as C
rng = np.random.default_rng(7)

N = 62; RATIOS = [1.5, 1.9, 2.5, 4.0]; NREP = 200; a = 0.30; theta = 0.25  # near-critical, recoverable
ones = np.ones(N) / np.sqrt(N)

def coupling():
    v = rng.standard_normal(N); v -= (v @ ones) * ones; v /= np.linalg.norm(v)
    Cmat = np.outer(v, v); np.fill_diagonal(Cmat, 0.0)       # hollow rank-1
    return theta * Cmat, v

def gen_panel(B, Tlen):
    X = np.zeros((Tlen, N)); x = rng.standard_normal(N) * 0.1
    for t in range(Tlen):
        x = x + B @ x + 0.5 * rng.standard_normal(N); X[t] = x
    return X

lam_true = float(np.linalg.eigvalsh(C.sym(coupling()[0]))[-1])  # ~theta; recompute per-rep below

out = {"N": N, "nrep": NREP, "by_ratio": {}}
for ratio in RATIOS:
    W = int(round(N * ratio))
    eig_err, tl_hats = [], []
    fp = 0; ndet = 0
    for _ in range(NREP):
        # (a,b) known near-critical coupling: leading coupling-eigenvalue recovery + raw t_l level
        Cmat, v = coupling(); B = -a * np.eye(N) + Cmat
        lam_c = float(np.linalg.eigvalsh(C.sym(Cmat))[-1])
        X = gen_panel(B, W + 5)[-W:]
        Bhat = C.fitB(X)
        lam_hat = float(np.linalg.eigvalsh(C.sym(C.offd(Bhat)))[-1])   # Weyl-relevant: top coupling eigenvalue
        eig_err.append(abs(lam_hat - lam_c) / (abs(lam_c) + 1e-12))
        bq = np.linalg.eigh(C.sym(np.corrcoef(X.T)))[1][:, -1]
        tl_hats.append(C.tlB(Bhat, bq))
        # (c) no-coupling null: surrogate FPR through the actual pipeline (resid+std)
        phi = rng.uniform(0.3, 0.85, N)
        Y = np.zeros((W, N)); y = rng.standard_normal(N) * 0.1
        for t in range(W): y = phi * y + np.sqrt(1 - phi ** 2) * rng.standard_normal(N); Y[t] = y
        Ys = C._std(C.resid(Y)); bqy = np.linalg.eigh(C.sym(np.corrcoef(Ys.T)))[1][:, -1]
        tl0 = C.tlB(C.fitB(Ys), bqy)
        ge = sum(1 for _ in range(60)
                 if C.tlB(C.fitB(Ys[(np.arange(W)[:, None] - rng.integers(1, W, N)) % W, np.arange(N)]), bqy) >= tl0)
        ndet += 1
        if ge / 60 < 0.05: fp += 1
    out["by_ratio"][f"{ratio:.1f}"] = {
        "W": W,
        "coupling_eig_rel_error_median": round(float(np.median(eig_err)), 3),
        "tl_hat_median": round(float(np.median(tl_hats)), 4),
        "surrogate_fpr": round(fp / ndet, 3)}

# t_l inflation relative to the W/N=4.0 (lowest-noise) operating point (positive = inflated at low W/N)
ref = out["by_ratio"]["4.0"]["tl_hat_median"]
for ratio in RATIOS:
    r = out["by_ratio"][f"{ratio:.1f}"]
    r["tl_inflation_vs_lownoise"] = round(r["tl_hat_median"] / ref - 1, 3) if ref else None
    print(f"W/N={ratio:.1f} (W={r['W']}): coupling_eig_rel_err={r['coupling_eig_rel_error_median']:.3f} "
          f"tl_inflation={r['tl_inflation_vs_lownoise']}  surrogate_FPR={r['surrogate_fpr']:.3f}")

with open(os.path.join(ROOT, "results", "fix7_wn.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=2)
print("wrote results/fix7_wn.json")
