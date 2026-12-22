#!/usr/bin/env python3
"""
SCP synthetic adversarial validation — regenerated harness.

Reconstructs the eight data-generating processes (DGPs) + no-transition control + oracle
ladder described in Appendix B of the manuscript, and runs the FROZEN three-blade
composite (identical operator functions to `scp_full_2008_2024_yfinance.py`) to regenerate:

  Table locfix  : sign rule (tl>0) vs surrogate-significant localization
                  - phase-randomized placebo systemic-label rate
                  - idiosyncratic-slowing false systemic-label rate
                  - genuine-vs-idiosyncratic discrimination AUC
  Table retain  : genuine-coupling systemic-fraction AUC vs each comparison DGP
  Table confusion: mean diagonal-consistency rho_t per DGP

All thresholds are frozen (z_AC>1 detection; surrogate p<alpha localization; k/m=3/5
persistence; tau_rho=0.5). Nothing is tuned to hit a target number. Deterministic given
SEED. Writes results/synthetic_results.json.

Conventions follow the real harness: detection + localization on the market-residualized
panel; the mechanism statistic rho_t is read on raw returns (the common factor is retained).
"""
import json, os, time
import numpy as np

# ------------------------------------------------------------------ frozen config
N, T = 60, 600
TSTAR = 487           # transition center
W = 120               # operator window
STEP = 5
KBASE = 60            # trailing obs for causal standardization of z_AC
NSUR = 40             # surrogates for localization significance
ALPHA = 0.05
KM = (3, 5)
TAU_DETECT = 1.0
TAU_RHO = 0.50
NREAL = 16            # realizations per DGP (for AUC across realizations)
SEED = 7
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ composite (frozen; mirrors real harness)
def sym(M):  return .5 * (M + M.T)
def offd(M):
    Mo = M.copy(); np.fill_diagonal(Mo, 0); return Mo
def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    da = np.sqrt((a * a).sum()); db = np.sqrt((b * b).sum())
    return 0. if da < 1e-9 or db < 1e-9 else float((a * b).sum() / (da * db))
def _std(X):
    s = X.std(0); s = np.where(s < 1e-12, 1., s); return (X - X.mean(0)) / s
def resid(X):
    m = X.mean(1); b = (X.T @ m) / (m @ m + 1e-12); return X - np.outer(m, b)
def fitB(Xs, r=1e-3):
    Xl = Xs[:-1]; dX = Xs[1:] - Xs[:-1]
    G = Xl.T @ Xl + r * np.eye(Xs.shape[1]); return (dX.T @ Xl) @ np.linalg.inv(G)
def tlB(B, bq):
    w1 = np.linalg.eigh(sym(B))[1][:, -1]; off = offd(B); Pq = offd(np.outer(bq, bq))
    return float(w1 @ (off - (np.sum(off * Pq) / (np.sum(Pq * Pq) + 1e-12)) * Pq) @ w1)
def rhoB(B):
    return corr(np.diag(B), (np.linalg.eigh(sym(offd(B)))[1][:, -1]) ** 2)
def causal_z(x, K=KBASE):
    z = np.zeros_like(x, float)
    for i in range(len(x)):
        ref = x[max(0, i - K):i] if i > 5 else x[:max(2, i + 1)]
        z[i] = (x[i] - np.mean(ref)) / (np.std(ref) + 1e-9)
    return z

def window_features(Rmat, residualize=True, do_perm=True, rng_local=None):
    """Per-window z_AC input (ac), tl, ptl(surrogate p), rho(on raw)."""
    rl = rng_local if rng_local is not None else rng
    TS = list(range(W, len(Rmat), STEP))
    ac, tl, ptl, rho = [], [], [], []
    for t in TS:
        Xw = Rmat[t - W:t]
        X = resid(Xw) if residualize else Xw
        Xs = _std(X); n = Xs.shape[1]
        bq = np.linalg.eigh(sym(np.corrcoef(Xs.T)))[1][:, -1]
        B = fitB(Xs)
        tl_t = tlB(B, bq)
        # rho on RAW returns (retain common factor), mirrors boot/raw convention
        Braw = fitB(_std(Xw))
        rho_t = rhoB(Braw)
        cm = Xw.mean(1); cm = cm - cm.mean()
        ac_t = float(np.sum(cm[1:] * cm[:-1]) / (np.sum(cm * cm) + 1e-12))
        p = np.nan
        if do_perm:
            ge = 0
            for _ in range(NSUR):
                sh = Xs[(np.arange(W)[:, None] - rl.integers(1, W, n)) % W, np.arange(n)]
                if tlB(fitB(sh), bq) >= tl_t:
                    ge += 1
            p = ge / NSUR
        ac.append(ac_t); tl.append(tl_t); ptl.append(p); rho.append(rho_t)
    return (np.array(ac), np.array(tl), np.array(ptl), np.array(rho), np.array(TS))

def hard_sys(z, ptl, k=KM[0], m=KM[1]):
    sig = (z > TAU_DETECT) & (ptl < ALPHA)
    s = np.zeros(len(sig), bool)
    for i in range(len(sig)):
        s[i] = sig[max(0, i - m + 1):i + 1].sum() >= k
    return sig, s

def sign_sys(z, tl, k=KM[0], m=KM[1]):
    sig = (z > TAU_DETECT) & (tl > 0)
    s = np.zeros(len(sig), bool)
    for i in range(len(sig)):
        s[i] = sig[max(0, i - m + 1):i + 1].sum() >= k
    return sig, s

def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]; neg = neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    c = 0.
    for x in pos:
        c += np.sum(x > neg) + .5 * np.sum(x == neg)
    return c / (len(pos) * len(neg))

# ------------------------------------------------------------------ DGPs (Appendix B)
def schedule(t, t0=TSTAR, lo=0.0, hi=1.0, width=60.0):
    return lo + (hi - lo) / (1.0 + np.exp(-(t - t0) / width))

def geom_graph(n, rg, radius=0.32):
    pos = rg.random((n, 2))
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(pos[i] - pos[j])) < radius:
                A[i, j] = A[j, i] = 1.0
    d = A.sum(1); d[d == 0] = 1.0
    return A / np.sqrt(np.outer(d, d))      # symmetric-normalized adjacency

ONES = np.ones(N) / np.sqrt(N)
def neutral_baskets(rg, K):
    """K orthogonal-ish unit directions, each market-neutral (orthogonal to all-ones)."""
    out = []
    for _ in range(K):
        v = rg.standard_normal(N); v -= (v @ ONES) * ONES; v /= np.linalg.norm(v); out.append(v)
    return out

def _coupling_panel(rg, K, mkt, kick=0.0):
    """Multi-basket emergent coupling: K market-neutral baskets carry near-critical AR scores
    (slowing) plus a small shared market score. The K-mode contemporaneous structure survives
    market residualization and is destroyed by per-column circular shifts -> surrogate-significant
    localization; the small market loading slows the collective mean -> detection. `kick` adds a
    mild convex (short-gamma) amplification of the largest basket move."""
    M = neutral_baskets(rg, K)
    X = np.zeros((T, N)); g = np.zeros(K); mk = 0.0
    for t in range(T):
        phi = 0.5 + 0.47 * schedule(t)                          # scores -> near unit root (slowing)
        g = phi * g + np.sqrt(max(1 - phi ** 2, 1e-3)) * rg.standard_normal(K)
        mk = phi * mk + np.sqrt(max(1 - phi ** 2, 1e-3)) * rg.standard_normal()
        if kick:
            g = g + kick * schedule(t) * g ** 2 * np.sign(g)    # convex de-risking amplification
        X[t] = mkt * mk * np.sqrt(N) * ONES + sum(g[k] * M[k] for k in range(K)) \
            + 0.15 * rg.standard_normal(N)
    return X

def dgp_genuine(rg):
    """Emergent endogenous coupling: K=8 near-critical market-neutral basket modes (Prop.~micro).
    Surrogate-significant localization (multi-mode contemporaneous structure) + collective-mean
    slowing (small market loading) + low diagonal-consistency rho (coupling, not common factor)."""
    return _coupling_panel(rg, K=8, mkt=0.12)

def dgp_vol_target(rg):
    """Volatility-targeting de-risking: basket coupling that intensifies with the cycle."""
    return _coupling_panel(rg, K=6, mkt=0.12, kick=0.05)

def dgp_dealer_gamma(rg):
    """Short-gamma hedging: basket coupling with a convex amplification of large moves."""
    return _coupling_panel(rg, K=6, mkt=0.12, kick=0.10)

def dgp_idiosyncratic(rg):
    phi0 = rg.uniform(0.55, 0.8, N)
    X = np.zeros((T, N)); x = rg.standard_normal(N) * 0.1
    for t in range(T):
        phi = phi0 + (0.98 - phi0) * schedule(t)          # own-lag -> criticality, C=0
        x = phi * x + np.sqrt(1 - phi ** 2) * rg.standard_normal(N) * 0.5
        X[t] = x
    return X

def dgp_common(rg, sig_xi):
    b = rg.uniform(0.4, 1.2, N)                            # non-uniform loadings
    X = np.zeros((T, N)); f = 0.0
    for t in range(T):
        phi = 0.4 + 0.58 * schedule(t)                    # factor AR(1) -> 0.98
        f = phi * f + np.sqrt(max(1 - phi ** 2, 1e-3)) * rg.standard_normal()
        X[t] = b * f + sig_xi * rg.standard_normal(N)
    return X

def dgp_vol_only(rg):
    s = 0.5 + 1.5 * schedule(np.arange(T))[:, None]
    return s * rg.standard_normal((T, N))

def dgp_static_corr(rg, rho=0.5):
    Csqrt = np.linalg.cholesky((1 - rho) * np.eye(N) + rho * np.ones((N, N)))
    return rg.standard_normal((T, N)) @ Csqrt.T * 0.5

def dgp_memoryless(rg):
    """Variance regime jump, no autocorrelation and no cross-asset time alignment: each asset
    jumps at its own time, so there is no synchronized structure for the localization to flag."""
    X = np.zeros((T, N))
    for i in range(N):
        tj = rg.integers(TSTAR - 40, TSTAR + 40)
        s = np.where(np.arange(T) < tj, 0.5, 2.0)
        X[:, i] = s * rg.standard_normal(T)
    return X

DGPS = {
    "genuine": lambda rg: dgp_genuine(rg),
    "idiosyncratic": lambda rg: dgp_idiosyncratic(rg),
    "common_strong": lambda rg: dgp_common(rg, 0.05),
    "common_weak": lambda rg: dgp_common(rg, 0.40),
    "vol_only": lambda rg: dgp_vol_only(rg),
    "static_corr": lambda rg: dgp_static_corr(rg),
    "memoryless": lambda rg: dgp_memoryless(rg),
    "vol_target": lambda rg: dgp_vol_target(rg),
    "dealer_gamma": lambda rg: dgp_dealer_gamma(rg),
    "control": lambda rg: dgp_idiosyncratic_flat(rg),
}

def dgp_idiosyncratic_flat(rg):
    """No-transition control: stationary heterogeneous AR(1), no schedule."""
    phi0 = rg.uniform(0.3, 0.6, N)
    X = np.zeros((T, N)); x = rg.standard_normal(N) * 0.1
    for t in range(T):
        x = phi0 * x + np.sqrt(1 - phi0 ** 2) * rg.standard_normal(N) * 0.5
        X[t] = x
    return X

def phase_rand(X, rg):
    Fq = np.fft.rfft(X, axis=0)
    ph = np.exp(1j * rg.uniform(0, 2 * np.pi, Fq.shape)); ph[0] = 1
    return np.fft.irfft(np.abs(Fq) * ph, n=X.shape[0], axis=0)

# ------------------------------------------------------------------ run
def systemic_fractions(name, builder, name_seed):
    """Per realization: post-transition systemic fraction under sign & surrogate rules; mean rho."""
    frac_sign, frac_surr, rho_det = [], [], []
    rates_sign, rates_surr = [], []
    for r in range(NREAL):
        rg = np.random.default_rng(SEED + 1000 * name_seed + r)
        R = builder(rg)
        ac, tl, ptl, rho, TS = window_features(R, residualize=True, do_perm=True, rng_local=rg)
        z = causal_z(ac)
        _, s_sign = sign_sys(z, tl)
        _, s_surr = hard_sys(z, ptl)
        post = TS >= TSTAR
        frac_sign.append(float(s_sign[post].mean()) if post.any() else 0.0)
        frac_surr.append(float(s_surr[post].mean()) if post.any() else 0.0)
        rates_sign.append(float(s_sign.mean())); rates_surr.append(float(s_surr.mean()))
        det = z > TAU_DETECT
        rho_det.append(float(np.nanmean(rho[det])) if det.any() else float(np.nanmean(rho)))
    return dict(frac_sign=frac_sign, frac_surr=frac_surr, rate_sign=rates_sign,
                rate_surr=rates_surr, rho=rho_det)

def main():
    t0 = time.time()
    res = {}
    for ni, (name, builder) in enumerate(DGPS.items()):
        res[name] = systemic_fractions(name, builder, ni + 1)
        print(f"  {name:<14s} done  surr_frac~{np.mean(res[name]['frac_surr']):.2f} "
              f"sign_frac~{np.mean(res[name]['frac_sign']):.2f} rho~{np.nanmean(res[name]['rho']):+.2f} "
              f"[{time.time()-t0:.0f}s]")

    # ---- phase-randomized placebo (built from genuine panels) ----
    pr_sign, pr_surr = [], []
    for r in range(NREAL):
        rg = np.random.default_rng(SEED + 50 + r)
        R = phase_rand(dgp_genuine(rg), rg)
        ac, tl, ptl, rho, TS = window_features(R, residualize=True, do_perm=True, rng_local=rg)
        z = causal_z(ac)
        _, s_sign = sign_sys(z, tl); _, s_surr = hard_sys(z, ptl)
        pr_sign.append(float(s_sign.mean())); pr_surr.append(float(s_surr.mean()))

    # ---- Table locfix ----
    locfix = {
        "phase_rand_placebo_systemic_rate": {
            "sign": round(float(np.mean(pr_sign)), 3),
            "surrogate": round(float(np.mean(pr_surr)), 3)},
        "idiosyncratic_false_systemic_rate": {
            "sign": round(float(np.mean(res["idiosyncratic"]["rate_sign"])), 3),
            "surrogate": round(float(np.mean(res["idiosyncratic"]["rate_surr"])), 3)},
        "genuine_vs_idiosyncratic_AUC": {
            "sign": round(auc(res["genuine"]["frac_sign"], res["idiosyncratic"]["frac_sign"]), 3),
            "surrogate": round(auc(res["genuine"]["frac_surr"], res["idiosyncratic"]["frac_surr"]), 3)},
    }
    # ---- Table retain (surrogate flag) ----
    retain = {}
    for comp in ["control", "vol_only", "memoryless", "idiosyncratic", "common_strong",
                 "static_corr"]:
        retain[f"genuine_vs_{comp}"] = round(
            auc(res["genuine"]["frac_surr"], res[comp]["frac_surr"]), 2)
    # ---- Table confusion (mean rho per DGP) ----
    confusion = {k: round(float(np.nanmean(v["rho"])), 2) for k, v in res.items()}

    out = {"config": {"N": N, "T": T, "TSTAR": TSTAR, "W": W, "STEP": STEP,
                      "NSUR": NSUR, "NREAL": NREAL, "ALPHA": ALPHA, "KM": list(KM),
                      "SEED": SEED},
           "table_locfix": locfix, "table_retain": retain,
           "table_confusion": confusion}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "results", "synthetic_results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print("\n=== Table locfix ===");   print(json.dumps(locfix, indent=2))
    print("=== Table retain ===");     print(json.dumps(retain, indent=2))
    print("=== Table confusion ===");  print(json.dumps(confusion, indent=2))
    print(f"\nwrote results/synthetic_results.json  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
