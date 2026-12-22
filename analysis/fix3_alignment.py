#!/usr/bin/env python3
"""
Fix 3 — quantify the aligned-innovation gap in Theorem 1 (Assumption 1iv).

Tests the rank-collapse law D_h = D* + c_h m_t as innovation alignment is degraded. We fix a
symmetric operator sym B with dominant margin m_t (gap gamma=0.1) and set Omega with its dominant
eigenvector rotated away from u_1(sym B) by a principal angle theta (theta=0 aligned, 90 deg
near-orthogonal). For each (m_t, theta) we form Sigma_{t,h}=sum_k A^k Omega A^kT (A=I+B), compute
erank, fit the slope c_h over m_t in [0,0.5], and locate the angle where c_h changes sign. We then
estimate the empirical per-window alignment angle on the real panel (angle between the dominant
eigenvector of sym(B_hat) and of the residual-innovation covariance) and report the fraction below
the sign-preserving threshold. Writes results/fix3_alignment.json.
"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
import composite as C
rng = np.random.default_rng(7)

N, GAMMA, H = 62, 0.10, 20
MGRID = np.linspace(0.0, 0.5, 11)
ANGLES = np.array([0, 10, 20, 30, 40, 45, 50, 60, 70, 80, 89])  # degrees

UB, _ = np.linalg.qr(rng.standard_normal((N, N)))   # fixed eigenbasis of sym B
lam_om = np.linspace(1.0, 0.3, N)                    # innovation spectrum (largest power on dom. mode)
RDIR = rng.standard_normal(N); RDIR -= (RDIR @ UB[:, 0]) * UB[:, 0]; RDIR /= np.linalg.norm(RDIR)

def omega_basis(theta_deg):
    """Innovation basis whose dominant eigenvector makes principal angle theta with u_1(sym B).
    The slowing mode's innovation power omega_11 = u1^T Omega u1 decreases with theta (leading term
    lam_max*cos^2(theta) plus leakage from the other modes, so it has a positive floor, not zero at
    90 deg); theta=0 is aligned."""
    th = np.deg2rad(theta_deg)
    om_dom = np.cos(th) * UB[:, 0] + np.sin(th) * RDIR
    M = np.column_stack([om_dom, UB[:, 1:]])
    Q, _ = np.linalg.qr(M)                            # orthonormal basis with om_dom first
    return Q

def erank_h(m, theta_deg):
    mu = np.concatenate([[-m, -m - GAMMA], np.linspace(-m - GAMMA - 0.05, -0.95, N - 2)])
    B = UB @ np.diag(mu) @ UB.T
    A = np.eye(N) + B
    Uom = omega_basis(theta_deg); Om = Uom @ np.diag(lam_om) @ Uom.T
    Sig = np.zeros((N, N)); Ak = np.eye(N)
    for _ in range(H):
        Sig = Sig + Ak @ Om @ Ak.T; Ak = A @ Ak
    return C.erank(Sig)

def slope_at(theta_deg):
    D = np.array([erank_h(m, theta_deg) for m in MGRID])
    return float(np.polyfit(MGRID, D, 1)[0])

slopes = {int(th): round(slope_at(th), 4) for th in ANGLES}
flip = next((int(th) for th in ANGLES if slopes[int(th)] <= 0), None)   # single-mode flip angle (None=no flip)
c0 = slopes[0]
atten_at = lambda th: round(1 - slope_at(th) / c0, 3)   # fractional attenuation vs aligned

# adversarial multi-mode misalignment: fully random innovation basis (the regime Remark 3 flags)
def erank_random(m, seed):
    rg2 = np.random.default_rng(seed)
    mu = np.concatenate([[-m, -m - GAMMA], np.linspace(-m - GAMMA - 0.05, -0.95, N - 2)])
    B = UB @ np.diag(mu) @ UB.T; A = np.eye(N) + B
    Ur, _ = np.linalg.qr(rg2.standard_normal((N, N)))
    Om = Ur @ np.diag(lam_om) @ Ur.T
    Sig = np.zeros((N, N)); Ak = np.eye(N)
    for _ in range(H):
        Sig = Sig + Ak @ Om @ Ak.T; Ak = A @ Ak
    return C.erank(Sig)
rand_slopes = []
for s in range(200):
    D = np.array([erank_random(m, 1000 + s) for m in MGRID])
    rand_slopes.append(float(np.polyfit(MGRID, D, 1)[0]))
rand_slopes = np.array(rand_slopes)
frac_neg_random = float((rand_slopes <= 0).mean())

# stability-enforced multi-regime robustness: does ANY structural degradation flip the sign
# once Assumption (ii) rho(A)<1 is imposed? (misalignment, near-degeneracy, operator asymmetry)
def slope_regime(Bfun, seed):
    rg2 = np.random.default_rng(seed)
    Ur, _ = np.linalg.qr(rg2.standard_normal((N, N))); Om = Ur @ np.diag(lam_om) @ Ur.T
    Ds = []
    for m in MGRID:
        B = Bfun(m, rg2); A = np.eye(N) + B
        if np.max(np.abs(np.linalg.eigvals(A))) >= 1.0:
            return None                                   # enforce Assumption (ii): rho(A)<1
        Sig = np.zeros((N, N)); Ak = np.eye(N)
        for _ in range(H):
            Sig = Sig + Ak @ Om @ Ak.T; Ak = A @ Ak
        Ds.append(C.erank(Sig))
    return float(np.polyfit(MGRID, Ds, 1)[0])
def B_degenerate(m, rg2):   # near-degenerate top pair (gap -> 0): tests Assumption (i)
    mu = np.concatenate([[-m, -m - 1e-6], np.linspace(-m - 0.05, -0.95, N - 2)])
    return UB @ np.diag(mu) @ UB.T
def B_asym(skew):           # symmetric-gap operator + skew-symmetric part (Assumption: B symmetric)
    def f(m, rg2):
        S = UB @ np.diag(np.concatenate([[-m, -m - GAMMA], np.linspace(-m - GAMMA - 0.05, -0.95, N - 2)])) @ UB.T
        K = rg2.standard_normal((N, N)); K = (K - K.T); K = K / (np.linalg.norm(K, 2) + 1e-12) * skew
        return S + K
    return f
regimes = {}
for name, Bfun in [("near_degenerate", B_degenerate), ("asym_skew_0.25", B_asym(0.25)), ("asym_skew_0.5", B_asym(0.5))]:
    sl = [slope_regime(Bfun, 2000 + i) for i in range(120)]; sl = np.array([s for s in sl if s is not None])
    regimes[name] = {"stable_draws": int(len(sl)),
                     "frac_slope_nonpositive": round(float((sl <= 0).mean()), 3) if len(sl) else None,
                     "min_slope": round(float(sl.min()), 2) if len(sl) else None}

# ---- empirical per-window alignment angle on the real panel ----
d = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
R = d["R"]; W = C.W
angles_emp = []
for t in range(W, len(R), C.STEP):
    Xw = C.resid(R[t - W:t]); Xs = C._std(Xw)
    B = C.fitB(Xs)
    w1 = np.linalg.eigh(C.sym(B))[1][:, -1]
    resid_eps = (Xs[1:] - Xs[:-1]) - Xs[:-1] @ B.T          # innovations of the VAR fit
    Om = np.cov(resid_eps.T)
    o1 = np.linalg.eigh(C.sym(Om))[1][:, -1]
    ang = np.degrees(np.arccos(min(1.0, abs(float(w1 @ o1)))))
    angles_emp.append(ang)
angles_emp = np.array(angles_emp)
thr = 45 if (flip is None or flip > 45) else flip
frac_below = float((angles_emp < thr).mean())

emp_med = float(np.median(angles_emp))
out = {"config": {"N": N, "gamma": GAMMA, "h": H, "m_grid": list(np.round(MGRID, 3))},
       "single_mode_misalignment": {
           "slope_c_h_by_angle_deg": slopes,
           "sign_flip_angle_deg": flip,
           "attenuation_at_45deg": atten_at(45),
           "attenuation_at_empirical_median": atten_at(emp_med)},
       "adversarial_random_multimode": {
           "n_draws": len(rand_slopes), "frac_slope_nonpositive": round(frac_neg_random, 3),
           "min_slope": round(float(rand_slopes.min()), 3), "median_slope": round(float(np.median(rand_slopes)), 3)},
       "stability_enforced_regimes": regimes,
       "empirical_window_angles": {"median": round(emp_med, 1),
                                   "p90": round(float(np.percentile(angles_emp, 90)), 1),
                                   "n_windows": len(angles_emp)}}
with open(os.path.join(ROOT, "results", "fix3_alignment.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, indent=2)
print("single-mode slope by angle:", slopes, " flip:", flip)
print(f"attenuation: 45deg={atten_at(45)}, empirical median {emp_med:.0f}deg -> {atten_at(emp_med)}")
print(f"adversarial random multi-mode: frac c_h<=0 = {frac_neg_random:.3f}, min slope = {rand_slopes.min():.2f}")
print("stability-enforced regimes:", {k: (v["frac_slope_nonpositive"], v["min_slope"]) for k, v in regimes.items()})
print(f"empirical window angle median = {emp_med:.1f} deg (n={len(angles_emp)})")
print("wrote results/fix3_alignment.json")
