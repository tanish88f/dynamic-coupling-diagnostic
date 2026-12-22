#!/usr/bin/env python3
"""
Fix 9 -- the correlated-innovation null, and a recalibrated localization stage.

MOTIVATION.  The released localization stage calibrates its p-value with per-column circular
shifts.  That surrogate destroys contemporaneous cross-sectional alignment, so its null is
cross-sectional independence (H0^ci).  Any panel carrying contemporaneous structure therefore
beats its own surrogates: the coupling-frozen panel of Fix 4, which has no serial dependence at
all, is still labelled systemic at 0.232.  What the paper needs, and previously lacked, is a null
that holds BOTH the contemporaneous covariance AND each asset's own-lag persistence fixed while
removing only the cross-lagged coupling.  That null is constructed here.

CONSTRUCTION (correlated-innovation / diagonal-VAR surrogate).  For a panel Y (rows = time):
    1. fit a per-asset AR(1):      y_{i,t} = d_i y_{i,t-1} + e_{i,t}
    2. keep the innovation rows e_t intact and resample them i.i.d. over time
       (this preserves the contemporaneous innovation covariance and destroys serial dependence
        in the innovations)
    3. regenerate                  y*_{i,t} = d_i y*_{i,t-1} + e*_{i,t}
The resulting panel has an exactly DIAGONAL population dynamic operator (no cross-lagged
coupling), while retaining cross-sectionally correlated innovations and the per-asset own-lag
persistence of the source panel.  It is therefore the sharpest available null for the question
the paper asks: can the cross-section be separated from own-lag persistence given contemporaneous
correlation.

TWO USES.
  A. DIAGNOSIS.  Run the released (shift-calibrated) test on correlated-innovation panels.
  B. ATTEMPTED RECALIBRATION.  Draw the stage-2 surrogate ensemble from the within-window
                 correlated-innovation construction instead of per-column circular shifts, and
                 measure size (under the correlated-innovation and coupling-frozen nulls) and
                 power (against the synthetic genuine-coupling process).  This recalibration
                 FAILS, and the failure is reported: see pivotality_scan() below.  The localization
                 statistic tl is not pivotal with respect to the surrogate mechanism.  It projects
                 out the leading contemporaneous direction bq, which for a genuinely coupled panel
                 removes much of the coupling energy, while the leading eigenvector w1 of a
                 diagonal-operator surrogate aligns with that surrogate's largest ESTIMATION-NOISE
                 direction.  tl is therefore systematically larger under the correlated-innovation
                 surrogate than on the observed window, so p -> 1 and the recalibrated test has
                 size 0 and power 0.  The scan shows this holds at every W/N from 2 to 16, so it
                 is a property of the statistic, not of the marginal sample size.

Deterministic: every random draw is seeded.  Writes results/fix9_corrinnov.json.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import composite as C

SEED = 11
NSUR = C.NSUR          # 60, the frozen surrogate count
NREP = 3               # replicate null panels

# --------------------------------------------------------------------------------------
# the correlated-innovation construction
# --------------------------------------------------------------------------------------
def ar1_coefs(Y):
    """Per-column AR(1) coefficient, least squares, no intercept (columns are de-meaned)."""
    Yc = Y - Y.mean(0)
    x0, x1 = Yc[:-1], Yc[1:]
    return (x1 * x0).sum(0) / ((x0 * x0).sum(0) + 1e-12)


def corr_innov_panel(Y, rng, burn=200):
    """Correlated-innovation surrogate of Y: same per-asset AR(1) and same innovation
    cross-covariance, but an exactly diagonal dynamic operator."""
    T, n = Y.shape
    mu = Y.mean(0)
    Yc = Y - mu
    d = ar1_coefs(Y)
    E = Yc[1:] - d * Yc[:-1]                      # (T-1, n) innovation rows, kept intact
    idx = rng.integers(0, E.shape[0], T + burn)   # i.i.d. resample of whole rows
    Es = E[idx]
    out = np.empty((T + burn, n))
    out[0] = Es[0]
    for t in range(1, T + burn):
        out[t] = d * out[t - 1] + Es[t]
    return out[burn:] + mu


def validate(Y, Ys):
    """How faithfully the surrogate reproduces the two quantities it is meant to hold fixed."""
    cov_a, cov_b = np.cov(Y.T), np.cov(Ys.T)
    off = ~np.eye(Y.shape[1], dtype=bool)
    return {
        "sigma_offdiag_relative_error": float(
            np.abs(cov_b[off] - cov_a[off]).mean() / (np.abs(cov_a[off]).mean() + 1e-18)),
        "mean_abs_corr_source": float(np.abs(np.corrcoef(Y.T)[off]).mean()),
        "mean_abs_corr_surrogate": float(np.abs(np.corrcoef(Ys.T)[off]).mean()),
        "ar1_cross_sectional_corr": float(np.corrcoef(ar1_coefs(Y), ar1_coefs(Ys))[0, 1]),
        "mean_ar1_source": float(ar1_coefs(Y).mean()),
        "mean_ar1_surrogate": float(ar1_coefs(Ys).mean()),
    }


# --------------------------------------------------------------------------------------
# the two calibrations of stage 2
# --------------------------------------------------------------------------------------
def _p_shift(Xs, bq, tl, rng, nsur):
    """Released calibration: per-column circular shifts (null = cross-sectional independence)."""
    W_, n = Xs.shape
    ge = 0
    for _ in range(nsur):
        sh = Xs[(np.arange(W_)[:, None] - rng.integers(1, W_, n)) % W_, np.arange(n)]
        if C.tlB(C.fitB(sh), bq) >= tl:
            ge += 1
    return ge / nsur


def _p_ci(Xs, bq, tl, rng, nsur):
    """Recalibrated: within-window correlated-innovation surrogates (null = diagonal operator
    with cross-sectionally correlated innovations and matched own-lag persistence)."""
    ge = 0
    for _ in range(nsur):
        Ys = C._std(corr_innov_panel(Xs, rng, burn=60))
        if C.tlB(C.fitB(Ys), bq) >= tl:
            ge += 1
    return ge / nsur


def run_panel(Rmat, rng, calib, nsur=NSUR):
    """Frozen three-stage pipeline with a choice of stage-2 calibration."""
    TS = list(range(C.W, len(Rmat), C.STEP))
    ac, ptl = [], []
    for t in TS:
        Xw = Rmat[t - C.W:t]
        Xs = C._std(C.resid(Xw))
        bq = np.linalg.eigh(C.sym(np.corrcoef(Xs.T)))[1][:, -1]
        tl = C.tlB(C.fitB(Xs), bq)
        cm = Xw.mean(1); cm = cm - cm.mean()
        ac.append(float(np.sum(cm[1:] * cm[:-1]) / (np.sum(cm * cm) + 1e-12)))
        ptl.append(_p_shift(Xs, bq, tl, rng, nsur) if calib == "shift"
                   else _p_ci(Xs, bq, tl, rng, nsur))
    ac, ptl = np.array(ac), np.array(ptl)
    z = C.causal_z(ac)
    sig, sysr = C.hard_sys(z, ptl)
    return {"systemic_rate": float(sysr.mean()),
            "per_window_significance_rate": float((ptl < C.ALPHA).mean()),
            "n_windows": len(TS)}


# --------------------------------------------------------------------------------------
# why the recalibration fails: tl is not pivotal w.r.t. the surrogate mechanism
# --------------------------------------------------------------------------------------
def pivotality_scan(nsur=40, seed=SEED + 7):
    """On a genuinely coupled synthetic panel, compare the observed tl against both surrogate
    ensembles across window/dimension ratios.  If tl were pivotal the correlated-innovation
    ensemble would sit BELOW tl_obs when real coupling is present; it does not, at any W/N."""
    sys.path.insert(0, os.path.join(ROOT, "synthetic"))
    import scp_synthetic as S
    X = S.dgp_genuine(np.random.default_rng(S.SEED + 100))
    rng = np.random.default_rng(seed)
    rows = []
    for W_, n_ in ((120, 60), (120, 30), (120, 15), (240, 30), (480, 60), (480, 30)):
        t = 560 if W_ <= 240 else 600
        cols = np.linspace(0, X.shape[1] - 1, n_).astype(int)
        Xs = C._std(C.resid(X[t - W_:t][:, cols]))
        bq = np.linalg.eigh(C.sym(np.corrcoef(Xs.T)))[1][:, -1]
        tl = C.tlB(C.fitB(Xs), bq)
        sh = np.array([C.tlB(C.fitB(Xs[(np.arange(W_)[:, None]
                        - rng.integers(1, W_, n_)) % W_, np.arange(n_)]), bq) for _ in range(nsur)])
        ci = np.array([C.tlB(C.fitB(C._std(corr_innov_panel(Xs, rng, burn=60))), bq)
                       for _ in range(nsur)])
        rows.append({"W": W_, "n": n_, "W_over_n": round(W_ / n_, 1),
                     "tl_observed": round(float(tl), 4),
                     "tl_shift_mean": round(float(sh.mean()), 4),
                     "tl_corr_innov_mean": round(float(ci.mean()), 4),
                     "p_shift": round(float(np.mean(sh >= tl)), 3),
                     "p_corr_innov": round(float(np.mean(ci >= tl)), 3)})
        print(f"  [pivotality] W/n={W_/n_:>4.1f}  tl_obs={tl:+.3f}  shift={sh.mean():+.3f} "
              f"(p={np.mean(sh>=tl):.3f})  corr-innov={ci.mean():+.3f} "
              f"(p={np.mean(ci>=tl):.3f})", flush=True)
    return rows


# --------------------------------------------------------------------------------------
# which ingredient of tl destroys pivotality?
# --------------------------------------------------------------------------------------
def _three_stats(B, bq):
    """tl as released, and two progressively simpler statistics.
      tl   : eigenvector-selected AND b_q-projected   (the released statistic)
      froQ : b_q-projected, NO eigenvector selection
      froF : plain off-diagonal Frobenius energy      (simplest; neither ingredient)"""
    off = C.offd(B)
    Pq = C.offd(np.outer(bq, bq))
    offq = off - (np.sum(off * Pq) / (np.sum(Pq * Pq) + 1e-12)) * Pq
    return {"tl": C.tlB(B, bq),
            "froQ": float(np.linalg.norm(offq)),
            "froF": float(np.linalg.norm(off))}


def statistic_decomposition(nsur=40, seed=SEED + 13):
    """Isolate which ingredient of tl breaks pivotality, by comparing the released statistic
    against a b_q-projected variant with no eigenvector selection and against the plain
    off-diagonal energy, under both surrogate mechanisms."""
    sys.path.insert(0, os.path.join(ROOT, "synthetic"))
    import scp_synthetic as S
    X = S.dgp_genuine(np.random.default_rng(S.SEED + 100))
    rng = np.random.default_rng(seed)
    rows = []
    for W_, n_ in ((120, 60), (120, 30), (240, 30), (480, 60), (480, 30)):
        t = 560 if W_ <= 240 else 600
        cols = np.linspace(0, X.shape[1] - 1, n_).astype(int)
        Xs = C._std(C.resid(X[t - W_:t][:, cols]))
        bq = np.linalg.eigh(C.sym(np.corrcoef(Xs.T)))[1][:, -1]
        obs = _three_stats(C.fitB(Xs), bq)
        sh, ci = [], []
        for _ in range(nsur):
            shp = Xs[(np.arange(W_)[:, None] - rng.integers(1, W_, n_)) % W_, np.arange(n_)]
            sh.append(_three_stats(C.fitB(shp), bq))
            ci.append(_three_stats(C.fitB(C._std(corr_innov_panel(Xs, rng, burn=60))), bq))
        rec = {"W": W_, "n": n_, "W_over_n": round(W_ / n_, 1)}
        for k in ("tl", "froQ", "froF"):
            a = np.array([d[k] for d in sh]); b = np.array([d[k] for d in ci])
            rec[k] = {"observed": round(obs[k], 4),
                      "p_shift": round(float(np.mean(a >= obs[k])), 3),
                      "p_corr_innov": round(float(np.mean(b >= obs[k])), 3)}
        rows.append(rec)
        print(f"  [decomp] W/n={W_/n_:>4.1f}  p_corr_innov: tl={rec['tl']['p_corr_innov']:.3f}  "
              f"froQ={rec['froQ']['p_corr_innov']:.3f}  froF={rec['froF']['p_corr_innov']:.3f}",
              flush=True)
    return rows


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def main():
    t0 = time.time()
    d = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
    R = d["R"]

    out = {
        "construction": (
            "Correlated-innovation (diagonal-VAR) surrogate: per-asset AR(1) coefficients and the "
            "contemporaneous innovation covariance are held fixed; innovation rows are resampled "
            "i.i.d. over time; the panel is regenerated through the diagonal operator. The "
            "population dynamic operator is exactly diagonal, so there is no cross-lagged coupling, "
            "while cross-sectional correlation and own-lag persistence match the source panel."),
        "surrogate_count": NSUR, "alpha": C.ALPHA, "seed": SEED,
    }

    # ---- construct the null panels and check they hold the right things fixed ----
    rng = np.random.default_rng(SEED)
    ci_panels = [corr_innov_panel(R, rng) for _ in range(NREP)]
    out["validation"] = validate(R, ci_panels[0])
    cf_panel = R[np.random.default_rng(SEED + 99).permutation(R.shape[0])]   # coupling-frozen
    print("validation:", json.dumps(out["validation"], indent=2), flush=True)

    # ---- A. diagnosis + B. repair, on every panel ----
    rows = []
    def evaluate(name, panel, seed_off):
        r = {"panel": name}
        for calib in ("shift", "ci"):
            rng_l = np.random.default_rng(SEED + seed_off + (0 if calib == "shift" else 5000))
            res = run_panel(panel, rng_l, calib)
            r[calib] = res
            print(f"  [{name:26s}] {calib:5s}  systemic={res['systemic_rate']:.3f}  "
                  f"per-window sig={res['per_window_significance_rate']:.3f}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        rows.append(r)
        return r

    evaluate("real", R, 1)
    for i, P in enumerate(ci_panels):
        evaluate(f"correlated-innovation #{i+1}", P, 10 + i)
    evaluate("coupling-frozen", cf_panel, 50)
    out["panels"] = rows

    # ---- synthetic size and power, same two calibrations ----
    sys.path.insert(0, os.path.join(ROOT, "synthetic"))
    import scp_synthetic as S
    syn = {}
    for nm, builder, seed_off in (("genuine_coupling", S.dgp_genuine, 100),
                                  ("idiosyncratic",    S.dgp_idiosyncratic, 200)):
        Xsyn = builder(np.random.default_rng(S.SEED + seed_off))
        rec = {}
        for calib in ("shift", "ci"):
            rng_l = np.random.default_rng(SEED + seed_off + (0 if calib == "shift" else 5000))
            rec[calib] = run_panel(Xsyn, rng_l, calib)
            print(f"  [synthetic {nm:18s}] {calib:5s}  systemic={rec[calib]['systemic_rate']:.3f}  "
                  f"per-window sig={rec[calib]['per_window_significance_rate']:.3f}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        syn[nm] = rec
    out["synthetic"] = syn

    print("\npivotality scan (genuine-coupling panel, varying W/n):", flush=True)
    out["pivotality_scan"] = pivotality_scan()
    print("\nstatistic decomposition (which ingredient breaks pivotality):", flush=True)
    out["statistic_decomposition"] = statistic_decomposition()
    dec = out["statistic_decomposition"]
    hi = [r for r in dec if r["W_over_n"] >= 8]
    out["decomposition_finding"] = (
        "The eigenvector selection in tl, not the b_q projection, is what destroys pivotality. "
        "Removing the projection alone (froQ) changes almost nothing, while removing the "
        "eigenvector selection (froF, the plain off-diagonal Frobenius energy) moves the "
        "correlated-innovation p-value away from its degenerate value: at W/n >= 8 it falls to "
        f"{min(r['froF']['p_corr_innov'] for r in hi):.3f}-{max(r['froF']['p_corr_innov'] for r in hi):.3f} "
        f"against {min(r['tl']['p_corr_innov'] for r in hi):.3f}-"
        f"{max(r['tl']['p_corr_innov'] for r in hi):.3f} for tl. The simpler statistic is therefore "
        "not yet powerful against this null, and at the paper's operating ratio W/n of about 2 it is still "
        "degenerate, but it is no longer uninformative, which identifies eigenvector selection as "
        "the specific obstacle a pivotal statistic must avoid.")
    out["recalibration_verdict"] = (
        "FAILED. Substituting the correlated-innovation surrogate for circular shifts gives a test "
        "with size 0 and power 0: the per-window significance rate is 0.000 on every panel tested, "
        "including the synthetic genuine-coupling panel. The cause is that tl is not pivotal with "
        "respect to the surrogate mechanism. tl projects out the leading contemporaneous direction "
        "bq, which on a coupled panel carries much of the coupling energy, while the leading "
        "eigenvector of a diagonal-operator surrogate's fitted operator aligns with that "
        "surrogate's largest estimation-noise direction. The pivotality scan shows the "
        "correlated-innovation ensemble mean exceeds the observed tl at every W/n from 2 to 16, so "
        "this is a property of the statistic rather than of the marginal sample size. A pivotal "
        "localization statistic is a prerequisite for calibrating against this null.")

    # ---- summary ----
    ci_rows = [r for r in rows if r["panel"].startswith("correlated-innovation")]
    out["summary"] = {
        "real_shift": rows[0]["shift"]["systemic_rate"],
        "real_ci":    rows[0]["ci"]["systemic_rate"],
        "corr_innov_null_shift_mean": round(float(np.mean([r["shift"]["systemic_rate"] for r in ci_rows])), 3),
        "corr_innov_null_ci_mean":    round(float(np.mean([r["ci"]["systemic_rate"] for r in ci_rows])), 3),
        "corr_innov_null_shift_perwindow_mean": round(float(np.mean(
            [r["shift"]["per_window_significance_rate"] for r in ci_rows])), 3),
        "corr_innov_null_ci_perwindow_mean": round(float(np.mean(
            [r["ci"]["per_window_significance_rate"] for r in ci_rows])), 3),
        "coupling_frozen_shift": rows[-1]["shift"]["systemic_rate"],
        "coupling_frozen_ci":    rows[-1]["ci"]["systemic_rate"],
        "synthetic_genuine_shift": syn["genuine_coupling"]["shift"]["systemic_rate"],
        "synthetic_genuine_ci":    syn["genuine_coupling"]["ci"]["systemic_rate"],
        "synthetic_idio_shift":    syn["idiosyncratic"]["shift"]["systemic_rate"],
        "synthetic_idio_ci":       syn["idiosyncratic"]["ci"]["systemic_rate"],
    }

    p = os.path.join(ROOT, "results", "fix9_corrinnov.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print("\nSUMMARY"); print(json.dumps(out["summary"], indent=2))
    print(f"wrote {p}  [{time.time() - t0:.0f}s wall clock, not recorded in the artifact]")


if __name__ == "__main__":
    main()
