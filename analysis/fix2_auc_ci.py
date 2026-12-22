#!/usr/bin/env python3
"""
Fix 2 — confidence intervals on the C2 AUC differences (composite vs each static baseline).

Two complementary inferences on AUC(composite) - AUC(baseline), on the SAME pre-event vs
matched-calm window sets (paired):
  (a) DeLong-DeLong-Clarke-Pearson closed-form SE for correlated AUCs (placement-value /
      structural-component estimator), giving a normal-approx 95% CI;
  (b) moving-block bootstrap over the window timeline (block length = 12 windows ~ 60 trading
      days, the user-specified block; also reported at 24 windows for robustness), 1000 draws,
      reporting the 2.5/97.5 percentiles of the AUC-difference distribution.
Reads the saved window-level series (us_full_bundle.npz); writes results/fix2_auc_ci.json.
"""
import json, os, math, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
d = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
tarr = d["tarr"]; dates = list(d["dates"]); T = len(dates)
fragr, avgcorr, pc1, rvol, coverank = d["fragr"], d["avgcorr"], d["pc1"], d["rvol"], d["coverank"]
rng = np.random.default_rng(7)

# pre-event vs matched-calm masks (identical construction to replication/scp_full_us.py EVAL4)
EVENTS = [("GFC_Lehman","2008-09-15"),("GFC_Oct2008","2008-10-10"),("FlashCrash2010","2010-05-06"),
          ("USDowngrade2011","2011-08-08"),("China2015","2015-08-24"),("Jan2016","2016-01-20"),
          ("Volmageddon2018","2018-02-05"),("Q4_2018","2018-12-24"),("COVID2020","2020-03-23"),
          ("Jun2022","2022-06-16"),("Sep2022","2022-09-30")]
def eidx(s):
    for i,dd in enumerate(dates):
        if dd >= s: return i
    return T-1
EV = {nm: eidx(s) for nm,s in EVENTS if eidx(s) < T - 60}
near = lambda t: min(abs(t-e) for e in EV.values())
pre_mask = np.array([any(0 <= (e-t) <= 25 for e in EV.values()) for t in tarr])
calm_mask = np.array([near(t) > 60 for t in tarr])
lo, hi = np.percentile(avgcorr[pre_mask], [10, 90])
matched = calm_mask & (avgcorr >= lo) & (avgcorr <= hi)

# scores oriented so higher => more pre-event-like (coverank: lower erank => more concentrated)
SCORES = {"composite": fragr, "avgcorr": avgcorr, "pc1": pc1, "rvol": rvol, "coverank": -coverank}

def auc(pos, neg):
    c = sum(np.sum(x > neg) + 0.5*np.sum(x == neg) for x in pos)
    return float(c / (len(pos)*len(neg)))

# ---- DeLong covariance of all AUCs on the shared (pre, calm) sets ----
names = list(SCORES.keys())
POS = {k: SCORES[k][pre_mask] for k in names}
NEG = {k: SCORES[k][matched] for k in names}
m = pre_mask.sum(); n = matched.sum()
def psi(a, b):  # a: (m,), b: (n,) -> placement matrix mxn
    A = a[:, None]; B = b[None, :]; return (A > B).astype(float) + 0.5*(A == B)
V10 = {}; V01 = {}; AUC = {}
for k in names:
    P = psi(POS[k], NEG[k])
    V10[k] = P.mean(1); V01[k] = P.mean(0); AUC[k] = float(P.mean())
def cov(u, v):  # sample covariance
    return float(np.cov(np.vstack([u, v]))[0, 1])
def auc_cov(k, l):
    s10 = cov(V10[k], V10[l]); s01 = cov(V01[k], V01[l]); return s10/m + s01/n

delong = {}
for k in names:
    if k == "composite": continue
    diff = AUC["composite"] - AUC[k]
    var = auc_cov("composite","composite") + auc_cov(k,k) - 2*auc_cov("composite",k)
    se = float(np.sqrt(max(var, 0)))
    z = diff/se if se > 0 else np.nan
    delong[k] = {"auc_composite": round(AUC["composite"],3), "auc_baseline": round(AUC[k],3),
                 "diff": round(diff,4), "se_delong": round(se,4),
                 "ci95": [round(diff-1.96*se,4), round(diff+1.96*se,4)],
                 "z": round(float(z),2), "p_one_sided": round(float(0.5*math.erfc(z/np.sqrt(2))) if se>0 else float("nan"),3)}

# ---- moving-block bootstrap over the window timeline ----
def block_boot_ci(Lwin, ndraw=1000):
    nblocks = int(np.ceil(len(tarr)/Lwin))
    out = {k: [] for k in names if k != "composite"}
    idx_all = np.arange(len(tarr))
    for _ in range(ndraw):
        starts = rng.integers(0, len(tarr)-Lwin+1, nblocks)
        samp = np.concatenate([idx_all[s:s+Lwin] for s in starts])
        pm = pre_mask[samp]; mm = matched[samp]
        if pm.sum() < 5 or mm.sum() < 5: continue
        ac_comp = auc(fragr[samp][pm], fragr[samp][mm])
        for k in out:
            ac_b = auc(SCORES[k][samp][pm], SCORES[k][samp][mm])
            out[k].append(ac_comp - ac_b)
    return {k: {"ci95": [round(float(np.percentile(v,2.5)),4), round(float(np.percentile(v,97.5)),4)],
                "median": round(float(np.median(v)),4), "n_draws": len(v)} for k, v in out.items()}

boot12 = block_boot_ci(12)   # ~60 trading days
boot24 = block_boot_ci(24)   # ~ window-overlap length

res = {"n_pre": int(m), "n_matched": int(n), "auc": {k: round(AUC[k],3) for k in names},
       "delong": delong, "block_bootstrap_60d_blocks": boot12, "block_bootstrap_120d_blocks": boot24}
with open(os.path.join(ROOT, "results", "fix2_auc_ci.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(res, f, indent=2)
print(f"n_pre={m} n_matched={n}")
for k in delong:
    db = delong[k]; b = boot12[k]
    print(f"  composite-{k:<9s} diff={db['diff']:+.3f}  SE(DeLong)={db['se_delong']:.3f}  "
          f"CI_DeLong=[{db['ci95'][0]:+.3f},{db['ci95'][1]:+.3f}]  CI_boot60d=[{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}]")
print("wrote results/fix2_auc_ci.json")
