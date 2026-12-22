#!/usr/bin/env python3
"""
SCP full US 2007-2024 — AUGMENTED corroboration harness (saves everything).

A faithful extension of the frozen `scp_full_2008_2024_yfinance.py`. The composite,
thresholds, universe, and pre-registered events are byte-identical; the ONLY changes are
(i) it SAVES the price matrix, returns, every real/placebo/baseline series, the rho
bootstrap draws, and the C2/C3 arrays into one bundle, and (ii) it writes a machine-readable
results JSON so every printed number is reproducible from a released artifact.

Because a fresh 2026 yfinance pull (auto-adjusted prices, current-membership survivors) does
not bit-reproduce the original saved features, this run is reported as a CORROBORATING
replication, not as the canonical headline (which stays locked to data/scp_us_features.npz).
"""
import json, os, sys, time
import numpy as np
try:
    import yfinance as yf, pandas as pd
except Exception:
    sys.exit("pip install yfinance pandas numpy  # then re-run")

START, END = "2007-01-01", "2024-12-31"
W, STEP, KBASE, NSUR = 120, 5, 60, 60
ALPHA, KM = 0.05, (3, 5)
NBOOT, TAU_DETECT, TAU_RHO, CONF = 300, 1.0, 0.50, 0.80
SEED = 7
RNG = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))

UNIVERSE = ["AAPL","MSFT","JNJ","JPM","XOM","PG","KO","PEP","WMT","HD","DIS","MCD","CSCO",
 "INTC","ORCL","IBM","CVX","MRK","PFE","ABT","T","VZ","WFC","BAC","C","GS","MS","AXP",
 "CAT","BA","MMM","GE","HON","UNH","MDT","AMGN","GILD","LLY","BMY","TXN","QCOM","ADBE",
 "NKE","SBUX","LOW","TGT","COST","CL","KMB","MO","DUK","SO","NEE","UNP","UPS","FDX","DE",
 "EMR","COP","SLB","HAL","BK","USB","PNC","SPG","AMT"]
EVENTS = [("GFC_Lehman","2008-09-15"), ("GFC_Oct2008","2008-10-10"),
          ("FlashCrash2010","2010-05-06"), ("USDowngrade2011","2011-08-08"),
          ("China2015","2015-08-24"), ("Jan2016","2016-01-20"),
          ("Volmageddon2018","2018-02-05"), ("Q4_2018","2018-12-24"),
          ("COVID2020","2020-03-23"), ("Jun2022","2022-06-16"), ("Sep2022","2022-09-30")]
PRIOR = {"GFC_Lehman":"coupling(credit/dealer)","GFC_Oct2008":"coupling/common",
 "FlashCrash2010":"exogenous(micro)","USDowngrade2011":"common(macro)",
 "China2015":"common(macro)","Jan2016":"common(macro)","Volmageddon2018":"coupling(vol-unwind)",
 "Q4_2018":"common(macro/liq)","COVID2020":"exogenous(pandemic)","Jun2022":"common(rates)","Sep2022":"common(rates)"}

def load_panel():
    print(f"downloading {len(UNIVERSE)} tickers {START}..{END} ...")
    df = yf.download(UNIVERSE, start=START, end=END, auto_adjust=True, progress=False)
    px = df["Close"].copy() if isinstance(df.columns, pd.MultiIndex) else df.copy()
    px = px.dropna(axis=1, how="all")
    cov = px.notna().mean(0)
    px = px.loc[:, cov[cov >= 0.98].index].ffill().dropna(how="any")
    px = px.loc[:, px.std() > 0]
    dates = px.index.strftime("%Y-%m-%d").tolist()
    C = px.values.astype(float)
    R = np.diff(np.log(C), axis=0); R[np.abs(R) > 0.40] = 0.0
    return R, dates[1:], list(px.columns), C

R, DATES, UNI, PX = load_panel()
T, N = R.shape
print(f"panel: T={T} N={N} W/N={W/N:.2f} span {DATES[0]}..{DATES[-1]}")

def eidx(s):
    for i, d in enumerate(DATES):
        if d >= s: return i
    return T - 1
EV = {nm: eidx(s) for nm, s in EVENTS if eidx(s) < T - W // 2}

# ---- composite (frozen) ----
def sym(M): return .5 * (M + M.T)
def offd(M): Mo = M.copy(); np.fill_diagonal(Mo, 0); return Mo
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); da = np.sqrt((a*a).sum()); db = np.sqrt((b*b).sum())
    return 0. if da < 1e-9 or db < 1e-9 else float((a*b).sum()/(da*db))
def lead(M):
    w = np.sort(np.clip(np.linalg.eigvalsh(sym(M)), 0, None))[::-1]; return w[0]/(w.sum()+1e-12)
def erank(M):
    w = np.clip(np.linalg.eigvalsh(sym(M)), 0, None); s = w.sum(); return (s*s)/(np.sum(w*w)+1e-18) if s > 0 else 1.
def avgcorr(X):
    Cc = np.corrcoef(X.T); Cc = np.nan_to_num(Cc); return Cc[np.triu_indices(X.shape[1], 1)].mean()
def _std(X):
    s = X.std(0); s = np.where(s < 1e-12, 1., s); return (X - X.mean(0))/s
def resid(X):
    m = X.mean(1); b = (X.T@m)/(m@m+1e-12); return X - np.outer(m, b)
def fitB(Xs, r=1e-3):
    Xl = Xs[:-1]; dX = Xs[1:]-Xs[:-1]; G = Xl.T@Xl + r*np.eye(Xs.shape[1]); return (dX.T@Xl)@np.linalg.inv(G)
def tlB(B, bq):
    w1 = np.linalg.eigh(sym(B))[1][:, -1]; off = offd(B); Pq = offd(np.outer(bq, bq))
    return float(w1@(off-(np.sum(off*Pq)/(np.sum(Pq*Pq)+1e-12))*Pq)@w1)
def rhoB(B): return corr(np.diag(B), (np.linalg.eigh(sym(offd(B)))[1][:, -1])**2)
def wfeat(Rmat, t, residualize=True, do_perm=True):
    Xw = Rmat[t-W:t]; X = resid(Xw) if residualize else Xw; Xs = _std(X); n = Xs.shape[1]
    bq = np.linalg.eigh(sym(np.corrcoef(Xs.T)))[1][:, -1]; B = fitB(Xs)
    tl = tlB(B, bq); rho = rhoB(B)
    cm = Xw.mean(1); cm = cm - cm.mean(); ac = float(np.sum(cm[1:]*cm[:-1])/(np.sum(cm*cm)+1e-12))
    ptl = np.nan
    if do_perm:
        ge = 0
        for _ in range(NSUR):
            sh = Xs[(np.arange(W)[:, None]-RNG.integers(1, W, n)) % W, np.arange(n)]
            if tlB(fitB(sh), bq) >= tl: ge += 1
        ptl = ge/NSUR
    return dict(ac=ac, tl=tl, rho=rho, ptl=ptl, avgcorr=avgcorr(Xw), pc1=lead(np.cov(Xw.T)),
                rvol=float(Xw.std()), coverank=erank(np.cov(Xw.T)))
def causal_z(x, K=KBASE):
    z = np.zeros_like(x, float)
    for i in range(len(x)):
        ref = x[max(0, i-K):i] if i > 5 else x[:max(2, i+1)]; z[i] = (x[i]-np.mean(ref))/(np.std(ref)+1e-9)
    return z
TS = list(range(W, T, STEP)); tarr = np.array(TS)
def series(Rmat, residualize=True, do_perm=True):
    K = ['ac','tl','rho','ptl','avgcorr','pc1','rvol','coverank']; out = {k: [] for k in K}; t0 = time.time()
    for n_, t in enumerate(TS):
        f = wfeat(Rmat, t, residualize, do_perm)
        for k in K: out[k].append(f[k])
        if n_ % 50 == 0: print(f"   ...{n_}/{len(TS)} [{time.time()-t0:.0f}s]", end="\r")
    print(); return {k: np.array(v) for k, v in out.items()}
def auc(p, n):
    p = np.asarray(p, float); n = np.asarray(n, float); p = p[np.isfinite(p)]; n = n[np.isfinite(n)]
    if not len(p) or not len(n): return float("nan")
    c = 0.
    for x in p: c += np.sum(x > n) + .5*np.sum(x == n)
    return c/(len(p)*len(n))
def near(t): return min(abs(t-e) for e in EV.values())
def hard_sys(z, ptl, k=KM[0], m=KM[1]):
    sig = (z > TAU_DETECT) & (ptl < ALPHA); s = np.zeros(len(sig), bool)
    for i in range(len(sig)): s[i] = sig[max(0, i-m+1):i+1].sum() >= k
    return sig, s

OUT = {"panel": {"N": N, "T": T, "WN": round(W/N, 3), "span": [DATES[0], DATES[-1]],
                 "n_windows": len(tarr), "universe": UNI, "seed": SEED}}
print("computing real features ..."); Fr = series(R, True, True)
def phase_rand(X):
    Fq = np.fft.rfft(X, axis=0); ph = np.exp(1j*RNG.uniform(0, 2*np.pi, Fq.shape)); ph[0] = 1
    return np.fft.irfft(np.abs(Fq)*ph, n=X.shape[0], axis=0)
def block_shuffle(X, L=10):
    nb = X.shape[0]//L; o = RNG.permutation(nb)
    idx = np.concatenate([np.arange(k*L, k*L+L) for k in o]); out = X.copy(); out[:len(idx)] = X[idx]; return out
print("computing placebos ..."); Fp = series(phase_rand(R), True, True); Fb = series(block_shuffle(R), True, True)
zr, zp, zb = causal_z(Fr['ac']), causal_z(Fp['ac']), causal_z(Fb['ac'])

# EVAL 1
OUT["placebo"] = {"frozen_sign": {"real": round(float(((zr > 1) & (Fr['tl'] > 0)).mean()), 3),
                                  "phase_rand": round(float(((zp > 1) & (Fp['tl'] > 0)).mean()), 3),
                                  "block_shuffle": round(float(((zb > 1) & (Fb['tl'] > 0)).mean()), 3)}}
for k, m in [(2, 3), (3, 5), (5, 10)]:
    _, sr = hard_sys(zr, Fr['ptl'], k, m); _, sp = hard_sys(zp, Fp['ptl'], k, m); _, sb = hard_sys(zb, Fb['ptl'], k, m)
    OUT["placebo"][f"hardened_{k}_{m}"] = {"real": round(float(sr.mean()), 3),
                                           "phase_rand": round(float(sp.mean()), 3),
                                           "block_shuffle": round(float(sb.mean()), 3)}
sigr, sysr = hard_sys(zr, Fr['ptl']); fragr = np.maximum(0, zr)*(Fr['ptl'] < ALPHA)

# EVAL 2
calm = fragr[np.array([near(t) > 60 for t in tarr])]; ev_rows = []
for nm, e in EV.items():
    pre = (tarr >= e-30) & (tarr <= e-5); coin = (tarr >= e-3) & (tarr <= e+7); p40 = (tarr >= e-40) & (tarr <= e+5)
    zpre = float(np.nanmean(zr[pre])) if pre.any() else float('nan'); zc = float(np.nanmean(zr[coin])) if coin.any() else float('nan')
    sg = float(sigr[pre].mean()) if pre.any() else 0.; su = float(sysr[p40].mean()) if p40.any() else 0.
    fp = float(100*np.mean(calm < np.nanmean(fragr[pre]))) if pre.any() else float('nan')
    timing = 'LEAD' if (sg > 0.4 and zpre > 0.7) else ('coincident' if (np.isfinite(zc) and zc > zpre+0.5) else 'none')
    ev_rows.append({"event": nm, "frag_pct": round(fp, 0), "sustained": round(su, 2), "sig_pre": round(sg, 2),
                    "zac_pre": round(zpre, 2), "zac_coin": round(zc, 2), "timing": timing})
OUT["events"] = ev_rows

# EVAL 3 (mechanism, RAW)
def boot_rho(t):
    Xw = R[t-W:t]; rr = []
    for _ in range(NBOOT):
        L = 5; st = RNG.integers(0, W-L, W//L); idx = np.concatenate([np.arange(s, s+L) for s in st])[:W]
        rr.append(rhoB(fitB(_std(Xw[idx]))))
    return np.array(rr)
mech = {}; boot_draws = {}
for nm, e in EV.items():
    rr = np.concatenate([boot_rho(t) for t in range(e-8, e+3, 5)]); pc = float(np.mean(rr > TAU_RHO))
    med = float(np.median(rr)); loq, hiq = (float(x) for x in np.percentile(rr, [10, 90]))
    lab = 'COMMON-FACTOR' if pc >= CONF else ('COUPLING' if (1-pc) >= CONF else 'UNCERTAIN')
    mech[nm] = {"rho_med": round(med, 2), "ci": [round(loq, 2), round(hiq, 2)],
                "P_rho_gt_half": round(pc, 2), "label": lab, "prior": PRIOR.get(nm, '?')}
    boot_draws[nm] = rr
OUT["mechanism"] = mech

# EVAL 4 (C2/C3)
pre_mask = np.array([any(0 <= (e-t) <= 25 for e in EV.values()) for t in tarr]); calm_mask = np.array([near(t) > 60 for t in tarr])
loq, hiq = np.percentile(Fr['avgcorr'][pre_mask], [10, 90]); matched = calm_mask & (Fr['avgcorr'] >= loq) & (Fr['avgcorr'] <= hiq)
OUT["c2"] = {"n_pre": int(pre_mask.sum()), "n_matched": int(matched.sum())}
for nm, arr in [('composite', fragr), ('avgcorr', Fr['avgcorr']), ('pc1', Fr['pc1']), ('rvol', Fr['rvol']), ('coverank', -Fr['coverank'])]:
    OUT["c2"][nm] = round(float(auc(arr[pre_mask], arr[matched])), 3)
OUT["c3"] = {}
for H in [0, 10, 20, 30, 40, 60]:
    row = [round(float(auc([np.nanmean(a[(tarr >= e-H-4) & (tarr <= e-H+4)]) for e in EV.values()], a[matched])), 3)
           for a in [fragr, Fr['avgcorr'], Fr['pc1'], Fr['rvol']]]
    OUT["c3"][f"H{H}"] = {"composite": row[0], "avgcorr": row[1], "pc1": row[2], "rvol": row[3]}

# ---- save bundle + json ----
np.savez(os.path.join(HERE, "..", "results", "us_full_bundle.npz"),
         prices=PX, dates_px=np.array([START]+DATES), R=R, dates=np.array(DATES), uni=np.array(UNI),
         tarr=tarr, zr=zr, zp=zp, zb=zb,
         ac_r=Fr['ac'], tl_r=Fr['tl'], ptl_r=Fr['ptl'], avgcorr=Fr['avgcorr'], pc1=Fr['pc1'],
         rvol=Fr['rvol'], coverank=Fr['coverank'], sysr=sysr, sigr=sigr, fragr=fragr,
         ac_p=Fp['ac'], tl_p=Fp['tl'], ptl_p=Fp['ptl'], ac_b=Fb['ac'], tl_b=Fb['tl'], ptl_b=Fb['ptl'],
         **{f"boot_rho_{k}": v for k, v in boot_draws.items()})
with open(os.path.join(HERE, "..", "results", "us_corroboration.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(OUT, f, indent=2)
print("\n=== placebo ==="); print(json.dumps(OUT["placebo"], indent=2))
print("=== events ===")
for r in ev_rows: print(f"  {r['event']:<16s} sust={r['sustained']:.2f} sig={r['sig_pre']:.2f} zpre={r['zac_pre']:+.2f} zcoin={r['zac_coin']:+.2f} {r['timing']}")
print("=== mechanism ===");
for nm, mm in mech.items(): print(f"  {nm:<16s} rho={mm['rho_med']:+.2f}{mm['ci']} P={mm['P_rho_gt_half']:.2f} -> {mm['label']}")
print("=== C2 ==="); print(json.dumps(OUT["c2"], indent=2))
print("=== C3 ==="); print(json.dumps(OUT["c3"], indent=2))
print("\nwrote results/us_corroboration.json and results/us_full_bundle.npz")
