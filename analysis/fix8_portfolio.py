#!/usr/bin/env python3
"""
Fix 8 — economic-significance check (NOT an alpha claim).

A deliberately simple, transaction-cost-free long/flat rule: hold the equal-weight portfolio on
days the diagnostic is NOT in the hardened systemic state, hold cash when it is. Positions are
strictly causal: the systemic flag for day t uses only the most recent window that ended on or
before t. We report annualized Sharpe, max drawdown, turnover, time-in-market, and the per-event
contribution of the differential against the always-invested benchmark over each pre-registered event.
This is a cost-free upper bound on the diagnostic's economic value, demonstrating the pre-event
labels coincide with elevated realized drawdown. Reads us_full_bundle.npz; writes results/fix8_portfolio.json.
"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
d = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
R = d["R"]; tarr = d["tarr"]; sysr = d["sysr"].astype(bool); dates = list(d["dates"]); T = R.shape[0]
mkt = R.mean(1)                                    # equal-weight daily return

# causal daily systemic flag: for day t, use the latest window with tarr[j] <= t
flag = np.zeros(T, bool); j = 0
for t in range(T):
    while j + 1 < len(tarr) and tarr[j + 1] <= t: j += 1
    flag[t] = sysr[j] if tarr[0] <= t else False   # invested by default before first window
invested = ~flag
strat = invested * mkt

def ann_sharpe(r): return float(np.mean(r) / (np.std(r) + 1e-12) * np.sqrt(252))
def maxdd(r):
    eq = np.cumprod(1 + r); peak = np.maximum.accumulate(eq); return float(((eq - peak) / peak).min())

turnover = float(np.mean(np.abs(np.diff(invested.astype(float)))))   # fraction of days position flips
res = {
    "benchmark_equalweight": {"ann_sharpe": round(ann_sharpe(mkt), 3), "max_drawdown": round(maxdd(mkt), 3)},
    "long_flat_strategy": {"ann_sharpe": round(ann_sharpe(strat), 3), "max_drawdown": round(maxdd(strat), 3),
                            "time_in_market": round(float(invested.mean()), 3),
                            "turnover_frac_days": round(turnover, 4),
                            "n_switches": int(np.abs(np.diff(invested.astype(int))).sum())},
}

# per-event contribution: cumulative (strat - bench) log-growth differential over [e-5, e+30]
EVENTS = [("Volmageddon2018","2018-02-05"),("Jan2016","2016-01-20"),("USDowngrade2011","2011-08-08"),
          ("Q4_2018","2018-12-24"),("COVID2020","2020-03-23"),("GFC_Lehman","2008-09-15")]
def eidx(s):
    for i,dd in enumerate(dates):
        if dd >= s: return i
    return T-1
ev_contrib = {}
for nm, s in EVENTS:
    e = eidx(s); a, b = max(0, e-5), min(T, e+30)
    g_strat = float(np.prod(1 + strat[a:b]) - 1); g_bench = float(np.prod(1 + mkt[a:b]) - 1)
    ev_contrib[nm] = {"window": [dates[a], dates[b-1]], "strat_ret": round(g_strat, 4),
                      "bench_ret": round(g_bench, 4), "differential": round(g_strat - g_bench, 4),
                      "avoided_drawdown": bool(g_strat - g_bench > 0)}
res["per_event_differential"] = ev_contrib

with open(os.path.join(ROOT, "results", "fix8_portfolio.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(res, f, indent=2)
print("benchmark:", res["benchmark_equalweight"])
print("long/flat :", res["long_flat_strategy"])
for nm, c in ev_contrib.items():
    print(f"  {nm:<16s} diff={c['differential']:+.4f}  (strat {c['strat_ret']:+.4f} vs bench {c['bench_ret']:+.4f})")
print("wrote results/fix8_portfolio.json")
