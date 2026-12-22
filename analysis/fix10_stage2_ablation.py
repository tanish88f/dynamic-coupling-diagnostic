#!/usr/bin/env python3
"""
Fix 10 -- ablation of the localization stage.

Fix 9 established that stage 2 is satisfied in 96.5% of windows on the observed panel, so it is
very nearly non-binding there. The immediate question is then what stage 2 is for. This script
answers it by removing the stage and rerunning every claim that depends on it.

  FULL    sig_t = 1{z_AC,t > tau} AND 1{p_tl,t < alpha}   (released three-stage rule)
  NO-S2   sig_t = 1{z_AC,t > tau}                          (slowing detection only)

Both are then put through the identical 3/5 persistence rule and the identical event-timing rule,
so the comparison isolates the localization gate and nothing else. Everything is read from saved
features; no surrogates are regenerated, so the script is exactly reproducible and fast.

Writes results/fix10_stage2_ablation.json.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import composite as C

TAU, ALPHA, K, M = C.TAU_DETECT, C.ALPHA, C.KM[0], C.KM[1]

EVENTS = [("GFC_Lehman", "2008-09-15"), ("GFC_Oct2008", "2008-10-10"),
          ("FlashCrash2010", "2010-05-06"), ("USDowngrade2011", "2011-08-08"),
          ("China2015", "2015-08-24"), ("Jan2016", "2016-01-20"),
          ("Volmageddon2018", "2018-02-05"), ("Q4_2018", "2018-12-24"),
          ("COVID2020", "2020-03-23"), ("Jun2022", "2022-06-16"),
          ("Sep2022", "2022-09-30")]


def persist(sig, k=K, m=M):
    s = np.zeros(len(sig), bool)
    for i in range(len(sig)):
        s[i] = sig[max(0, i - m + 1):i + 1].sum() >= k
    return s


def variants(z, ptl):
    """(significance indicator, systemic label) under both rules."""
    full = (z > TAU) & (ptl < ALPHA)
    nos2 = (z > TAU)
    return {"FULL": (full, persist(full)), "NO_S2": (nos2, persist(nos2))}


def main():
    out = {"rule": {"FULL": "1{z_AC>tau} AND 1{p_tl<alpha}, then 3/5 persistence",
                    "NO_S2": "1{z_AC>tau} only, then 3/5 persistence"},
           "tau": TAU, "alpha": ALPHA, "persistence": f"{K}/{M}"}

    # ---------- 1. placebo separation: the decisive test of whether stage 2 is load-bearing ----------
    b = np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)
    rates = {}
    for nm, zk, pk in (("real", "zr", "ptl_r"), ("phase_randomized", "zp", "ptl_p"),
                       ("block_shuffle", "zb", "ptl_b")):
        v = variants(b[zk], b[pk])
        rates[nm] = {k: round(float(v[k][1].mean()), 3) for k in ("FULL", "NO_S2")}
    out["placebo_separation"] = rates
    out["placebo_gap"] = {
        k: {"real_minus_phase_randomized": round(rates["real"][k] - rates["phase_randomized"][k], 3),
            "real_minus_block_shuffle": round(rates["real"][k] - rates["block_shuffle"][k], 3)}
        for k in ("FULL", "NO_S2")}

    # ---------- 2. event timing on the canonical N=62 panel ----------
    d = np.load(os.path.join(ROOT, "data", "scp_us_features.npz"), allow_pickle=True)
    tarr, zr, ptl = d["tarr"], d["zr"], d["ptl"]
    DATES = list(d["dates"])
    T = len(DATES)

    def eidx(s):
        for i, dd in enumerate(DATES):
            if dd >= s:
                return i
        return T - 1

    EV = {nm: eidx(s) for nm, s in EVENTS if eidx(s) < T - 60}
    V = variants(zr, ptl)

    timing = {}
    for key, (sig, sysr) in V.items():
        rows = []
        for nm, e in EV.items():
            pre = (tarr >= e - 30) & (tarr <= e - 5)
            coin = (tarr >= e - 3) & (tarr <= e + 7)
            p40 = (tarr >= e - 40) & (tarr <= e + 5)
            zpre = float(np.nanmean(zr[pre])) if pre.any() else float("nan")
            zc = float(np.nanmean(zr[coin])) if coin.any() else float("nan")
            sg = float(sig[pre].mean()) if pre.any() else 0.0
            su = float(sysr[p40].mean()) if p40.any() else 0.0
            lab = ("LEAD" if (sg > 0.4 and zpre > 0.7)
                   else ("coincident" if (np.isfinite(zc) and zc > zpre + 0.5) else "none"))
            rows.append({"event": nm, "sustained_pre40": round(su, 2),
                         "sig_pre": round(sg, 2), "timing": lab})
        timing[key] = rows
        out.setdefault("real_rate_canonical", {})[key] = round(float(sysr.mean()), 3)
    out["event_timing"] = timing

    a = {r["event"]: r["timing"] for r in timing["FULL"]}
    z_ = {r["event"]: r["timing"] for r in timing["NO_S2"]}
    changed = {k: [a[k], z_[k]] for k in a if a[k] != z_[k]}
    out["timing_labels_changed"] = changed
    out["timing_identical"] = (len(changed) == 0)
    out["n_lead"] = {k: sum(1 for r in timing[k] if r["timing"] == "LEAD") for k in timing}

    out["finding"] = (
        "Removing the localization stage leaves the event-timing split unchanged"
        if out["timing_identical"] else
        f"Removing the localization stage changes {len(changed)} event label(s): {changed}"
    ) + (". The stage remains load-bearing for the placebo control: without it the phase-randomized "
         f"rate rises from {rates['phase_randomized']['FULL']} to "
         f"{rates['phase_randomized']['NO_S2']}, collapsing the real-versus-placebo gap from "
         f"{out['placebo_gap']['FULL']['real_minus_phase_randomized']} to "
         f"{out['placebo_gap']['NO_S2']['real_minus_phase_randomized']}."
         if rates["phase_randomized"]["NO_S2"] > rates["phase_randomized"]["FULL"] + 0.02 else
         ". The placebo control also survives removal, so the stage is redundant on this panel.")

    p = os.path.join(ROOT, "results", "fix10_stage2_ablation.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("placebo_separation", "placebo_gap", "real_rate_canonical",
                       "timing_identical", "timing_labels_changed", "n_lead")}, indent=2))
    print("\n" + out["finding"])
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
