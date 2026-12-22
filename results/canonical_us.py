#!/usr/bin/env python3
"""
Canonical US 2007-2024 recompute (N=62 survivor panel) from the SAVED features.

This script re-derives every saved-derivable headline number in the manuscript
straight from `data/scp_us_features.npz` (the "62 mega-cap survivors" run that the
event-timing table, GFC-boundary numbers, and COVID analysis were built on). It writes
  - results/canonical_us.json   (machine-readable locked values)
  - results/ledger_us.tsv       (numbers-ledger rows: key, value, source)

Window/event definitions are byte-identical to the frozen harness
`scp_full_2008_2024_yfinance.py` (EVAL 1 / EVAL 2): detection z_AC>1, localization
surrogate p<0.05, k/m = 3/5 persistence; pre=[e-30,e-5], coin=[e-3,e+7], p40=[e-40,e+5];
LEAD <=> sig(pre)>0.4 and z_AC(pre)>0.7.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.abspath(os.path.join(HERE, "..", "data", "scp_us_features.npz"))

TAU_DETECT = 1.0
ALPHA = 0.05
KM = (3, 5)

# Pre-registered events, identical to the frozen harness.
EVENTS = [("GFC_Lehman", "2008-09-15"), ("GFC_Oct2008", "2008-10-10"),
          ("FlashCrash2010", "2010-05-06"), ("USDowngrade2011", "2011-08-08"),
          ("China2015", "2015-08-24"), ("Jan2016", "2016-01-20"),
          ("Volmageddon2018", "2018-02-05"), ("Q4_2018", "2018-12-24"),
          ("COVID2020", "2020-03-23"), ("Jun2022", "2022-06-16"),
          ("Sep2022", "2022-09-30")]
CHARACTER = {"GFC_Lehman": "endog. credit/funding", "GFC_Oct2008": "GFC crash leg",
             "FlashCrash2010": "exogenous (microstructure)", "USDowngrade2011": "macro/credit",
             "China2015": "exogenous", "Jan2016": "risk-off",
             "Volmageddon2018": "endog. vol-unwind", "Q4_2018": "QT/liquidity",
             "COVID2020": "exogenous (pandemic)", "Jun2022": "rates", "Sep2022": "rates"}


def main():
    d = np.load(NPZ, allow_pickle=True)
    tarr, zr, tl, ptl = d["tarr"], d["zr"], d["tl"], d["ptl"]
    fragr, sysr, sigr = d["fragr"], d["sysr"], d["sigr"]
    DATES, UNI = list(d["dates"]), list(d["uni"])
    T, N = len(DATES), len(UNI)

    def eidx(s):
        for i, dd in enumerate(DATES):
            if dd >= s:
                return i
        return T - 1

    EV = {nm: eidx(s) for nm, s in EVENTS if eidx(s) < T - 60}

    out = {"panel": {"N": N, "T": T, "W": 120, "WN": round(120 / N, 3),
                     "span": [DATES[0], DATES[-1]], "n_windows": int(len(tarr)),
                     "universe": UNI, "source_file": "data/scp_us_features.npz"}}

    # ---- placebo (real rates only; placebos not saved -> regenerated separately) ----
    frozen_real = float(((zr > 1) & (tl > 0)).mean())
    out["placebo_real"] = {
        "frozen_sign_rule": round(frozen_real, 3),
        "hardened_3_5": round(float(sysr.mean()), 3),
        "significance_rate": round(float(sigr.mean()), 3),
    }

    # ---- event table (mechanical) ----
    calm = fragr[np.array([min(abs(t - e) for e in EV.values()) > 60 for t in tarr])]
    rows = []
    for nm, e in EV.items():
        pre = (tarr >= e - 30) & (tarr <= e - 5)
        coin = (tarr >= e - 3) & (tarr <= e + 7)
        p40 = (tarr >= e - 40) & (tarr <= e + 5)
        zpre = float(np.nanmean(zr[pre])) if pre.any() else float("nan")
        zc = float(np.nanmean(zr[coin])) if coin.any() else float("nan")
        sg = float(sigr[pre].mean()) if pre.any() else 0.0
        su = float(sysr[p40].mean()) if p40.any() else 0.0
        fp = float(100 * np.mean(calm < np.nanmean(fragr[pre]))) if pre.any() else float("nan")
        timing = ("LEAD" if (sg > 0.4 and zpre > 0.7)
                  else ("coincident" if (np.isfinite(zc) and zc > zpre + 0.5) else "none"))
        rows.append({"event": nm, "character": CHARACTER[nm], "date": DATES[e],
                     "frag_pct": round(fp, 0), "sustained_pre40": round(su, 2),
                     "sig_pre": round(sg, 2), "zac_pre": round(zpre, 2),
                     "zac_coin": round(zc, 2), "timing": timing})
    out["events"] = rows

    # ---- GFC regime + anchor ----
    gi0, gi1 = eidx("2007-08-01"), eidx("2009-03-09")
    reg = (tarr >= gi0) & (tarr <= gi1)
    qq = eidx("2007-08-09")
    k = int(np.argmin(np.abs(tarr - qq)))
    out["gfc"] = {
        "regime_window": ["2007-08-01", "2009-03-09"],
        "sustained_systemic_fraction": round(float(sysr[reg].mean()), 3),
        "zac_mean": round(float(np.nanmean(zr[reg])), 2),
        "frac_zac_gt1": round(float((zr[reg] > 1).mean()), 3),
        "quantquake_2007_08_09_zac": round(float(zr[k]), 2),
    }

    # ---- write json + ledger ----
    jpath = os.path.join(HERE, "canonical_us.json")
    with open(jpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)

    led = [("key", "value", "source")]
    led.append(("us.N", N, "data/scp_us_features.npz:uni"))
    led.append(("us.T", T, "data/scp_us_features.npz:dates"))
    led.append(("us.WN", out["panel"]["WN"], "W/N = 120/N"))
    led.append(("us.placebo.frozen_real", out["placebo_real"]["frozen_sign_rule"],
                "((zr>1)&(tl>0)).mean()"))
    led.append(("us.placebo.hardened_3_5_real", out["placebo_real"]["hardened_3_5"],
                "sysr.mean()"))
    led.append(("us.sig_rate", out["placebo_real"]["significance_rate"], "sigr.mean()"))
    for r in rows:
        for col in ("sustained_pre40", "sig_pre", "zac_pre", "zac_coin", "timing"):
            led.append((f"us.event.{r['event']}.{col}", r[col],
                        "EVAL2 window stat on saved features"))
    led.append(("us.gfc.sustained_frac", out["gfc"]["sustained_systemic_fraction"],
                "sysr[regime].mean()"))
    led.append(("us.gfc.zac_mean", out["gfc"]["zac_mean"], "nanmean(zr[regime])"))
    led.append(("us.gfc.quantquake_zac", out["gfc"]["quantquake_2007_08_09_zac"],
                "zr at window nearest 2007-08-09"))
    tpath = os.path.join(HERE, "ledger_us.tsv")
    with open(tpath, "w", encoding="utf-8", newline="\n") as f:
        for row in led:
            f.write("\t".join(str(x) for x in row) + "\n")

    # ---- console summary ----
    print(f"panel: N={N} T={T} W/N={out['panel']['WN']} span {DATES[0]}..{DATES[-1]} windows={len(tarr)}")
    print(f"placebo real: frozen={frozen_real:.3f} hardened3/5={sysr.mean():.3f} sig={sigr.mean():.3f}")
    print(f"{'event':<16s}{'frag':>5s}{'sust':>6s}{'sig':>6s}{'zpre':>7s}{'zcoin':>7s}  timing")
    for r in rows:
        print(f"{r['event']:<16s}{r['frag_pct']:>5.0f}{r['sustained_pre40']:>6.2f}"
              f"{r['sig_pre']:>6.2f}{r['zac_pre']:>+7.2f}{r['zac_coin']:>+7.2f}  {r['timing']}")
    g = out["gfc"]
    print(f"GFC regime: sustained={g['sustained_systemic_fraction']} zac_mean={g['zac_mean']} "
          f"frac(z>1)={g['frac_zac_gt1']} quantquake={g['quantquake_2007_08_09_zac']}")
    print(f"wrote {jpath}\nwrote {tpath}")


if __name__ == "__main__":
    main()
