#!/usr/bin/env python3
"""
How often would an arbitrary date count as a LEAD?

The event table labels an episode LEAD when, over the 30 to 5 trading days before it, more than
40% of windows are significant and the mean z_AC exceeds 0.7. Four of the eleven episodes meet
that rule. This script asks what the same rule returns on dates that are not events, which is the
comparison needed before "4 of 11" can be read as evidence of early warning.

Three numbers are reported:
  1. the LEAD frequency over every admissible trading day, and over calm days only
     (more than 60 trading days from any event);
  2. a circular-shift test: the whole event calendar is moved by the same offset, which keeps
     the spacing between events and the serial dependence of the diagnostic;
  3. Fisher's exact test for LEAD among the eight episodes not labelled exogenous against the
     three that are.

Runs offline from data/scp_us_features.npz in about a second; writes
results/fix11_event_base_rate.json.
"""
import json
import os
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
NPZ = os.path.join(ROOT, "data", "scp_us_features.npz")

EVENTS = [("GFC_Lehman", "2008-09-15", False), ("GFC_Oct2008", "2008-10-10", False),
          ("FlashCrash2010", "2010-05-06", True), ("USDowngrade2011", "2011-08-08", False),
          ("China2015", "2015-08-24", True), ("Jan2016", "2016-01-20", False),
          ("Volmageddon2018", "2018-02-05", False), ("Q4_2018", "2018-12-24", False),
          ("COVID2020", "2020-03-23", True), ("Jun2022", "2022-06-16", False),
          ("Sep2022", "2022-09-30", False)]


def is_lead(e, tarr, z, sig):
    """The frozen LEAD rule of results/canonical_us.py at trading-day index e."""
    pre = (tarr >= e - 30) & (tarr <= e - 5)
    return bool(pre.any() and sig[pre].mean() > 0.4 and np.nanmean(z[pre]) > 0.7)


def main():
    d = np.load(NPZ, allow_pickle=True)
    tarr, z, sig = d["tarr"], d["zr"], d["sigr"].astype(float)
    dates = [str(x) for x in d["dates"]]
    idx = [next(i for i, x in enumerate(dates) if x >= s) for _, s, _ in EVENTS]
    lead = [is_lead(e, tarr, z, sig) for e in idx]
    n, k = len(idx), sum(lead)

    lo, hi = int(tarr[0]) + 30, len(dates) - 60          # full pre-window, same tail cut as the table
    days = np.arange(lo, hi)
    flag = np.array([is_lead(e, tarr, z, sig) for e in days])
    calm = np.array([min(abs(e - i) for i in idx) > 60 for e in days])

    span = hi - lo
    offsets = np.arange(1, span)
    shifted = np.array([sum(flag[(e - lo + o) % span] for e in idx) for o in offsets])

    exo = [x for _, _, x in EVENTS]
    n_exo = sum(exo)
    k_exo = sum(a and b for a, b in zip(lead, exo))
    # P(no more than k_exo of the k leads fall on the exogenous episodes | margins)
    fisher = sum(comb(n_exo, j) * comb(n - n_exo, k - j) for j in range(k_exo + 1)) / comb(n, k)

    out = {
        "rule": "sig(pre) > 0.4 and mean z_AC(pre) > 0.7 over trading days [-30, -5]",
        "n_events": n, "n_lead": k,
        "lead_events": [nm for (nm, _, _), f in zip(EVENTS, lead) if f],
        "base_rate_all_days": round(float(flag.mean()), 3), "n_days": int(len(days)),
        "base_rate_calm_days": round(float(flag[calm].mean()), 3), "n_calm_days": int(calm.sum()),
        "circular_shift": {"n_offsets": int(len(offsets)),
                           "mean_leads": round(float(shifted.mean()), 2),
                           "p_at_least_observed": round(float((np.sum(shifted >= k) + 1)
                                                              / (len(offsets) + 1)), 3)},
        "fisher_exogenous": {"lead_exogenous": k_exo, "n_exogenous": n_exo,
                             "lead_other": k - k_exo, "n_other": n - n_exo,
                             "p_one_sided": round(fisher, 3)},
    }
    p = os.path.join(ROOT, "results", "fix11_event_base_rate.json")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
