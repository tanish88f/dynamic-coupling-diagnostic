#!/usr/bin/env python3
"""Rerun the computations behind the paper, compare them with the saved results and with the printed numbers.

    python reproduce.py          analyses from the shipped data, the printed numbers, the figures (a few minutes)
    python reproduce.py --slow   also the simulation studies (about ten minutes more)

Each analysis is rerun and its output compared with the saved file in results/, which is then left as it was.
Four analyses need daily returns. These are not redistributed: analysis/second_panel.py downloads the prices
from Yahoo Finance again, which gives close but not identical values, so they are skipped unless the returns are
present. Exit code 1 if any check fails.
"""
import json
import math
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FAST = ["panel62", "event_base_rate", "stage2_ablation", "auc_intervals", "rho_factors", "rho_search"]
SLOW = ["simulated_panels", "window_length", "size_order", "size_persistence"]
NEEDS_RETURNS = ["capacity_alignment", "permuted_days", "portfolio", "correlated_null"]
OUTPUT = {"simulated_panels": "synthetic_results"}
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
failures = []


def report(ok, name, note=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({note})" if note else ""), flush=True)
    if not ok:
        failures.append(name)


def same(a, b, tol):
    """Equal structures with numbers equal to the tolerance."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b))
    return a == b


def rerun(name):
    out = RESULTS / f"{OUTPUT.get(name, name)}.json"
    saved = out.read_bytes()
    run = subprocess.run([sys.executable, str(ROOT / "analysis" / f"{name}.py")], cwd=ROOT, env=ENV,
                         capture_output=True, text=True, errors="replace")
    tol = 2e-2 if name == "rho_search" else 1e-6
    try:
        ok = run.returncode == 0 and same(json.loads(saved), json.loads(out.read_text(encoding="utf-8")), tol)
    finally:
        out.write_bytes(saved)
    last = (run.stderr.strip().splitlines() or [""])[-1] if run.returncode else ""
    report(ok, f"analysis/{name}.py reproduces results/{out.name}", last[:150])


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def num(x, d=3, sign=False):
    """A number as printed in the paper."""
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    s = f"{q:+}" if sign else f"{q}"
    return "0." + "0" * d if s in ("-0." + "0" * d, "+0." + "0" * d) and not sign else s


def printed_numbers():
    """(what, text that must appear in paper/main.tex) built from the saved results."""
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", tex)
    p62, p66 = load("panel62"), load("panel66")
    abl, corr = load("stage2_ablation")["placebo_separation"], load("correlated_null")
    days = {s["name"]: s["rate"] for s in load("permuted_days")["surrogates"]}["coupling-frozen"]
    base, auc, port = load("event_base_rate"), load("auc_intervals"), load("portfolio")
    syn, rho = load("synthetic_results"), load("rho_factors")
    bundle = np.load(RESULTS / "panel66_windows.npz", allow_pickle=True)
    passes = {k: float((bundle[k] < 0.05).mean()) for k in ("ptl_r", "ptl_p", "ptl_b")}
    by_panel = {p["panel"]: p["shift"] for p in corr["panels"]}
    ar1 = corr["summary"]["corr_innov_null_shift_mean"]
    checks = []

    def need(what, text):
        checks.append((what, re.sub(r"\s+", " ", text)))

    # table of controls
    rows = [("Observed returns", passes["ptl_r"], abl["real"]["FULL"], abl["real"]["NO_S2"]),
            ("Phases randomized", passes["ptl_p"], abl["phase_randomized"]["FULL"], abl["phase_randomized"]["NO_S2"]),
            ("Days shuffled in blocks of ten", passes["ptl_b"], abl["block_shuffle"]["FULL"],
             abl["block_shuffle"]["NO_S2"]),
            ("Days permuted", by_panel["coupling-frozen"]["per_window_significance_rate"], days, days),
            ("Correlated AR(1) shocks", corr["summary"]["corr_innov_null_shift_perwindow_mean"], ar1, ar1)]
    for name, a, b, c in rows:
        need(f"controls: {name}", f"{name} & ${num(a)}$ & ${num(b)}$ & ${num(c)}$")
    g = corr["synthetic"]["genuine_coupling"]["shift"]
    need("controls: simulated baskets", f"Simulated, eight baskets & ${num(g['per_window_significance_rate'])}$ & "
         f"${num(g['systemic_rate'])}$")
    need("data: label rates", f"is ${num(p62['placebo_real']['hardened_3_5'])}$ in the first panel and "
         f"${num(p66['placebo']['hardened_3_5']['real'])}$")

    # table of episodes
    names = {"USDowngrade2011": r"U.S.\ downgrade 2011", "Jan2016": "January 2016", "Volmageddon2018": "February 2018",
             "Q4_2018": "December 2018", "GFC_Oct2008": "October 2008", "China2015": "August 2015",
             "Jun2022": "June 2022", "GFC_Lehman": "September 2008", "FlashCrash2010": "Flash Crash 2010",
             "COVID2020": "March 2020", "Sep2022": "September 2022"}
    word = {"LEAD": r"\textbf{Lead}", "coincident": "Coincident", "none": "None"}
    for e in p62["events"]:
        zpre = num(e["zac_pre"], 2, True)
        zpre = "-0.00" if zpre == "-0.00" else zpre
        need(f"episode: {e['event']}", f"{names[e['event']]} & ${num(e['sustained_pre40'], 2)}$ & ${num(e['sig_pre'], 2)}$"
             f" & ${zpre}$ & ${num(e['zac_coin'], 2, True)}$ & {word[e['timing']]}")
    gfc = p62["gfc"]
    need("2007-09", f"the share of systemic windows is ${num(gfc['sustained_systemic_fraction'], 2)}$, the mean of "
         f"$\\zac$ is ${num(gfc['zac_mean'], 2)}$")

    # base rate and calendar shifts
    need("base rate", f"Over all {base['n_days']} admissible days it returns a lead on "
         f"${100 * base['base_rate_all_days']:.1f}\\%$ of them, and on ${100 * base['base_rate_calm_days']:.1f}\\%$ "
         f"of the {base['n_calm_days']} days")
    need("calendar shifts", f"gives ${base['circular_shift']['mean_leads']:.2f}$ leads on average and four or more "
         f"with probability $p={base['circular_shift']['p_at_least_observed']:.3f}$")
    need("Fisher test", f"$p={base['fisher_exogenous']['p_one_sided']:.3f}$")

    # areas under the curve
    a = auc["auc"]
    need("AUC", f"Its AUC is ${num(a['composite'])}$, against ${num(a['avgcorr'])}$ for average correlation, "
         f"${num(a['pc1'])}$ for the first component's share, ${num(a['rvol'])}$ for realized volatility and "
         f"${num(a['coverank'])}$ for effective rank")
    for key, name in (("avgcorr", "Average correlation"), ("pc1", "First component share"),
                      ("rvol", "Realized volatility"), ("coverank", "Effective rank")):
        d, ci = auc["delong"][key], auc["block_bootstrap_60d_blocks"][key]["ci95"]
        need(f"AUC table: {name}", f"{name} & ${num(a[key])}$ & ${num(d['diff'], 3, True)}$ & ${num(d['se_delong'])}$ & "
             f"$[{num(ci[0], 3, True)},{num(ci[1], 3, True)}]$")

    # trading rule
    bench, strat = port["benchmark_equalweight"], port["long_flat_strategy"]
    need("trading rule", f"Sharpe ratio is ${num(strat['ann_sharpe'])}$ against ${num(bench['ann_sharpe'])}$")

    # simulated panels
    fix = syn["table_locfix"]
    need("simulated: uncalibrated", f"labels ${num(fix['idiosyncratic_false_systemic_rate']['sign'])}$ of all windows")
    need("simulated: AUC", f"rises from an AUC of ${num(fix['genuine_vs_idiosyncratic_AUC']['sign'], 2)}$ to "
         f"${num(fix['genuine_vs_idiosyncratic_AUC']['surrogate'], 2)}$")
    mean_rho = syn["table_confusion"]
    for key, name in (("genuine", "Eight slowing baskets"), ("common_strong", "Slowing, low noise"),
                      ("common_weak", "Slowing, high noise"), ("static_corr", "Constant correlation, no dynamics")):
        row = re.search(re.escape(name) + r" & [^&]*& \$([+-][0-9.]+)\$", flat)
        report(bool(row) and abs(float(row.group(1)) - mean_rho[key]) < 0.006, f"printed: mean rho, {name}")

    # several factors
    med = {r["K"]: r["median"] for r in rho["by_number_of_baskets"]}
    need("several factors", f"median is ${num(med[2], 2)}$ with two, ${num(med[4], 2)}$ with four and "
         f"${num(med[8], 2)}$ with eight")

    # size studies
    order = {(r["N"], r["phi"]): r for r in load("size_order")["rows"]}
    for n, ratio in ((12, "10.0"), (24, "5.0"), (36, "3.3"), (48, "2.5"), (60, "2.0")):
        cells = [num(order[n, p][k]) for k in ("released", "corrected") for p in (0.0, 0.3, 0.8)]
        need(f"order of operations: N={n}", f"${n}$ & ${ratio}$ & " + " & ".join(f"${c}$" for c in cells))
    wrap = load("size_persistence")["rows"]
    for key, name in (("correlation", "Correlation, 2 columns"), ("released", "Released order, 62"),
                      ("refit", "Shifted first, 62")):
        need(f"near a unit root: {name}", name + " & " + " & ".join(f"${num(r[key])}$" for r in wrap))
    decomp = corr["statistic_decomposition"]
    for r in decomp:
        need(f"decomposition: W={r['W']}, N={r['n']}", f"${r['W']}$ & ${r['n']}$ & ${num(r['tl']['p_corr_innov'])}$ & "
             f"${num(r['froQ']['p_corr_innov'])}$ & ${num(r['froF']['p_corr_innov'])}$")
    wn = load("window_length")["by_ratio"]
    cells = [f"${wn[k]['coupling_eig_rel_error_median']:.1f}$" for k in ("1.5", "1.9", "2.5", "4.0")]
    need("window length", "Relative error of leading eigenvalue & " + " & ".join(cells))

    for what, text in checks:
        report(text in flat, f"printed: {what}")


def main():
    slow = "--slow" in sys.argv
    print("Analyses rerun from the shipped data")
    for name in FAST + (SLOW if slow else []):
        rerun(name)
    if not slow:
        print("  skipped: the simulation studies " + ", ".join(SLOW) + " (add --slow)")
    if (ROOT / "data" / "local" / "panel66_returns.npz").exists():
        for name in NEEDS_RETURNS:
            rerun(name)
    else:
        print("  skipped: " + ", ".join(NEEDS_RETURNS) + " (daily returns are not redistributed)")
    print("Numbers printed in the paper")
    printed_numbers()
    print("Figures")
    fig = subprocess.run([sys.executable, str(ROOT / "plots.py")], cwd=ROOT, env=ENV, capture_output=True, text=True,
                         errors="replace")
    report(fig.returncode == 0, "plots.py draws every figure", (fig.stderr.strip().splitlines() or [""])[-1][:150]
           if fig.returncode else "")
    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
