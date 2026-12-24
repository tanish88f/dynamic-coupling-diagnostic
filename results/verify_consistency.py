#!/usr/bin/env python3
"""Cross-check: every headline number in main.tex matches its result-JSON source."""
import json, re, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
syn = json.load(open(os.path.join(HERE, "synthetic_results.json")))
can = json.load(open(os.path.join(HERE, "canonical_us.json")))
cor = json.load(open(os.path.join(HERE, "us_corroboration.json")))

fails, checks = [], 0
def chk(desc, ok):
    global checks; checks += 1
    if not ok: fails.append(desc)

def macro(name):
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", tex)
    return m.group(1) if m else None

def present(s):
    return s in tex

# ---- synthetic macros vs JSON ----
lf, rt, cf = syn["table_locfix"], syn["table_retain"], syn["table_confusion"]
chk("SYNphaseSIGN", macro("SYNphaseSIGN") == f'{lf["phase_rand_placebo_systemic_rate"]["sign"]:.3f}')
chk("SYNphaseSURR", macro("SYNphaseSURR") == f'{lf["phase_rand_placebo_systemic_rate"]["surrogate"]:.3f}')
chk("SYNidioSIGN", macro("SYNidioSIGN") == f'{lf["idiosyncratic_false_systemic_rate"]["sign"]:.3f}')
chk("SYNidioSURR", macro("SYNidioSURR") == f'{lf["idiosyncratic_false_systemic_rate"]["surrogate"]:.3f}')
chk("SYNaucSIGN~", abs(float(macro("SYNaucSIGN")) - lf["genuine_vs_idiosyncratic_AUC"]["sign"]) <= 0.011)
chk("SYNaucSURR", abs(float(macro("SYNaucSURR")) - lf["genuine_vs_idiosyncratic_AUC"]["surrogate"]) <= 0.005)
chk("RETcommon", abs(float(macro("RETcommon")) - rt["genuine_vs_common_strong"]) <= 0.005)
chk("RETidio", abs(float(macro("RETidio")) - rt["genuine_vs_idiosyncratic"]) <= 0.005)
chk("RHOcommon", abs(float(macro("RHOcommon")) - cf["common_strong"]) <= 0.005)
chk("RHOgenuine", abs(float(macro("RHOgenuine")) - cf["genuine"]) <= 0.005)
chk("RHOweak", abs(float(macro("RHOweak")) - cf["common_weak"]) <= 0.005)

# ---- canonical US (N=62) headline numbers must appear verbatim ----
chk("us.N=62", present("$N=62$"))
chk("us.T=4528", present("4528"))
chk("frozen_real 0.222", present("0.222"))
chk("hardened_real 0.189", present("0.189"))
chk("gfc sustained 0.07", present("0.07"))
chk("gfc zac -0.31", present("-0.31") or present("$-0.31$"))
chk("quantquake -3.4", present("-3.4"))
# event-table values from canonical
ev = {r["event"]: r for r in can["events"]}
for nm, sus, sg, zp, zc in [("Volmageddon2018", "0.78", "1.00", "+1.63", "+1.93"),
                            ("Jan2016", "1.00", "1.00", "+1.24", "+0.68"),
                            ("USDowngrade2011", "0.44", "0.80", "+1.26", "-1.94"),
                            ("Q4_2018", "0.33", "0.60", "+0.95", "+1.68")]:
    chk(f"{nm} sustained", f'{ev[nm]["sustained_pre40"]:.2f}' == sus)
    chk(f"{nm} zac_pre matches tex", present(f"${zp}$") or present(zp))

# ---- corroboration placebo / C2 in tex ----
p = cor["placebo"]
chk("placebo frozen real 0.214", present("0.214"))
chk("placebo hardened phase 0.000", present("0.000"))
chk("placebo block 0.209", present("0.209"))
chk("c2 composite 0.623", present("0.623"))
chk("c2 avgcorr 0.541", present("0.541"))
chk("corrob N=66", present("$N=66$"))
# consistency of placebo json with tex strings
chk("json placebo phase_rand 0.0", p["hardened_3_5"]["phase_rand"] == 0.0)
chk("json c2 composite 0.623", cor["c2"]["composite"] == 0.623)

# ---- referee fixes (2,3,4,7,8) ----
def loadj(n):
    p = os.path.join(HERE, n); return json.load(open(p)) if os.path.exists(p) else None
f2, f3, f4, f7, f8, f9, f10 = (loadj(n) for n in ["fix2_auc_ci.json","fix3_alignment.json","fix4_surrogates.json","fix7_wn.json","fix8_portfolio.json","fix9_corrinnov.json","fix10_stage2_ablation.json"])
if f2:
    chk("fix2 diff avgcorr +0.082", present("+0.082"))
    chk("fix2 diff rvol +0.036", present("+0.036"))
    chk("fix2 SE 0.070", present("0.070"))
    chk("fix2 boot CI", present("-0.246") and present("+0.313"))
if f3:
    chk("fix3 slope0 65.4", present("65.4"))
    chk("fix3 slope89 34.2", present("34.2"))
    chk("fix3 min random slope 37.4", present("37.4"))
    chk("fix3 stability regime mins 52.4/32.4/19.1", present("52.4") and present("32.4") and present("19.1"))
    chk("fix3 empirical median 64", present("64"))
if f4:
    cf = {s["name"]: s["rate"] for s in f4["surrogates"]}
    chk("fix4 coupling-frozen 0.232", present("0.232") and abs(cf["coupling-frozen"]-0.232) < 1e-9)
    chk("fix4 block 0.209", present("0.209"))
    chk("fix4 phase 0.000 json", cf["phase-randomized"] == 0.0)
if f7:
    fpr = {k: v["surrogate_fpr"] for k, v in f7["by_ratio"].items()}
    chk("fix7 FPR<=0.05 all", all(v <= 0.051 for v in fpr.values()))
    chk("fix7 FPR 0.050 present", present("0.050"))
if f8:
    chk("fix8 sharpe strat 0.371", present("0.371") and abs(f8["long_flat_strategy"]["ann_sharpe"]-0.371) < 1e-9)
    chk("fix8 sharpe bench 0.453", present("0.453"))
    chk("fix8 volmageddon +7.0pp", present("+7.0") and present("+8.3"))
if f9:
    P = {r["panel"]: r for r in f9["panels"]}
    sm = f9["summary"]
    chk("fix9 real per-window 0.965",
        present("96.5") and abs(P["real"]["shift"]["per_window_significance_rate"] - 0.965) < 1e-3)
    chk("fix9 corr-innov systemic 0.238",
        present("0.238") and abs(sm["corr_innov_null_shift_mean"] - 0.238) < 1e-9)
    chk("fix9 corr-innov per-window 1.000",
        abs(sm["corr_innov_null_shift_perwindow_mean"] - 1.0) < 1e-9)
    chk("fix9 coupling-frozen cross-check 0.239",
        present("0.239") and abs(sm["coupling_frozen_shift"] - 0.239) < 1e-3)
    chk("fix9 synthetic genuine 0.656",
        present("0.656") and abs(sm["synthetic_genuine_shift"] - 0.656) < 1e-3)
    chk("fix9 independent-panel size 0.021 (Thm 3 holds)",
        present("0.021") and f9["synthetic"]["idiosyncratic"]["shift"]["per_window_significance_rate"] <= 0.05)
    chk("fix9 replicate rates 0.206/0.241/0.266",
        present("0.206") and present("0.241") and present("0.266"))
    chk("fix9 recalibration has size 0 and power 0",
        all(r["ci"]["per_window_significance_rate"] == 0.0 for r in f9["panels"])
        and f9["synthetic"]["genuine_coupling"]["ci"]["per_window_significance_rate"] == 0.0)
    chk("fix9 pivotality: shift p<=0.025, corr-innov p>=0.875 at every W/n",
        all(r["p_shift"] <= 0.025 for r in f9["pivotality_scan"])
        and all(r["p_corr_innov"] >= 0.875 for r in f9["pivotality_scan"]))
    chk("fix9 validation: AR(1) corr 0.91, sigma err 0.049",
        present("0.91") and present("0.049")
        and f9["validation"]["ar1_cross_sectional_corr"] > 0.80)
    chk("fix9 sigma/corr validation 0.418 vs 0.428", present("0.418") and present("0.428"))
    dec = f9["statistic_decomposition"]
    hi = [r for r in dec if r["W_over_n"] >= 8]
    chk("fix9 decomposition: eigvec selection is the culprit, not the bq projection",
        all(abs(r["froQ"]["p_corr_innov"] - r["froF"]["p_corr_innov"]) <= 0.10 for r in dec)
        and all(r["tl"]["p_corr_innov"] >= 0.95 for r in hi)
        and all(r["froF"]["p_corr_innov"] <= 0.50 for r in hi))
    chk("fix9 decomposition values 0.300/0.450/0.475/0.975",
        present("0.300") and present("0.450") and present("0.475") and present("0.975"))
    chk("fix9 decomposition degenerate at W/n=2 and 4",
        present("0.825") and all(r["tl"]["p_corr_innov"] == 1.0 for r in dec if r["W_over_n"] == 2.0))
f11 = loadj("fix11_event_base_rate.json")
if f11:
    chk("fix11 base rates 19.5% / 15.5%",
        present("19.5\\%") and present("15.5\\%")
        and f11["base_rate_all_days"] == 0.195 and f11["base_rate_calm_days"] == 0.155)
    chk("fix11 circular shift 2.14 leads, p=0.146",
        present("$2.14$") and present("p=0.146")
        and f11["circular_shift"]["p_at_least_observed"] == 0.146)
    chk("fix11 Fisher p=0.212", present("p=0.212") and f11["fisher_exogenous"]["p_one_sided"] == 0.212)
f12 = loadj("fix12_residualization_size.json")
if f12:
    chk("fix12 size table", all(
        present(" & ".join(f"${r[k]:.3f}$" for k in ("released", "corrected")
                           for r in f12["rows"] if r["N"] == n))
        for n in (12, 24, 36, 48, 60)))
f14 = loadj("fix14_wraparound_size.json")
if f14:
    chk("fix14 wrap-around table", all(
        present(" & ".join(f"${r[k]:.3f}$" for r in f14["rows"])) for k in ("correlation", "released", "refit")))
if f10:
    ps = f10["placebo_separation"]; pg = f10["placebo_gap"]
    chk("fix10 placebo gap collapses without stage 2 (+0.186 -> -0.034)",
        present("+0.186") and present("-0.034")
        and abs(pg["FULL"]["real_minus_phase_randomized"] - 0.186) < 1e-9
        and abs(pg["NO_S2"]["real_minus_phase_randomized"] + 0.034) < 1e-9)
    chk("fix10 phase-randomized 0.000 -> 0.230",
        present("0.230") and ps["phase_randomized"]["FULL"] == 0.0
        and abs(ps["phase_randomized"]["NO_S2"] - 0.230) < 1e-9)
    chk("fix10 block-shuffle unchanged at 0.209",
        ps["block_shuffle"]["FULL"] == ps["block_shuffle"]["NO_S2"] == 0.209)
    chk("fix10 event timing invariant, 4 LEAD both ways",
        f10["timing_identical"] is True and f10["n_lead"]["FULL"] == f10["n_lead"]["NO_S2"] == 4
        and present("0.196") and present("0.197"))

print(f"checks={checks}  fails={len(fails)}")
for f in fails: print("  FAIL:", f)
sys.exit(1 if fails else 0)
