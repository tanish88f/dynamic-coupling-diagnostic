#!/usr/bin/env python3
"""
Build the GRT-style numbers ledger: every reported figure -> {value, source file, status}.

Consolidates:
  - canonical_us.json       (N=62 saved features; status: verified-exact)
  - synthetic_results.json  (regenerated synthetic harness; status: regenerated)
  - us_corroboration.json   (N=66 frozen replication; status: corroboration)

Writes numbers_ledger.tsv (repo root of SCP_final) with columns:
  key  value  source_file  source_field  status
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
def J(name): return json.load(open(os.path.join(HERE, name)))

rows = [("key", "value", "source_file", "source_field", "status")]

# ---------- canonical US (N=62, verified-exact from saved features) ----------
c = J("canonical_us.json")
sf = "results/canonical_us.json"
rows += [
    ("us.N", c["panel"]["N"], sf, "panel.N", "verified-exact"),
    ("us.T", c["panel"]["T"], sf, "panel.T", "verified-exact"),
    ("us.WN", c["panel"]["WN"], sf, "panel.WN", "verified-exact"),
    ("us.placebo.frozen_real", c["placebo_real"]["frozen_sign_rule"], sf, "placebo_real", "verified-exact"),
    ("us.placebo.hardened35_real", c["placebo_real"]["hardened_3_5"], sf, "placebo_real", "verified-exact"),
    ("us.sig_rate", c["placebo_real"]["significance_rate"], sf, "placebo_real", "verified-exact"),
    ("us.gfc.sustained_frac", c["gfc"]["sustained_systemic_fraction"], sf, "gfc", "verified-exact"),
    ("us.gfc.zac_mean", c["gfc"]["zac_mean"], sf, "gfc", "verified-exact"),
    ("us.gfc.quantquake_zac", c["gfc"]["quantquake_2007_08_09_zac"], sf, "gfc", "verified-exact"),
]
for r in c["events"]:
    for col in ("sustained_pre40", "sig_pre", "zac_pre", "zac_coin", "timing"):
        rows.append((f"us.event.{r['event']}.{col}", r[col], sf, "events", "verified-exact"))

# ---------- synthetic (regenerated) ----------
if os.path.exists(os.path.join(HERE, "synthetic_results.json")):
    s = J("synthetic_results.json"); sf = "results/synthetic_results.json"
    lf = s["table_locfix"]
    rows += [
        ("syn.phaserand.sign", lf["phase_rand_placebo_systemic_rate"]["sign"], sf, "table_locfix", "regenerated"),
        ("syn.phaserand.surr", lf["phase_rand_placebo_systemic_rate"]["surrogate"], sf, "table_locfix", "regenerated"),
        ("syn.idio.sign", lf["idiosyncratic_false_systemic_rate"]["sign"], sf, "table_locfix", "regenerated"),
        ("syn.idio.surr", lf["idiosyncratic_false_systemic_rate"]["surrogate"], sf, "table_locfix", "regenerated"),
        ("syn.auc.sign", lf["genuine_vs_idiosyncratic_AUC"]["sign"], sf, "table_locfix", "regenerated"),
        ("syn.auc.surr", lf["genuine_vs_idiosyncratic_AUC"]["surrogate"], sf, "table_locfix", "regenerated"),
    ]
    for k, v in s["table_retain"].items():
        rows.append((f"syn.retain.{k}", v, sf, "table_retain", "regenerated"))
    for k, v in s["table_confusion"].items():
        rows.append((f"syn.rho.{k}", v, sf, "table_confusion", "regenerated"))

# ---------- US corroboration (N=66) ----------
if os.path.exists(os.path.join(HERE, "us_corroboration.json")):
    u = J("us_corroboration.json"); sf = "results/us_corroboration.json"
    rows.append(("corrob.N", u["panel"]["N"], sf, "panel.N", "corroboration"))
    for rule, d in u["placebo"].items():
        for col, v in d.items():
            rows.append((f"corrob.placebo.{rule}.{col}", v, sf, "placebo", "corroboration"))
    for k, v in u["c2"].items():
        rows.append((f"corrob.c2.{k}", v, sf, "c2", "corroboration"))
    for nm, m in u["mechanism"].items():
        rows.append((f"corrob.mech.{nm}.rho", m["rho_med"], sf, "mechanism", "corroboration"))
        rows.append((f"corrob.mech.{nm}.label", m["label"], sf, "mechanism", "corroboration"))

# ---------- referee-fix analyses ----------
def add_json(fname, prefix, status):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p): return
    obj = json.load(open(p)); sf = f"results/{fname}"
    def walk(o, key):
        if isinstance(o, dict):
            for k, v in o.items(): walk(v, f"{key}.{k}")
        elif isinstance(o, list):
            pass
        else:
            rows.append((f"{prefix}.{key}".replace("..", "."), o, sf, key, status))
    walk(obj, "")

add_json("fix2_auc_ci.json", "fix2", "regenerated")
add_json("fix3_alignment.json", "fix3", "regenerated")
add_json("fix4_surrogates.json", "fix4", "regenerated")
add_json("fix7_wn.json", "fix7", "regenerated")
add_json("fix8_portfolio.json", "fix8", "regenerated")
add_json("fix9_corrinnov.json", "fix9", "regenerated")
add_json("fix10_stage2_ablation.json", "fix10", "verified-exact")
add_json("fix11_event_base_rate.json", "fix11", "verified-exact")
add_json("fix13_rho_factors.json", "fix13", "verified-exact")
add_json("fix14_wraparound_size.json", "fix14", "regenerated")
for row in json.load(open(os.path.join(HERE, "fix13_rho_factors.json"), encoding="utf-8"))["by_number_of_baskets"]:
    for k in ("p10", "median", "p90"):
        rows.append((f"fix13.baskets_{row['K']}.{k}", row[k], "results/fix13_rho_factors.json",
                     "by_number_of_baskets", "verified-exact"))

out = os.path.join(ROOT, "numbers_ledger.tsv")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
print(f"wrote {out}  ({len(rows)-1} ledger rows)")
