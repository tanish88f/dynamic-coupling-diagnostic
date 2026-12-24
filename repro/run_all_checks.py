#!/usr/bin/env python3
"""
Single-command verification of the released numbers. Exits 0 only if every gate passes:

  1. schema validation of the released result JSONs
  2. ledger integrity (well-formed rows, closed status vocabulary, source files present)
  3. every checked number in the manuscript equals its JSON source
  4. rebuilding the ledger leaves numbers_ledger.tsv unchanged
  5. the analysis scripts that run from shipped data reproduce their JSON byte for byte
     (add --slow for the simulation studies)
  6. no absolute paths or secret-like tokens in shipped text; no dead archive link
  7. the manuscript builds with no undefined references (skipped if TeX is absent)
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import schemas  # noqa: E402

FAILS, NOTES = [], []


def gate(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


print("Verification\n" + "=" * 60)

# ---- 1. schemas ----
print("\n[1] result-JSON schemas")
for name in schemas.SCHEMAS:
    p = os.path.join(ROOT, "results", name)
    if not os.path.exists(p):
        gate(f"schema {name}", False, "file missing")
        continue
    problems = schemas.validate(name, json.load(open(p)))
    gate(f"schema {name}", not problems, "; ".join(problems[:3]))

# ---- 2. ledger integrity ----
print("\n[2] ledger integrity")
led = os.path.join(ROOT, "numbers_ledger.tsv")
rows = [l.rstrip("\n").split("\t") for l in open(led, encoding="utf-8")][1:]
VOCAB = {"verified-exact", "regenerated", "corroboration"}
bad_width = [r for r in rows if len(r) != 5]
bad_status = sorted({r[4] for r in rows if len(r) == 5 and r[4] not in VOCAB})
missing_src = sorted({r[2] for r in rows if len(r) == 5
                      and r[2].startswith("results/")
                      and not os.path.exists(os.path.join(ROOT, r[2]))})
gate("ledger rows well-formed", not bad_width, f"{len(bad_width)} malformed")
gate("ledger statuses in vocabulary", not bad_status, ",".join(bad_status))
gate("ledger source files exist", not missing_src, ",".join(missing_src))
gate("ledger non-trivial", len(rows) >= 200, f"{len(rows)} rows")

# ---- 3. manuscript-number audit ----
print("\n[3] manuscript numbers vs JSON")
r = subprocess.run([sys.executable, os.path.join(ROOT, "results", "verify_consistency.py")],
                   capture_output=True, text=True, errors="replace", cwd=ROOT)
tail = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
gate("verify_consistency.py", r.returncode == 0, tail)

# ---- 4. ledger rebuild idempotent ----
print("\n[4] ledger rebuild idempotence")
before = sha(led)
r = subprocess.run([sys.executable, os.path.join(ROOT, "results", "build_ledger.py")],
                   capture_output=True, text=True, errors="replace", cwd=ROOT)
gate("build_ledger.py runs", r.returncode == 0)
gate("ledger unchanged by rebuild", sha(led) == before)

# ---- 5. determinism of fast scripts ----
print("\n[5] determinism (fast analysis scripts)")
FAST = [("fix2_auc_ci.py", "fix2_auc_ci.json"),
        ("fix10_stage2_ablation.py", "fix10_stage2_ablation.json"),
        ("fix11_event_base_rate.py", "fix11_event_base_rate.json"),
        ("fix13_rho_factors.py", "fix13_rho_factors.json")]
# Simulation studies: about seven minutes in total, so only with --slow.
SLOW = [("../synthetic/scp_synthetic.py", "synthetic_results.json"),
        ("fix7_wn.py", "fix7_wn.json"),
        ("fix12_residualization_size.py", "fix12_residualization_size.json"),
        ("fix14_wraparound_size.py", "fix14_wraparound_size.json")]
# These also need the daily return matrix, which is not redistributed.
NEEDS_RETURNS = [("fix3_alignment.py", "fix3_alignment.json"),
                 ("fix8_portfolio.py", "fix8_portfolio.json")]
# fix9 takes ~6-10 minutes, so it is checked on request rather than on every run:
#   SCP_FULL_DETERMINISM=1 python repro/run_all_checks.py
if os.environ.get("SCP_FULL_DETERMINISM") == "1":
    NEEDS_RETURNS.append(("fix9_corrinnov.py", "fix9_corrinnov.json"))
else:
    NOTES.append("fix9_corrinnov.py determinism not re-run (slow); "
                 "set SCP_FULL_DETERMINISM=1 to include it")
def _has_tier1():
    """Tier-1 = the raw-adjacent return matrix. Absent from distributed archives by design."""
    p = os.path.join(ROOT, "results", "us_full_bundle.npz")
    if not os.path.exists(p):
        return False
    try:
        import numpy as np
        return "R" in set(np.load(p, allow_pickle=True).files)
    except Exception:
        return False


if "--slow" in sys.argv:
    FAST += SLOW
else:
    NOTES.append("simulation studies not rerun; add --slow to include them (about 7 minutes)")
if _has_tier1():
    FAST += NEEDS_RETURNS
else:
    NOTES.append("daily return matrix absent (it is never redistributed): fix3, fix4, fix8 and fix9 "
                 "were not rerun; replication/scp_full_us.py downloads the prices they need")


def rerun(job):
    """Run one script; report whether it reproduced its JSON, and restore the released file if not."""
    script, out = job
    p = os.path.join(ROOT, "results", out)
    before = open(p, "rb").read()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rr = subprocess.run([sys.executable, os.path.join(ROOT, "analysis", script)],
                        capture_output=True, text=True, errors="replace", cwd=ROOT, env=env)
    same = open(p, "rb").read() == before
    if not same:
        open(p, "wb").write(before)
    return out, rr.returncode, same


with ThreadPoolExecutor(max_workers=2) as pool:
    for out, code, same in pool.map(rerun, FAST):
        gate(f"reproduces {out}", code == 0 and same,
             "" if same and code == 0 else ("nonzero exit" if code else "output changed"))

# ---- 6. hygiene ----
print("\n[6] hygiene scan")
PAT = re.compile(r"/Users/|/home/[a-z]|C:\\\\|api[_-]?key\s*=|secret\s*=|password\s*=|"
                 r"bearer\s+[A-Za-z0-9]|BEGIN [A-Z ]*PRIVATE KEY", re.I)
hits = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in {"__pycache__", ".git", ".venv", "venv", ".pytest_cache"}]
    for f in fn:
        if not f.endswith((".py", ".tex", ".bib", ".md", ".json", ".txt", ".cff", ".yml")):
            continue
        if f == "run_all_checks.py":
            continue          # names the patterns it scans for
        p = os.path.join(dp, f)
        try:
            txt = open(p, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        for m in PAT.finditer(txt):
            hits.append(f"{os.path.relpath(p, ROOT)}: {m.group(0)[:32]}")
gate("no absolute paths / secrets in shipped text", not hits, "; ".join(hits[:3]))

# ---- 6b. no dead archive DOI ----
print("\n[6b] archive links")
stale = []
for rel in ("paper/main.tex", "README.md", "CITATION.cff", "repro/DATA_LINEAGE.md"):
    if "zenodo" in open(os.path.join(ROOT, rel), encoding="utf-8").read().lower():
        stale.append(rel)
gate("no link to the never-registered v1.0 DOI", not stale, ",".join(stale))

# ---- 7. optional LaTeX build ----
print("\n[7] LaTeX build (optional)")
if shutil.which("pdflatex") is None:
    NOTES.append("pdflatex absent: manuscript build gate skipped")
    print("  [SKIP] pdflatex not installed")
else:
    with tempfile.TemporaryDirectory() as td:
        for item in ("main.tex", "refs.bib", "main.bbl", "twocolumn.sty"):
            src = os.path.join(ROOT, "paper", item)
            if os.path.exists(src):
                shutil.copy(src, td)
        shutil.copytree(os.path.join(ROOT, "paper", "figs"), os.path.join(td, "figs"))
        ok = True
        for _ in range(2):
            rr = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"],
                                capture_output=True, text=True, errors="replace", cwd=td)
            ok = ok and rr.returncode == 0
        log = open(os.path.join(td, "main.log"), errors="ignore").read()
        undef = len(re.findall(r"Reference `[^']+' on page \d+ undefined|Citation `[^']+' on page \d+ undefined", log))
        gate("standalone pdflatex build", ok and os.path.exists(os.path.join(td, "main.pdf")))
        gate("no undefined refs/citations", undef == 0, f"{undef} undefined")

# ---- summary ----
print("\n" + "=" * 60)
for n in NOTES:
    print("NOTE:", n)
if FAILS:
    print(f"RESULT: FAIL ({len(FAILS)} gate(s)): {', '.join(FAILS)}")
    sys.exit(1)
print("RESULT: ALL GATES PASS")
sys.exit(0)
