"""The released data reproduce the released results, and the paper quotes them correctly."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def panel():
    return np.load(os.path.join(ROOT, "data", "scp_us_features.npz"), allow_pickle=True)


def test_headline_rates_follow_from_the_rule(panel):
    z, p = panel["zr"], panel["ptl"]
    sig = (z > 1.0) & (p < 0.05)
    held = np.array([sig[max(0, i - 4):i + 1].sum() >= 3 for i in range(len(sig))])
    want = load("canonical_us.json")["placebo_real"]
    assert round(sig.mean(), 3) == want["significance_rate"] == 0.217
    assert round(held.mean(), 3) == want["hardened_3_5"] == 0.189


def test_no_daily_prices_or_returns_are_shipped(panel):
    for z in (panel, np.load(os.path.join(ROOT, "results", "us_full_bundle.npz"), allow_pickle=True)):
        n_days = len(z["dates"])
        for key in z.files:
            if key != "dates":
                assert n_days not in z[key].shape and n_days + 1 not in z[key].shape, key


def test_event_table_and_base_rate_agree():
    events = {e["event"] for e in load("canonical_us.json")["events"] if e["timing"] == "LEAD"}
    base = load("fix11_event_base_rate.json")
    assert events == set(base["lead_events"])
    assert base["circular_shift"]["p_at_least_observed"] > 0.05


def test_ledger_rows_have_a_source_and_status():
    with open(os.path.join(ROOT, "numbers_ledger.tsv"), encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t"))[1:]
    assert len(rows) > 300
    for row in rows:
        assert len(row) == 5
        assert os.path.exists(os.path.join(ROOT, row[2])), row
        assert row[4] in {"verified-exact", "regenerated", "corroboration"}


def test_all_release_gates_pass():
    run = subprocess.run([sys.executable, os.path.join(ROOT, "repro", "run_all_checks.py")],
                         capture_output=True, text=True, errors="replace")
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
