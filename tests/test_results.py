"""The saved data reproduce the saved results."""
import json
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def panel():
    return np.load(os.path.join(ROOT, "data", "panel62_windows.npz"), allow_pickle=True)


def test_headline_rates_follow_from_the_rule(panel):
    z, p = panel["zr"], panel["ptl"]
    sig = (z > 1.0) & (p < 0.05)
    held = np.array([sig[max(0, i - 4):i + 1].sum() >= 3 for i in range(len(sig))])
    want = load("panel62.json")["placebo_real"]
    assert round(sig.mean(), 3) == want["significance_rate"] == 0.217
    assert round(held.mean(), 3) == want["hardened_3_5"] == 0.189


def test_no_daily_prices_or_returns_are_shipped(panel):
    for z in (panel, np.load(os.path.join(ROOT, "results", "panel66_windows.npz"), allow_pickle=True)):
        n_days = len(z["dates"])
        for key in z.files:
            if key != "dates":
                assert n_days not in z[key].shape and n_days + 1 not in z[key].shape, key


def test_event_table_and_base_rate_agree():
    events = {e["event"] for e in load("panel62.json")["events"] if e["timing"] == "LEAD"}
    base = load("event_base_rate.json")
    assert events == set(base["lead_events"])
    assert base["circular_shift"]["p_at_least_observed"] > 0.05


def test_search_found_nothing_below_the_family_of_theorem5c():
    for row in load("rho_search.json")["sizes"]:
        assert row["smallest_found"] >= row["value_of_theorem_5c"] - 2e-4
