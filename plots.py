"""Draw the README figure from the saved results. Run: python plots.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.fix11_event_base_rate import EVENTS, NPZ, is_lead

ROOT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID, BLUE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#b9b9b9"


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    sur = {s["name"]: s["rate"] for s in load("fix4_surrogates.json")["surrogates"]}
    corr = load("fix9_corrinnov.json")["summary"]["corr_innov_null_shift_mean"]
    bars = [("Observed returns", sur["real"], BLUE),
            ("Phase-randomized\n(assets made independent)", sur["phase-randomized"], GREY),
            ("Block shuffle\n(10-day blocks kept)", sur["block-shuffle (L=10)"], GREY),
            ("Rows permuted\n(covariance kept, no dynamics)", sur["coupling-frozen"], GREY),
            ("Correlated AR(1) shocks\n(no cross-asset lags)", corr, GREY)]

    d = np.load(NPZ, allow_pickle=True)
    tarr, z, sig = d["tarr"], d["zr"], d["sigr"].astype(float)
    dates = [str(x) for x in d["dates"]]
    idx = [next(i for i, x in enumerate(dates) if x >= s) for _, s, _ in EVENTS]
    lo, hi = int(tarr[0]) + 30, len(dates) - 60
    flag = np.array([is_lead(e, tarr, z, sig) for e in range(lo, hi)])
    span = hi - lo
    leads = np.array([sum(flag[(e - lo + o) % span] for e in idx) for o in range(1, span)])
    share = np.bincount(leads, minlength=8) / len(leads)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(bars))[::-1]
    a.barh(y, [v for _, v, _ in bars], color=[c for *_, c in bars], height=0.56)
    for yi, (_, v, _) in zip(y, bars):
        a.text(v + 0.004, yi, f"{v:.1%}", va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, [n for n, *_ in bars])
    a.tick_params(axis="y", colors=INK)
    a.set_xlim(0, 0.29)
    a.set_xticks([])
    a.spines["bottom"].set_visible(False)
    a.set_title("Share of windows labelled systemic", loc="left", fontsize=11, pad=12)

    k = np.arange(len(share))
    b.bar(k, share, width=0.62, color=[BLUE if i == 4 else GREY for i in k])
    b.set_xticks(k)
    b.set_yticks([0, 0.1, 0.2, 0.3], ["0%", "10%", "20%", "30%"])
    b.set_axisbelow(True)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.set_xlabel("Events, out of 11, preceded by a lead signal", color=MUTED, fontsize=9.5)
    b.set_title("Lead count when the event calendar is shifted", loc="left", fontsize=11, pad=12)
    b.annotate("Actual calendar: 4", (4, share[4]), (4.15, share[4] + 0.075), fontsize=9.5, color=INK,
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    for ax in (a, b):
        style(ax)
    a.spines["bottom"].set_visible(False)
    fig.tight_layout(w_pad=3)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "summary.png"), dpi=170, metadata={"Software": None})


if __name__ == "__main__":
    main()
