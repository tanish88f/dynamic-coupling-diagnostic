"""Draw every figure of the paper, and the README figure, from the saved results. Run: python plots.py

Nothing here changes a result. Where a figure shows a whole distribution of which only summaries are saved (bootstrap
draws of the AUC differences, surrogate values of the pivotality scan), it is redrawn with the analysis code and seeds,
and the saved summaries are asserted to come out again. Drawn illustrations (simulated windows, the two-asset
examples, the ellipses) follow the formulas of the paper and are described as illustrations in the captions.
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.dates import DateFormatter, MonthLocator, YearLocator
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))   # the analysis scripts import each other flat
from analysis import composite as C
from analysis.fix11_event_base_rate import EVENTS, NPZ, is_lead
from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DOT, FAINT, FULL, GREY, GRID, INK, LIGHT, MUTED,
                      ORANGE, RUSTS, SEQ_BLUE, clean, dot, label, panel, plt, rows, save)

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper" / "figs"
NAMES = {"GFC_Lehman": "Sept. 2008", "GFC_Oct2008": "Oct. 2008", "FlashCrash2010": "Flash Crash",
         "USDowngrade2011": "U.S. downgrade", "China2015": "Aug. 2015", "Jan2016": "Jan. 2016",
         "Volmageddon2018": "Feb. 2018", "Q4_2018": "Dec. 2018", "COVID2020": "March 2020", "Jun2022": "June 2022",
         "Sep2022": "Sept. 2022"}


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def bundle():
    return np.load(ROOT / "results" / "us_full_bundle.npz", allow_pickle=True)


def day(s):
    return date.fromisoformat(str(s))


def canvas(width, height):
    """A figure and a function that places an axes by inches from the top left corner."""
    fig = plt.figure(figsize=(width, height))

    def place(left, top, w, h, **kw):
        return fig.add_axes((left / width, 1 - (top + h) / height, w / width, h / height), **kw)

    def text(left, top, s, **kw):
        kw.setdefault("va", "top")
        return fig.text(left / width, 1 - top / height, s, **kw)

    return fig, place, text


def blank(ax, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


# --------------------------------------------------------------------------------------------------- figure 1
def shifted_calendars():
    """Share of circular shifts of the event calendar that give 0, 1, 2, ... leads."""
    d = np.load(NPZ, allow_pickle=True)
    tarr, z, sig = d["tarr"], d["zr"], d["sigr"].astype(float)
    dates = [str(x) for x in d["dates"]]
    idx = [next(i for i, x in enumerate(dates) if x >= s) for _, s, _ in EVENTS]
    lo, hi = int(tarr[0]) + 30, len(dates) - 60
    flag = np.array([is_lead(e, tarr, z, sig) for e in range(lo, hi)])
    span = hi - lo
    leads = np.array([sum(flag[(e - lo + o) % span] for e in idx) for o in range(1, span)])
    return np.bincount(leads, minlength=8) / len(leads)


def auc(pos, neg):
    neg = np.sort(neg)
    below, upto = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((below + upto).sum() / (2 * len(pos) * len(neg)))


def auc_sets():
    """Scores and the pre-event and matched-calm windows of analysis/fix2_auc_ci.py, with its block bootstrap."""
    d = bundle()
    tarr, dates = d["tarr"], list(d["dates"])
    total = len(dates)
    idx = [next((i for i, x in enumerate(dates) if x >= s), total - 1) for _, s, _ in EVENTS]
    idx = [e for e in idx if e < total - 60]
    pre = np.array([any(0 <= e - t <= 25 for e in idx) for t in tarr])
    calm = np.array([min(abs(t - e) for e in idx) > 60 for t in tarr])
    lo, hi = np.percentile(d["avgcorr"][pre], [10, 90])
    matched = calm & (d["avgcorr"] >= lo) & (d["avgcorr"] <= hi)
    scores = {"composite": d["fragr"], "avgcorr": d["avgcorr"], "pc1": d["pc1"], "rvol": d["rvol"], "coverank": -d["coverank"]}

    rng, length = np.random.default_rng(7), 12
    draws = {k: [] for k in scores if k != "composite"}
    for _ in range(1000):
        starts = rng.integers(0, len(tarr) - length + 1, int(np.ceil(len(tarr) / length)))
        take = (starts[:, None] + np.arange(length)).ravel()
        p, m = pre[take], matched[take]
        if p.sum() < 5 or m.sum() < 5:
            continue
        own = auc(scores["composite"][take][p], scores["composite"][take][m])
        for k in draws:
            draws[k].append(own - auc(scores[k][take][p], scores[k][take][m]))

    saved = load("fix2_auc_ci.json")
    assert (pre.sum(), matched.sum()) == (saved["n_pre"], saved["n_matched"])
    for k, v in draws.items():
        draws[k] = np.array(v)
        assert np.allclose(np.percentile(v, [2.5, 97.5]), saved["block_bootstrap_60d_blocks"][k]["ci95"], atol=6e-5), k
        assert abs(auc(scores[k][pre], scores[k][matched]) - saved["auc"][k]) < 6e-4, k
    return scores, pre, matched, draws


def matrix_glyph(ax, x, y, size, diag, off, n=4):
    """A small n x n matrix: diagonal cells and off-diagonal cells filled, empty, or marked as not controlled."""
    cell = size / n
    for i in range(n):
        for j in range(n):
            state = diag if i == j else off
            face = {True: BLUES[3] if i == j else BLUES[1], False: "white", None: BAND_BLUE}[state]
            ax.add_patch(Rectangle((x + j * cell, y + (n - 1 - i) * cell), cell, cell, fc=face, ec="#c9ccd0", lw=0.4))
    ax.add_patch(Rectangle((x, y), size, size, fc="none", ec=INK, lw=0.6))
    if off is None:
        ax.text(x + size * 0.72, y + size * 0.7, "?", ha="center", va="center", fontsize=8.5, color=INK, zorder=4,
                bbox={"boxstyle": "square,pad=0.02", "fc": "white", "ec": "none"})


def summary():
    ab, corr = load("fix10_stage2_ablation.json")["placebo_separation"], load("fix9_corrinnov.json")
    frozen = {s["name"]: s["rate"] for s in load("fix4_surrogates.json")["surrogates"]}["coupling-frozen"]
    b7 = bundle()
    passes = {k: float((b7[k] < C.ALPHA).mean()) for k in ("ptl_r", "ptl_p", "ptl_b")}
    perm = next(p for p in corr["panels"] if p["panel"] == "coupling-frozen")["shift"]["per_window_significance_rate"]
    ar1 = corr["summary"]["corr_innov_null_shift_perwindow_mean"]
    auc_json = load("fix2_auc_ci.json")
    draws = auc_sets()[3]

    H = 4.28
    fig, place, text = canvas(FULL, H)

    # (a) what each control keeps, and how often it is labelled
    text(0.02, 0.02, "(a)  The label stays without any lagged coupling and goes only when same-day correlation goes", fontsize=8)
    n_rows, pitch, top = 5, 0.335, 0.62
    g = place(0.0, top, 3.55, n_rows * pitch)
    blank(g, (0, 3.55), (0, n_rows * pitch))
    heads = ((1.62, "same-day\ncovariance"), (2.34, "effect on\nthe next day"), (3.18, "stage 2\npasses"))
    for x, s in heads:
        text(x, 0.27, s, ha="center", fontsize=7, color=MUTED, linespacing=1.05)
    text(0.02, 0.38, "panel", fontsize=7, color=MUTED)
    cases = [("Observed returns", "", True, True, None, ab["real"]["FULL"], ab["real"]["NO_S2"], passes["ptl_r"]),
             ("Phases randomized", "each stock on its own", False, True, False, ab["phase_randomized"]["FULL"],
              ab["phase_randomized"]["NO_S2"], passes["ptl_p"]),
             ("Days shuffled in blocks", "lags within 10 days kept", True, True, None, ab["block_shuffle"]["FULL"],
              ab["block_shuffle"]["NO_S2"], passes["ptl_b"]),
             ("Days permuted", "no dynamics at all", True, False, False, frozen, frozen, perm),
             ("Correlated AR(1) shocks", "own persistence only", True, True, False, corr["summary"]["corr_innov_null_shift_mean"],
              corr["summary"]["corr_innov_null_shift_mean"], ar1)]
    a = place(4.02, top, 2.9, n_rows * pitch)
    for i, (name, note, cov_off, b_diag, b_off, full, without, p2) in enumerate(cases):
        yc = (n_rows - i - 0.5) * pitch
        if i == 1:
            g.add_patch(Rectangle((0, yc - pitch / 2), 3.55, pitch, fc=BAND_ORANGE, ec="none", alpha=0.55, zorder=0))
            a.axhspan(yc - pitch / 2, yc + pitch / 2, color=BAND_ORANGE, alpha=0.55, lw=0, zorder=0)
        g.text(0.02, yc + (0.055 if note else 0), name, va="center", fontsize=7.6)
        if note:
            g.text(0.02, yc - 0.075, note, va="center", fontsize=6.4, color=MUTED)
        matrix_glyph(g, 1.62 - 0.13, yc - 0.13, 0.26, True, cov_off)
        matrix_glyph(g, 2.34 - 0.13, yc - 0.13, 0.26, b_diag, b_off)
        g.text(3.18, yc, f"{100 * p2:.0f}%" if p2 == 1 else f"{100 * p2:.1f}%", ha="center", va="center", fontsize=7.6)
        a.add_patch(Rectangle((0, yc - 0.085), 100 * full, 0.17, fc=BLUE if i == 0 else BLUES[1], ec="none", zorder=2))
        dot(a, 100 * without, yc, ORANGE, hollow=True, size=5.6, zorder=4)
        if abs(full - without) < 5e-4:
            a.text(100 * full + 1.0, yc, f"{100 * full:.1f}", va="center", fontsize=7.4)
        else:
            a.text(100 * without + 1.0, yc, f"{100 * without:.1f}", va="center", fontsize=7.4, color=ORANGE)
            if full > 0.01:
                a.text(100 * full - 0.4, yc, f"{100 * full:.1f}", va="center", ha="right", fontsize=7.4, color="white", zorder=5)
            else:
                a.text(0.45, yc, f"{100 * full:.1f}", va="center", fontsize=7.4, color=BLUES[4])
    a.axvline(100 * ab["real"]["FULL"], color=INK, lw=0.7, ls=DASH, zorder=3)
    a.set_xlim(0, 28.5)
    a.set_ylim(0, n_rows * pitch)
    a.set_yticks([])
    clean(a)
    a.spines["left"].set_position(("data", 0))
    a.set_xlabel("windows labelled systemic (%)", labelpad=1.5)
    a.add_patch(Rectangle((0.2, n_rows * pitch + 0.215), 1.5, 0.085, fc=BLUE, ec="none", clip_on=False))
    a.text(2.2, n_rows * pitch + 0.258, "three-stage label", fontsize=7, va="center")
    dot(a, 13.0, n_rows * pitch + 0.258, ORANGE, hollow=True, size=5.6, clip_on=False)
    a.text(13.9, n_rows * pitch + 0.258, "slowing stage alone", fontsize=7, va="center")
    a.text(100 * ab["real"]["FULL"], n_rows * pitch + 0.045, "observed rate", fontsize=6.4, ha="center", color=INK)

    # key for the glyphs
    key = place(0.0, top + n_rows * pitch + 0.06, 3.55, 0.22)
    blank(key, (0, 3.55), (0, 0.22))
    for x, face, s in ((0.02, BLUES[3], "own stock"), (0.82, BLUES[1], "across stocks"), (1.82, "white", "absent"),
                       (2.47, BAND_BLUE, "? not removed: unknown")):
        key.add_patch(Rectangle((x, 0.06), 0.1, 0.1, fc=face, ec="#9a9ea3", lw=0.5))
        key.text(x + 0.15, 0.11, s, fontsize=6.6, va="center", color=MUTED)

    # (b) moved calendars
    share = 100 * shifted_calendars()
    p_value = load("fix11_event_base_rate.json")["circular_shift"]["p_at_least_observed"]
    lower = 2.82
    b = place(0.45, lower, 2.35, 1.12)
    k = np.arange(len(share))
    b.bar(k, share, width=0.9, color=[BLUE if i >= 4 else "#d3d6da" for i in k], lw=0)
    for i in k:
        b.text(i, share[i] + 0.8, f"{share[i]:.0f}" if share[i] >= 0.5 else f"{share[i]:.1f}", ha="center", fontsize=6.6)
    b.set_xticks(k)
    b.set_xlim(-0.6, 7.6)
    b.set_ylim(0, 37)
    b.set_xlabel("events with a lead, out of 11", labelpad=1.5)
    b.set_ylabel("shifted calendars (%)", labelpad=2)
    b.text(4.0, 29.5, "actual calendar: 4", fontsize=7, color=BLUE)
    b.text(4.0, 24.5, f"4 or more: $p={p_value:.3f}$", fontsize=7)
    b.plot([4, 4], [share[4] + 4, 22.5], color=BLUE, lw=0.6)
    clean(b)
    text(0.02, lower - 0.21, "(b)  Moving every date together", fontsize=8)

    # (c) distribution of the AUC differences
    base = [("avgcorr", "average correlation"), ("pc1", "first component"), ("rvol", "realized volatility"), ("coverank", "effective rank")]
    c = place(4.38, lower, 2.54, 1.12)
    edges = np.arange(-22, 26) * 0.025
    for i, (key_, name) in enumerate(base):
        y0 = len(base) - 1 - i
        v = draws[key_]
        h = np.histogram(v, edges)[0]
        h = 0.78 * h / max(np.histogram(draws[k_], edges)[0].max() for k_, _ in base)
        assert np.histogram(v, edges)[0].sum() == len(v)
        hh = np.r_[h, h[-1]]
        c.fill_between(edges, y0, y0 + hh, step="post", color="#d3d6da", lw=0)
        c.fill_between(edges, y0, y0 + np.where(edges < -1e-9, hh, 0), step="post", color=RUSTS[0], lw=0)
        c.axhline(y0, color="#9a9ea3", lw=0.5)
        r = auc_json["delong"][key_]
        block = auc_json["block_bootstrap_60d_blocks"][key_]["ci95"]
        c.plot(block, [y0 - 0.13] * 2, "|-", color=INK, lw=0.6, ms=4.5, mew=0.7)        # 95%, resampled blocks
        c.plot(r["ci95"], [y0 - 0.13] * 2, color=BLUE, lw=2.0, solid_capstyle="butt")    # 95%, DeLong
        dot(c, r["diff"], y0 - 0.13, BLUE, size=4.4)
        c.text(0.67, y0 + 0.18, f"+{r['diff']:.3f}", fontsize=7, ha="right")
        c.text(-0.575, y0 + 0.13, name, fontsize=7, ha="right")
        c.text(-0.575, y0 - 0.19, f"{100 * np.mean(v < 0):.0f}% of draws below 0", fontsize=6.2, ha="right", color=ORANGE)
    c.axvline(0, color=INK, lw=0.8)
    c.set_xlim(-0.56, 0.68)
    c.set_ylim(-0.34, len(base) - 0.1)
    c.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
    c.set_yticks([])
    c.set_xlabel("AUC minus baseline AUC", labelpad=1.5)
    clean(c)
    c.spines["left"].set_visible(False)
    text(3.12, lower - 0.21, "(c)  No edge over a simple measure is significant", fontsize=8)
    save(fig, "summary", PAPER, ROOT / "figures" / "summary.png")


# --------------------------------------------------------------------------------------------------- non-identification
def node(ax, xy, name, r=0.13, face="white", edge=INK):
    ax.add_patch(Circle(xy, r, fc=face, ec=edge, lw=0.8, zorder=3))
    ax.text(*xy, name, ha="center", va="center", fontsize=7.2, zorder=4)


def arrow(ax, p, q, color, rad=0.0, lw=1.1, shrink=9, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=7, color=color,
                                 lw=lw, shrinkA=shrink, shrinkB=shrink, zorder=2, ls=ls))


def self_loop(ax, xy, color, side, r=0.13):
    x, y = xy
    arrow(ax, (x + side * r * 0.7, y + r * 0.8), (x + side * r * 0.7, y - r * 0.8), color, rad=-1.9 * side, shrink=0, lw=1.0)


def nonid():
    m, theta = 0.1, 0.4
    A1 = (1 - m) * np.eye(2)
    A2 = np.array([[1 - m - theta, theta], [theta, 1 - m - theta]])
    k = np.arange(0, 13)
    r1 = np.array([np.linalg.matrix_power(A1, i)[:, 0] for i in k])
    r2 = np.array([np.linalg.matrix_power(A2, i)[:, 0] for i in k])
    assert np.allclose(r1.mean(1), r2.mean(1))
    for A in (A1, A2):
        assert np.all(np.linalg.eigvalsh(np.eye(2) - A @ A.T) > 0)

    H = 2.3
    fig, place, text = canvas(FULL, H)
    text(0.02, 0.02, "(a)  Same summaries", fontsize=8)
    for row, (title, coupled, col) in enumerate((("$B_1$: no coupling", False, BLUE), ("$B_2$: coupled", True, ORANGE))):
        g = place(0.0, 0.25 + row * 0.79, 1.55, 0.79)
        blank(g, (0, 1.55), (0, 0.79))
        g.text(0.775, 0.72, title, ha="center", va="center", fontsize=7.6, color=col)
        p, q = (0.45, 0.34), (1.10, 0.34)
        self_loop(g, p, col, -1)
        self_loop(g, q, col, 1)
        if coupled:
            arrow(g, p, q, col, rad=-0.28)
            arrow(g, q, p, col, rad=-0.28)
            g.text(0.775, 0.54, r"$\theta$", ha="center", va="center", fontsize=7.4, color=col)
            g.text(0.775, 0.13, r"$\theta$", ha="center", va="center", fontsize=7.4, color=col)
        node(g, p, "1")
        node(g, q, "2")
    text(0.02, 1.88, "Both:  $\\mathrm{Cov}\\,X=I$, margin $m$,\nmean has autocorrelation $1-m$.", fontsize=7, color=MUTED, linespacing=1.15)

    text(1.78, 0.02, "(b)  Different stock by stock", fontsize=8)
    for row, (title, y1, y2) in enumerate((("stock 1", r1[:, 0], r2[:, 0]), ("stock 2", r1[:, 1], r2[:, 1]))):
        ax = place(2.1, 0.27 + row * 0.53, 1.33, 0.43)
        ax.plot(k, y1, color=BLUE, lw=1.2)
        dot(ax, k, y1, BLUE, size=2.8)
        ax.plot(k, y2, color=ORANGE, lw=1.2)
        dot(ax, k, y2, ORANGE, size=2.8)
        ax.set_xlim(-0.3, 12.3)
        ax.set_ylim(-0.06, 1.08)
        ax.set_yticks([0, 0.5, 1], ["0", "", "1"])
        ax.text(12.2, 1.02, title, ha="right", va="top", fontsize=7)
        ax.set_xticks([0, 4, 8, 12], [])
        clean(ax)
    ax = place(2.1, 1.47, 1.33, 0.43)
    ax.plot(k, r1.mean(1), color=BLUE, lw=2.6)
    ax.plot(k, r2.mean(1), color=ORANGE, lw=1.1, ls=(0, (2.5, 2)))
    ax.set_xlim(-0.3, 12.3)
    ax.set_ylim(-0.06, 0.62)
    ax.set_yticks([0, 0.5], ["0", ".5"])
    ax.set_xticks([0, 4, 8, 12])
    ax.text(12.2, 0.6, "their mean: identical", ha="right", va="top", fontsize=7)
    ax.set_xlabel("days after a unit shock to stock 1", labelpad=1.5)
    clean(ax)
    fig.text(1.83 / FULL, 1 - 1.05 / H, "response", rotation=90, va="center", ha="center", fontsize=7.6)

    # (c) factor model and feedback twin
    text(3.68, 0.02, "(c)  A common factor and its feedback twin", fontsize=8)
    n, phi, v, sigma2 = 6, 0.9, 1.0, 1.0
    b = np.linspace(1.2, 0.4, n)
    c = phi * v / (sigma2 + v * b @ b)
    B = c * np.outer(b, b) - np.eye(n)
    cov = v * np.outer(b, b) + sigma2 * np.eye(n)
    assert np.allclose(phi * v * np.outer(b, b) @ np.linalg.inv(cov) - np.eye(n), B)

    g = place(3.68, 0.25, 1.35, 0.82)
    blank(g, (0, 1.35), (0, 0.82))
    stocks = [(0.18 + 0.2 * i, 0.14) for i in range(n)]
    for s in stocks:
        arrow(g, (0.68, 0.53), s, BLUE, shrink=5, lw=0.9)
        g.add_patch(Circle(s, 0.055, fc="white", ec=INK, lw=0.7, zorder=3))
    self_loop(g, (0.68, 0.53), BLUE, 1, r=0.105)
    node(g, (0.68, 0.53), "$f$", r=0.105, face=BAND_BLUE)
    g.text(0.02, 0.76, "one slowing factor", fontsize=7.2, color=BLUE, va="center")

    g = place(3.68, 1.17, 1.35, 0.82)
    blank(g, (0, 1.35), (0, 0.82))
    ring = [(0.68 + 0.42 * np.cos(t), 0.32 + 0.26 * np.sin(t)) for t in np.pi / 2 + np.arange(6) * np.pi / 3]
    for i in range(6):
        for j in range(i + 1, 6):
            g.plot(*zip(ring[i], ring[j]), color=ORANGE, lw=0.7, zorder=1)
    for s in ring:
        g.add_patch(Circle(s, 0.055, fc="white", ec=INK, lw=0.7, zorder=3))
    g.text(0.02, 0.76, "feedback", fontsize=7.2, color=ORANGE, va="center")
    g.text(0.02, 0.66, "among stocks", fontsize=7.2, color=ORANGE, va="center")

    text(5.08, 0.94, r"$\Rightarrow$", fontsize=13)
    hm = place(5.42, 0.42, 1.18, 1.18)
    off = B + np.eye(n)
    hm.imshow(off, cmap=SEQ_BLUE, vmin=0, vmax=off.max() * 1.05)
    hm.set_xticks([])
    hm.set_yticks([])
    for s in hm.spines.values():
        s.set_linewidth(0.6)
    hm.set_title("the same operator", fontsize=7.6, pad=3)
    cb = place(6.67, 0.42, 0.07, 1.18)
    cb.imshow(np.linspace(off.max() * 1.05, 0, 128)[:, None], cmap=SEQ_BLUE, aspect="auto", extent=(0, 1, 0, off.max() * 1.05))
    cb.set_xticks([])
    cb.yaxis.tick_right()
    cb.set_yticks([0, 0.1, 0.2])
    cb.tick_params(labelsize=6.4, pad=1)
    text(6.01, 1.66, "$B+I=c\\,bb^{\\top}$\nand the same covariance\nand first autocovariance", ha="center", fontsize=7, linespacing=1.15)
    save(fig, "nonid", PAPER)


# --------------------------------------------------------------------------------------------------- theory
def spectrum(m, n=62, gap=0.10):
    return np.concatenate([[-m, -m - gap], np.linspace(-m - gap - 0.05, -0.95, n - 2)])


def capacity(m, h, n=62, gap=0.10):
    """Forward diversification capacity on the aligned spectrum of analysis/fix3_alignment.py."""
    mu = spectrum(m, n, gap)
    s = np.linspace(1.0, 0.3, n) * sum((1 + mu) ** (2 * k) for k in range(h))
    return s.sum() ** 2 / (s ** 2).sum()


def factor_bound_draws():
    """(beta, rho) for the one-factor panels of analysis/fix13_rho_factors.py, with its random sequence."""
    from analysis.fix13_rho_factors import DRAWS, KS, N, NOISE, SEED, baskets, operator
    rng = np.random.default_rng(SEED)
    for k in KS:
        for _ in range(DRAWS):
            baskets(rng, k)
    beta, rho = [], []
    for _ in range(DRAWS):
        b = rng.uniform(0.4, 1.2, N)
        beta.append(float((b ** 2).max() / (b @ b)))
        rho.append(C.rhoB(operator(np.outer(b, b), NOISE ** 2, standardize=False)))
    assert round(min(rho), 4) == load("fix13_rho_factors.json")["one_market_factor"]["rho_min_raw_units"]
    return np.array(beta), np.array(rho)


def theory():
    fix3 = load("fix3_alignment.json")
    H = 4.0
    fig, place, text = canvas(FULL, H)
    top, low, ph = 0.3, 2.28, 1.36

    # (a) the idea: forward covariance of two assets
    text(0.02, 0.02, "(a)  What capacity measures", fontsize=8)
    g = place(0.08, top, 1.62, ph + 0.33)
    blank(g, (-1.1, 1.1), (-1.5, 1.45))
    g.set_aspect("equal", adjustable="box")
    for mm, col, ls in ((0.3, BLUES[0], "-"), (0.05, BLUES[2], "-"), (0.0, BLUES[4], "-")):
        s = np.array([sum((1 + mu) ** (2 * k) for k in range(20)) for mu in (-mm, -0.5)])
        D = s.sum() ** 2 / (s ** 2).sum()
        axes = 2 * np.sqrt(s / s.sum())
        g.add_patch(Ellipse((0, 0), axes[0], axes[1], angle=45, fc="none", ec=col, lw=1.4, ls=ls))
        yy = {0.3: 1.37, 0.05: 1.19, 0.0: 1.01}[mm]
        g.plot([-1.04, -0.9], [yy, yy], color=col, lw=1.5)
        g.text(-0.85, yy, f"$m={mm:g}$: $D={D:.2f}$", fontsize=6.8, va="center")
    arrow(g, (-1.05, -1.3), (-0.65, -1.3), INK, shrink=0, lw=0.7)
    arrow(g, (-1.05, -1.3), (-1.05, -0.9), INK, shrink=0, lw=0.7)
    g.text(-0.62, -1.3, "asset 1", fontsize=6.4, va="center")
    g.text(-1.07, -0.86, "asset 2", fontsize=6.4, va="bottom", ha="left")
    g.text(1.1, -1.3, "two assets, $h=20$", fontsize=6.4, ha="right", va="center", color=MUTED)

    # (b) curves
    text(1.9, 0.02, "(b)  It falls as the margin closes", fontsize=8)
    a = place(2.22, top, 1.58, ph)
    m = np.linspace(0, 0.5, 161)
    for h, col in zip((5, 20, 60), (BLUES[1], BLUES[3], BLUES[4])):
        a.plot(m, [capacity(x, h) for x in m], color=col, lw=1.6)
        label(a, {5: 0.012, 20: 0.044, 60: 0.092}[h], {5: 42.5, 20: 23.5, 60: 9}[h], f"$h={h}$", color=col)
    a.set_xlim(0, 0.5)
    a.set_ylim(0, 60)
    a.set_xlabel("stability margin $m$", labelpad=1.5)
    a.set_ylabel("capacity $D_h$ (of 62)", labelpad=2)
    clean(a)

    # (c) map over margin and horizon
    text(4.12, 0.02, "(c)  Over margin and horizon", fontsize=8)
    a = place(4.46, top, 2.02, ph)
    mg, hg = np.linspace(0, 0.5, 101), np.arange(1, 61)
    Z = np.array([[capacity(x, h) for x in mg] for h in hg])
    levels = np.arange(0, 60.1, 5)
    cs = a.contourf(mg, hg, Z, levels=levels, cmap=SEQ_BLUE)
    lines = a.contour(mg, hg, Z, levels=[10, 20, 30, 40, 50], colors=[INK, INK, "white", "white", "white"], linewidths=0.6)
    a.clabel(lines, fmt="%d", fontsize=6.2, inline_spacing=1, manual=[(0.02, 45), (0.035, 24), (0.06, 16), (0.12, 30), (0.3, 30)])
    for h, col in zip((5, 20, 60), (BLUES[1], BLUES[3], BLUES[4])):
        a.axhline(h, color=INK, lw=0.6, ls=DOT, clip_on=False)
    a.set_yticks([1, 5, 20, 40, 60])
    a.set_xlim(0, 0.5)
    a.set_ylim(1, 60)
    a.set_xlabel("stability margin $m$", labelpad=1.5)
    a.set_ylabel("horizon $h$ (days)", labelpad=1)
    cb = place(6.55, top, 0.08, ph)
    bar = fig.colorbar(cs, cax=cb, ticks=[0, 20, 40, 60])
    bar.outline.set_linewidth(0.6)
    cb.tick_params(labelsize=6.4, pad=1)
    cb.set_title("$D_h$", fontsize=7, pad=3)

    # (d) misalignment
    text(0.02, low - 0.25, "(d)  The sign survives misalignment", fontsize=8)
    b = place(0.45, low, 1.55, ph)
    s = fix3["single_mode_misalignment"]["slope_c_h_by_angle_deg"]
    ang = np.array([int(k) for k in s])
    emp = fix3["empirical_window_angles"]
    b.axvspan(emp["median"], emp["p90"], color=LIGHT, lw=0)
    b.axvline(emp["median"], color=GREY, lw=0.8)
    b.text(emp["median"] + 1.5, 4, "data: median\nto 90th\npercentile", fontsize=6.4, linespacing=1.05)
    b.fill_between(ang, 0, list(s.values()), color=BAND_BLUE, lw=0, alpha=0.6)
    b.plot(ang, list(s.values()), color=BLUE, lw=1.4)
    dot(b, ang, list(s.values()), BLUE, size=3.8)
    lowest = fix3["adversarial_random_multimode"]["min_slope"]
    b.axhline(lowest, color=ORANGE, lw=1, ls=DASH)
    label(b, 1, lowest - 2.5, "lowest of 200 random\nbases, several modes", color=ORANGE, fontsize=6.4, va="top", linespacing=1.05)
    b.set_ylim(0, 72)
    b.set_xlim(0, 90)
    b.set_xticks([0, 30, 60, 90])
    b.set_xlabel("angle of shocks to slow mode (deg)", labelpad=1.5)
    b.set_ylabel("slope $c_{20}$ of capacity", labelpad=2)
    clean(b)

    # (e) Theorem 4a
    text(2.2, low - 0.25, "(e)  One factor keeps $\\rho$ near 1", fontsize=8)
    e = place(2.68, low, 1.35, ph)
    beta, rho = factor_bound_draws()
    x = np.linspace(0, 0.199, 100)
    a_ = (1 - 2 * x) * (1 - x) ** 2
    bound = 2 * np.sqrt(a_) / (1 + a_)
    e.fill_between(x, 0.88, bound, color=LIGHT, lw=0)
    e.plot(x, bound, color=INK, lw=1.2)
    e.plot(beta, rho, "o", ms=2.2, color=BLUE, mew=0, alpha=0.7)
    e.set_xlim(0, 0.2)
    e.set_ylim(0.88, 1.012)
    e.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0", ".05", ".1", ".15", ".2"])
    e.set_yticks([0.9, 0.95, 1.0])
    e.text(0.055, 1.002, "400 simulated panels", fontsize=6.6, color=BLUE, va="bottom")
    e.text(0.07, 0.93, "bound of\nTheorem 4(a)", fontsize=6.8)
    e.set_xlabel("largest loading share $\\beta$", labelpad=1.5)
    e.set_ylabel("population $\\rho$", labelpad=2)
    clean(e)

    # (f) several factors
    text(4.3, low - 0.25, "(f)  Several factors lower $\\rho$, no feedback", fontsize=8)
    c = place(4.72, low, 2.2, ph)
    by_k = load("fix13_rho_factors.json")["by_number_of_baskets"]
    k = [r["K"] for r in by_k]
    c.axhline(0, color=INK, lw=0.6)
    c.fill_between(k, [r["p10"] for r in by_k], [r["p90"] for r in by_k], color=BLUES[0], alpha=0.45, lw=0)
    c.plot(k, [r["median"] for r in by_k], color=BLUE, lw=1.4)
    dot(c, k, [r["median"] for r in by_k], BLUE, size=4.2)
    for r in by_k:
        if r["K"] in (2, 4, 8):
            c.text(r["K"] + 0.25, r["median"] + 0.09, f"{r['median']:.2f}".replace("-", "\u2212"), fontsize=6.8)
    c.text(1.3, 1.02, "one factor", fontsize=6.8, va="center")
    c.text(12.1, 0.93, "line: median\nband: 10\u201390% of\nrandom loadings", fontsize=6.4, ha="right", va="top", color=MUTED, linespacing=1.1)
    c.set_xticks(k)
    c.set_xlim(0.7, 12.3)
    c.set_ylim(-0.45, 1.12)
    c.set_xlabel("number of slowing factors", labelpad=1.5)
    c.set_ylabel("population $\\rho$", labelpad=1)
    clean(c)
    save(fig, "theory", PAPER)


# --------------------------------------------------------------------------------------------------- surrogate test
def surrogate():
    d = bundle()
    rng = np.random.default_rng(3)
    W, n = 120, 16
    f = rng.standard_normal(W)
    X = 0.8 * f[:, None] + 0.6 * rng.standard_normal((W, n))          # simulated: same-day correlation, no lags
    X = (X - X.mean(0)) / X.std(0)
    shift = rng.integers(1, W, n)
    Y = X[(np.arange(W)[:, None] - shift) % W, np.arange(n)]
    big = np.argsort(f)[-1]                                           # the day all stocks move up most

    H = 2.28
    fig, place, text = canvas(FULL, H)
    cmap = plt.get_cmap("RdBu_r")
    for i, (M, title) in enumerate(((X, "(a)  A correlated window"), (Y, "(b)  One surrogate of it"))):
        left = 0.3 + i * 2.02
        text(left - 0.28, 0.02, title, fontsize=8)
        a = place(left, 0.45, 1.72, 1.29)
        a.imshow(M.T, cmap=cmap, vmin=-2.8, vmax=2.8, aspect="auto", interpolation="nearest", extent=(0, W, n, 0))
        a.set_xticks([0, 60, 120])
        a.set_yticks([])
        a.set_xlabel("day in window", labelpad=1.5)
        for s in a.spines.values():
            s.set_linewidth(0.6)
        xs = (big + shift) % W if i else np.full(n, big)
        a.plot(xs + 0.5, np.arange(n) + 0.5, "o", ms=2.6, mfc="none", mec=INK, mew=0.7, ls="none")
        if i == 0:
            a.set_ylabel("stock", labelpad=2)
            a.annotate("one day, all stocks", (big + 0.5, 0), (big + 0.5, -2.1), fontsize=6.8, ha="center", annotation_clip=False,
                       arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6, "shrinkA": 0, "shrinkB": 0})
        else:
            text(left + 0.86, 0.27, "each stock shifted by its own offset", fontsize=6.8, ha="center")
    text(2.14, 1.02, r"$\rightarrow$", fontsize=12, ha="center")
    cb = place(0.62, 2.13, 1.0, 0.055)
    cb.imshow(np.linspace(-2.8, 2.8, 128)[None, :], cmap=cmap, aspect="auto", extent=(-2.8, 2.8, 0, 1))
    cb.set_yticks([])
    cb.set_xticks([])
    text(0.58, 2.10, "down", fontsize=6.4, ha="right")
    text(1.66, 2.10, "up", fontsize=6.4)
    text(2.32, 2.12, "simulated; circles follow one day", fontsize=6.4, color=MUTED)

    text(4.28, 0.02, "(c)  Size is exact, against independence only", fontsize=8)
    a = place(4.68, 0.28, 2.22, 1.56)
    x = np.linspace(0, 1, 601)
    a.plot(x, x, color=INK, lw=0.9, ls=DASH)
    a.fill_between(x, 0, x, color=LIGHT, lw=0, alpha=0.7)
    for key, col, lw in (("ptl_b", BLUES[0], 3.2), ("ptl_r", BLUE, 1.6), ("ptl_p", ORANGE, 1.6)):
        v = (np.sort(np.rint(d[key] * C.NSUR)) + 1) / (C.NSUR + 1)        # p-value of Theorem 3
        a.step(np.r_[0, v, 1], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", color=col, lw=lw)
    a.axvline(3 / (C.NSUR + 1), color=MUTED, lw=0.8, ls=DOT)
    a.set_xlim(-0.012, 1)
    a.set_ylim(0, 1.04)
    a.set_xticks([0, 3 / (C.NSUR + 1), 0.25, 0.5, 0.75, 1], ["0", ".05", ".25", ".5", ".75", "1"])
    a.tick_params(axis="x", labelsize=6.6)
    a.set_yticks([0, 0.5, 1])
    a.set_xlabel("permutation $p$-value $\\hat p$ of the window", labelpad=1.5)
    a.set_ylabel("share of windows with $\\hat p$ at most", labelpad=1)
    clean(a)
    label(a, 0.13, 0.905, "observed (dark) and block-shuffled (light)", color=BLUE, fontsize=6.6)
    label(a, 0.66, 0.3, "phases randomized", color=ORANGE, fontsize=6.8)
    a.text(0.45, 0.49, "exact size", fontsize=6.8, rotation=34, rotation_mode="anchor")
    save(fig, "surrogate", PAPER)


# --------------------------------------------------------------------------------------------------- pivotality
def pivotality_draws():
    """The surrogate values behind results/fix9_corrinnov.json: same panel, windows and random sequence."""
    from analysis.fix9_corrinnov import SEED, corr_innov_panel
    from synthetic import scp_synthetic as S
    X = S.dgp_genuine(np.random.default_rng(S.SEED + 100))
    rng = np.random.default_rng(SEED + 7)
    out = []
    for r in load("fix9_corrinnov.json")["pivotality_scan"]:
        W, n = r["W"], r["n"]
        t = 560 if W <= 240 else 600
        cols = np.linspace(0, X.shape[1] - 1, n).astype(int)
        Xs = C._std(C.resid(X[t - W:t][:, cols]))
        bq = np.linalg.eigh(C.sym(np.corrcoef(Xs.T)))[1][:, -1]
        tl = C.tlB(C.fitB(Xs), bq)
        sh = np.array([C.tlB(C.fitB(Xs[(np.arange(W)[:, None] - rng.integers(1, W, n)) % W, np.arange(n)]), bq) for _ in range(40)])
        ci = np.array([C.tlB(C.fitB(C._std(corr_innov_panel(Xs, rng, burn=60))), bq) for _ in range(40)])
        for got, key in ((tl, "tl_observed"), (sh.mean(), "tl_shift_mean"), (ci.mean(), "tl_corr_innov_mean")):
            assert abs(got - r[key]) < 2e-3, (W, n, key, got, r[key])
        assert np.mean(sh >= tl) == r["p_shift"] and abs(np.mean(ci >= tl) - r["p_corr_innov"]) < 1e-9
        out.append((r, tl, sh, ci))
    return out


def pivotality():
    draws = pivotality_draws()
    parts = {(r["W"], r["n"]): r for r in load("fix9_corrinnov.json")["statistic_decomposition"]}
    H = 2.75
    fig, place, text = canvas(COL, H)
    top, ph = 0.56, 1.84
    a = place(0.74, top, 1.66, ph)
    b = place(2.55, top, 0.8, ph)
    n_rows = len(draws)
    jitter = np.random.default_rng(0)
    for i, (r, tl, sh, ci) in enumerate(draws):
        y = n_rows - 1 - i
        for ax in (a, b):
            if i % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#f4f4f5", lw=0, zorder=0)
        for values, col, dy in ((sh, GREY, 0.17), (ci, ORANGE, -0.17)):
            a.plot(values, y + dy + jitter.uniform(-0.09, 0.09, len(values)), "o", ms=2.2, color=col, mew=0, alpha=0.75)
        a.plot([tl, tl], [y - 0.38, y + 0.38], color=BLUE, lw=2.0, solid_capstyle="butt")
        key = (r["W"], r["n"])
        if key in parts:
            for stat, mark, col, dy in (("tl", "o", ORANGE, 0.2), ("froQ", "s", RUSTS[0], 0.0), ("froF", "D", INK, -0.2)):
                dot(b, parts[key][stat]["p_corr_innov"], y + dy, col, size=3.8, marker=mark, clip_on=False, hollow=stat == "froF")
        else:
            b.text(0.5, y, "not run", fontsize=6.2, color=MUTED, ha="center", va="center")
    for ax in (a, b):
        ax.set_ylim(-0.5, n_rows - 0.5)
        clean(ax)
    a.set_xscale("log")
    lo = min(min(sh.min(), ci.min(), tl) for _, tl, sh, ci in draws)
    hi = max(max(sh.max(), ci.max(), tl) for _, tl, sh, ci in draws)
    a.set_xlim(min(0.15, lo * 0.9), max(10, hi * 1.1))
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if a.get_xlim()[0] <= t <= a.get_xlim()[1]]
    a.set_xticks(ticks, [f"{t:g}" for t in ticks])
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    rows(a, [f"$W={r['W']}$, $N={r['n']}$" for r, *_ in draws], np.arange(n_rows)[::-1])
    a.set_xlabel("statistic $\\ell$ (log scale)", labelpad=1.5)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlim(0, 1.04)
    b.axvline(C.ALPHA, color=INK, lw=0.7, ls=DASH)
    b.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
    b.set_xlabel("$p$ against AR(1)", labelpad=1.5)

    text(0.02, 0.02, "(a)  Surrogate values of $\\ell$", fontsize=8)
    text(2.3, 0.02, "(b)  Which step fails", fontsize=8)
    k = place(0.0, 0.18, COL, 0.34)
    blank(k, (0, COL), (0, 0.34))
    k.plot([0.08, 0.08], [0.18, 0.3], color=BLUE, lw=2)
    k.text(0.14, 0.24, "coupled panel (simulated)", fontsize=6.6, va="center")
    for y, col, s in ((0.11, GREY, "shifted columns"), (-0.0, ORANGE, "correlated AR(1)")):
        k.plot(0.08 if y else 0.08, y + 0.02, "o", ms=2.6, color=col, clip_on=False)
        k.text(0.14, y + 0.02, s + ", 40 draws", fontsize=6.6, va="center")
    for y, mark, col, s, hollow in ((0.24, "o", ORANGE, "$\\ell$", False), (0.13, "s", RUSTS[0], "no projection on $q$\u2019s complement", False),
                                    (0.02, "D", INK, "no eigenvector", True)):
        s = {"s": "no eigenvector, with $q$ removed", "D": "no eigenvector, $q$ kept", "o": "$\\ell$ itself"}[mark]
        dot(k, 1.83, y, col, size=3.8, marker=mark, hollow=hollow, clip_on=False)
        k.text(1.9, y, s, fontsize=6.6, va="center")
    save(fig, "pivotality", PAPER)


# --------------------------------------------------------------------------------------------------- timeline
def timeline():
    d = np.load(NPZ, allow_pickle=True)
    dates, tarr, z = d["dates"], d["tarr"], d["zr"]
    t = [day(dates[i]) for i in tarr]
    timing = {e["event"]: e["timing"] for e in load("canonical_us.json")["events"]}
    H = 3.35
    fig, place, text = canvas(FULL, H)
    left, width = 1.08, FULL - 1.08 - 0.05
    a = place(left, 0.02, width, 2.25)
    b = place(left, 2.33, width, 0.78, sharex=a)
    a.axhline(0, color=FAINT, lw=0.6)
    a.fill_between(t, 1, z, where=z > 1, color=BLUES[1], lw=0, interpolate=True, alpha=0.75)
    a.plot(t, z, color=BLUE, lw=0.8)
    a.axhline(1, color=INK, lw=0.7, ls=DASH)
    lo, top = np.floor(z.min()) - 0.3, 5.4
    a.set_ylim(lo, top + 3.4)
    a.set_yticks([-9, -6, -3, 0, 3])
    look = {"LEAD": (ORANGE, "-", 1.2), "coincident": (MUTED, "-", 0.8), "none": (MUTED, (0, (1.5, 1.5)), 0.8)}
    level = {"GFC_Lehman": (2, "right"), "GFC_Oct2008": (1, "left"), "FlashCrash2010": (2, "left"), "USDowngrade2011": (1, "left"),
             "China2015": (2, "right"), "Jan2016": (1, "left"), "Volmageddon2018": (2, "right"), "Q4_2018": (1, "left"),
             "COVID2020": (2, "left"), "Jun2022": (1, "right"), "Sep2022": (1, "left")}
    for name, s, _ in EVENTS:
        col, ls, lw = look[timing[name]]
        lev, side = level[name]
        yy = top + (0.6 if lev == 1 else 1.95)
        a.plot([day(s)] * 2, [lo, yy + 0.8], color=col, lw=lw, ls=ls, zorder=1)
        a.annotate(NAMES[name], (day(s), yy), xytext=(-2.5 if side == "right" else 2.5, 0), textcoords="offset points",
                   ha=side, fontsize=6.8, color=ORANGE if timing[name] == "LEAD" else INK)
    a.set_ylabel("slowing statistic $z_{\\rm AC}$")
    a.tick_params(axis="x", bottom=False, labelbottom=False)
    clean(a)
    a.spines["bottom"].set_visible(False)
    a.spines["left"].set_bounds(lo, 3)
    a.text(day("2013-09-15"), -6.2, "detection level $z_{\\rm AC}=1$ (dashed)", fontsize=6.8, color=MUTED, ha="center")

    handles = dict(colors=INK)
    for yi, key, col in ((2, "sigr", BLUES[1]), (1, "sysr", BLUES[3])):
        on = d[key].astype(bool)
        for i in np.flatnonzero(on):
            end = t[min(i + 1, len(t) - 1)]
            b.add_patch(Rectangle((t[i].toordinal() - date(1970, 1, 1).toordinal(), yi - 0.36), max((end - t[i]).days, 7) + 2, 0.72, fc=col, ec="none"))
    # every trading day on which the frozen lead rule would fire, had an episode started that day
    zz, sig = d["zr"], d["sigr"].astype(float)
    lo_d, hi_d = int(tarr[0]) + 30, len(dates) - 60
    flag = np.array([is_lead(e, tarr, zz, sig) for e in range(lo_d, hi_d)])
    assert round(float(flag.mean()), 3) == load("fix11_event_base_rate.json")["base_rate_all_days"]
    x = np.array([day(dates[e]).toordinal() - date(1970, 1, 1).toordinal() for e in range(lo_d, hi_d)])
    for i in np.flatnonzero(flag):
        b.add_patch(Rectangle((x[i], -0.36), 3.2, 0.72, fc=ORANGE, ec="none"))
    for name, s, _ in EVENTS:
        e = next(i for i, v in enumerate(dates) if str(v) >= s)
        b.plot(day(s), 0, "v", ms=4, mfc=ORANGE if timing[name] == "LEAD" else "white", mec=INK, mew=0.7, zorder=5)
    b.set_ylim(-0.62, 2.55)
    b.set_yticks([2, 1, 0], ["stages 1 and 2 pass", "labelled systemic", f"a date here counts\nas a lead ({100 * flag.mean():.1f}%)"])
    b.tick_params(axis="y", length=0, labelsize=6.8)
    clean(b)
    b.spines["left"].set_visible(False)
    b.set_xlim(day("2007-01-01"), day("2025-02-01"))
    b.xaxis.set_major_locator(YearLocator(2, month=1, day=1))
    b.xaxis.set_major_formatter(DateFormatter("%Y"))
    save(fig, "timeline", PAPER)


# --------------------------------------------------------------------------------------------------- episodes
def episodes():
    d = np.load(NPZ, allow_pickle=True)
    dates, tarr, z, lab, sig = d["dates"], d["tarr"], d["zr"], d["sysr"].astype(bool), d["sigr"].astype(bool)
    t = np.array([day(dates[i]) for i in tarr])
    spans = [("2007 to 2009", "2007-06-25", "2009-06-30", ["GFC_Lehman", "GFC_Oct2008"]),
             ("February 2018", "2017-06-01", "2018-07-31", ["Volmageddon2018"]),
             ("March 2020", "2019-08-01", "2020-12-31", ["COVID2020"])]
    events = {n: s for n, s, _ in EVENTS}
    saved = {e["event"]: e for e in load("canonical_us.json")["events"]}
    H = 2.75
    fig, place, text = canvas(FULL, H)
    widths, x0 = [2.45, 1.98, 1.98], 0.45
    for (title, s, e, names), w, letter in zip(spans, widths, "abc"):
        a = place(x0, 0.23, w, 1.65)
        b = place(x0, 1.92, w, 0.22)
        k = (t >= day(s)) & (t <= day(e))
        tk, zk = t[k], z[k]
        a.axhline(0, color=FAINT, lw=0.6)
        a.fill_between(tk, 1, zk, where=zk > 1, color=BLUES[1], lw=0, interpolate=True, alpha=0.75)
        a.plot(tk, zk, color=BLUE, lw=1.1)
        a.axhline(1, color=INK, lw=0.7, ls=DASH)
        for name in names:
            i = next(i for i, v in enumerate(dates) if str(v) >= events[name])
            win = (tarr >= i - 30) & (tarr <= i - 5)
            mean, share = float(z[win].mean()), float(sig[win].mean())
            assert abs(mean - saved[name]["zac_pre"]) < 6e-3, (name, mean)
            first, last = day(dates[i - 30]), day(dates[i - 5])
            a.axvspan(first, last, color=BAND_ORANGE, lw=0, zorder=0)
            a.plot([first, last], [mean, mean], color=ORANGE, lw=2.4, solid_capstyle="butt", zorder=5)
            a.plot([first, last], [0.7, 0.7], color=ORANGE, lw=0.8, ls=DOT, zorder=5)
            a.axvline(day(events[name]), color=INK, lw=0.8)
            txt = f"$\\bar z={mean:+.2f}$\n{100 * share:.0f}% pass"
            if name == "GFC_Lehman":
                a.annotate("Sept. 2008\n" + txt, (first, -5.2), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=6.8, linespacing=1.15)
            elif name == "GFC_Oct2008":
                a.annotate("Oct. 2008\n" + txt, (day(events[name]), -5.2), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=6.8, linespacing=1.15)
            elif name == "Volmageddon2018":
                a.annotate("5 February 2018\n" + txt + "\nlead", (day(events[name]), -5.2), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=6.8, linespacing=1.15)
            else:
                a.annotate("trough,\n23 March\n" + txt + "\nno lead", (day(events[name]), -6.3), xytext=(22, 0), textcoords="offset points", ha="left", va="center", fontsize=6.8, linespacing=1.15)
        if title == "2007 to 2009":
            a.annotate("Aug. 2007: $-3.4$", (day("2007-08-09"), -3.39), (day("2007-10-15"), -7.6), fontsize=6.8,
                       arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6, "shrinkB": 1})
        if title == "March 2020":
            a.axvline(day("2020-02-24"), color=MUTED, lw=0.8, ls=(0, (1.5, 1.5)))
            a.annotate("sell-off", (day("2020-02-24"), 5.1), xytext=(-3, 0), textcoords="offset points", ha="right", fontsize=6.8)
        a.set_ylim(np.floor(z.min()) - 0.3, 6.0)
        a.set_yticks([-9, -6, -3, 0, 3], None if letter == "a" else [])
        a.set_xlim(day(s), day(e))
        b.set_xlim(a.get_xlim())
        a.set_xticks([])
        clean(a)
        a.spines["bottom"].set_visible(False)
        if letter != "a":
            a.spines["left"].set_visible(False)
            a.tick_params(axis="y", left=False)
        for yi, arr, col in ((1, sig, BLUES[1]), (0, lab, BLUES[3])):
            for i in np.flatnonzero(arr & k):
                left_ = t[i].toordinal() - date(1970, 1, 1).toordinal()
                b.add_patch(Rectangle((left_, yi - 0.4), 7, 0.8, fc=col, ec="none"))
        b.set_ylim(-0.5, 1.5)
        b.set_yticks([1, 0], ["pass", "label"] if letter == "a" else [])
        b.tick_params(axis="y", length=0, labelsize=6.6, pad=2)
        b.xaxis.set_major_locator(MonthLocator(bymonth=(1, 7) if letter == "a" else (1, 4, 7, 10)))
        b.xaxis.set_major_formatter(DateFormatter("%b %Y" if letter == "a" else "%b %y"))
        clean(b)
        b.spines["left"].set_visible(False)
        text(x0 - 0.04, 0.02, f"({letter})  {title}", fontsize=8)
        if letter == "a":
            a.set_ylabel("slowing statistic $z_{\\rm AC}$", labelpad=2)
        x0 += w + 0.08

    k = place(0.45, 2.45, FULL - 0.5, 0.25)
    blank(k, (0, FULL - 0.5), (0, 0.25))
    k.add_patch(Rectangle((0.02, 0.07), 0.24, 0.13, fc=BAND_ORANGE, ec="none"))
    k.text(0.32, 0.135, "days $-30$ to $-5$ before an episode", fontsize=6.8, va="center")
    k.plot([2.4, 2.62], [0.135, 0.135], color=ORANGE, lw=2.4)
    k.text(2.68, 0.135, "mean $\\bar z$ of $z_{\\rm AC}$ there", fontsize=6.8, va="center")
    k.plot([4.05, 4.27], [0.135, 0.135], color=ORANGE, lw=0.9, ls=DOT)
    k.text(4.33, 0.135, "a lead needs $\\bar z>0.7$ and more than 40% passing", fontsize=6.8, va="center")
    save(fig, "episodes", PAPER)


# --------------------------------------------------------------------------------------------------- horizons
def horizons():
    scores, pre, matched, _ = auc_sets()
    saved = load("fix2_auc_ci.json")["auc"]
    c3 = load("us_corroboration.json")["c3"]
    h = np.array([int(k[1:]) for k in c3])
    H = 4.38
    fig, place, text = canvas(COL, H)

    text(0.02, 0.02, "(a)  25 days before an episode against calm", fontsize=8)
    a = place(0.42, 0.25, 1.6, 1.6)
    a.plot([0, 1], [0, 1], color=INK, lw=0.7, ls=DASH)
    style = [("avgcorr", "average correlation", GREY, "-", 0.9), ("pc1", "first component", GREY, DASH, 0.9),
             ("coverank", "effective rank", GREY, DOT, 1.1), ("rvol", "realized volatility", ORANGE, "-", 1.3),
             ("composite", "diagnostic", BLUE, "-", 1.7)]
    for key, name, col, ls, lw in style:
        pos, neg = scores[key][pre], scores[key][matched]
        th = np.r_[np.inf, np.unique(np.r_[pos, neg])[::-1]]
        tpr = np.array([(pos >= c).mean() for c in th])
        fpr = np.array([(neg >= c).mean() for c in th])
        assert abs(np.trapezoid(tpr, fpr) - saved[key]) < 6e-4
        a.plot(fpr, tpr, color=col, ls=ls, lw=lw)
    a.set_xlim(-0.005, 1)
    a.set_ylim(0, 1.005)
    a.set_aspect("equal", adjustable="box")
    a.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
    a.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
    a.set_xlabel("share of calm windows above", labelpad=1.5)
    a.set_ylabel("share of pre-event windows above", labelpad=1)
    clean(a)
    text(2.12, 0.42, "AUC", fontsize=7, color=MUTED)
    for i, (key, name, col, ls, lw) in enumerate(style[::-1]):
        g = place(2.1, 0.62 + 0.21 * i, 1.29, 0.17)
        blank(g, (0, 1.29), (0, 0.17))
        g.plot([0.01, 0.16], [0.085, 0.085], color=col, ls=ls, lw=lw)
        g.text(0.2, 0.08, f"{saved[key]:.3f}", fontsize=6.8, va="center")
        g.text(0.48, 0.08, name.replace("average", "avg."), fontsize=6.6, va="center")

    text(0.02, 2.31, "(b)  By horizon: eleven episodes per point", fontsize=8)
    b = place(0.42, 2.54, 2.23, 1.5)
    se = 0.09
    b.axhspan(0.5 - 2 * se, 0.5 + 2 * se, color="#efeff0", lw=0, zorder=0)
    b.axhspan(0.5 - se, 0.5 + se, color="#e0e2e5", lw=0, zorder=0)
    b.axhline(0.5, color=INK, lw=0.7, ls=DASH)
    for key, col, lw, ls, mk in (("avgcorr", GREY, 1.0, "-", "o"), ("pc1", GREY, 1.0, DASH, "s"), ("rvol", ORANGE, 1.3, "-", "o"),
                                 ("composite", BLUE, 1.7, "-", "o")):
        v = [c3[k][key] for k in c3]
        b.plot(h, v, color=col, lw=lw, ls=ls)
        dot(b, h, v, col, size=3.8, marker=mk)
    for yy, s, col in ((0.615, "diagnostic", BLUE), (0.545, "volatility", ORANGE), (0.445, "avg.\ncorrelation", INK),
                       (0.385, "first\ncomponent", INK)):
        b.text(63, yy, s, va="center", fontsize=6.8, color=col, linespacing=1.0, clip_on=False)
    b.text(0, 0.5 - 2 * se + 0.008, "grey: chance $\\pm$1 and $\\pm$2 standard errors ($\\approx$0.09)", fontsize=6.4, color=MUTED)
    b.set_xlim(-2, 62)
    b.set_xticks(h)
    b.set_ylim(0.3, 0.76)
    b.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    b.set_xlabel("trading days before the episode", labelpad=1.5)
    b.set_ylabel("AUC", labelpad=2)
    clean(b)
    save(fig, "horizons", PAPER)


# --------------------------------------------------------------------------------------------------- mechanism
def mechanism():
    d = bundle()
    mech = sorted(load("us_corroboration.json")["mechanism"].items(), key=lambda kv: (kv[1]["rho_med"], kv[1]["P_rho_gt_half"]))
    by_k = {r["K"]: r["median"] for r in load("fix13_rho_factors.json")["by_number_of_baskets"]}
    H = 3.98
    fig, place, text = canvas(COL, H)
    top, ph = 0.42, 3.03
    a = place(0.8, top, 1.82, ph)
    edges = np.arange(-0.36, 0.901, 0.03)
    hist = {}
    for name, r in mech:
        v = d[f"boot_rho_{name}"]
        assert np.allclose(np.percentile(v, [10, 90]), r["ci"], atol=6e-3) and abs(np.median(v) - r["rho_med"]) < 6e-3
        hist[name] = np.histogram(v, edges)[0]
        assert hist[name].sum() == len(v)
    peak = max(h.max() for h in hist.values())
    n = len(mech)
    for i, (name, r) in enumerate(mech):
        y0 = n - 1 - i
        hh = 0.86 * np.r_[hist[name], 0] / peak
        a.fill_between(edges, y0, y0 + np.where(edges < 0.5 - 1e-9, hh, 0), step="post", color=BLUES[0], lw=0, zorder=2)
        a.fill_between(edges, y0, y0 + np.where(edges >= 0.5 - 1e-9, hh, 0), step="post", color="#d3d6da", lw=0, zorder=2)
        a.axhline(y0, color="#9a9ea3", lw=0.4, zorder=2.5)
        a.plot(r["ci"], [y0 - 0.14] * 2, color=BLUE, lw=1.2, solid_capstyle="butt", zorder=3)
        dot(a, r["rho_med"], y0 - 0.14, BLUE, size=3.8, zorder=4)
        a.text(1.27, y0 + 0.05, f"{r['rho_med']:.2f}", ha="right", va="center", fontsize=7, clip_on=False)
        a.text(1.57, y0 + 0.05, f"{r['P_rho_gt_half']:.2f}", ha="right", va="center", fontsize=7, clip_on=False)
    a.axvline(0.5, color=INK, lw=0.8, ls=DASH, zorder=3)
    a.axvline(by_k[1], color=INK, lw=1.0, zorder=3)
    a.set_xlim(-0.33, 1.04)
    a.set_ylim(-0.4, n - 0.05)
    rows(a, [NAMES[k] for k, _ in mech], np.arange(n)[::-1] + 0.2)
    a.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1], ["\u2212.25", "0", ".25", ".5", ".75", "1"])
    a.set_xlabel("diagonal consistency $\\rho$", labelpad=1.5)
    clean(a)
    a.spines["left"].set_visible(False)
    for k in (8, 4, 2, 1):
        a.plot([by_k[k]] * 2, [n - 0.05, n + 0.12], color=INK, lw=0.8, clip_on=False)
        a.text(by_k[k], n + 0.2, f"{k}", ha="center", va="bottom", fontsize=6.6, clip_on=False)
    text(0.02, 0.02, "number of independent factors with no feedback\n(population medians, for comparison)", fontsize=6.6,
         color=MUTED, linespacing=1.15)
    text(2.93, top - 0.16, "med.", ha="right", fontsize=6.6, color=MUTED)
    text(3.385, top - 0.17, "$P_{>.5}$", ha="right", fontsize=6.8, color=MUTED)
    k = place(0.0, H - 0.17, COL, 0.15)
    blank(k, (0, COL), (0, 0.15))
    k.add_patch(Rectangle((0.06, 0.03), 0.12, 0.09, fc=BLUES[0], ec="none"))
    k.add_patch(Rectangle((0.18, 0.03), 0.12, 0.09, fc="#d3d6da", ec="none"))
    k.text(0.35, 0.075, "900 block resamples, below/above .5", fontsize=6.6, va="center")
    k.plot([2.3, 2.56], [0.075, 0.075], color=BLUE, lw=1.2)
    dot(k, 2.43, 0.075, BLUE, size=3.8)
    k.text(2.62, 0.075, "median, 80%", fontsize=6.6, va="center")
    save(fig, "mechanism", PAPER)


def main():
    for draw in (summary, nonid, theory, surrogate, pivotality, timeline, episodes, horizons, mechanism):
        draw()
        print("drew", draw.__name__, flush=True)


if __name__ == "__main__":
    main()
