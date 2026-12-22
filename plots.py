"""Draw every figure of the paper, and the README figure, from the saved results. Run: python plots.py"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from analysis.fix11_event_base_rate import EVENTS, NPZ, is_lead
from figstyle import (BLUE, BLUES, COL, DASH, FULL, GREEN, GREY, INK, LIGHT, MUTED, ORANGE, clean, dot, panel, plt,
                      rows, save)

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper" / "figs"
NAMES = {"GFC_Lehman": "Sept. 2008", "GFC_Oct2008": "Oct. 2008", "FlashCrash2010": "Flash Crash",
         "USDowngrade2011": "U.S. downgrade", "China2015": "Aug. 2015", "Jan2016": "Jan. 2016",
         "Volmageddon2018": "Feb. 2018", "Q4_2018": "Dec. 2018", "COVID2020": "March 2020", "Jun2022": "June 2022",
         "Sep2022": "Sept. 2022"}


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def day(s):
    return date.fromisoformat(str(s))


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


def summary():
    ab, corr = load("fix10_stage2_ablation.json")["placebo_separation"], load("fix9_corrinnov.json")["summary"]
    frozen = {s["name"]: s["rate"] for s in load("fix4_surrogates.json")["surrogates"]}["coupling-frozen"]
    auc = load("fix2_auc_ci.json")
    fig = plt.figure(figsize=(FULL, 2.35))
    a, b, c = (fig.add_axes((x, 0.17, w, 0.73)) for x, w in ((0.181, 0.21), (0.462, 0.2), (0.797, 0.188)))

    data = [("Observed returns", ab["real"]["FULL"], ab["real"]["NO_S2"]),
            ("Phases randomized", ab["phase_randomized"]["FULL"], ab["phase_randomized"]["NO_S2"]),
            ("Days shuffled in blocks", ab["block_shuffle"]["FULL"], None),
            ("Days permuted", frozen, None),
            ("Correlated AR(1) shocks", corr["corr_innov_null_shift_mean"], None)]
    y = np.arange(len(data))[::-1]
    for yi, (name, full, without) in zip(y, data):
        a.plot([0, 100 * full], [yi, yi], color=LIGHT, lw=2.2, zorder=1)
        if without is not None:
            dot(a, 100 * without, yi, ORANGE, hollow=True, size=5, label="slowing stage only" if yi == y[0] else None)
        dot(a, 100 * full, yi, BLUE, size=5.4, label="three-stage rule" if yi == y[0] else None)
        if without is None or full == 0:
            a.text(100 * full + 1.1, yi, f"{100 * full:.1f}", va="center", fontsize=7)
    a.text(100 * data[0][1] - 1.0, y[0] + 0.33, f"{100 * data[0][1]:.1f}", ha="center", fontsize=7)
    a.text(100 * data[1][2] + 1.1, y[1], f"{100 * data[1][2]:.1f}", va="center", fontsize=7)
    a.text(100 * data[0][2] + 1.1, y[0], f"{100 * data[0][2]:.1f}", va="center", fontsize=7)
    rows(a, [n for n, *_ in data], y)
    a.set_xlim(0, 29)
    a.set_ylim(-1.25, len(data) - 0.45)
    a.set_xlabel("windows labelled systemic (%)")
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], loc="lower left", bbox_to_anchor=(-0.72, -0.03), ncol=2, columnspacing=1.2, handletextpad=0.1)
    clean(a, "x")
    panel(a, "a", "What the label responds to", x=-0.8)

    share = 100 * shifted_calendars()
    k = np.arange(len(share))
    b.bar(k, share, width=0.66, color=[BLUE if i == 4 else LIGHT for i in k])
    b.set_xticks(k)
    b.set_xlabel("events with a lead, out of 11")
    b.set_ylabel("shifted calendars (%)")
    b.set_ylim(0, 33)
    b.annotate("actual\ncalendar", (4, share[4] + 0.5), (4.6, share[4] + 7.5), fontsize=7, linespacing=1.05,
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkB": 1})
    clean(b)
    panel(b, "b", "Leads after moving the dates", x=-0.27)

    base = [("avgcorr", "Average correlation"), ("pc1", "First component"), ("rvol", "Realized volatility"),
            ("coverank", "Effective rank")]
    y = np.arange(len(base))[::-1]
    for yi, (key, _) in zip(y, base):
        r, w = auc["delong"][key], auc["block_bootstrap_60d_blocks"][key]["ci95"]
        c.plot(w, [yi, yi], color=LIGHT, lw=5, solid_capstyle="butt", label="95%, blocks" if yi == y[0] else None)
        c.plot(r["ci95"], [yi, yi], color=BLUES[1], lw=1.6, label="95%, DeLong" if yi == y[0] else None)
        dot(c, r["diff"], yi, BLUE, size=5.2)
        c.text(max(r["diff"], 0.115), yi + 0.2, f"+{r['diff']:.3f}", ha="center", fontsize=7)
    c.axvline(0, color=INK, lw=0.7)
    rows(c, [n for _, n in base], y)
    c.set_xlim(-0.32, 0.46)
    c.set_ylim(-1.05, len(base) - 0.4)
    c.set_xlabel("AUC minus baseline AUC")
    c.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.08, -0.04), columnspacing=0.9, handletextpad=0.4)
    clean(c, "x")
    panel(c, "c", "Edge over simple measures", x=-0.68)
    save(fig, "summary", PAPER, ROOT / "figures" / "summary.png")


def timeline():
    d = np.load(NPZ, allow_pickle=True)
    dates, tarr, z = d["dates"], d["tarr"], d["zr"]
    t = [day(dates[i]) for i in tarr]
    timing = {e["event"]: e["timing"] for e in load("canonical_us.json")["events"]}
    fig, (a, b) = plt.subplots(2, 1, figsize=(FULL, 2.75), sharex=True, gridspec_kw={"height_ratios": [6.2, 1], "hspace": 0.09})
    a.plot(t, z, color=BLUE, lw=0.9)
    a.axhline(1, color=INK, lw=0.7, ls=DASH)
    a.axhline(0, color="#c4c8cd", lw=0.6)
    lo, top = np.floor(z.min()) - 0.3, 5.0
    a.set_ylim(lo, top + 3.6)
    a.set_yticks([-9, -6, -3, 0, 3])
    look = {"LEAD": (ORANGE, "-"), "coincident": (MUTED, "-"), "none": (GREY, (0, (1.5, 1.5)))}
    level = {"GFC_Lehman": (2, "right"), "GFC_Oct2008": (1, "left"), "FlashCrash2010": (2, "left"), "USDowngrade2011": (1, "left"),
             "China2015": (2, "right"), "Jan2016": (1, "left"), "Volmageddon2018": (2, "right"), "Q4_2018": (1, "left"),
             "COVID2020": (2, "left"), "Jun2022": (1, "right"), "Sep2022": (1, "left")}
    for name, s, _ in EVENTS:
        c, ls = look[timing[name]]
        lev, side = level[name]
        yy = top + (0.55 if lev == 1 else 2.0)
        a.plot([day(s)] * 2, [lo, yy + 0.8], color=c, lw=0.9, ls=ls, zorder=1)
        a.annotate(NAMES[name], (day(s), yy), xytext=(-2.5 if side == "right" else 2.5, 0), textcoords="offset points",
                   ha=side, fontsize=6.5, color=INK, fontweight="bold" if timing[name] == "LEAD" else "normal")
    a.set_ylabel("slowing statistic $z_{\\rm AC}$")
    clean(a)
    a.spines["bottom"].set_visible(False)
    for yi, key, c, lab in ((1, "sigr", BLUES[0], "stages 1 and 2"), (0, "sysr", BLUE, "systemic label")):
        on = d[key].astype(bool)
        b.eventplot([[x.toordinal() - date(1970, 1, 1).toordinal() for x, f in zip(t, on) if f]], lineoffsets=yi, linelengths=0.8,
                    linewidths=1.0, colors=c)
    b.set_yticks([1, 0], ["stages 1 and 2 pass", "systemic label"])
    b.tick_params(axis="y", colors=INK, labelsize=6.8)
    b.set_ylim(-0.6, 1.6)
    clean(b, None)
    b.set_xlim(day("2007-01-01"), day("2025-02-01"))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.985, bottom=0.085)
    save(fig, "timeline", PAPER)


def episodes():
    d = np.load(NPZ, allow_pickle=True)
    dates, tarr, z, lab = d["dates"], d["tarr"], d["zr"], d["sysr"].astype(bool)
    t = np.array([day(dates[i]) for i in tarr])
    spans = [("2007 to 2009", "2007-06-25", "2009-06-30", [("Aug. 2007", "2007-08-09"), ("Lehman", "2008-09-15"), ("Oct. 2008", "2008-10-10")]),
             ("February 2018", "2017-06-01", "2018-07-31", [("volatility spike", "2018-02-05")]),
             ("March 2020", "2019-08-01", "2020-12-31", [("sell-off", "2020-02-24"), ("trough", "2020-03-23")])]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95), sharey=True, gridspec_kw={"width_ratios": [1.15, 0.95, 1], "wspace": 0.07})
    from matplotlib.dates import DateFormatter, MonthLocator
    for ax, letter, (title, s, e, marks) in zip(axes, "abc", spans):
        k = (t >= day(s)) & (t <= day(e))
        tk, zk, lk = t[k], z[k], lab[k]
        for i in np.flatnonzero(lk):
            ax.axvspan(tk[i], tk[min(i + 1, len(tk) - 1)], color=ORANGE, alpha=0.2, lw=0)
        ax.plot(tk, zk, color=BLUE, lw=1.2)
        ax.axhline(1, color=INK, lw=0.7, ls=DASH)
        ax.axhline(0, color="#c4c8cd", lw=0.6)
        for i, (n, m) in enumerate(marks):
            ax.axvline(day(m), color=MUTED, lw=0.8)
            left = n in ("Lehman", "sell-off")
            ax.annotate(n, (day(m), 5.05), xytext=(-2.5 if left else 2.5, 0), textcoords="offset points", ha="right" if left else "left", fontsize=6.8)
        ax.set_ylim(np.floor(z.min()) - 0.3, 6.2)
        ax.set_yticks([-9, -6, -3, 0, 3])
        ax.set_xlim(day(s), day(e))
        ax.xaxis.set_major_locator(MonthLocator(bymonth=(1, 7) if "2009" in title else (1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(DateFormatter("%b %Y" if "2009" in title else "%b %y"))
        clean(ax)
        panel(ax, letter, title)
    axes[0].set_ylabel("slowing statistic $z_{\\rm AC}$")
    fig.subplots_adjust(left=0.062, right=0.99, top=0.89, bottom=0.115)
    save(fig, "episodes", PAPER)


def capacity(m, h, n=62, gap=0.10):
    """Forward diversification capacity on the aligned spectrum of analysis/fix3_alignment.py."""
    mu = np.concatenate([[-m, -m - gap], np.linspace(-m - gap - 0.05, -0.95, n - 2)])
    s = np.linspace(1.0, 0.3, n) * sum((1 + mu) ** (2 * k) for k in range(h))
    return s.sum() ** 2 / (s ** 2).sum()


def theory():
    fix3 = load("fix3_alignment.json")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw={"wspace": 0.34})
    m = np.linspace(0, 0.5, 120)
    for h, col in zip((5, 20, 60), (BLUES[0], BLUES[2], BLUES[3])):
        y = [capacity(x, h) for x in m]
        a.plot(m, y, color=col, lw=1.7, label=f"$h={h}$")
    a.legend(loc="lower right", labelspacing=0.3)
    a.set_xlim(0, 0.5)
    a.set_ylim(0, 60)
    a.set_xlabel("stability margin $m$")
    a.set_ylabel("capacity $D_h$ (of 62)")
    clean(a)
    panel(a, "a", "Capacity falls with the margin", x=-0.17)

    s = fix3["single_mode_misalignment"]["slope_c_h_by_angle_deg"]
    ang = np.array([int(k) for k in s])
    b.plot(ang, list(s.values()), "-", color=BLUE, lw=1.4)
    dot(b, ang, list(s.values()), BLUE, size=4.4)
    lowest = fix3["adversarial_random_multimode"]["min_slope"]
    b.axhline(lowest, color=ORANGE, lw=1, ls=DASH)
    b.text(1, lowest - 2.5, "lowest of 200\nrandom bases", fontsize=6.8, va="top", linespacing=1.05)
    med = fix3["empirical_window_angles"]["median"]
    b.axvline(med, color=GREY, lw=0.8)
    b.text(med + 1.5, 67.5, "median\nin data", fontsize=6.8, va="top", linespacing=1.05)
    b.set_ylim(0, 70)
    b.set_xlim(-2, 92)
    b.set_xticks([0, 30, 60, 90])
    b.set_xlabel("angle between shock and slow mode (deg)")
    b.set_ylabel("slope $c_h$, $h=20$")
    clean(b)
    panel(b, "b", "The sign survives misalignment", x=-0.17)

    rho = load("fix13_rho_factors.json")["by_number_of_baskets"]
    k = [r["K"] for r in rho]
    c.axhline(0, color="#c4c8cd", lw=0.6)
    c.fill_between(k, [r["p10"] for r in rho], [r["p90"] for r in rho], color=BLUES[0], alpha=0.45, lw=0)
    c.plot(k, [r["median"] for r in rho], color=BLUE, lw=1.4)
    dot(c, k, [r["median"] for r in rho], BLUE, size=4.6)
    c.text(1.45, 0.985, "one factor", fontsize=7, va="center")
    c.set_xticks(k)
    c.set_xlim(0.6, 12.3)
    c.set_ylim(-0.45, 1.08)
    c.set_xlabel("number of slowing factors, no feedback")
    c.set_ylabel("population $\\rho$")
    clean(c)
    panel(c, "c", "Several factors mimic coupling", x=-0.19)
    fig.subplots_adjust(left=0.058, right=0.982, top=0.895, bottom=0.185)
    save(fig, "theory", PAPER)


def pivotality():
    scan = load("fix9_corrinnov.json")["pivotality_scan"]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    y = np.arange(len(scan))[::-1]
    for yi, r in zip(y, scan):
        ax.plot([r["tl_shift_mean"], r["tl_corr_innov_mean"]], [yi, yi], color=LIGHT, lw=2.2, zorder=1)
        dot(ax, r["tl_shift_mean"], yi, GREY, size=5, label="shifted columns, mean" if yi == y[0] else None)
        dot(ax, r["tl_observed"], yi, BLUE, size=5.6, label="observed" if yi == y[0] else None)
        dot(ax, r["tl_corr_innov_mean"], yi, ORANGE, size=5, label="correlated AR(1), mean" if yi == y[0] else None)
    rows(ax, [f"$W={r['W']}$, $N={r['n']}$" for r in scan], y)
    ax.set_xlim(0, 6.6)
    ax.set_ylim(-0.6, len(scan) - 0.4)
    ax.set_xlabel("localization statistic $\\ell$ on a coupled panel")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.02), handletextpad=0.1, labelspacing=0.35)
    clean(ax, "x")
    fig.subplots_adjust(left=0.225, right=0.985, top=0.985, bottom=0.175)
    save(fig, "pivotality", PAPER)


def horizons():
    c3 = load("us_corroboration.json")["c3"]
    h = [int(k[1:]) for k in c3]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for key, col, lw in (("avgcorr", GREY, 1.1), ("pc1", GREY, 1.1), ("rvol", ORANGE, 1.4), ("composite", BLUE, 1.8)):
        y = [v[key] for v in c3.values()]
        ax.plot(h, y, color=col, lw=lw, ls=DASH if key == "pc1" else "-")
        dot(ax, h, y, col, size=4.2)
    ax.axhline(0.5, color=INK, lw=0.7)
    for yy, s in ((0.614, "diagnostic"), (0.543, "volatility"), (0.434, "avg. correlation"), (0.402, "first component")):
        ax.text(62, yy, s, va="center", fontsize=6.9)
    ax.text(0, 0.503, "chance", fontsize=6.8, color=MUTED, va="bottom")
    ax.set_xlim(-1.5, 81)
    ax.set_xticks(h)
    ax.set_ylim(0.38, 0.73)
    ax.set_xlabel("horizon before the event (trading days)")
    ax.set_ylabel("AUC")
    clean(ax)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.975, bottom=0.185)
    save(fig, "horizons", PAPER)


def mechanism():
    mech = sorted(load("us_corroboration.json")["mechanism"].items(), key=lambda kv: (kv[1]["rho_med"], kv[1]["P_rho_gt_half"]))
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    y = np.arange(len(mech))[::-1]
    ax.axvline(0.5, color=INK, lw=0.7, ls=DASH)
    for yi, (k, r) in zip(y, mech):
        ax.plot(r["ci"], [yi, yi], color=BLUES[0], lw=3, solid_capstyle="butt")
        dot(ax, r["rho_med"], yi, BLUE, size=5)
        ax.text(0.785, yi, f"{r['rho_med']:.2f}", va="center", ha="right", fontsize=7)
        ax.text(0.905, yi, f"{r['P_rho_gt_half']:.2f}", va="center", ha="right", fontsize=7)
    ax.text(0.785, len(mech) - 0.35, "median", ha="right", fontsize=6.8, color=MUTED)
    ax.text(0.915, len(mech) - 0.35, "$P(\\rho>\\frac{1}{2})$", ha="right", fontsize=6.8, color=MUTED)
    rows(ax, [NAMES[k] for k, _ in mech], y)
    ax.set_xlim(0.12, 0.92)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.set_ylim(-0.6, len(mech) + 0.2)
    ax.set_xlabel("diagonal consistency $\\rho$, median and 80% interval")
    clean(ax, "x")
    fig.subplots_adjust(left=0.235, right=0.985, top=0.99, bottom=0.145)
    save(fig, "mechanism", PAPER)


def main():
    for draw in (summary, timeline, episodes, theory, pivotality, horizons, mechanism):
        draw()
        print("drew", draw.__name__)


if __name__ == "__main__":
    main()
