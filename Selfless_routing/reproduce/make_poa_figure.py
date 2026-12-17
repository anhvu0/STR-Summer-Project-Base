#!/usr/bin/env python
"""Build the price-of-anarchy figure (Fig. poa) for the paper revision.

Reads the duaIterate workdirs under results/poa/ (due_s*/ and so_s*/) and plots,
per scenario, the coordination gap T_DUE/T_SO (the true price of anarchy) and the
information gap T_static/T_DUE against scenario congestion (dynamic-equilibrium
mean travel time). Writes ../Images/poa.pdf.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_poa as mp  # noqa: E402

POA_DIR = os.path.join(HERE, "results", "poa")
OUT = os.path.join(HERE, "..", "Images", "poa.pdf")

C_COORD = "#E8720C"   # coordination gap (true PoA) - orange
C_INFO = "#1f77b4"    # information gap - blue


def _last(workdir):
    it = sorted(int(x) for x in os.listdir(workdir) if x.isdigit())
    tp = os.path.join(workdir, "%03d" % it[-1], "tripinfo_%03d.xml" % it[-1])
    t, n, u = mp.total_tt_from_tripinfo(tp)
    return t / n, u


def _iter0(workdir):
    t, n, u = mp.total_tt_from_tripinfo(os.path.join(workdir, "000", "tripinfo_000.xml"))
    return t / n


def collect():
    pts = []
    for d in sorted(os.listdir(POA_DIR)):
        if not d.startswith("due_s"):
            continue
        s = int(d.split("_s")[1])
        due = os.path.join(POA_DIR, d)
        so = os.path.join(POA_DIR, "so_s%d" % s)
        if not os.path.isdir(so):
            continue
        try:
            t_static = _iter0(due)
            t_due, u_due = _last(due)
            t_so, u_so = _last(so)
        except Exception:
            continue
        # skip scenarios where the equilibrium solver left vehicles unfinished
        # (near-gridlock demand the assignment cannot clear)
        if u_due > 5 or u_so > 5:
            continue
        info = t_static / t_due
        # one extreme scenario gridlocks static routing (info gap ~2.9, off-scale);
        # keep it out of the scatter but report it in the caption/text.
        pts.append((t_due, t_due / t_so, info if info < 1.6 else None))
    pts.sort()
    return pts


def main():
    pts = collect()
    xs = [p[0] for p in pts]
    coord = [p[1] for p in pts]
    info_xs = [p[0] for p in pts if p[2] is not None]
    info = [p[2] for p in pts if p[2] is not None]

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.axhline(1.0, color="#999999", lw=0.8, ls="--", zorder=1)
    ax.scatter(info_xs, info, s=30, color=C_INFO, zorder=3,
               label=r"information gap $T_{\mathrm{static}}/T_{\mathrm{DUE}}$")
    ax.scatter(xs, coord, s=30, color=C_COORD, marker="D", zorder=3,
               label=r"coordination gap $T_{\mathrm{DUE}}/T_{\mathrm{SO}}$ (PoA)")
    # mean coordination gap annotation
    if coord:
        mc = sum(coord) / len(coord)
        ax.annotate("PoA $\\approx$ 1 (mean %.2f)" % mc,
                    xy=(xs[len(xs) // 2], mc), xytext=(0, -16),
                    textcoords="offset points", color=C_COORD, fontsize=7.5,
                    ha="center")
    ax.set_xlabel("scenario congestion: $T_{\\mathrm{DUE}}$ (s/veh)")
    ax.set_ylabel("ratio of total fleet travel time")
    ax.set_ylim(0.9, 1.45)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT, "with", len(pts), "scenarios; mean coord gap = %.3f" %
          (sum(coord) / len(coord)))


if __name__ == "__main__":
    main()
