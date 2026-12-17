#!/usr/bin/env python
"""Penetration-sweep figure (Fig. penetration) from the replicated data.

Reads results/penetration_rep.csv (each (seed, level, arm) averaged over SUMO-seed
replications) and plots the median per-scenario fleet-travel-time advantage of the
deployed policy (MAPPO, guard on) over static Dijkstra as a function of the
controlled share of the corridor fleet, with a bootstrap 95% band. A light second
trace shows the non-shortest (detour) rate rising as control falls. Single panel,
no overlapping axis labels. Writes ../Images/penetration_sweep.pdf.
"""
import csv
import os
import random
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "results", "penetration_rep.csv")
OUT = os.path.join(HERE, "..", "Images", "penetration_sweep.pdf")

C_ON = "#E8720C"
C_NZ = "#5B3E96"
LEVELS = [10, 25, 50, 75, 100]


def load():
    acc = defaultdict(lambda: defaultdict(list))  # (seed,level,arm)->metric->[vals]
    for r in csv.DictReader(open(CSV)):
        k = (int(r["seed"]), int(r["level_pct"]), r["arm"])
        acc[k]["tt"].append(float(r["fleet_mean_tt"]))
        if r["route_choice_nonzero_rate"] not in ("", "nan"):
            acc[k]["nz"].append(float(r["route_choice_nonzero_rate"]))
    per = {k: {m: statistics.mean(v) for m, v in md.items()} for k, md in acc.items()}
    seeds = sorted({k[0] for k in per})
    return per, seeds


def boot_ci(vals, nboot=5000):
    rng = random.Random(0)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(nboot))
    return ms[int(0.025 * nboot)], ms[int(0.975 * nboot)]


def main():
    per, seeds = load()
    med, lo, hi, nz = [], [], [], []
    for L in LEVELS:
        deltas = []
        nzs = []
        for s in seeds:
            on = per.get((s, L, "mappo_on"))
            dij = per.get((s, L, "dijkstra"))
            if on and dij:
                deltas.append(on["tt"] - dij["tt"])
                if "nz" in on:
                    nzs.append(on["nz"])
        med.append(statistics.median(deltas))
        l, h = boot_ci(deltas)
        lo.append(l); hi.append(h)
        nz.append(statistics.mean(nzs) if nzs else float("nan"))

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    ax.axhline(0, color="#999999", lw=0.8, ls="--")
    ax.fill_between(LEVELS, lo, hi, color=C_ON, alpha=0.15, linewidth=0)
    ax.plot(LEVELS, med, "-o", color=C_ON, ms=4, label="median gain vs Dijkstra")
    ax.set_xlabel("controlled share of the 450-vehicle corridor fleet (\\%)")
    ax.set_ylabel("median $\\Delta$ travel time (s)", color=C_ON)
    ax.tick_params(axis="y", labelcolor=C_ON)
    ax.set_xticks(LEVELS)
    for sp in ("top",):
        ax.spines[sp].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(LEVELS, nz, ":s", color=C_NZ, ms=3.5, label="non-shortest rate")
    ax2.set_ylabel("non-shortest rate", color=C_NZ)
    ax2.tick_params(axis="y", labelcolor=C_NZ)
    ax2.set_ylim(0, 0.6)
    ax2.spines["top"].set_visible(False)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", OUT)
    print("median gains:", [round(m, 1) for m in med])
    print("non-shortest:", [round(x, 3) for x in nz])


if __name__ == "__main__":
    main()
