#!/usr/bin/env python
"""NYC training-dynamics figure (replaces the dense Section 5.1 prose).

Reads the logs of a 300-episode NYC training run:
  <run>/rl_episode_metrics.csv        (per episode)
  <run>/rl_frozen_eval_metrics.csv    (per held-out checkpoint)
  <run>/model.best.pt.meta.json       (the episode the selection rule chose)
and writes --out (default ../Images/nyc_training.pdf; it refuses to overwrite without --force).

Usage: make_nyc_training_figure.py --run-dir <run>/train [--out file.pdf] [--force]

Two panels (the per-episode fleet-travel-time panel was dropped 2026-07-15: with
each training seed drawing different demand, the training-time trace is
demand noise, not a meaningful learning curve):
  (a) approx. KL vs target           -- the per-update learning signal is weak
  (b) held-out checkpoint travel time vs static Dijkstra -- gain saturates early, then drifts
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(HERE, "..", "Images", "nyc_training.pdf")
TARGET_KL = 0.015

ORANGE = "#E8720C"
VIOLET = "#5B3E96"
INK = "#222222"


def col(path, name, xkey="episode"):
    out = []
    for r in csv.DictReader(open(path)):
        try:
            out.append((int(float(r[xkey])), float(r[name])))
        except (ValueError, TypeError, KeyError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="training run folder holding the two CSVs")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    args = ap.parse_args()
    EP_CSV = os.path.join(args.run_dir, "rl_episode_metrics.csv")
    FZ_CSV = os.path.join(args.run_dir, "rl_frozen_eval_metrics.csv")
    OUT_PATH = args.out
    if os.path.exists(OUT_PATH) and not args.force:
        raise SystemExit("%s exists; pass --force to overwrite" % OUT_PATH)
    meta_path = os.path.join(args.run_dir, "model.best.pt.meta.json")
    selected = json.load(open(meta_path))["episode"] if os.path.exists(meta_path) else None
    ep_tt = col(EP_CSV, "avg_travel_time")
    ep_kl = col(EP_CSV, "approx_kl")
    fz_tt = col(FZ_CSV, "avg_travel_time_mean")
    fz_base = col(FZ_CSV, "baseline_avg_travel_time_mean")

    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    })
    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(5.4, 2.4))
    ta = [t for _, t in ep_tt]  # kept for the summary print only (panel dropped)

    # (a) approx KL vs target
    eb, kl = zip(*ep_kl)
    ax_b.plot(eb, kl, color=VIOLET, linewidth=0.9)
    ax_b.axhline(TARGET_KL, color="0.4", linestyle=":", linewidth=1.0)
    ax_b.set_ylim(0, TARGET_KL * 1.25)
    ax_b.set_title("(a) PPO update size", loc="left")
    ax_b.set_xlabel("episode")
    ax_b.set_ylabel("approx. KL")
    med = sorted(k for _, k in ep_kl)[len(ep_kl) // 2]
    ax_b.annotate("target %g" % TARGET_KL, xy=(0.05, 0.90), xycoords="axes fraction",
                  fontsize=6, color="0.35")
    ax_b.annotate("median %.4f" % med, xy=(0.30, 0.30), xycoords="axes fraction",
                  fontsize=6, color=VIOLET)

    # (c) held-out checkpoint TT vs static Dijkstra
    if fz_tt:
        ec, tc = zip(*fz_tt)
        ax_c.plot(ec, tc, color=ORANGE, marker="o", markersize=2.5, label="MAPPO checkpoint")
        if fz_base:
            _, tb = zip(*fz_base)
            ax_c.plot(ec, tb, color="0.45", linestyle="--", label="static Dijkstra")
        if selected is not None and selected in ec:
            # The selection rule ranks completion, timeouts, then p90 before the mean,
            # so the selected episode need not be the lowest point of this panel.
            ax_c.annotate("selected ep%d" % selected, xy=(0.35, 0.15), xycoords="axes fraction",
                          fontsize=6, color=INK)
    ax_c.set_title("(b) Held-out travel time", loc="left")
    ax_c.set_xlabel("episode")
    ax_c.set_ylabel("held-out mean TT (s)")
    ax_c.legend(loc="upper right", frameon=False)

    for ax in (ax_b, ax_c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print("wrote", os.path.abspath(OUT_PATH))
    print("episodes %d  tt %.0f-%.0f  median KL %.4f  frozen evals %d"
          % (len(ep_tt), min(ta), max(ta), med, len(fz_tt)))


if __name__ == "__main__":
    main()
