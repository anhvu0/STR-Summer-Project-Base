#!/usr/bin/env python
"""Build the chained-Braess result figure (Fig. braess) for the paper.

Single panel (the former panel (a), the estimated per-network gap bars, was
dropped 2026-07-15: its gap ratios are stated in the text, so it was redundant):
  Where every controller lands on Braess. Fleet travel time for the arms
  run through the identical deployment harness (20 held-out seeds,
  seed-pinned, median), with the selfish-equilibrium band shaded and the
  measured system optimum T_SO as the target. Replanning does not beat
  static routing. The MAPPO policy lands inside the selfish band and beats
  every adaptive selfish controller. The tuned fixed split approaches T_SO.

Braess numbers are read from the raw eval artifacts via braess_numbers.py (R1:
no hard-coded results). Writes ../Images/braess_result.pdf.
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from braess_numbers import numbers

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Images", "braess_result.pdf")

C_COORD = "#E8720C"   # coordination gap (true PoA)
C_INFO = "#1f77b4"    # information gap
C_MAPPO = "#2a9d4a"   # learned policy
C_BASE = "#8a8f98"    # selfish baselines
C_BAND = "#f4c790"    # selfish-equilibrium band shading

NUM = numbers()

# --- Braess deployment (20 seeds, median s/veh, unified metric) ----------------
C_SPLIT = "#7048b6"   # tuned fixed split (oracle static assignment)
labels = ["Dijkstra static", "Dijkstra dynamic", "Toll-Dijkstra",
          "MAPPO (marg.-cost)", "Fixed split (tuned)"]
tt = [NUM["DijStaticMedian"], NUM["DijDynamicMedian"], NUM["TollDijkstraMedian"],
      NUM["MappoMargMedian"], NUM["FixedSplitMedian"]]
colors_b = [C_BASE, C_BASE, C_BASE, C_MAPPO, C_SPLIT]
T_SO = NUM["TSO"]   # measured system optimum (tightened grid-search upper bound)
BAND_LO, BAND_HI = NUM["BRBandLow"], NUM["BRBandHigh"]

fig, axb = plt.subplots(1, 1, figsize=(3.35, 2.05))

y = range(len(labels))
axb.axvspan(BAND_LO, BAND_HI, color=C_BAND, alpha=0.45, lw=0)
axb.barh(list(y), tt, color=colors_b, height=0.6)
axb.axvline(T_SO, color=C_COORD, lw=1.4, ls="--")
# Two annotation rows above the bars, staggered so they cannot collide with
# each other, the y tick labels, or the axis edge.
axb.text(T_SO + 3, -1.25, f"$T_{{SO}}={T_SO:.0f}$ (optimum)", color=C_COORD,
         fontsize=7.5, va="center", ha="left")
axb.text((BAND_LO + BAND_HI) / 2, -0.5, "selfish eq. band", color="#b05e00",
         fontsize=7.5, va="center", ha="center")
axb.set_yticks(list(y))
axb.set_yticklabels(labels, fontsize=8.5)
axb.set_xlim(min(T_SO - 15, 275), max(max(tt) + 20, 445))
axb.set_ylim(len(labels) - 0.4, -1.75)
axb.set_xlabel("fleet travel time (s/veh)", fontsize=9.5)
axb.set_title("Braess: where each controller lands", fontsize=9.5)
for i, v in enumerate(tt):
    axb.text(v - 4, i, f"{v:.0f}", ha="right", va="center", color="white",
             fontsize=8, fontweight="bold")
axb.tick_params(labelsize=8.5)

fig.tight_layout(pad=0.5)
fig.savefig(OUT, bbox_inches="tight")
print("wrote", os.path.abspath(OUT))
