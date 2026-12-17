#!/usr/bin/env python
"""Render the NYC-grid network (Appendix) from the SUMO net, faithfully.

Draws every drivable edge as a line from the OpenStreetMap cut used in training,
so the reader sees the real irregular street grid rather than a stylised guess.
Writes ../Images/nyc_map.pdf. Reads only the net XML (no simulation).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("SUMO_HOME", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", ".venv",
    "lib", "python3.14", "site-packages", "sumo"))
sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
NET = os.path.join(REPO, "configurations", "maps", "simple_nyc.net.xml")
OUT = os.path.join(HERE, "..", "Images", "nyc_map.pdf")

INK = "#3a3f47"


def main():
    net = sumolib.net.readNet(NET)
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    for edge in net.getEdges():
        if not edge.allows("passenger"):
            continue
        xs, ys = zip(*edge.getShape())
        ax.plot(xs, ys, color=INK, linewidth=0.5, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, bbox_inches="tight")
    print("wrote", os.path.abspath(OUT), "edges:", len(net.getEdges()))


if __name__ == "__main__":
    main()
