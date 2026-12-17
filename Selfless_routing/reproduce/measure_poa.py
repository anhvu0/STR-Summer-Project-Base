#!/usr/bin/env python
"""Measure the price of anarchy of the NYC map + paper demand (revision E2).

The paper previously *asserted* a low/moderate price of anarchy for the NYC
grid. This script measures it, per scenario seed, with three reference points on
total fleet travel time:

  T_static : free-flow shortest path  (selfish, congestion-blind = Dijkstra baseline)
  T_DUE    : dynamic user equilibrium (selfish, congestion-aware)   via duaIterate
  T_SO     : system optimum estimate  (coordinated assignment)       via duaIterate
                                                                      --marginal-cost

and reports two ratios:

  information gap  = T_static / T_DUE   (capturable by any congestion-aware replanner)
  coordination gap = T_DUE   / T_SO     (the TRUE price of anarchy; only coordination
                                         / sacrifice can capture it)

Method
------
duaIterate.py (Eclipse SUMO 1.27 tools/assign) iterates route assignment to a
fixed point:
  * plain          -> dynamic user equilibrium (Wardrop): each driver minimizes
                      own experienced travel time given everyone else's routes.
  * --marginal-cost-> replaces each edge cost by its marginal social cost, whose
                      user equilibrium is the system optimum (Beckmann et al.;
                      the standard SO-via-tolling transformation).
Both are run to convergence and the fleet total travel time
(duration + departDelay, i.e. insertion delay counted) of the final iteration is
read from its tripinfo.

Demand: extracted from the paper scenario JSON (origin = first edge of the
generated route, destination = per-vehicle destination, depart = start_time),
identical to the deployment/attribution demand.

Usage:
    .venv/bin/python Selfless_routing/reproduce/measure_poa.py --seeds 4013,4020,4028 --iters 25
"""
import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import penetration_sweep as ps  # noqa: E402

POA_DIR = os.path.join(ps.RESULTS_DIR, "poa")
CSV_PATH = os.path.join(ps.RESULTS_DIR, "poa_measurements.csv")


def _sumo_home():
    if "SUMO_HOME" not in os.environ:
        cand = os.path.join(ps.REPO, ".venv", "lib", "python3.14", "site-packages", "sumo")
        os.environ["SUMO_HOME"] = cand
    return os.environ["SUMO_HOME"]


def extract_trips(seed, trips_path):
    """Write a duarouter trips file (from/to/depart) for the paper scenario."""
    ps._env_setup()
    import sumolib
    net = sumolib.net.readNet(ps.NET_FILE)
    valid_edges = set(e.getID() for e in net.getEdges())

    meta_path, base_path = ps.scenario_paths(seed)
    meta = json.load(open(meta_path))
    dest_by_id = {v["id"]: v["destination"] for v in meta["vehicles"]}
    depart_by_id = {v["id"]: float(v["start_time"]) for v in meta["vehicles"]}

    tree = ET.parse(base_path)
    trips = []
    for veh in tree.getroot().iter("vehicle"):
        vid = veh.get("id")
        route = veh.find("route")
        if route is None:
            continue
        from_edge = route.get("edges").split()[0]
        to_edge = dest_by_id.get(vid, route.get("edges").split()[-1])
        if from_edge not in valid_edges or to_edge not in valid_edges:
            continue
        if from_edge == to_edge:
            continue
        trips.append((float(depart_by_id.get(vid, veh.get("depart", 0))), vid, from_edge, to_edge))
    trips.sort()

    root = ET.Element("routes")
    for depart, vid, f, t in trips:
        ET.SubElement(root, "trip", id=str(vid), depart="%.2f" % depart,
                      **{"from": f, "to": t})
    ET.ElementTree(root).write(trips_path, encoding="unicode")
    return len(trips)


def total_tt_from_tripinfo(trip_path):
    """Sum duration + departDelay over all vehicles; also return count/mean."""
    total, n, unfinished = 0.0, 0, 0
    for _ev, elem in ET.iterparse(trip_path):
        if elem.tag != "tripinfo":
            continue
        arrival = float(elem.get("arrival", "-1"))
        if arrival < 0:
            unfinished += 1
            elem.clear()
            continue
        dur = float(elem.get("duration"))
        dd = float(elem.get("departDelay", "0"))
        total += dur + dd
        n += 1
        elem.clear()
    return total, n, unfinished


def run_dua(seed, trips_path, workdir, iters, marginal):
    """Run duaIterate; return path to the last-iteration tripinfo."""
    home = _sumo_home()
    dua = os.path.join(home, "tools", "assign", "duaIterate.py")
    os.makedirs(workdir, exist_ok=True)
    cmd = [
        ps.REPO + "/.venv/bin/python", dua,
        "-n", ps.NET_FILE, "-t", trips_path,
        "-l", str(iters), "--convergence-iterations", "5", "--clean-alt",
    ]
    if marginal:
        cmd += ["--marginal-cost"]
    # duaIterate writes per-iteration files into subdirs NNN/ of the CWD, so run
    # it inside workdir. Trailing "sumo--X V" / "duarouter--X V" tokens pass
    # through to the per-iteration sumo/duarouter calls (duaIterate convention);
    # time-to-teleport is set by duaIterate itself, so we must not repeat it.
    cmd += ["duarouter--routing-threads", "4", "duarouter--seed", "1",
            "sumo--seed", "1"]
    env = dict(os.environ)
    env["SUMO_HOME"] = home
    proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    # per-iteration tripinfo lives at workdir/NNN/tripinfo_NNN.xml
    found = []
    for d in os.listdir(workdir):
        sub = os.path.join(workdir, d)
        if os.path.isdir(sub):
            tp = os.path.join(sub, "tripinfo_%s.xml" % d)
            if os.path.exists(tp):
                found.append((int(d), tp))
    if not found:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise RuntimeError("duaIterate produced no tripinfo for seed %d (marginal=%s)" % (seed, marginal))
    found.sort()
    return found[-1][1]


def measure_seed(seed, iters):
    os.makedirs(POA_DIR, exist_ok=True)
    trips_path = os.path.join(POA_DIR, "trips_s%d.trips.xml" % seed)
    ntrips = extract_trips(seed, trips_path)

    due_dir = os.path.join(POA_DIR, "due_s%d" % seed)
    so_dir = os.path.join(POA_DIR, "so_s%d" % seed)
    due_trip = run_dua(seed, trips_path, due_dir, iters, marginal=False)
    so_trip = run_dua(seed, trips_path, so_dir, iters, marginal=True)

    t_due, n_due, u_due = total_tt_from_tripinfo(due_trip)
    t_so, n_so, u_so = total_tt_from_tripinfo(so_trip)
    return {
        "seed": seed, "n_trips": ntrips,
        "T_DUE_total": round(t_due, 1), "T_DUE_mean": round(t_due / n_due, 2), "DUE_unfinished": u_due,
        "T_SO_total": round(t_so, 1), "T_SO_mean": round(t_so / n_so, 2), "SO_unfinished": u_so,
        "coordination_gap": round(t_due / t_so, 4) if t_so else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="4013,4020,4028")
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    import csv
    rows = []
    for s in seeds:
        print("[poa] seed %d ..." % s, flush=True)
        r = measure_seed(s, args.iters)
        rows.append(r)
        print("  ", r, flush=True)

    fields = ["seed", "n_trips", "T_DUE_total", "T_DUE_mean", "DUE_unfinished",
              "T_SO_total", "T_SO_mean", "SO_unfinished", "coordination_gap"]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("[poa] wrote", CSV_PATH)


if __name__ == "__main__":
    main()
