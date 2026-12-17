#!/usr/bin/env python
"""Replicated, deterministic penetration sweep (paper revision).

Same design as penetration_sweep.py (fixed demand per seed, nested control
subsets at 10/25/50/75/100%), but averages each (seed, level, arm) over several
SUMO-RNG replications so the near-gridlock scenarios do not dominate the trend
with a single chaotic draw. Runs under run_deterministic.sh (fixed
PYTHONHASHSEED + CPU) for bitwise reproducibility. Writes
results/penetration_rep.csv.

Usage:
    Selfless_routing/reproduce/run_deterministic.sh penetration_rep.py --workers 12
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import penetration_sweep as ps  # noqa: E402

CSV_PATH = os.path.join(ps.RESULTS_DIR, "penetration_rep.csv")
DEFAULT_SEEDS = list(range(4010, 4030))
DEFAULT_LEVELS = [10, 25, 50, 75, 100]
DEFAULT_ARMS = ["dijkstra", "mappo_on", "mappo_off"]
DEFAULT_REPS = [1, 2, 3]

CSV_FIELDS = ["seed", "level_pct", "arm", "sumo_seed", "fleet_mean_tt",
              "fleet_p50_tt", "fleet_p90_tt", "fleet_completion",
              "fleet_deadline_misses", "route_choice_nonzero_rate", "wall_seconds"]


def run_one(task):
    seed, level, arm, sumo_seed, model_path = task
    ps._env_setup()
    t0 = time.time()
    import traci
    from sumolib import checkBinary
    from core.STR_SUMO import StrSumo
    from core.Util import ConnectionInfo, Vehicle

    meta = json.load(open(ps.scenario_paths(seed)[0]))
    subset = set(meta["subsets"][str(level)])
    by_id = {v["id"]: v for v in meta["vehicles"]}
    vehicles = {vid: Vehicle(vid, by_id[vid]["destination"], by_id[vid]["start_time"],
                             by_id[vid]["deadline"]) for vid in sorted(subset, key=int)}
    ci = ConnectionInfo(ps.NET_FILE)
    if arm == "dijkstra":
        from controller.DijkstraController import DijkstraPolicy
        scheduler = DijkstraPolicy(ci, weight_mode="distance")
    else:
        from controller.MAPPOController import MAPPOPolicy
        scheduler = MAPPOPolicy(vehicles, ci, model_path, deterministic=True,
                                detour_throttle=(arm == "mappo_on"), route_reservations=True)
    trip_path = os.path.join(ps.TRIP_DIR, "rep_s%d_p%03d_%s_r%d.xml" % (seed, level, arm, sumo_seed))
    sim = StrSumo(scheduler, ci, vehicles)
    traci.start([checkBinary("sumo"), "-c", ps.cfg_path(seed, level), "--quit-on-end",
                 "--no-step-log", "--no-warnings", "--seed", str(sumo_seed),
                 "--tripinfo-output", trip_path, "--tripinfo-output.write-unfinished"])
    try:
        sim.run(verbose=False, return_stats=True, print_runtime_summary=False)
    finally:
        try:
            traci.close()
        except Exception:
            pass
    m = ps._metrics_from_tripinfo(trip_path, meta, subset)
    row = {k: m[k] for k in ("fleet_mean_tt", "fleet_p50_tt", "fleet_p90_tt",
                             "fleet_completion", "fleet_deadline_misses")}
    row.update({"seed": seed, "level_pct": level, "arm": arm, "sumo_seed": sumo_seed,
                "route_choice_nonzero_rate": "", "wall_seconds": round(time.time() - t0, 1)})
    if arm != "dijkstra":
        row["route_choice_nonzero_rate"] = round(float(
            scheduler.get_runtime_metrics().get("route_choice_nonzero_rate", float("nan"))), 4)
    return row


def _done():
    d = set()
    if os.path.exists(CSV_PATH):
        for r in csv.DictReader(open(CSV_PATH)):
            d.add((int(r["seed"]), int(r["level_pct"]), r["arm"], int(r["sumo_seed"])))
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)))
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--reps", default=",".join(map(str, DEFAULT_REPS)))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--model", default=ps.MODEL_PATH)
    a = p.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    levels = [int(x) for x in a.levels.split(",") if x.strip()]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    reps = [int(x) for x in a.reps.split(",") if x.strip()]
    ps.generate_scenarios(seeds, levels)
    done = _done()
    tasks = [(s, l, arm, r, a.model) for s in seeds for l in levels for arm in arms
             for r in reps if (s, l, arm, r) not in done]
    random.Random(0).shuffle(tasks)
    print("[rep] %d tasks (%d done), %d workers" % (len(tasks), len(done), a.workers))
    if not tasks:
        return
    write_header = not os.path.exists(CSV_PATH)
    t0 = time.time()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader(); f.flush()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(run_one, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    row = fut.result()
                except Exception as exc:
                    print("[rep] FAILED %s: %r" % (futs[fut][:4], exc)); continue
                w.writerow(row); f.flush()
                if i % 20 == 0 or i == len(tasks):
                    print("[rep] %4d/%d (elapsed %.0fs)" % (i, len(tasks), time.time() - t0))
    print("[rep] done -> %s" % CSV_PATH)


if __name__ == "__main__":
    main()
