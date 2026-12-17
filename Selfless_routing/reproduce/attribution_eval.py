#!/usr/bin/env python
"""Baseline-attribution experiment (paper revision E1).

Decomposes the deployed MAPPO gain layer by layer, so a reviewer can see how
much of the fleet-travel-time improvement over the static Dijkstra baseline is
replanning, how much is the engineered candidate/reservation stack, and how much
is the learned policy. All arms run at 100% penetration on the same held-out
demand (seeds 4010-4029, 450 corridor + 150 background vehicles, pattern 2,
0.5 s spawn) that the deployment table uses.

Arms
----
- dijkstra          : static free-flow shortest path (paper baseline, T_static).
- dijkstra_dynamic  : shortest path on LIVE per-edge travel time, replanned at the
                      same per-edge-change cadence the MAPPO fleet uses -> an
                      instantaneous dynamic-user-equilibrium proxy with the same
                      congestion information the policy sees.
- mappo_index0      : full deployment stack (candidate generator + reservations +
                      replanning) but always picks candidate 0 (congestion-aware
                      shortest route). Isolates the engineered stack from the RL.
- mappo_untrained   : architecture with random-initialized actor weights (guard on).
                      Isolates training from architecture.
- mappo_on          : deployed policy, detour guard active.
- mappo_off          : deployed policy, guard ablated.

Reuses the penetration_sweep harness (scenario generation, tripinfo metrics,
resumable CSV). Writes results to results/attribution_eval.csv.

Usage:
    .venv/bin/python Selfless_routing/reproduce/attribution_eval.py --workers 10
    ... --seeds 4010 --arms dijkstra,dijkstra_dynamic   # smoke test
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

import penetration_sweep as ps  # noqa: E402  (harness helpers, env setup)

RESULTS_DIR = ps.RESULTS_DIR
CSV_PATH = os.path.join(RESULTS_DIR, "attribution_eval.csv")
TRIP_DIR = ps.TRIP_DIR

LEVEL = 100
DEFAULT_SEEDS = list(range(4010, 4030))
ALL_ARMS = ["dijkstra", "dijkstra_dynamic", "mappo_index0",
            "mappo_untrained", "mappo_on", "mappo_off"]
# SUMO RNG replications per (scenario, arm). Near-gridlock scenarios are
# chaotically sensitive: a single realization is not a stable per-scenario
# estimate, so we average travel time over these SUMO seeds (identical across
# arms, so the comparison is paired). Runs are otherwise bitwise reproducible
# (PYTHONHASHSEED + CPU inference; see run_attribution.sh).
DEFAULT_REPS = [1, 2, 3, 4, 5]

CSV_FIELDS = [
    "seed", "arm", "sumo_seed", "fleet_mean_tt", "fleet_p50_tt", "fleet_p90_tt", "fleet_p95_p50",
    "fleet_completion", "fleet_deadline_misses", "fleet_unfinished",
    "strsumo_avg_tt", "strsumo_completion", "strsumo_deadlines",
    "strsumo_timeout_rate", "step_limit_reached",
    "route_choice_nonzero_rate", "wall_seconds",
]


def run_one(task):
    """One (seed, arm, sumo_seed) simulation at 100% penetration. Fresh ConnectionInfo per run."""
    seed, arm, sumo_seed, model_path = task
    ps._env_setup()
    t0 = time.time()
    import traci
    from sumolib import checkBinary
    from core.STR_SUMO import StrSumo
    from core.Util import ConnectionInfo, Vehicle

    meta_path, _ = ps.scenario_paths(seed)
    meta = json.load(open(meta_path))
    subset = set(meta["subsets"][str(LEVEL)])
    by_id = {v["id"]: v for v in meta["vehicles"]}
    vehicles = {
        vid: Vehicle(vid, by_id[vid]["destination"],
                     by_id[vid]["start_time"], by_id[vid]["deadline"])
        for vid in sorted(subset, key=int)
    }

    connection_info = ConnectionInfo(ps.NET_FILE)
    if arm == "dijkstra":
        from controller.DijkstraController import DijkstraPolicy
        scheduler = DijkstraPolicy(connection_info, weight_mode="distance")
    elif arm == "dijkstra_dynamic":
        from controller.DijkstraController import DijkstraPolicy
        scheduler = DijkstraPolicy(connection_info, weight_mode="traveltime")
    else:
        from controller.MAPPOController import MAPPOPolicy
        kwargs = dict(deterministic=True, route_reservations=True)
        if arm == "mappo_index0":
            kwargs.update(force_index0=True, detour_throttle=True)
        elif arm == "mappo_untrained":
            kwargs.update(randomize_actor=True, randomize_seed=seed, detour_throttle=True)
        elif arm == "mappo_on":
            kwargs.update(detour_throttle=True)
        elif arm == "mappo_off":
            kwargs.update(detour_throttle=False)
        else:
            raise SystemExit("unknown arm %r" % arm)
        scheduler = MAPPOPolicy(vehicles, connection_info, model_path, **kwargs)

    trip_path = os.path.join(TRIP_DIR, "attr_s%d_%s_r%d.xml" % (seed, arm, sumo_seed))
    simulation = StrSumo(scheduler, connection_info, vehicles)
    traci.start([
        checkBinary("sumo"), "-c", ps.cfg_path(seed, LEVEL), "--quit-on-end",
        "--no-step-log", "--no-warnings", "--seed", str(sumo_seed),
        "--tripinfo-output", trip_path,
        "--tripinfo-output.write-unfinished",
    ])
    try:
        _total, _end, deadlines_missed, stats = simulation.run(
            verbose=False, return_stats=True, print_runtime_summary=False)
    finally:
        try:
            traci.close()
        except Exception:
            pass

    row = ps._metrics_from_tripinfo(trip_path, meta, subset)
    # keep only the fleet-level fields for this table
    keep = {k: row[k] for k in (
        "fleet_mean_tt", "fleet_p50_tt", "fleet_p90_tt", "fleet_p95_p50",
        "fleet_completion", "fleet_deadline_misses", "fleet_unfinished")}
    keep.update({
        "seed": seed, "arm": arm, "sumo_seed": sumo_seed,
        "strsumo_avg_tt": round(float(stats.get("avg_travel_time", float("nan"))), 3),
        "strsumo_completion": round(float(stats.get("completion_rate", 0.0)), 4),
        "strsumo_deadlines": int(deadlines_missed),
        "strsumo_timeout_rate": round(float(stats.get("timeout_rate", 0.0)), 4),
        "step_limit_reached": int(bool(stats.get("step_limit_reached", False))),
        "route_choice_nonzero_rate": "",
        "wall_seconds": round(time.time() - t0, 1),
    })
    if arm.startswith("mappo"):
        metrics = scheduler.get_runtime_metrics()
        keep["route_choice_nonzero_rate"] = round(
            float(metrics.get("route_choice_nonzero_rate", float("nan"))), 4)
    return keep


def _done_keys():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH) as f:
            for row in csv.DictReader(f):
                done.add((int(row["seed"]), row["arm"], int(row["sumo_seed"])))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--reps", default=",".join(str(r) for r in DEFAULT_REPS),
                        help="SUMO RNG seeds to average over per (scenario, arm)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--model", default=ps.MODEL_PATH)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    reps = [int(r) for r in args.reps.split(",") if r.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise SystemExit("unknown arm %r (choose from %s)" % (a, ALL_ARMS))

    # scenarios/routes for level 100 must exist (generated by the penetration sweep).
    ps.generate_scenarios(seeds, [LEVEL])

    done = _done_keys()
    tasks = [(s, a, r, args.model) for s in seeds for a in arms for r in reps
             if (s, a, r) not in done]
    rng = random.Random(0)
    rng.shuffle(tasks)
    print("[attr] %d tasks (%d done), %d workers" % (len(tasks), len(done), args.workers))
    if not tasks:
        return

    write_header = not os.path.exists(CSV_PATH)
    t0 = time.time()
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                task = futures[fut]
                try:
                    row = fut.result()
                except Exception as exc:
                    print("[attr] FAILED %s: %r" % (task[:3], exc))
                    continue
                writer.writerow(row)
                f.flush()
                print("[attr] %3d/%d s%d r%s %-16s fleet=%.1fs nonzero=%s wall=%.0fs (elapsed %.0fs)"
                      % (i, len(tasks), row["seed"], row["sumo_seed"], row["arm"],
                         row["fleet_mean_tt"], row["route_choice_nonzero_rate"],
                         row["wall_seconds"], time.time() - t0))
    print("[attr] complete -> %s" % CSV_PATH)


if __name__ == "__main__":
    main()
