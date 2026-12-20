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

Protocol (rewritten 2026-12-19, docs/fix_design_2026-12.md F1, F2, A2, A7):
- Demand is CARRIED: results/scenarios/scenario_s<seed>.json and results/routes/base_s<seed>.rou.xml
  are read, hashed and never regenerated (a missing file stops the run).
- Every controlled vehicle is inserted with its free-flow shortest path as initial route
  (written per run folder; results/ is not modified). Before, controlled vehicles started on a
  one-edge stub and could "arrive" on their start edge (plan.md P12).
- Outcomes follow core/vehicle_outcomes.py: only arrivals on the destination edge count.
  Per-vehicle outcomes are written to <out-dir>/vehicles.csv for the paired analysis
  (analyze_attribution.py).
- A run that fails controller integrity, or a simulator error, fails its cell; any failed or
  missing cell makes the script exit non-zero.
- Results go to a fresh --out-dir with a manifest (checkpoint SHA-256, demand hashes, protocol
  versions, code commit). --resume only continues a folder whose manifest matches exactly.

Usage:
    .venv/bin/python Selfless_routing/reproduce/attribution_eval.py \
        --model configurations/model/runs/<run>/<model>.best.pt --out-dir <new folder> --workers 10
    ... --seeds 4010 --arms dijkstra,dijkstra_dynamic --reps 1   # smoke test
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import penetration_sweep as ps  # noqa: E402  (harness helpers, env setup)

LEVEL = 100
DEFAULT_SEEDS = list(range(4010, 4030))
ALL_ARMS = ["dijkstra", "dijkstra_dynamic", "mappo_index0",
            "mappo_untrained", "mappo_on", "mappo_off"]
ARM_KIND = {"dijkstra": "dijkstra_distance", "dijkstra_dynamic": "dijkstra_traveltime"}
# SUMO RNG replications per (scenario, arm), identical across arms (paired design). The
# analysis averages repeats within a scenario; the 20 scenarios are the statistical units.
DEFAULT_REPS = [1, 2, 3, 4, 5]
INSERTION_PROTOCOL = "full-initial-route-v1"
# v3: teleport callback in StrSumo, fork-based integrity gate, full-roster checks (impl review).
EVAL_PROTOCOL = "attribution-eval-v3-2026-12-19"

CSV_FIELDS = [
    "seed", "arm", "sumo_seed", "model_sha256",
    "ctl_intended", "ctl_arrived", "ctl_arrived_via_teleport", "ctl_ended_elsewhere", "ctl_capped",
    "ctl_never_inserted", "ctl_completion", "ctl_mean_time_completed", "ctl_mean_duration_completed",
    "strsumo_avg_tt", "strsumo_completion", "strsumo_timeout_rate", "step_limit_reached", "max_step",
    "route_choice_nonzero_rate", "epoch_boundaries", "multi_candidate_epochs", "actor_applied_epochs",
    "route_structural_shortest_infeasible", "ended_without_actor_decision", "exec_commits_prefix_mismatch",
    "dijkstra_dynamic_weight_reads", "dijkstra_weight_fallbacks", "vehicles_kept_initial_route",
    "wall_seconds",
]
VEHICLE_FIELDS = ["seed", "arm", "sumo_seed", "vehicle_id", "state", "time_primary", "duration",
                  "depart_delay", "arrival_edge", "never_inserted"]
ARM_SETTINGS = {
    "dijkstra": {"weight_mode": "distance"},
    "dijkstra_dynamic": {"weight_mode": "traveltime"},
    "mappo_index0": {"deterministic": True, "route_reservations": True, "force_index0": True, "detour_throttle": True},
    "mappo_untrained": {"deterministic": True, "route_reservations": True, "randomize_actor": True,
                        "randomize_seed": "scenario seed", "detour_throttle": True},
    "mappo_on": {"deterministic": True, "route_reservations": True, "detour_throttle": True},
    "mappo_off": {"deterministic": True, "route_reservations": True, "detour_throttle": False},
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def scenario_files(seed):
    meta_path, base_path = ps.scenario_paths(seed)
    for path in (meta_path, base_path):
        if not os.path.exists(path):
            raise SystemExit("carried demand file missing, refusing to regenerate: %s" % path)
    return meta_path, base_path


def prepare_scenario(seed, out_dir, net):
    """Write this run folder's route and config files for one scenario (full initial routes)."""
    meta_path, base_path = scenario_files(seed)
    meta = json.load(open(meta_path))
    dest = {v["id"]: v["destination"] for v in meta["vehicles"]}
    subset = set(meta["subsets"][str(LEVEL)]) if str(LEVEL) in meta.get("subsets", {}) else set(dest)
    routes_dir = os.path.join(out_dir, "routes")
    cfg_dir = os.path.join(out_dir, "cfg")
    os.makedirs(routes_dir, exist_ok=True)
    os.makedirs(cfg_dir, exist_ok=True)
    tree = ET.parse(base_path)
    cache = {}
    for veh in tree.getroot().iter("vehicle"):
        vid = veh.get("id")
        if vid not in dest:
            continue
        route = veh.find("route")
        start = route.get("edges").split()[0]
        key = (start, dest[vid])
        if key not in cache:
            path, _cost = net.getShortestPath(net.getEdge(start), net.getEdge(dest[vid]))
            if path is None:
                raise SystemExit("no path %s -> %s (seed %d)" % (start, dest[vid], seed))
            cache[key] = " ".join(e.getID() for e in path)
        route.set("edges", cache[key])
    rou_path = os.path.join(routes_dir, "s%d.rou.xml" % seed)
    tree.write(rou_path + ".tmp", encoding="unicode")
    os.replace(rou_path + ".tmp", rou_path)
    cfg = ET.Element("configuration")
    inp = ET.SubElement(cfg, "input")
    ET.SubElement(inp, "net-file", value=ps.NET_FILE)
    ET.SubElement(inp, "route-files", value=os.path.abspath(rou_path))
    t = ET.SubElement(cfg, "time")
    ET.SubElement(t, "begin", value="0")
    ET.SubElement(t, "end", value="200000")
    cfg_path = os.path.join(cfg_dir, "s%d.sumocfg" % seed)
    ET.ElementTree(cfg).write(cfg_path, encoding="unicode")
    return {
        "scenario_json_sha256": sha256_file(meta_path),
        "base_route_sha256": sha256_file(base_path),
        "run_route_sha256": sha256_file(rou_path),
        "controlled": len(subset),
    }


def resolve_route_reservations(model_path, flag):
    """F5: explicit flag, else the checkpoint's recorded training setting, else the legacy default (on)."""
    if flag in ("on", "off"):
        return flag == "on", "flag"
    for meta_path in (model_path + ".meta.json",):
        if os.path.exists(meta_path):
            eff = (json.load(open(meta_path)).get("effective_settings") or {})
            if "route_reservations" in eff:
                return bool(eff["route_reservations"]), "checkpoint meta"
    return True, "legacy default (no recorded setting)"


def run_one(task):
    """One (seed, arm, sumo_seed) simulation at 100% penetration. Fresh ConnectionInfo per run."""
    seed, arm, sumo_seed, model_path, out_dir, model_sha, route_reservations = task
    ps._env_setup()
    t0 = time.time()
    import traci
    from sumolib import checkBinary
    from core.STR_SUMO import StrSumo
    from core.Util import ConnectionInfo, Vehicle
    from core.vehicle_outcomes import check_controller_integrity, from_tripinfo, summarize_outcomes

    meta_path, _ = scenario_files(seed)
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
        kwargs = dict(deterministic=True, route_reservations=bool(route_reservations))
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

    trip_path = os.path.join(out_dir, "trips", "attr_s%d_%s_r%d.xml" % (seed, arm, sumo_seed))
    simulation = StrSumo(scheduler, connection_info, vehicles)
    traci.start([
        checkBinary("sumo"), "-c", os.path.join(out_dir, "cfg", "s%d.sumocfg" % seed), "--quit-on-end",
        "--no-step-log", "--no-warnings", "--seed", str(sumo_seed),
        "--tripinfo-output", trip_path,
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
    ])
    try:
        _total, _end, _deadlines_missed, stats = simulation.run(
            verbose=False, return_stats=True, print_runtime_summary=False)
    finally:
        try:
            traci.close()
        except Exception:
            pass

    check_controller_integrity(stats, ARM_KIND.get(arm, "mappo"), context="s%d %s r%d" % (seed, arm, sumo_seed))
    end_time = float(stats.get("max_step", 0))
    outcomes = from_tripinfo(
        trip_path,
        intended={vid: by_id[vid]["destination"] for vid in subset},
        scheduled_depart={vid: by_id[vid]["start_time"] for vid in subset},
        end_time=end_time,
    )
    # Parity gate (design A1): the live tracker and tripinfo must agree for every vehicle.
    live = stats.get("final_state_by_vehicle") or {}
    mismatch = sorted(v for v in outcomes if live.get(v) != outcomes[v].state)
    if mismatch:
        from core.vehicle_outcomes import IntegrityError
        raise IntegrityError("s%d %s r%d: live and tripinfo outcomes differ for %d vehicles, e.g. %s" % (
            seed, arm, sumo_seed, len(mismatch),
            [(v, live.get(v), outcomes[v].state) for v in mismatch[:3]]))
    row = {k: "" for k in CSV_FIELDS}
    row.update(summarize_outcomes(outcomes))
    metrics = stats.get("controller_runtime_metrics") or {}
    row.update({
        "seed": seed, "arm": arm, "sumo_seed": sumo_seed, "model_sha256": model_sha,
        "strsumo_avg_tt": round(float(stats.get("avg_travel_time", float("nan"))), 3),
        "strsumo_completion": round(float(stats.get("completion_rate", 0.0)), 4),
        "strsumo_timeout_rate": round(float(stats.get("timeout_rate", 0.0)), 4),
        "step_limit_reached": int(bool(stats.get("step_limit_reached", False))),
        "max_step": int(end_time),
        "exec_commits_prefix_mismatch": stats.get("exec_commits_prefix_mismatch", ""),
        "vehicles_kept_initial_route": stats.get("vehicles_kept_initial_route", ""),
        "wall_seconds": round(time.time() - t0, 1),
    })
    if arm.startswith("mappo"):
        row["route_choice_nonzero_rate"] = round(float(metrics.get("route_choice_nonzero_rate", float("nan"))), 4)
        for key in ("epoch_boundaries", "multi_candidate_epochs", "actor_applied_epochs",
                    "route_structural_shortest_infeasible", "ended_without_actor_decision"):
            row[key] = metrics.get(key, "")
    else:
        row["dijkstra_dynamic_weight_reads"] = metrics.get("dynamic_weight_reads", "")
        row["dijkstra_weight_fallbacks"] = metrics.get("dynamic_weight_fallbacks", "")
    row = {k: row.get(k, "") for k in CSV_FIELDS}
    vehicle_rows = [{
        "seed": seed, "arm": arm, "sumo_seed": sumo_seed, "vehicle_id": o.vehicle_id, "state": o.state,
        "time_primary": "" if o.time_primary is None else round(o.time_primary, 3),
        "duration": "" if o.duration is None else round(o.duration, 3),
        "depart_delay": "" if o.depart_delay is None else round(o.depart_delay, 3),
        "arrival_edge": o.arrival_edge or "", "never_inserted": int(o.never_inserted),
    } for o in sorted(outcomes.values(), key=lambda o: int(o.vehicle_id))]
    return row, vehicle_rows


def _git_state():
    try:
        commit = subprocess.check_output(["git", "-C", ps.REPO, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ps.REPO, "status", "--porcelain", "--untracked-files=no"],
                                             text=True).strip())
    except Exception:
        commit, dirty = "unknown", True
    return commit, dirty


def build_manifest(args, seeds, arms, reps, model_sha, demand):
    from core.vehicle_outcomes import OUTCOME_PROTOCOL_VERSION
    commit, dirty = _git_state()
    return {
        "eval_protocol": EVAL_PROTOCOL,
        "insertion_protocol": INSERTION_PROTOCOL,
        "outcome_protocol": OUTCOME_PROTOCOL_VERSION,
        "model": os.path.abspath(args.model),
        "model_sha256": model_sha,
        "net_sha256": sha256_file(ps.NET_FILE),
        "seeds": seeds, "arms": arms, "reps": reps, "level_pct": LEVEL,
        "arm_settings": {a: (dict(ARM_SETTINGS[a], route_reservations=args._route_reservations[0])
                             if "route_reservations" in ARM_SETTINGS[a] else ARM_SETTINGS[a]) for a in arms},
        "route_reservations_source": args._route_reservations[1],
        "demand": {str(s): demand[s] for s in seeds},
        "code_commit": commit,
        "code_dirty_at_start": dirty,
        "code_sources_sha256": _code_sources_sha(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _code_sources_sha():
    """One hash over the evaluation's effective sources (a dirty tree on the same commit differs)."""
    import glob
    h = hashlib.sha256()
    files = [os.path.join(HERE, "attribution_eval.py"), os.path.join(HERE, "penetration_sweep.py")]
    for sub in ("core", "controller"):
        files += sorted(glob.glob(os.path.join(ps.REPO, sub, "*.py")))
    for path in files:
        h.update(os.path.relpath(path, ps.REPO).encode())
        with open(path, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def expected_vehicle_ids(seed):
    meta = json.load(open(scenario_files(seed)[0]))
    dest = {str(v["id"]) for v in meta["vehicles"]}
    return {str(v) for v in meta["subsets"][str(LEVEL)]} if str(LEVEL) in meta.get("subsets", {}) else dest


def _reconcile_for_resume(rows_path, veh_path, model_sha, expected_ids=None):
    """Make an interrupted folder consistent before appending (Codex impl review rounds 1-2).

    A cell is kept only if it has exactly one complete summary row and exactly the expected
    vehicle rows (each once, when ``expected_ids`` maps seed -> IDs). Everything else of that
    cell is dropped and the cell runs again. Rows from another checkpoint stop the resume.
    """
    rows, vrows = [], []
    if os.path.exists(rows_path):
        with open(rows_path, newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if None not in r and all(r.get(k) is not None for k in CSV_FIELDS)]
    for r in rows:
        if r["model_sha256"] != model_sha:
            raise SystemExit("--resume refused: rows.csv holds results for checkpoint %s" % r["model_sha256"])
    if os.path.exists(veh_path):
        with open(veh_path, newline="") as f:
            vrows = [r for r in csv.DictReader(f)
                     if None not in r and all(r.get(k) is not None for k in VEHICLE_FIELDS)]
    key = lambda r: (int(r["seed"]), r["arm"], int(r["sumo_seed"]))
    summaries = {}
    for r in rows:
        summaries.setdefault(key(r), []).append(r)
    vehicles = {}
    for r in vrows:
        vehicles.setdefault(key(r), []).append(r["vehicle_id"])
    keep = set()
    for cell, rs in summaries.items():
        ids = vehicles.get(cell, [])
        if len(rs) != 1 or len(ids) != len(set(ids)) or not ids:
            continue
        if expected_ids is not None and set(ids) != set(expected_ids.get(cell[0], ())):
            continue
        keep.add(cell)
    _rewrite_csv(rows_path, CSV_FIELDS, [r for r in rows if key(r) in keep])
    _rewrite_csv(veh_path, VEHICLE_FIELDS, [r for r in vrows if key(r) in keep])
    return keep


def _rewrite_csv(path, fields, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_done(rows_path):
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path) as f:
            for row in csv.DictReader(f):
                done.add((int(row["seed"]), row["arm"], int(row["sumo_seed"])))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--reps", default=",".join(str(r) for r in DEFAULT_REPS),
                        help="SUMO RNG seeds per (scenario, arm), identical across arms")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--model", required=True, help="MAPPO checkpoint (no default: name it explicitly)")
    parser.add_argument("--out-dir", required=True, help="fresh folder for this evaluation")
    parser.add_argument("--route-reservations", choices=("meta", "on", "off"), default="meta",
                        help="MAPPO arms: Layer B reservations. 'meta' (default) uses the setting recorded in "
                             "<model>.meta.json and falls back to on (the legacy default) if none is recorded")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted evaluation in --out-dir (manifest must match)")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    reps = [int(r) for r in args.reps.split(",") if r.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise SystemExit("unknown arm %r (choose from %s)" % (a, ALL_ARMS))
    if not os.path.exists(args.model):
        raise SystemExit("model not found: %s" % args.model)
    out_dir = os.path.abspath(args.out_dir)
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.resume:
        raise SystemExit("--out-dir %s is not empty; use a fresh folder (or --resume)" % out_dir)
    os.makedirs(os.path.join(out_dir, "trips"), exist_ok=True)

    ps._env_setup()
    import sumolib
    net = sumolib.net.readNet(ps.NET_FILE)
    model_sha = sha256_file(args.model)
    route_reservations, reservations_source = resolve_route_reservations(os.path.abspath(args.model), args.route_reservations)
    args._route_reservations = (route_reservations, reservations_source)
    print("MAPPO route reservations: %s (%s)" % ("on" if route_reservations else "off", reservations_source))
    if args.resume and not os.path.exists(manifest_path):
        raise SystemExit("--resume refused: %s has no manifest.json" % out_dir)
    if args.resume:
        # Everything but the demand hashes is checked before any run file is rewritten.
        old = json.load(open(manifest_path))
        early = build_manifest(args, seeds, arms, reps, model_sha, {s: None for s in seeds})
        diff = [k for k in early if k not in ("code_dirty_at_start", "demand") and old.get(k) != early.get(k)]
        if diff:
            raise SystemExit("--resume refused: manifest differs in %s" % diff)
    demand = {s: prepare_scenario(s, out_dir, net) for s in seeds}
    manifest = build_manifest(args, seeds, arms, reps, model_sha, demand)
    if args.resume:
        keys = [k for k in manifest if k not in ("code_dirty_at_start",)]
        diff = [k for k in keys if old.get(k) != manifest.get(k)]
        if diff:
            raise SystemExit("--resume refused: manifest differs in %s" % diff)
    else:
        _atomic_write_text(manifest_path, json.dumps(manifest, indent=1, sort_keys=True))

    rows_path = os.path.join(out_dir, "rows.csv")
    veh_path = os.path.join(out_dir, "vehicles.csv")
    if args.resume:
        _reconcile_for_resume(rows_path, veh_path, model_sha,
                              expected_ids={s: expected_vehicle_ids(s) for s in seeds})
    done = _read_done(rows_path)
    expected = {(s, a, r) for s in seeds for a in arms for r in reps}
    tasks = [(s, a, r, os.path.abspath(args.model), out_dir, model_sha, args._route_reservations[0])
             for (s, a, r) in sorted(expected - done)]
    rng = random.Random(0)
    rng.shuffle(tasks)
    print("[attr] %d tasks (%d done), %d workers -> %s" % (len(tasks), len(done & expected), args.workers, out_dir))

    failures = []
    t0 = time.time()
    if tasks:
        new_rows = not os.path.exists(rows_path)
        new_veh = not os.path.exists(veh_path)
        with open(rows_path, "a", newline="") as f, open(veh_path, "a", newline="") as fv:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            vwriter = csv.DictWriter(fv, fieldnames=VEHICLE_FIELDS)
            if new_rows:
                writer.writeheader()
            if new_veh:
                vwriter.writeheader()
            f.flush(); fv.flush()
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(run_one, t): t for t in tasks}
                for i, fut in enumerate(as_completed(futures), 1):
                    task = futures[fut]
                    try:
                        row, vehicle_rows = fut.result()
                    except Exception as exc:
                        print("[attr] FAILED %s: %r" % (task[:3], exc))
                        failures.append((task[:3], repr(exc)))
                        continue
                    # vehicles first, then the row: a row present means its vehicles are complete.
                    vwriter.writerows(vehicle_rows)
                    fv.flush(); os.fsync(fv.fileno())
                    writer.writerow(row)
                    f.flush(); os.fsync(f.fileno())
                    print("[attr] %3d/%d s%d r%s %-16s completion=%.3f mean_completed=%.1fs wall=%.0fs (elapsed %.0fs)"
                          % (i, len(tasks), row["seed"], row["sumo_seed"], row["arm"],
                             float(row["ctl_completion"]), float(row["ctl_mean_time_completed"]),
                             row["wall_seconds"], time.time() - t0))
    missing = sorted(expected - _read_done(rows_path))
    if failures or missing:
        report = os.path.join(out_dir, "FAILED_CELLS.json")
        _atomic_write_text(report, json.dumps({"failures": failures, "missing": missing}, indent=1))
        raise SystemExit("[attr] INCOMPLETE: %d failed, %d missing cells (see %s)" % (len(failures), len(missing), report))
    stale = os.path.join(out_dir, "FAILED_CELLS.json")
    if os.path.exists(stale):
        # Every expected cell is now present; keep the old report under another name.
        os.replace(stale, os.path.join(out_dir, "FAILED_CELLS.resolved.json"))
    print("[attr] complete -> %s" % out_dir)


if __name__ == "__main__":
    main()
