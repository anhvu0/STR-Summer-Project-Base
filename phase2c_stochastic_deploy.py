"""Phase 2c: stochastic-DEPLOYMENT eval of the phase2b checkpoints.

The frozen-eval stochastic pass during training is a *diagnostic* (sampled routing,
Layer A OFF). This harness measures the deployable variant instead: sampled routing
with the recalibrated Layer A ON, so the fleet spreads across alternatives while the
spare-capacity veto still guards pointless/pile-on detours.

Motivation (phase2b, 150 eps / 30 seeds): the sampled policy improved near-monotonically
while greedy argmax oscillated, and at the final checkpoint the Layer-A-off sampled eval
BEAT the greedy deployment (449.5 vs 469.2 avg). If sampling also wins with Layer A on,
stochastic deployment is a zero-retrain fix for the argmax-herding churn.

Runs 2 checkpoints (ep74 best, ep149 final) x 30 held-out seeds x 3 samples.
Every sampled run is compared with Dijkstra and with the greedy run of the same
checkpoint, both simulated here on the same demand by the same code.

The July 2026 results compared with numbers stored in the metadata of the ep74 checkpoint
instead. --historical-reference does that again. Those numbers come from older code, so
a difference to them mixes the policy with every change made since; --legacy-replay
brings back the known defects of that code that affected the policy. It is not shown to
reproduce the July numbers. Greedy ep74, mean cost in s:

    seed   stored in July   committed code           replay   without the option
    6000   396.6            397 or 390 (hash seed)   408      398
    6002   347.6            330                      331      not run

The committed code depends on PYTHONHASHSEED, which was not recorded in July.

Writes per-run rows to configurations/phase2c_stochastic_deploy.csv (a NEW file; the
live rl_*_metrics.csv files are never opened) and prints paired aggregates at the end.

Run:
  PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo .venv/bin/python \
      phase2c_stochastic_deploy.py

Options: --checkpoint [NAME=]PATH (repeatable) replaces the two checkpoints, --backend
selects traci or libsumo, and --use-ledger scores both the greedy and the sampled policy
by ledger cost instead. Checkpoints of the matched executor always use the ledger.
"""

import argparse
import copy
import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from dataclasses import replace

from core.provenance import resolve_traci_backend

if __name__ == "__main__":
    # The modules below import TraCI, so the backend has to be known before them.
    _backend_parser = argparse.ArgumentParser(add_help=False)
    _backend_parser.add_argument("--backend", choices=["traci", "libsumo"], default="traci")
    resolve_traci_backend(_backend_parser.parse_known_args()[0].backend, install=True)

import numpy as np
import traci
from sumolib import checkBinary

from controller.MAPPOController import MAPPOPolicy
from controller.DijkstraController import DijkstraPolicy
from core.STR_SUMO import StrSumo
from core.ledger_runner import InsertionTimeView, Scenario, run_scenario
from core.mappo import (
    MAPPOConfig, describe_checkpoint, format_checkpoint_description, ledger_required, load_mappo_checkpoint,
)
from core.provenance import backend_name
from core.run_config import RUN_CONFIG_KEY, EvalProtocolConfig, RunConfig
from core.rl_training_pipeline import RLTrainingPipeline
from tools.stats_protocol import refuse_test_seeds

EVAL_SEEDS = list(range(6000, 6030))
SAMPLES_PER_SEED = 3
CHECKPOINTS = {
    "ep74_best": "configurations/model/mappo_policy_nyc_phase2b.best.pt",
    "ep149_final": "configurations/model/mappo_policy_nyc_phase2b.pt",
}
BEST_META = "configurations/model/mappo_policy_nyc_phase2b.best.pt.meta.json"
OUTPUT_CSV = "configurations/phase2c_stochastic_deploy.csv"  # The July 2026 results.
RERUN_CSV = "configurations/phase2c_stochastic_deploy_rerun.csv"


def build_pipeline():
    # Only used for vehicle generation, the runtime sumocfg, and connection_info.
    # CSV truncation happens inside .train()/.run(), which is never called here.
    return RLTrainingPipeline(
        sumocfg_path="./configurations/myconfig.sumocfg",
        model_output_path="configurations/model/phase2c_unused.pt",
        best_model_output_path="configurations/model/phase2c_unused.best.pt",
        episodes=0,
        spawn_interval=0.5,
        mappo_config=MAPPOConfig(),
        eval_every=0,
        frozen_eval_seeds=EVAL_SEEDS,
        eval_spawn_interval=0.5,
        fast_training_profile=True,
        target_pattern=2,
        num_target_vehicles=450,
        num_random_vehicles=150,
    )


def run_episode(pipeline, sumo_binary, controller, vehicles):
    simulation = StrSumo(controller, pipeline.connection_info, vehicles)
    try:
        traci.start([
            sumo_binary,
            "-c", pipeline.runtime_sumocfg_path,
            "--quit-on-end",
            "--no-step-log",
            "--no-warnings",
        ])
        _, _, _, stats = simulation.run(verbose=False, return_stats=True, print_runtime_summary=False)
    finally:
        try:
            traci.close()
        except Exception:
            pass
    return stats


def sign_test_p(deltas):
    """Two-sided sign test on paired deltas (ignores zeros)."""
    wins = sum(1 for d in deltas if d < 0)
    losses = sum(1 for d in deltas if d > 0)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(p, 1.0)


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate sampled deployment of MAPPO checkpoints.")
    parser.add_argument("--checkpoint", action="append", metavar="[NAME=]PATH",
                        help="Checkpoint to test; repeatable. Default: phase2b, episodes 74 and 149.")
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_SEED, help="Sampled runs per seed.")
    parser.add_argument("--output-csv", default=None,
                        help="Default: {}, or no file with the ledger. Its previous content is "
                             "replaced. The July 2026 results are in {}.".format(RERUN_CSV, OUTPUT_CSV))
    parser.add_argument("--use-ledger", dest="use_ledger", action="store_true", default=None,
                        help="Score with the trip ledger; failed or teleported trips count until step 4000. "
                             "Turned on by itself for checkpoints of the matched executor.")
    parser.add_argument("--no-use-ledger", dest="use_ledger", action="store_false",
                        help="Insist on the legacy run. An error for checkpoints of the matched executor.")
    parser.add_argument("--historical-reference", action="store_true",
                        help="Legacy run only: compare with the stored results of older code in {} instead of "
                             "simulating the references.".format(BEST_META))
    parser.add_argument("--legacy-replay", action="store_true",
                        help="Only for checkpoints without run_config: lane occupancy up to 1%% read as a share, "
                             "first instead of nearest serving lane, no revisit detection, old random stream.")
    parser.add_argument("--legacy-layer-a", action="store_true",
                        help="Layer A as before July 12, 2026: veto near-capacity detours on network saturation. "
                             "The phase2 and phase2b checkpoints were evaluated after that change.")
    parser.add_argument("--backend", choices=["traci", "libsumo"], default="traci", help="SUMO backend.")
    return parser


def parse_checkpoints(values):
    if not values:
        return dict(CHECKPOINTS)
    named = (value.split("=", 1) if "=" in value else (os.path.basename(value), value) for value in values)
    return {name: path for name, path in named}


def sampling_rng(seed, sample, legacy_replay=False):
    """Random numbers of one sampled run. RandomState repeats the old np.random stream."""
    number = int(seed) * 1000 + int(sample)
    return np.random.RandomState(number) if legacy_replay else np.random.default_rng(number)


def replay_options(args):
    """MAPPOPolicy options for the old behavior; none by default."""
    options = {"legacy_layer_a_veto": True} if args.legacy_layer_a else {}
    if args.legacy_replay:
        options.update(legacy_replay=True, legacy_layer_a_veto=args.legacy_layer_a)
    return options


def prepare_evaluation(args):
    """Check seeds and checkpoints before any demand exists.

    Returns the checkpoints and sets ``args.use_ledger`` to what they need.
    """
    refuse_test_seeds(args.seeds, "phase2c_stochastic_deploy.py")
    checkpoints = parse_checkpoints(args.checkpoint)
    needed = []
    for path in checkpoints.values():
        info = describe_checkpoint(path)
        print(format_checkpoint_description(info))
        needed.append(ledger_required(info, args.use_ledger))
        if (args.legacy_replay or args.legacy_layer_a) and info["has_run_config"]:
            raise ValueError("{} has a run_config; the legacy options are for older checkpoints".format(path))
    args.use_ledger = any(needed)
    if args.use_ledger and args.historical_reference:
        raise ValueError("--historical-reference holds travel times of finished trips, not ledger costs")
    return checkpoints


def simulated_references(args, pipeline, sumo_binary, path, vehicles, net_xml, dijkstra):
    """Dijkstra (unless already known) and the greedy policy on ``vehicles``, as a metadata row."""
    if dijkstra is None:
        copies = copy.deepcopy(vehicles)
        dijkstra = run_episode(pipeline, sumo_binary, DijkstraPolicy(pipeline.connection_info), copies)
    copies = copy.deepcopy(vehicles)
    greedy = run_episode(pipeline, sumo_binary, MAPPOPolicy(
        copies, pipeline.connection_info, path, net_xml_file=net_xml, deterministic=True,
        **replay_options(args)), copies)
    return dijkstra, {
        "baseline_avg_travel_time": dijkstra["avg_travel_time"],
        "baseline_p90_travel_time": dijkstra["p90_travel_time"],
        "avg_travel_time": greedy["avg_travel_time"], "p90_travel_time": greedy["p90_travel_time"]}


def run_with_ledger(args, checkpoints):
    """Ledger cost of the greedy and the sampled policy on the same demand."""
    pipeline = build_pipeline()
    net_path = os.path.join(pipeline.sumocfg_dir, pipeline.net_file)
    scenario = Scenario(pipeline.sumocfg_path, net_path, pipeline.num_target_vehicles,
                        pipeline.num_random_vehicles, pipeline.target_pattern, pipeline.eval_spawn_interval)
    rows = []
    for name, path in checkpoints.items():
        saved = load_mappo_checkpoint(path)[2].get(RUN_CONFIG_KEY)
        config = RunConfig.from_dict(saved) if saved is not None else None
        matched = config is not None and config.interface.route_executor == "matched"
        protocol = replace(config.protocol if config else EvalProtocolConfig(), backend=backend_name(traci))
        for seed in args.seeds:
            for sample in range(-1, args.samples):  # -1 is the greedy policy.
                def build_controller(vehicles):
                    view = vehicles if matched else {v: InsertionTimeView(x) for v, x in vehicles.items()}
                    return MAPPOPolicy(view, pipeline.connection_info, path, net_xml_file=net_path,
                                       deterministic=sample < 0,
                                       rng=sampling_rng(seed, max(sample, 0), args.legacy_replay),
                                       **replay_options(args))

                with tempfile.TemporaryDirectory(prefix="str_2c_") as run_dir:
                    summary = run_scenario(scenario, seed, run_dir, pipeline.connection_info,
                                           build_controller, protocol, matched=matched).summary()
                row = {"checkpoint": name, "seed": seed, "policy": "greedy" if sample < 0 else "sampled",
                       "sample_idx": max(sample, 0),
                       **{k: summary[k] for k in ("mean_cost", "p90", "teleports", "unfinished")}}
                rows.append(row)
                print(row, flush=True)
        for policy in ("greedy", "sampled"):
            costs = [r["mean_cost"] for r in rows if r["checkpoint"] == name and r["policy"] == policy]
            if costs:
                print(f"--- {name} {policy}: mean ledger cost {np.mean(costs):.1f} over {len(costs)} runs")
    if args.output_csv:
        with open(args.output_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    args = build_parser().parse_args(argv)
    checkpoints = prepare_evaluation(args)
    if not args.checkpoint:
        print("WARNING: no --checkpoint was given, so these are the default legacy phase2b checkpoints.")
    if args.use_ledger:
        run_with_ledger(args, checkpoints)
        return
    historical = None
    if args.historical_reference:
        print("WARNING: comparing with stored results of older code from {}. Differences are not caused by "
              "the policy alone.".format(BEST_META))
        with open(BEST_META) as f:
            meta = json.load(f)
        historical = {int(row["seed"]): row for row in meta["per_seed"]}
        missing = sorted(set(args.seeds) - set(historical))
        if missing:
            raise SystemExit("No reference results in {} for seeds {}".format(BEST_META, missing))
    greedy_name = "greedy-ep74 (stored)" if args.historical_reference else "greedy"

    pipeline = build_pipeline()
    sumo_binary = checkBinary("sumo")
    net_xml = os.path.join(pipeline.sumocfg_dir, pipeline.net_file)

    fields = [
        "checkpoint", "seed", "sample_idx", "reference",
        "avg_travel_time", "p50_travel_time", "p90_travel_time",
        "completion_rate", "route_choice_nonzero_rate",
        "baseline_avg_travel_time", "baseline_p90_travel_time",
        "greedy_avg_travel_time", "greedy_p90_travel_time",
    ]
    out = open(args.output_csv or RERUN_CSV, "w", newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()

    results = defaultdict(lambda: defaultdict(list))  # ckpt -> seed -> [stats]
    references = defaultdict(dict)  # ckpt -> seed -> Dijkstra and greedy travel times
    dijkstra_stats = {}
    for ckpt_name, ckpt_path in checkpoints.items():
        for seed in args.seeds:
            vehicles = pipeline.generate_episode_vehicles(
                episode_seed=int(seed),
                spawn_interval_override=pipeline.eval_spawn_interval,
            )
            if historical is not None:
                references[ckpt_name][int(seed)] = historical[int(seed)]
            else:
                dijkstra_stats[seed], references[ckpt_name][int(seed)] = simulated_references(
                    args, pipeline, sumo_binary, ckpt_path, vehicles, net_xml, dijkstra_stats.get(seed))
            for sample_idx in range(args.samples):
                sample_vehicles = copy.deepcopy(vehicles)
                policy = MAPPOPolicy(
                    sample_vehicles,
                    pipeline.connection_info,
                    ckpt_path,
                    net_xml_file=net_xml,
                    deterministic=False,
                    rng=sampling_rng(seed, sample_idx, args.legacy_replay),
                    **replay_options(args),
                    # detour_throttle left at default True: Layer A ON = deployment config.
                )
                stats = run_episode(pipeline, sumo_binary, policy, sample_vehicles)
                runtime = stats.get("controller_runtime_metrics") or {}
                ref = references[ckpt_name][int(seed)]
                row = {
                    "checkpoint": ckpt_name,
                    "seed": int(seed),
                    "sample_idx": sample_idx,
                    "reference": "historical" if historical is not None else "simulated",
                    "avg_travel_time": float(stats["avg_travel_time"]),
                    "p50_travel_time": float(stats["p50_travel_time"]),
                    "p90_travel_time": float(stats["p90_travel_time"]),
                    "completion_rate": float(stats["completion_rate"]),
                    "route_choice_nonzero_rate": float(runtime.get("route_choice_nonzero_rate", 0.0)),
                    "baseline_avg_travel_time": float(ref["baseline_avg_travel_time"]),
                    "baseline_p90_travel_time": float(ref["baseline_p90_travel_time"]),
                    "greedy_avg_travel_time": float(ref["avg_travel_time"]),
                    "greedy_p90_travel_time": float(ref["p90_travel_time"]),
                }
                writer.writerow(row)
                out.flush()
                results[ckpt_name][int(seed)].append(row)
                print(
                    f"[{ckpt_name}] seed {seed} sample {sample_idx}: "
                    f"avg {row['avg_travel_time']:.1f} p90 {row['p90_travel_time']:.1f} "
                    f"compl {row['completion_rate']:.3f} detour {row['route_choice_nonzero_rate']:.3f}",
                    flush=True,
                )
    out.close()

    print("\n===== PHASE 2C SUMMARY (stochastic deployment: sampled + Layer A ON) =====")
    for ckpt_name in checkpoints:
        per_seed, reference = results[ckpt_name], references[ckpt_name]
        seed_avg = {s: float(np.mean([r["avg_travel_time"] for r in rows])) for s, rows in per_seed.items()}
        seed_p90 = {s: float(np.mean([r["p90_travel_time"] for r in rows])) for s, rows in per_seed.items()}
        seed_compl = {s: float(np.mean([r["completion_rate"] for r in rows])) for s, rows in per_seed.items()}
        seed_rate = {s: float(np.mean([r["route_choice_nonzero_rate"] for r in rows])) for s, rows in per_seed.items()}

        base_avg = {s: float(reference[s]["baseline_avg_travel_time"]) for s in per_seed}
        base_p90 = {s: float(reference[s]["baseline_p90_travel_time"]) for s in per_seed}
        greedy_avg = {s: float(reference[s]["avg_travel_time"]) for s in per_seed}
        greedy_p90 = {s: float(reference[s]["p90_travel_time"]) for s in per_seed}

        d_avg_vs_greedy = [seed_avg[s] - greedy_avg[s] for s in per_seed]
        d_p90_vs_greedy = [seed_p90[s] - greedy_p90[s] for s in per_seed]

        print(f"\n--- {ckpt_name} ({checkpoints[ckpt_name]}) ---")
        print(f"avg  : {np.mean(list(seed_avg.values())):.1f} "
              f"(Dijkstra {np.mean(list(base_avg.values())):.1f}, {greedy_name} {np.mean(list(greedy_avg.values())):.1f})")
        print(f"p90  : {np.mean(list(seed_p90.values())):.1f} "
              f"(Dijkstra {np.mean(list(base_p90.values())):.1f}, {greedy_name} {np.mean(list(greedy_p90.values())):.1f})")
        print(f"compl: {np.mean(list(seed_compl.values())):.4f}   detour rate: {np.mean(list(seed_rate.values())):.3f}")
        print(f"wins vs Dijkstra   (avg): {sum(seed_avg[s] < base_avg[s] for s in per_seed)}/{len(per_seed)}   "
              f"(p90): {sum(seed_p90[s] < base_p90[s] for s in per_seed)}/{len(per_seed)}")
        print(f"wins vs {greedy_name} (avg): {sum(seed_avg[s] < greedy_avg[s] for s in per_seed)}/{len(per_seed)}   "
              f"(p90): {sum(seed_p90[s] < greedy_p90[s] for s in per_seed)}/{len(per_seed)}")
        print(f"paired delta vs {greedy_name}: avg {np.mean(d_avg_vs_greedy):+.1f}s "
              f"(sign-test p={sign_test_p(d_avg_vs_greedy):.3f}), "
              f"p90 {np.mean(d_p90_vs_greedy):+.1f}s (sign-test p={sign_test_p(d_p90_vs_greedy):.3f})")


if __name__ == "__main__":
    main()
