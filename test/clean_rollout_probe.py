"""Compare training with deployment in real simulations. Run by the parity tests.

    python test/clean_rollout_probe.py clean|full|junction|junction-v2 WORK_DIR
    python test/clean_rollout_probe.py train|train-eval|train-l0|ledger-error WORK_DIR

Runs in its own process because the SUMO backend can be chosen only once. Prints one
JSON line. ``clean`` and ``full`` train one episode, save the checkpoint, load it with
MAPPOPolicy and drive the same scenario with the actions that training sampled.
``full`` adds schema v2, live ETA, F2 and F3. ``junction`` encodes the same states with
the legacy training loop's encoder and with MAPPOPolicy. ``junction-v2`` trains one
episode of that loop with schema v2 and records the time feature it gave the network.

``train`` runs a short complete training, ``train-eval`` the same with frozen evaluation
and ``train-l0`` with the legacy reward. ``ledger-error`` makes every ledger fail.
"""

import copy
import json
import os
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np

from core.provenance import resolve_traci_backend, seed_all_rngs

NET = "configurations/maps/simple_nyc.net.xml"


def build_pipeline(work_dir, **options):
    from core.mappo import MAPPOConfig
    from core.rl_training_pipeline import RLTrainingPipeline
    config_dir = os.path.join(work_dir, "configurations")
    os.makedirs(os.path.join(config_dir, "maps"))
    shutil.copy(NET, os.path.join(config_dir, "maps"))
    shutil.copy("configurations/myconfig.sumocfg", config_dir)
    options.setdefault("mappo_config", MAPPOConfig(popart=True, gamma=1.0))
    return RLTrainingPipeline(
        sumocfg_path=os.path.join(config_dir, "myconfig.sumocfg"),
        model_output_path=os.path.join(work_dir, "model.pt"), episodes=options.pop("episodes", 1), spawn_interval=0.5,
        num_target_vehicles=60, num_random_vehicles=30, target_pattern=2, fast_training_profile=True, **options)


def probe_clean(work_dir, full):
    from controller.MAPPOController import MAPPOPolicy
    from core.clean_training import CleanTrainingLoop
    from core.ledger_runner import Scenario, run_scenario
    options = dict(schema_version="v2", live_eta=True, first_meaningful_branch=True, f3_cadence=True) if full else {}
    pipeline = build_pipeline(work_dir, reward_mode="clean", generator_mode="G2", **options)
    loop = CleanTrainingLoop(pipeline)

    captured = []
    simulate = loop._simulate
    loop._simulate = lambda *args: captured.append(simulate(*args)) or captured[-1]
    loop.rollout(0)
    train = captured[0]
    nodes = train.controller.nodes
    # The trainer's own networks are unchanged so far, so the file holds the same policy.
    pipeline.trainer.save_checkpoint(pipeline.model_output_path)

    # Conservation at gamma = 1, against the ledger of the real run.
    rewards = Counter()
    for transition in pipeline.trainer.buffer:
        rewards[transition.metadata["vehicle_id"]] += transition.reward
    first = {}
    for node in nodes:
        first.setdefault(node.vehicle_id, node.time)
    conservation = max(abs(
        rewards[vid] + 0.01 * (train.ledger.cost(vid).primary
                               - (first[vid] - train.ledger.trips[vid].trip.scheduled_depart)))
        for vid in first)

    replayed, position = [], iter(nodes)

    def build_controller(vehicles):
        policy = MAPPOPolicy(vehicles, pipeline.connection_info, pipeline.model_output_path, net_xml_file=NET)
        executor = policy._executor
        deployed_act = executor.act

        def act(decision, state, etas_s):
            greedy = deployed_act(decision, state, etas_s)
            node = next(position)
            replayed.append((decision, state, executor._logits, greedy, node))
            return node.action

        executor.act = act
        return policy

    scenario = Scenario(pipeline.sumocfg_path, loop.net_path, 60, 30, 2, 0.5)
    with tempfile.TemporaryDirectory(dir=work_dir) as run_dir:
        deployed = run_scenario(scenario, loop.scenario_seed(0), run_dir, pipeline.connection_info,
                                build_controller, loop.config.protocol)

    probability_gap, greedy_mismatch = 0.0, 0
    for decision, _, logits, greedy, node in replayed:
        if node.candidate_count > 1:
            probs = np.exp(logits - logits.max())
            probability_gap = max(probability_gap, float(np.abs(probs / probs.sum() - node.probs).max()))
            greedy_mismatch += int(greedy != int(np.argmax(node.probs)))
    installed = [[(e.time, e.vehicle_id, tuple(e.data["installed"])) for e in run.ledger.journal.of_kind(
        "route_installed")] for run in (train, deployed)]
    return {
        "nodes": len(nodes), "replayed": len(replayed), "genuine": sum(n.candidate_count > 1 for n in nodes),
        "largest_observation_gap": max(float(np.abs(s - n.observation).max()) for _, s, _, _, n in replayed),
        "identity_mismatches": sum(
            (d.vehicle.vehicle_id, d.step, len(d.candidates)) != (n.vehicle_id, n.time, n.candidate_count)
            for d, _, _, _, n in replayed),
        "mask_mismatches": sum(int(n.action_mask.sum()) != len(d.candidates) for d, _, _, _, n in replayed),
        "probability_gap": probability_gap, "greedy_mismatch": greedy_mismatch,
        "routes_installed": len(installed[0]), "installed_routes_equal": installed[0] == installed[1],
        "costs_equal": all(train.ledger.cost(v) == deployed.ledger.cost(v) for v in train.vehicles),
        "metrics_equal": dict(train.controller.metrics) == dict(deployed.controller._executor.metrics),
        "conservation_error": conservation,
        "steps_with_decisions": len({n.time for n in nodes}),
    }


def probe_junction(work_dir):
    import traci
    from controller.MAPPOController import MAPPOPolicy
    from core.ledger_runner import Scenario, run_scenario
    pipeline = build_pipeline(work_dir)
    pipeline.trainer.save_checkpoint(pipeline.model_output_path)
    gaps, feature_gaps = [], []

    def build_controller(vehicles):
        policy = MAPPOPolicy(vehicles, pipeline.connection_info, pipeline.model_output_path, net_xml_file=NET)
        encode, refresh = policy.getState, policy._refresh_density_stats
        # Counts of its own, refreshed when and how the training loop refreshes them.
        pipeline.connection_info = copy.copy(pipeline.connection_info)
        pipeline.connection_info.edge_vehicle_count = dict(pipeline.connection_info.edge_vehicle_count)

        def refresh_both(step, every=1):
            refresh(step, every)
            pipeline.update_edge_vehicle_counts(step, every=pipeline.density_refresh_every)

        policy._refresh_density_stats = refresh_both

        def get_state(vid, edge, destination, context=None, coordination_state=None):
            state = encode(vid, edge, destination, context=context, coordination_state=coordination_state)
            # Same simulation state, read by the training loop.
            pipeline._step_vehicle_results = traci.vehicle.getAllSubscriptionResults()
            pipeline._step_vehicle_wait_cache = {}
            pipeline._step_lane_occupancy_cache, pipeline._step_lane_halting_cache = {}, {}
            pipeline._episode_route_obs[vid] = policy._vehicle_route_obs.get(vid)
            other = pipeline.encode_state(vid, edge, destination, context=context, vehicle=vehicles[vid],
                                          step=context.step, coordination_state=coordination_state)
            gaps.append(float(np.abs(state - other).max()))
            allowed = {policy.decision_engine.get_next_edge(edge, a) for a in context.available_actions} - {None}
            lists = [generator.get_candidates(edge, destination, density, allowed_first_edges=allowed)
                     for generator, density in ((policy.route_generator, policy._edge_density),
                                                (pipeline.route_generator, pipeline._edge_density))]
            feature_gaps.append(
                float("inf") if [c.route_edges for c in lists[0]] != [c.route_edges for c in lists[1]]
                else max((float(np.abs(a.features - b.features).max()) for a, b in zip(*lists)), default=0.0))
            return state

        policy.getState = get_state
        return policy

    connection_info = pipeline.connection_info
    scenario = Scenario(pipeline.sumocfg_path, NET, 60, 30, 2, 0.5)
    with tempfile.TemporaryDirectory(dir=work_dir) as run_dir:
        run_scenario(scenario, 7, run_dir, connection_info, build_controller,
                     pipeline.run_config.protocol, matched=False)
    return {"states": len(gaps), "largest_state_gap": max(gaps), "largest_feature_gap": max(feature_gaps)}


def probe_junction_v2(work_dir):
    import traci
    pipeline = build_pipeline(work_dir, schema_version="v2")
    generate, seen = pipeline.route_generator.get_candidates, []

    def get_candidates(*args, **kwargs):
        candidates = generate(*args, **kwargs)
        # The last feature of schema v2, and what is left of the 4000 s.
        seen.extend((float(c.features[-1]), 1.0 - traci.simulation.getTime() / 4000.0) for c in candidates)
        return candidates

    pipeline.route_generator.get_candidates = get_candidates
    os.makedirs(os.path.join(work_dir, "configurations", "rou"))
    os.chdir(work_dir)  # The loop writes its demand and metrics files relative to this.
    pipeline.run()
    return {"candidates": len(seen), "earliest": max(f for f, _ in seen), "latest": min(f for f, _ in seen),
            "largest_time_gap": max(abs(f - expected) for f, expected in seen)}


def probe_training(work_dir, mode):
    import csv
    import hashlib
    import torch
    from core.clean_training import CleanTrainingLoop
    from core.mappo import MAPPOConfig, describe_checkpoint
    from core.trip_ledger import LedgerIntegrityError, TripLedger
    legacy = mode == "train-l0"
    options = {}
    if mode == "train-eval":  # One scenario per primary stratum.
        options = dict(eval_every=1, frozen_eval_seeds=eval_seeds(), eval_stochastic_samples=1)
    pipeline = build_pipeline(
        work_dir, reward_mode="legacy" if legacy else "clean", route_executor="matched", episodes=2,
        min_policy_decisions=20, run_seed=3,
        mappo_config=MAPPOConfig(popart=True, gamma=0.995 if legacy else 1.0, minibatch_size=32), **options)
    loop, error = CleanTrainingLoop(pipeline), None
    if mode == "ledger-error":
        TripLedger.check = lambda self: ["made up"]
    before = pipeline.trainer.transitions_collected
    try:
        loop.run()
    except LedgerIntegrityError as caught:
        error = str(caught)

    def digest(*arrays):
        return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()

    def rows(path):
        if not os.path.exists(path):
            return []
        with open(path, newline="") as handle:
            return list(csv.DictReader(handle))

    trainer = pipeline.trainer
    checkpoint = pipeline.model_output_path
    provenance = [json.loads(line) for line in open(loop.provenance_path)]
    return {
        "error": error, "episodes": rows(loop.episodes_csv), "evals": rows(loop.eval_csv),
        "updates": trainer.update_steps, "buffered": len(trainer.buffer),
        "collected": trainer.transitions_collected - before,
        "weights": digest(*(p.detach().cpu().numpy() for m in (trainer.actor, trainer.critic) for p in m.parameters())),
        "random_state": digest(np.random.get_state()[1], torch.get_rng_state().numpy()),
        "provenance": provenance, "kept_runs": os.listdir(loop.runs_dir),
        "checkpoint": describe_checkpoint(checkpoint) if os.path.exists(checkpoint) else None,
        "best_checkpoint": os.path.exists(pipeline.best_model_output_path),
        "shared_configs": [name for name in os.listdir(pipeline.sumocfg_dir) if "fast" in name],
    }


def eval_seeds():
    from tools.stats_protocol import PRIMARY_STRATA, SEED_BLOCKS, pattern2_classifier
    classify, found = pattern2_classifier(NET), {}
    for seed in SEED_BLOCKS["VAL-select"].seeds:
        found.setdefault(classify(seed).stratum, seed)
    return [found[stratum] for stratum in PRIMARY_STRATA]


if __name__ == "__main__":
    resolve_traci_backend("libsumo", install=True)
    seed_all_rngs(11)
    mode, directory = sys.argv[1:]
    if mode == "junction":
        result = probe_junction(directory)
    elif mode == "junction-v2":
        result = probe_junction_v2(directory)
    elif mode in ("clean", "full"):
        result = probe_clean(directory, mode == "full")
    else:
        result = probe_training(directory, mode)
    print("PROBE " + json.dumps(result))
