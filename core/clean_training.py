"""Training on the matched executor with a trip ledger.

``reward_mode="clean"`` always uses it. The legacy reward can use it too (arm L0), so
that both rewards are compared on the same candidates, triggers, demand and scoring.

Rollouts use the same controller class that deploys the policy, so training and
evaluation cannot drift apart. Order within an episode:

1. simulate, logging every route decision;
2. close SUMO and reconcile the ledger, which only then knows how each trip ended;
3. compute the rewards from the ledger and add the transitions to the buffer;
4. update the policy if enough genuine decisions were collected.

Transitions therefore never need a correction after they were stored. An episode that
crashes leaves nothing in the buffer and is skipped. A ledger that does not reconcile
(``LedgerIntegrityError``) ends the training: every number it gives may be wrong.

Demand comes from the TRAIN block without stratum X, in an order of its own for every
training seed. Frozen evaluation uses VAL-select scenarios and never changes the random
state of the training.
"""

import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import traci

from controller.DijkstraController import DijkstraPolicy
from controller.MAPPOController import MAPPOPolicy
from controller.MatchedControllers import MatchedMAPPOController
from core.candidate_metrics import time_to_cap
from core.central_observation import build_central_observation
from core.clean_reward import STALL_WAIT_S, CleanRewardConfig
from core.demand_manifest import STRATUM_X, build_stratum_map
from core.ledger_runner import LedgerRun, Scenario, run_scenario
from core.legacy_objective import LegacyObjective
from core.mappo import MAPPOTrainer
from core.provenance import derive_stream_seed
from core.route_authority import rules_for
from core.run_claim import matched_records
from core.trip_ledger import LedgerIntegrityError, Outcome, TripLedger
from tools.stats_protocol import (
    DEFAULT_QUOTAS, NYC_WEIGHTS, SEED_BLOCKS, SeedProtocolError, freeze_seeds, pattern2_classifier,
    refuse_test_seeds, require_scenarios, stratified_mean, train_roster, training_permutation,
)


@dataclass
class DecisionNode:
    """One route decision, as it was made."""

    vehicle_id: str
    time: float
    observation: np.ndarray
    central_observation: np.ndarray
    action: int
    candidate_count: int
    action_mask: np.ndarray
    log_prob: float
    value: float
    probs: Optional[np.ndarray] = None
    prior_logits: Optional[np.ndarray] = None
    decision_reward: float = 0.0  # Legacy objective only.


class RolloutController(MatchedMAPPOController):
    """The deployed controller, sampling from the trainer's policy and logging it."""

    def __init__(self, policy: MAPPOPolicy, trainer: MAPPOTrainer, horizon: int, track_stalls: bool = False,
                 objective: Optional[LegacyObjective] = None):
        interface = policy.run_config.interface
        super().__init__(policy, policy.live_eta_estimator,
                         rules_for(interface.first_meaningful_branch, interface.f3_cadence))
        self.trainer = trainer
        self.horizon = int(horizon)
        self.track_stalls = bool(track_stalls)
        self.objective = objective
        self.nodes: List[DecisionNode] = []
        self.stalled_at: Dict[str, List[float]] = defaultdict(list)
        self._arrived = 0
        self._due = 0
        self._central: Optional[Tuple[float, np.ndarray]] = None

    def begin_step(self, step):
        super().begin_step(step)
        if self.objective is not None:
            self.objective.begin_step(self.policy, step)

    def cleanup_vehicle_state(self, vehicle_id):
        if self.objective is not None:
            self.objective.arrived(vehicle_id, float(traci.simulation.getTime()))
        super().cleanup_vehicle_state(vehicle_id)
        self._arrived += 1  # StrSumo calls this once per controlled arrival.

    def make_decisions(self, vehicles, connection_info):
        self._due = sum(self.decision_due(vehicle) for vehicle in vehicles)
        decisions = super().make_decisions(vehicles, connection_info)
        if self.track_stalls:
            now = float(traci.simulation.getTime())
            for vid in traci.vehicle.getIDList():
                if vid in self.policy.vehicles and traci.vehicle.getWaitingTime(vid) > STALL_WAIT_S:
                    self.stalled_at[vid].append(now)
        return decisions

    def central_observation(self, step: float) -> np.ndarray:
        """State of the fleet at the start of this step's decisions."""
        if self._central is not None and self._central[0] == step:
            return self._central[1]
        policy = self.policy
        snapshots = []
        for vid in sorted(traci.vehicle.getIDList()):
            if vid in policy.vehicles:
                edge = traci.vehicle.getRoadID(vid)
                if edge in policy.connection_info.edge_index_dict:
                    snapshots.append((vid, policy._snapshot_vehicle(vid, edge, int(step))))
        snapshots = [(vid, snapshot) for vid, snapshot in snapshots if snapshot is not None]
        etas = [policy._estimate_eta(s.edge_id, policy.vehicles[vid].destination) for vid, s in snapshots]
        observation = build_central_observation(
            time_feature=time_to_cap(step, self.horizon),
            max_steps=self.horizon,
            total_controlled=len(policy.vehicles),
            arrived_count=self._arrived,
            speeds=[s.speed for _, s in snapshots],
            waits=[policy._vehicle_wait_time(vid) for vid, _ in snapshots],
            remaining_etas=[eta for eta in etas if np.isfinite(eta)],
            density_stats=(policy._density_mean, policy._density_std, policy._density_p95),
            vehicle_densities=[policy._edge_density(s.edge_id) for _, s in snapshots],
            open_decision_count=self._due,
        )
        self._central = (step, observation)
        return observation

    def act(self, decision, state, etas_s):
        count, central = len(decision.candidates), self.central_observation(decision.step)
        node = dict(vehicle_id=decision.vehicle.vehicle_id, time=decision.step, observation=state,
                    central_observation=central, candidate_count=count)

        def decision_reward(index):
            return 0.0 if self.objective is None else self.objective.decision_reward(decision.candidates, index)

        if count == 1:
            # Nothing to choose: a value-only node that keeps the vehicle's chain intact.
            mask = np.eye(1, self.trainer.action_size, dtype=np.float32)[0]
            self._logits = np.zeros(self.trainer.action_size, dtype=np.float32)
            self.nodes.append(DecisionNode(
                action=0, action_mask=mask, log_prob=0.0,
                value=self.trainer.evaluate_critic(state, central), decision_reward=decision_reward(0), **node))
            return 0
        selection = self.trainer.select_action(
            state, list(range(count)), central, deterministic=False, candidate_etas_s=etas_s)
        self._logits = selection.masked_logits
        self.nodes.append(DecisionNode(
            action=selection.action, action_mask=selection.action_mask, log_prob=selection.log_prob,
            value=selection.value, probs=selection.probs, prior_logits=selection.prior_logits,
            decision_reward=decision_reward(int(selection.action)), **node))
        return int(selection.action)


IntervalReward = Callable[[DecisionNode, float, Outcome, bool], float]


def record_transitions(
    trainer: MAPPOTrainer,
    nodes: Sequence[DecisionNode],
    ledger: TripLedger,
    reward: CleanRewardConfig,
    key_prefix: Tuple,
    stalled_at: Mapping[str, Sequence[float]] = {},
    interval_reward: Optional[IntervalReward] = None,
) -> Dict[str, Any]:
    """Turn the decisions of a reconciled episode into transitions.

    A vehicle's intervals are contiguous: each lasts until its next decision, the last
    one until the vehicle left the network or the horizon was reached. Only a trip the
    ledger calls ARRIVED_CLEAN is free of the failure liability.

    ``interval_reward(node, end, outcome, final)`` replaces the clean reward. All
    transitions are built before the first is stored, and storing them is undone if it
    fails, so the buffer holds the whole episode or none of it.
    """
    if not ledger.reconciled:
        raise RuntimeError("Reconcile the ledger first: outcomes are not known yet")
    by_vehicle: Dict[str, List[DecisionNode]] = defaultdict(list)
    for node in nodes:
        by_vehicle[node.vehicle_id].append(node)
    gamma = trainer.config.gamma
    total, discounted, intervals, genuine = 0.0, 0.0, [], 0
    rows: List[Dict[str, Any]] = []
    for vid, chain in by_vehicle.items():
        outcome, exit_time = ledger.outcome(vid), ledger.exit_time(vid)
        failed = outcome is not Outcome.ARRIVED_CLEAN
        teleported_at = ledger.first_teleport_time(vid)
        ended = reward.horizon if exit_time is None else min(exit_time, reward.horizon)
        for node, following in zip(chain, [*chain[1:], None]):
            final = following is None
            end = ended if final else following.time
            if interval_reward is None:
                value = reward.interval_reward(
                    node.time, end, failed=failed and final, stalled_at=stalled_at.get(vid, ()),
                    teleported_at=teleported_at)
            else:
                value = interval_reward(node, end, outcome, final)
            rows.append(dict(
                observation=node.observation,
                central_observation=node.central_observation,
                action=node.action,
                action_mask=node.action_mask,
                log_prob=node.log_prob,
                value=node.value,
                reward=value,
                next_observation=(node if final else following).observation,
                next_central_observation=(node if final else following).central_observation,
                done=final,  # H is terminal: the critic sees (H - t) / H.
                discount_steps=round(end - node.time),
                metadata={"vehicle_id": vid, "outcome": outcome.value},
                trajectory_key=(*key_prefix, vid, 0),
                actor_eligible=node.candidate_count > 1,
                old_probs=node.probs,
                prior_logits=node.prior_logits,
            ))
            total += value
            discounted += gamma ** round(node.time - chain[0].time) * value
            genuine += node.candidate_count > 1
            intervals.append(end - node.time)
    with trainer.atomic_recording():
        for row in rows:
            trainer.record_transition(**row)
    return {
        # The first adds up interval rewards, the second discounts each vehicle's to its first decision.
        "return_total": total, "discounted_return_total": discounted, "decisions": len(nodes), "genuine_decisions": genuine,
        "routed_vehicles": len(by_vehicle),
        "interval_p50": float(np.median(intervals)) if intervals else 0.0,
        "interval_p90": float(np.percentile(intervals, 90)) if intervals else 0.0,
    }


# nonbaseline_rate counts what the actor proposed. With F3 a proposal is only driven if it
# beats the current route by the switching gain; routes_installed counts those that were.
EPISODE_FIELDS = (
    "episode", "train_seed", "scenario_seed", "stratum", "manifest_sha256", "status", "return_total",
    "discounted_return_total", "decisions", "genuine_decisions", "routed_vehicles",
    "interval_p50", "interval_p90", "nonbaseline_rate", "routes_installed", "mean_cost", "p50_cost",
    "mean_cost_ts1", "mean_cost_ts2", "p90", "stalled_veh_s", "teleports", "unfinished", "clean_arrivals",
    "verified_arrivals", "bg_delay", "bg_mean_cost", "updated", "transitions_used", "genuine_buffered", "wall_seconds",
)
EVAL_METRICS = ("mean_cost", "p90", "stalled_veh_s", "teleports", "bg_delay", "unfinished", "clean_arrivals")


@contextmanager
def preserved_random_state():
    """Give Python, NumPy and torch their random state back at the end of the block."""
    python, legacy_numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(legacy_numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class CleanTrainingLoop:
    """Episodes, updates and frozen evaluation for one ``RLTrainingPipeline``.

    With ``pipeline.strict_protocol`` the demand must be pattern 2 and the frozen
    evaluation must use VAL-select seeds from all three primary strata. Its scores are
    then weighted by ``NYC_WEIGHTS``, the primary endpoint of Plan v3.

    ``run`` first claims every output and refuses to start if one exists. ``overwrite``
    deletes them instead, unless their run is still going; None takes the setting of the
    pipeline. The claim ends with ``run``, so a second one has to claim again.
    """

    def __init__(self, pipeline, overwrite: Optional[bool] = None):
        self.pipeline = pipeline
        self.overwrite = pipeline.overwrite if overwrite is None else bool(overwrite)
        self.trainer: MAPPOTrainer = pipeline.trainer
        self.config = pipeline.run_config
        self.net = pipeline.net
        self.net_path = os.path.join(pipeline.sumocfg_dir, pipeline.net_file)
        self.legacy_reward = pipeline.reward_mode == "legacy"
        self.reward = CleanRewardConfig(
            gamma=self.trainer.config.gamma, cost_per_second=pipeline.clean_cost_per_second,
            horizon=self.config.protocol.horizon, stall_extra=pipeline.stall_penalty_extra_rate)
        self.strata = build_stratum_map(self.net_path)
        records = matched_records(pipeline.model_output_path)
        self.episodes_csv, self.eval_csv = records["episodes"], records["eval"]
        self.provenance_path = records["provenance"]
        self.runs_dir = records["failed_runs"]  # Only runs that failed stay here.
        self._baseline_cache: Dict[int, Dict[str, Any]] = {}
        self._eval_started = False
        self.train_seed = int(pipeline.run_seed or 0)
        self.run_id = "run{}".format(self.train_seed)

        self.strict = bool(pipeline.strict_protocol)
        self.classify = pattern2_classifier(self.net_path) if pipeline.target_pattern == 2 else None
        if self.strict and self.classify is None:
            raise SeedProtocolError("The strict protocol needs target_pattern=2, whose scenarios have a stratum")
        roster = tuple(SEED_BLOCKS["TRAIN"].seeds) if self.classify is None else train_roster(self.classify)
        self.schedule = training_permutation(roster, self.train_seed)
        self.eval_seeds = self._eval_seeds()
        self.trainer.training_provenance = {
            **pipeline.run_identity(),
            "strict_protocol": self.strict, "scenario_block": "TRAIN", "scenarios": len(roster),
            "schedule_sha256": hashlib.sha256(json.dumps(self.schedule).encode()).hexdigest(),
            "frozen_eval_seeds": list(self.eval_seeds),
        }

    def _eval_seeds(self) -> Tuple[int, ...]:
        """The requested seeds after checking them, or the frozen VAL-select list."""
        seeds = tuple(self.pipeline.frozen_eval_seeds)
        if not seeds:
            if self.pipeline.eval_every <= 0:
                return ()
            if self.classify is None:
                raise SeedProtocolError("frozen_eval_seeds is required unless target_pattern=2")
            seeds = tuple(freeze_seeds(
                self.classify, {"VAL-select": DEFAULT_QUOTAS["VAL-select"]}).seeds("VAL-select"))
        refuse_test_seeds(seeds, "Checkpoint selection")
        if self.strict:
            require_scenarios(seeds, "VAL-select", self.classify, all_strata=True)
        return seeds

    # -- one scenario --------------------------------------------------------
    def _check_manifest(self, seed: int):
        """Refuse a scenario of stratum X or one that is not what the roster promised."""
        def check(manifest):
            if self.classify is None:
                return
            stratum, expected = manifest.scenario_stratum, self.classify(seed).stratum
            if stratum != expected:
                raise SeedProtocolError("Seed {} generated stratum {}, expected {}".format(seed, stratum, expected))
            if stratum == STRATUM_X:
                raise SeedProtocolError("Seed {} is in stratum X".format(seed))
        return check

    def _log_provenance(self, **entry) -> None:
        with open(self.provenance_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def _simulate(self, seed: int, build_controller, spawn_interval: float, purpose: str = "train",
                  episode: Optional[int] = None) -> LedgerRun:
        """Run one scenario. Its files are deleted if it succeeds and kept if it fails."""
        pipeline = self.pipeline
        scenario = Scenario(
            pipeline.sumocfg_path, self.net_path, pipeline.num_target_vehicles, pipeline.num_random_vehicles,
            pipeline.target_pattern, spawn_interval)
        os.makedirs(self.runs_dir, exist_ok=True)
        run_dir = tempfile.mkdtemp(prefix="{}_{}_".format(purpose, seed), dir=self.runs_dir)
        entry = {
            **self.pipeline.run_identity(), "purpose": purpose, "episode": episode, "scenario_seed": int(seed),
            "interface_hash": self.config.interface_hash(), "protocol_hash": self.config.protocol_hash()}
        try:
            run = run_scenario(scenario, seed, run_dir, pipeline.connection_info, build_controller,
                               self.config.protocol, stratum_map=self.strata,
                               check_manifest=self._check_manifest(int(seed)))
        except BaseException as error:
            self._log_provenance(**entry, status="failed: {}: {}".format(type(error).__name__, error),
                                 run_dir=run_dir)
            print("Run failed, its files are kept in {}".format(run_dir))
            raise
        manifest = run.ledger.manifest
        self._log_provenance(**entry, status="ok", stratum=manifest.scenario_stratum,
                             manifest_sha256=manifest.manifest_hash())
        shutil.rmtree(run_dir)
        return run

    def _policy(self, vehicles, deterministic: bool, rng: Optional[np.random.Generator] = None) -> MAPPOPolicy:
        return MAPPOPolicy(vehicles, self.pipeline.connection_info, None, deterministic=deterministic,
                           trainer=self.trainer, net=self.net, rng=rng)

    def scenario_seed(self, episode: int) -> int:
        """TRAIN scenario of an episode. The order depends only on the training seed."""
        return self.schedule[episode % len(self.schedule)]

    def rollout(self, episode: int) -> Dict[str, Any]:
        """Simulate one training episode and buffer its transitions."""
        objective = LegacyObjective(self.pipeline) if self.legacy_reward else None
        run = self._simulate(
            self.scenario_seed(episode),
            lambda vehicles: RolloutController(
                self._policy(vehicles, deterministic=False), self.trainer, self.reward.horizon,
                track_stalls=self.reward.stall_extra > 0 and not self.legacy_reward, objective=objective),
            self.pipeline.spawn_interval, "train", episode)
        controller, manifest = run.controller, run.ledger.manifest
        # Everything that can fail comes before the transitions are stored.
        result = {
            **run.summary(), "stratum": manifest.scenario_stratum, "manifest_sha256": manifest.manifest_hash(),
            "nonbaseline_rate": controller.policy.get_runtime_metrics()["route_choice_nonzero_rate"],
            "routes_installed": controller.metrics["route_changes_installed"]}
        result.update(record_transitions(
            self.trainer, controller.nodes, run.ledger, self.reward,
            (self.run_id, self.trainer.update_steps, episode), controller.stalled_at,
            None if objective is None else objective.interval_reward))
        return result

    # -- training ------------------------------------------------------------
    def claim_output_paths(self) -> None:
        """Reserve the outputs of this run and start its provenance log."""
        self.pipeline.claim_output_paths(self.overwrite)  # If this raises, the log is not touched.
        self._eval_started = False
        with open(self.provenance_path, "w", encoding="utf-8"):
            pass  # The log is appended to: drop the entries of an overwritten run.

    def run(self) -> None:
        with self.pipeline._exclusive_run():
            self._run()

    def _run(self) -> None:
        """The training itself. The caller holds ``pipeline._exclusive_run()``."""
        pipeline, trainer = self.pipeline, self.trainer
        self.claim_output_paths()
        fields = [*EPISODE_FIELDS, *(f for f in trainer.episode_metric_fields() if f not in EPISODE_FIELDS)]
        with open(self.episodes_csv, "w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()

        def write_row(row):
            with open(self.episodes_csv, "a", newline="") as handle:
                csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore").writerow(row)

        for episode in range(pipeline.episodes):
            trainer.reset_episode_tracking()
            started, counters = time.perf_counter(), trainer.capture_episode_metric_snapshot()
            row = {"episode": episode, "train_seed": self.train_seed, "scenario_seed": self.scenario_seed(episode)}
            try:
                row.update(self.rollout(episode), status="ok")
                pipeline.episodes_since_update += 1
            except (LedgerIntegrityError, SeedProtocolError) as error:
                # The accounting or the demand is wrong, not this episode. Stop (rule S2).
                write_row(dict(row, status="fatal: {}: {}".format(type(error).__name__, error)))
                raise
            except Exception as error:  # Nothing was buffered; the next episode is independent.
                row["status"] = "discarded: {}: {}".format(type(error).__name__, error)
                pipeline.discarded_episodes += 1
                print("[EP {:03d}] discarded: {}".format(episode, error))
                if pipeline.discarded_episodes > pipeline.max_discarded_episodes:
                    raise RuntimeError("Too many discarded episodes, last: {}".format(error)) from error
            trainer.set_entropy_progress(episode / max(pipeline.episodes - 1, 1))
            used = pipeline.maybe_update_policy(final=episode == pipeline.episodes - 1)
            row.update(
                trainer.episode_metric_row(counters), updated=int(used > 0), transitions_used=used,
                genuine_buffered=trainer.genuine_decisions_buffered,
                wall_seconds=round(time.perf_counter() - started, 2))
            write_row(row)
            if row["status"] == "ok":
                print("[EP {:03d}] cost={:.1f} unfinished={:.1%} teleports={} decisions={} (genuine {}) "
                      "non-baseline={:.1%} update={} kl={} {:.1f}s".format(
                          episode, row["mean_cost"], row["unfinished"], row["teleports"], row["decisions"],
                          row["genuine_decisions"], row["nonbaseline_rate"], used, trainer.last_approx_kl,
                          row["wall_seconds"]))
            if pipeline.eval_every > 0 and (
                    (episode + 1) % pipeline.eval_every == 0 or episode == pipeline.episodes - 1):
                self.frozen_eval(episode)
        trainer.save_checkpoint(pipeline.model_output_path)

    # -- evaluation ----------------------------------------------------------
    def _baseline(self, seed: int) -> Dict[str, Any]:
        """A0t: fastest free-flow route on the same executor."""
        if seed not in self._baseline_cache:
            info = self.pipeline.connection_info
            self._baseline_cache[seed] = self._simulate(
                seed, lambda vehicles: DijkstraPolicy(info, "freeflow_time", explicit_route=True, net=self.net),
                self.pipeline.eval_spawn_interval, "baseline").summary()
        return self._baseline_cache[seed]

    def _evaluate(self, seed: int, episode: int, rng: Optional[np.random.Generator] = None) -> Dict[str, Any]:
        """Greedy without ``rng``, else sampled with it."""
        run = self._simulate(seed, lambda vehicles: self._policy(vehicles, rng is None, rng),
                             self.pipeline.eval_spawn_interval, "frozen_eval", episode)
        controller = run.controller
        return dict(run.summary(), nonbaseline_rate=controller.get_runtime_metrics()["route_choice_nonzero_rate"],
                    routes_installed=controller._executor.metrics["route_changes_installed"])

    def _summarize(self, rows: Sequence[Mapping[str, Any]], name: str) -> Optional[float]:
        """Mean over the scenarios, weighted by stratum where the strata are known."""
        pairs = [(row["stratum"], row[name]) for row in rows if row[name] is not None]
        if not pairs:
            return None
        if all(stratum in NYC_WEIGHTS for stratum, _ in pairs):
            return stratified_mean(pairs, renormalize_missing=not self.strict)
        return float(np.mean([value for _, value in pairs]))

    def frozen_eval(self, episode: int) -> Dict[str, Any]:
        """Score the current policy on the held-out seeds and keep the best checkpoint.

        Training continues exactly as if this evaluation had not happened.
        """
        with preserved_random_state():
            return self._frozen_eval(episode)

    def _frozen_eval(self, episode: int) -> Dict[str, Any]:
        pipeline = self.pipeline
        rows = []
        for seed in self.eval_seeds:
            def sampling_rng(name):  # The same numbers for every checkpoint.
                return np.random.default_rng(derive_stream_seed(seed, "frozen-eval:{}".format(name)))

            scored = self._evaluate(
                seed, episode, None if pipeline.eval_deterministic else sampling_rng("deployment"))
            baseline = self._baseline(seed)
            row = {"seed": seed, "stratum": None if self.classify is None else self.classify(seed).stratum,
                   "nonbaseline_rate": scored["nonbaseline_rate"], "routes_installed": scored["routes_installed"]}
            for name in EVAL_METRICS:
                row[name], row["baseline_" + name] = scored[name], baseline[name]
            sampled = [self._evaluate(seed, episode, sampling_rng(sample))["mean_cost"]
                       for sample in range(pipeline.eval_stochastic_samples)]
            row["sampled_mean_cost"] = float(np.mean(sampled)) if sampled else None
            rows.append(row)
        summary: Dict[str, Any] = {"episode": episode, "train_seed": self.train_seed, "seeds": len(rows)}
        summary.update((name, self._summarize(rows, name)) for name in rows[0] if name not in ("seed", "stratum"))
        improved, key = pipeline._save_best_frozen_checkpoint(episode, summary, rows)
        summary.update(best_checkpoint_updated=int(improved), score_key=json.dumps(list(key)))
        with open(self.eval_csv, "a" if self._eval_started else "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary))
            if not self._eval_started:
                writer.writeheader()
                self._eval_started = True
            writer.writerow(summary)
        print("[EP {:03d} FROZEN_EVAL] cost={:.1f} (A0t {:.1f}) guardrails failed={} non-baseline={:.1%} "
              "best={}".format(episode, summary["mean_cost"], summary["baseline_mean_cost"], key[0],
                               summary["nonbaseline_rate"], "yes" if improved else "no"))
        return summary
