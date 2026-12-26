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

The pilot of stage S4 (``pipeline.p3_pilot``) trains on Pattern 3 scenarios of its own seed pool,
with exactly one update per episode, and stops at the first episode where anything fails. A mixture
(``pipeline.mixture``) does the same with one regime per episode in a fixed cycle. Its frozen evaluation
covers all four regimes, and it ends with ``completion.json``.

Demand comes from the TRAIN block without stratum X, in an order of its own for every
training seed. Frozen evaluation uses VAL-select scenarios and never changes the random
state of the training.
"""

import csv
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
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
from core.provenance import derive_stream_seed, sha256_file
from core.route_authority import rules_for
from core.run_claim import matched_records
from core.training_mixture import (
    MULTI, S4_CONTROL_RUNS, Mixture, MixtureIntegrityError, PresetError, Regime, completion_path, completion_record,
    control_settings, load_s4_refs, recipe_hash, require_s4_output, selection_score, validate_control_pipeline,
    validate_mixture_pipeline, validate_pilot_pipeline, write_completion,
)
from core.trip_ledger import LedgerIntegrityError, Outcome, TripLedger
from tools.stats_protocol import (
    DEFAULT_QUOTAS, NYC_WEIGHTS, SEED_BLOCKS, SeedProtocolError, freeze_seeds, pattern2_classifier,
    pattern3_permutation, refuse_s4_seeds, refuse_test_seeds, require_pool, require_scenarios, stratified_mean,
    train_roster, training_permutation,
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
# Additional columns of an S4 run. critic_only_update: all actor steps were undone.
REGIME_FIELDS = (
    "regime", "pattern", "controlled", "background", "spawn_interval", "background_routed_share", "buffer_before",
    "buffer_after", "dropped_transitions", "critic_only_update",
)
# Additional columns of a mixture. The returns are discounted sums of a vehicle's rewards from each
# decision on, explained_variance_pre is that of the critic's stored values before the update, and
# return_cost_corr compares a vehicle's return at its first decision with its cost in the ledger.
MIXTURE_FIELDS = (
    "regime_index", "minibatch_size_used", "decision_reward_sum", "step_reward_sum", "return_mean", "return_std",
    "explained_variance_pre", "return_cost_corr", "popart_mean", "popart_std", "popart_count", "popart_reset",
)
EVAL_METRICS = ("mean_cost", "p90", "stalled_veh_s", "teleports", "bg_delay", "unfinished", "clean_arrivals")
_REGIME_EVAL_FIELDS = ("nonbaseline_rate", "routes_installed", *(
    prefix + name for name in EVAL_METRICS for prefix in ("", "baseline_")))
# Frozen evaluation of a mixture: P2 has the columns of any other training, the others a prefix.
MIXTURE_EVAL_FIELDS = (
    "episode", "train_seed", "seeds", *_REGIME_EVAL_FIELDS, "sampled_mean_cost",
    *("{}_{}".format(regime, name) for regime in ("H1", "H2", "H0") for name in ("seeds", *_REGIME_EVAL_FIELDS)),
    "score", "q_P2", "q_H1", "q_H2", "q_H0", "gross_regimes", "recipe_hash", "best_checkpoint_updated", "score_key",
)
A3_TOLERANCE_S = 1e-6  # Between A3 in the loop and in s4_refs.json.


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

    mixture: Optional[Mixture] = None  # Only an S4 mixture has one.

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
        self._baseline_cache: Dict[Any, Dict[str, Any]] = {}  # By seed, or by regime and seed.
        self._eval_started = False
        self.train_seed = int(pipeline.run_seed or 0)
        self.run_id = "run{}".format(self.train_seed)
        self.regime: Optional[Regime] = None  # Only an S4 pilot has one.
        self._executed_seeds: Dict[str, List[int]] = defaultdict(list)  # Of an S4 run, by regime.
        if pipeline.p3_pilot is not None:
            self._init_pilot()
            return
        if pipeline.mixture is not None:
            self._init_mixture()
            return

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
        if pipeline.run_name in S4_CONTROL_RUNS:  # For the gate, which has no completion.json of a control.
            validate_control_pipeline(pipeline)
            self.trainer.training_provenance["control_settings"] = control_settings(pipeline)

    def _init_pilot(self) -> None:
        """Pattern 3 has no strata, so its own pool replaces the rules for Pattern 2 seeds."""
        pipeline = self.pipeline
        if self.overwrite:
            raise PresetError("An S4 run never overwrites another one")
        self.regime = validate_pilot_pipeline(pipeline)
        self.strict, self.classify, self.eval_seeds = True, None, ()
        self.schedule = pattern3_permutation(self.regime.train_pool, self.train_seed)
        self._require_pilot_schedule()
        self.trainer.training_provenance = {
            **pipeline.run_identity(),
            "strict_protocol": True, "scenario_block": self.regime.train_pool, "scenarios": len(self.schedule),
            "schedule_sha256": hashlib.sha256(json.dumps(self.schedule).encode()).hexdigest(),
            "frozen_eval_seeds": [], "p3_pilot": pipeline.p3_pilot, "s4_smoke": pipeline.s4_smoke,
            # False for every pilot: at most the pilot gate may evaluate it, and a smoke run not even that.
            "promotable": False, "episodes": pipeline.episodes, "regime": self._regime_columns(self.regime),
            "recipe_hash": recipe_hash(pipeline, self.regime),
        }

    def _require_pilot_schedule(self) -> None:
        pool = self.regime.train_pool
        require_pool(self.schedule[:self.pipeline.episodes], pool)
        if self.schedule != pattern3_permutation(pool, self.train_seed) or len(self.schedule) < self.pipeline.episodes:
            raise SeedProtocolError("The schedule is not that of {} for training seed {}".format(pool, self.train_seed))

    def _init_mixture(self) -> None:
        pipeline = self.pipeline
        if self.overwrite:
            raise PresetError("An S4 run never overwrites another one")
        self.mixture = mixture = validate_mixture_pipeline(pipeline)
        self.strict, self.classify = True, pattern2_classifier(self.net_path)
        # The order of any Pattern 2 training: P2 episode j is episode j of P2_300.
        self._p2_order = training_permutation(train_roster(self.classify), self.train_seed)
        self.schedules = {regime.name: self._planned_schedule(regime) for regime in mixture.regimes}
        self._require_mixture_plan()
        self.eval_seeds = self._eval_seeds()
        if self.eval_seeds != tuple(pipeline.s4_refs["p2_seeds"]):
            raise PresetError("The references of {} are for other VAL-select scenarios".format(pipeline.s4_refs["path"]))
        for regime in mixture.regimes:
            if regime.pattern == 3:
                require_pool(regime.select_seeds, "P3-SELECT-" + regime.name)
        self.trainer.training_provenance = {
            **pipeline.run_identity(),
            "strict_protocol": True, "mixture": mixture.name, "s4_smoke": pipeline.s4_smoke,
            "promotable": not pipeline.s4_smoke, "episodes": pipeline.episodes,
            "scenario_blocks": {r.name: r.train_pool or "TRAIN" for r in mixture.regimes},
            "schedule_sha256": {name: hashlib.sha256(json.dumps(order).encode()).hexdigest()
                                for name, order in self.schedules.items()},
            "frozen_eval_seeds": list(self.eval_seeds),
            "recipe_hash": recipe_hash(pipeline, mixture), "s4_refs_sha256": pipeline.s4_refs["sha256"],
        }

    def _planned_schedule(self, regime: Regime) -> Tuple[int, ...]:
        if regime.train_pool is None:
            return tuple(self._p2_order)
        return pattern3_permutation(regime.train_pool, self.train_seed)

    def _require_mixture_plan(self) -> None:
        for regime in self.mixture.regimes:
            count, order = self.mixture.episode_counts()[regime.name], self.schedules[regime.name]
            if order != self._planned_schedule(regime) or len(order) < count:
                raise SeedProtocolError("The schedule of {} is not that of training seed {}".format(
                    regime.name, self.train_seed))
            self._require_training_seeds(order[:count], regime)

    def _require_training_seeds(self, seeds: Sequence[int], regime: Regime) -> Tuple[int, ...]:
        """The seeds, if this regime may train on them."""
        if regime.train_pool is not None:
            return require_pool(seeds, regime.train_pool)
        refuse_test_seeds(seeds, "Training")
        require_scenarios(seeds, "TRAIN", self.classify)
        return tuple(int(seed) for seed in seeds)

    @staticmethod
    def _regime_columns(regime: Regime) -> Dict[str, Any]:
        return {"regime": regime.name, "pattern": regime.pattern, "controlled": regime.controlled,
                "background": regime.background, "spawn_interval": regime.spawn_interval}

    def _require_output(self, *paths) -> None:
        """Before every write: an S4 run stays inside runs_part_b/."""
        if self.regime is not None or self.mixture is not None or getattr(self.pipeline, "is_s4_run", False):
            require_s4_output(*paths)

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
        refuse_s4_seeds(seeds, "Checkpoint selection")  # Also without the strict protocol.
        if self.strict:
            require_scenarios(seeds, "VAL-select", self.classify, all_strata=True)
        return seeds

    # -- one scenario --------------------------------------------------------
    def _check_manifest(self, seed: int, regime: Optional[Regime] = None):
        """Refuse a scenario of stratum X or one that is not what the roster promised.

        With a ``regime``: the requested load must be exact, and with Pattern 3 it must have several
        destinations. Background trips without a route, about 3%, are normal and only logged.
        """
        def check_regime(manifest):
            found = len(manifest.controlled), len(manifest.background)
            if found != (regime.controlled, regime.background):
                raise SeedProtocolError(
                    "Seed {} requested {} controlled and {} background trips, {} has {} and {}".format(
                        seed, *found, regime.name, regime.controlled, regime.background))
            if not all(trip.routed for trip in manifest.controlled):
                raise SeedProtocolError("Seed {} has controlled trips without a route".format(seed))
            if regime.pattern == 3 and len({trip.destination_edge for trip in manifest.controlled}) < 2:
                raise SeedProtocolError("Seed {} has a single destination, which is not pattern 3".format(seed))

        if regime is not None and regime.pattern == 3:
            return check_regime

        def check(manifest):
            if regime is not None:
                check_regime(manifest)
            if self.classify is None:
                return
            stratum, expected = manifest.scenario_stratum, self.classify(seed).stratum
            if stratum != expected:
                raise SeedProtocolError("Seed {} generated stratum {}, expected {}".format(seed, stratum, expected))
            if stratum == STRATUM_X:
                raise SeedProtocolError("Seed {} is in stratum X".format(seed))
        return check

    def _log_provenance(self, **entry) -> None:
        self._require_output(self.provenance_path)
        with open(self.provenance_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def _simulate(self, seed: int, build_controller, spawn_interval: float, purpose: str = "train",
                  episode: Optional[int] = None, regime: Optional[Regime] = None) -> LedgerRun:
        """Run one scenario. Its files are deleted if it succeeds and kept if it fails.

        ``regime`` gives the load instead of the pipeline.
        """
        pipeline = self.pipeline
        load = pipeline.num_target_vehicles, pipeline.num_random_vehicles, pipeline.target_pattern
        if regime is not None:
            load = regime.controlled, regime.background, regime.pattern
        scenario = Scenario(pipeline.sumocfg_path, self.net_path, *load, spawn_interval)
        self._require_output(self.runs_dir)
        os.makedirs(self.runs_dir, exist_ok=True)
        self._require_output(self.runs_dir)
        run_dir = tempfile.mkdtemp(prefix="{}_{}_".format(purpose, seed), dir=self.runs_dir)
        entry = {
            **self.pipeline.run_identity(), "purpose": purpose, "episode": episode, "scenario_seed": int(seed),
            "interface_hash": self.config.interface_hash(), "protocol_hash": self.config.protocol_hash()}
        if regime is not None:
            entry.update(self._regime_columns(regime))
        try:
            run = run_scenario(scenario, seed, run_dir, pipeline.connection_info, build_controller,
                               self.config.protocol, stratum_map=self.strata,
                               check_manifest=self._check_manifest(int(seed), regime))
        except BaseException as error:
            self._log_provenance(**entry, status="failed: {}: {}".format(type(error).__name__, error),
                                 run_dir=run_dir)
            print("Run failed, its files are kept in {}".format(run_dir))
            raise
        manifest = run.ledger.manifest
        if regime is not None:
            entry["background_routed_share"] = self._routed_share(manifest)
        self._log_provenance(**entry, status="ok", stratum=manifest.scenario_stratum,
                             manifest_sha256=manifest.manifest_hash())
        self._require_output(run_dir)
        shutil.rmtree(run_dir)
        return run

    @staticmethod
    def _routed_share(manifest) -> float:
        return float(np.mean([trip.routed for trip in manifest.background])) if manifest.background else 1.0

    def _policy(self, vehicles, deterministic: bool, rng: Optional[np.random.Generator] = None) -> MAPPOPolicy:
        return MAPPOPolicy(vehicles, self.pipeline.connection_info, None, deterministic=deterministic,
                           trainer=self.trainer, net=self.net, rng=rng)

    def scenario_seed(self, episode: int) -> int:
        """TRAIN scenario of an episode. The order depends only on the training seed.

        An S4 run gets one of its own pool, and none twice.
        """
        regime = self._episode_regime(episode)
        if regime is not None:
            if not 0 <= episode < self.pipeline.episodes:
                raise SeedProtocolError("Episode {} is not part of this run".format(episode))
            if self.mixture is None:
                order, index = self.schedule, episode
            else:
                order, index = self.schedules[regime.name], self.mixture.slot(episode)[1]
            return self._require_training_seeds([order[index]], regime)[0]
        return self.schedule[episode % len(self.schedule)]

    def _episode_regime(self, episode: int) -> Optional[Regime]:
        """The regime of an S4 episode, None for any other training."""
        if self.mixture is None:
            return self.regime
        if not 0 <= episode < self.mixture.episodes:
            raise SeedProtocolError("Episode {} is not part of this run".format(episode))
        return self.mixture.slot(episode)[0]

    def _record_executed_seed(self, seed: int, regime: Regime) -> None:
        """Just before an S4 episode simulates ``seed``: it must be new and the one that was planned.

        This looks at what runs and not at the schedule, which may have changed since it was checked.
        """
        executed = self._executed_seeds[regime.name]
        if seed in executed:
            raise MixtureIntegrityError("training seed {} of {} is repeated: it was episode {} of this regime".format(
                seed, regime.name, executed.index(seed)))
        planned = self._planned_schedule(regime)[len(executed)]
        if seed != planned:
            raise MixtureIntegrityError("training seed {} of {} is not {}, the planned one".format(
                seed, regime.name, planned))
        executed.append(seed)

    def rollout(self, episode: int, regime: Optional[Regime] = None,
                scenario_seed: Optional[int] = None) -> Dict[str, Any]:
        """Simulate one training episode and buffer its transitions.

        An S4 episode is checked here, so no caller can get around it: its regime and its seed must be
        the planned ones, and no seed runs twice, also not after a failure.
        """
        if scenario_seed is not None:
            refuse_test_seeds([scenario_seed], "Training")
        planned_regime = self._episode_regime(episode)
        if regime is not None and regime != planned_regime:
            raise MixtureIntegrityError("regime {} is not the planned one of episode {}".format(regime.name, episode))
        regime = planned_regime
        if regime is not None:
            planned = self.scenario_seed(episode)
            scenario_seed, = self._require_training_seeds(
                [planned if scenario_seed is None else scenario_seed], regime)
            if scenario_seed != planned:
                raise MixtureIntegrityError("training seed {} of {} is not {}, the planned one of episode {}".format(
                    scenario_seed, regime.name, planned, episode))
            self._record_executed_seed(scenario_seed, regime)
        objective = LegacyObjective(self.pipeline) if self.legacy_reward else None
        run = self._simulate(
            self.scenario_seed(episode) if scenario_seed is None else scenario_seed,
            lambda vehicles: RolloutController(
                self._policy(vehicles, deterministic=False), self.trainer, self.reward.horizon,
                track_stalls=self.reward.stall_extra > 0 and not self.legacy_reward, objective=objective),
            self.pipeline.spawn_interval if regime is None else regime.spawn_interval, "train", episode, regime)
        controller, manifest = run.controller, run.ledger.manifest
        # Everything that can fail comes before the transitions are stored.
        result = {
            **run.summary(), "stratum": manifest.scenario_stratum, "manifest_sha256": manifest.manifest_hash(),
            "nonbaseline_rate": controller.policy.get_runtime_metrics()["route_choice_nonzero_rate"],
            "routes_installed": controller.metrics["route_changes_installed"]}
        if regime is not None:
            result.update(self._regime_columns(regime), background_routed_share=self._routed_share(manifest))
            if regime.pattern == 3:
                result["stratum"] = MULTI
        step_rewards: List[float] = []

        def noted_reward(node, end, outcome, final):
            """The same reward, with its step part noted."""
            times, rewards = objective._steps[node.vehicle_id]
            step_rewards.append(sum(rewards[bisect_right(times, node.time):bisect_right(times, end)]))
            return objective.interval_reward(node, end, outcome, final)

        interval_reward = None if objective is None else objective.interval_reward
        if self.mixture is not None:
            interval_reward = noted_reward
        result.update(record_transitions(
            self.trainer, controller.nodes, run.ledger, self.reward,
            (self.run_id, self.trainer.update_steps, episode), controller.stalled_at, interval_reward))
        if self.mixture is not None:
            result.update(self._return_diagnostics(run.ledger), step_reward_sum=float(sum(step_rewards)),
                          decision_reward_sum=float(sum(node.decision_reward for node in controller.nodes)))
        return result

    def _return_diagnostics(self, ledger: TripLedger) -> Dict[str, Optional[float]]:
        """Of the buffer, which holds exactly this episode. None where a number is not defined."""
        gamma, following = self.trainer.config.gamma, {}
        returns, values, first = [], [], {}
        for transition in reversed(self.trainer.buffer):
            key = transition.trajectory_key
            later = 0.0 if transition.done else following[key]
            following[key] = total = transition.reward + gamma ** transition.discount_steps * later
            returns.append(total)
            values.append(transition.value)
            if transition.metadata.get("vehicle_id") is not None:
                first[transition.metadata["vehicle_id"]] = total  # The last one kept is the first decision.
        if not returns:
            return {}
        returns, spread = np.asarray(returns), float(np.var(returns))
        found = {"return_mean": float(np.mean(returns)), "return_std": math.sqrt(spread)}
        if spread > 0:
            found["explained_variance_pre"] = 1.0 - float(np.var(returns - np.asarray(values))) / spread
        pairs = np.asarray([(total, ledger.cost(vid).primary) for vid, total in first.items()])
        if len(pairs) > 1 and (pairs.std(axis=0) > 0).all():
            found["return_cost_corr"] = float(np.corrcoef(pairs.T)[0, 1])
        return found

    # -- training ------------------------------------------------------------
    def claim_output_paths(self) -> None:
        """Reserve the outputs of this run and start its provenance log."""
        self._require_output(self.episodes_csv, self.eval_csv, self.provenance_path, self.runs_dir)
        self.pipeline.claim_output_paths(self.overwrite)  # If this raises, the log is not touched.
        self._eval_started = False
        self._require_output(self.provenance_path)
        with open(self.provenance_path, "w", encoding="utf-8"):
            pass  # The log is appended to: drop the entries of an overwritten run.

    def run(self) -> None:
        with self.pipeline._exclusive_run():
            self._run()

    def _run(self) -> None:
        """The training itself. The caller holds ``pipeline._exclusive_run()``."""
        if self.regime is not None or self.mixture is not None:
            self._run_s4()
            return
        pipeline, trainer = self.pipeline, self.trainer
        if pipeline.run_name in S4_CONTROL_RUNS:  # Settings may have changed since the loop was made.
            validate_control_pipeline(pipeline)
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
        self._require_output(pipeline.model_output_path)
        trainer.save_checkpoint(pipeline.model_output_path)

    def _require_unchanged_mixture(self) -> None:
        """Settings, references and schedules may have changed since the loop was made."""
        pipeline, training = self.pipeline, self.trainer.training_provenance
        validate_mixture_pipeline(pipeline)
        if load_s4_refs(pipeline.s4_refs["path"], self.mixture) != pipeline.s4_refs:
            raise PresetError("{} has changed".format(pipeline.s4_refs["path"]))
        if recipe_hash(pipeline, self.mixture) != training["recipe_hash"]:
            raise PresetError("The recipe has changed since the loop was made")
        self._require_mixture_plan()

    @contextmanager
    def _regime_minibatch(self, regime: Regime):
        """Larger minibatches for one update, so that no epoch has more than the regime allows.

        Gives the size in use. The config of the trainer is put back at the end, also after an error.
        """
        trainer, saved = self.trainer, self.trainer.config
        size = saved.minibatch_size
        if regime.max_minibatches is not None:
            size = max(size, math.ceil(len(trainer.buffer) / regime.max_minibatches))
            trainer.config = replace(saved, minibatch_size=size)
        try:
            yield size
        finally:
            trainer.config = saved

    def _run_s4(self) -> None:
        """Training of an S4 pilot or mixture: every episode gives exactly one update, or the training stops.

        The CSV row of a failed episode is written before the ``MixtureIntegrityError``. The
        checkpoint is written only if every episode succeeded. A mixture is evaluated on the way and
        ends with ``completion.json``.
        """
        pipeline, trainer, mixture = self.pipeline, self.trainer, self.mixture
        if mixture is None:
            what = "pilot " + self.regime.name
            validate_pilot_pipeline(pipeline)  # Settings may have changed since the loop was made.
            self._require_pilot_schedule()
        else:
            what = "mixture " + mixture.name
            self._require_unchanged_mixture()
            completion = completion_path(pipeline.best_model_output_path)
            self._require_output(completion)
            if os.path.lexists(completion):
                raise PresetError("{} exists: this training was already completed".format(completion))
        regime_counts, update_counts, actor_steps = defaultdict(int), defaultdict(int), defaultdict(int)
        if trainer.update_steps or trainer.buffer:
            raise MixtureIntegrityError("An S4 run starts with an untrained policy and an empty buffer")
        self.claim_output_paths()
        fields = [*EPISODE_FIELDS, *REGIME_FIELDS, *(() if mixture is None else MIXTURE_FIELDS),
                  *(f for f in trainer.episode_metric_fields() if f not in EPISODE_FIELDS)]
        self._require_output(self.episodes_csv)
        with open(self.episodes_csv, "w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()

        for episode in range(pipeline.episodes):
            trainer.reset_episode_tracking()
            started, counters = time.perf_counter(), trainer.capture_episode_metric_snapshot()
            row: Dict[str, Any] = {"episode": episode, "train_seed": self.train_seed,
                                   "buffer_before": len(trainer.buffer), "updated": 0, "transitions_used": 0}
            error: Optional[Exception] = None
            try:
                self._s4_episode(episode, row, counters)
                row["status"] = "ok"
            except Exception as caught:
                error, row["status"] = caught, "fatal: {}: {}".format(type(caught).__name__, caught)
                if trainer.buffer:
                    pipeline.dropped_transitions += trainer.discard_buffer()
            row.update(
                trainer.episode_metric_row(counters), genuine_buffered=trainer.genuine_decisions_buffered,
                buffer_after=len(trainer.buffer), dropped_transitions=pipeline.dropped_transitions,
                critic_only_update=int(row["updated"] and not trainer.last_actor_steps_accepted),
                wall_seconds=round(time.perf_counter() - started, 2))
            self._require_output(self.episodes_csv)
            with open(self.episodes_csv, "a", newline="") as handle:
                csv.DictWriter(handle, fieldnames=fields).writerow(row)  # Refuses a field without a column.
            if error is not None:
                raise MixtureIntegrityError("S4 {} stopped in episode {}: {}".format(
                    what, episode, row["status"])) from error
            print("[EP {:03d} {}] cost={:.1f} unfinished={:.1%} teleports={} decisions={} (genuine {}) "
                  "non-baseline={:.1%} update={} kl={} {:.1f}s".format(
                      episode, row["regime"], row["mean_cost"], row["unfinished"], row["teleports"], row["decisions"],
                      row["genuine_decisions"], row["nonbaseline_rate"], row["transitions_used"],
                      trainer.last_approx_kl, row["wall_seconds"]))
            regime_counts[row["regime"]] += 1
            update_counts[row["regime"]] += trainer.update_steps - counters["update_steps"]
            actor_steps[row["regime"]] += trainer.last_actor_steps_accepted
            if mixture is not None and (episode + 1) % mixture.eval_every == 0:
                self.frozen_eval(episode)
        self._require_output(pipeline.model_output_path)
        trainer.save_checkpoint(pipeline.model_output_path)
        if mixture is not None:
            self._require_unchanged_mixture()
            write_completion(completion, completion_record(
                mixture, pipeline.s4_smoke, self.train_seed, pipeline.run_name,
                trainer.training_provenance["recipe_hash"], sha256_file(pipeline.best_model_output_path),
                regime_counts, update_counts, pipeline.dropped_transitions, actor_steps))

    def _s4_episode(self, episode: int, row: Dict[str, Any], counters: Mapping[str, int]) -> None:
        """One rollout and its update. Fills ``row`` as far as it gets and raises if anything is wrong."""
        pipeline, trainer, config = self.pipeline, self.trainer, self.trainer.config
        regime = self._episode_regime(episode)
        row.update(self._regime_columns(regime))
        if self.mixture is not None:
            row["regime_index"] = self.mixture.slot(episode)[1]
        row["scenario_seed"] = seed = self.scenario_seed(episode)
        if trainer.buffer:
            raise MixtureIntegrityError(
                "the buffer holds {} transitions before the episode".format(len(trainer.buffer)))
        found = self.rollout(episode, regime, seed)
        problems = found.pop("problems", None)
        row.update(found)
        if problems:
            raise LedgerIntegrityError(problems)
        pipeline.episodes_since_update += 1
        trainer.set_entropy_progress(episode / max(pipeline.episodes - 1, 1))
        recorded = trainer.transitions_collected - counters["transitions_collected"]
        genuine, dropped = trainer.genuine_decisions_buffered, pipeline.dropped_transitions
        with self._regime_minibatch(regime) as minibatch_size:
            used = pipeline.maybe_update_policy(final=True)
        row.update(updated=int(used > 0), transitions_used=used)
        if self.mixture is not None:
            statistics = trainer.value_normalizer
            row.update(minibatch_size_used=minibatch_size, popart_mean=float(statistics.mean),
                       popart_std=float(statistics.std), popart_count=float(statistics.count),
                       popart_reset=int(used > 0 and trainer.last_popart_reset))
        wrong = [text for text, bad in (
            ("{} genuine decisions, fewer than {}: no update".format(genuine, pipeline.min_flush_decisions),
             genuine < pipeline.min_flush_decisions),
            ("{} transitions used of {} recorded".format(used, recorded), used != recorded or not used),
            ("{} updates instead of 1".format(trainer.update_steps - counters["update_steps"]),
             trainer.update_steps - counters["update_steps"] != 1),
            ("{} transitions left in the buffer".format(len(trainer.buffer)), trainer.buffer),
            ("{} transitions dropped".format(pipeline.dropped_transitions - dropped),
             pipeline.dropped_transitions != dropped),
            ("the PPO config changed", trainer.config is not config)) if bad]
        if wrong:
            raise MixtureIntegrityError("; ".join(wrong))

    # -- evaluation ----------------------------------------------------------
    def _baseline(self, seed: int, regime: Optional[Regime] = None) -> Dict[str, Any]:
        """A0t: fastest free-flow route on the same executor. For Pattern 3 of a mixture: A3.

        A3 comes from the code of the evaluations, with a new live ETA for every run.
        """
        key = seed if regime is None else (regime, seed)
        if key not in self._baseline_cache:
            info = self.pipeline.connection_info
            if regime is None or regime.baseline == "A0t":
                def build(vehicles):
                    return DijkstraPolicy(info, "freeflow_time", explicit_route=True, net=self.net)
            else:
                from eval_suite import build_controller

                def build(vehicles):
                    return build_controller(regime.baseline, info, self.net, vehicles, include_signal_delay=False)
            if regime is None:
                run = self._simulate(seed, build, self.pipeline.eval_spawn_interval, "baseline")
                self._baseline_cache[key] = run.summary()
            else:
                run = self._simulate(seed, build, regime.spawn_interval, "baseline", None, regime)
                self._baseline_cache[key] = dict(run.summary(), manifest_sha256=run.ledger.manifest.manifest_hash())
        return self._baseline_cache[key]

    def _evaluate(self, seed: int, episode: int, rng: Optional[np.random.Generator] = None,
                  regime: Optional[Regime] = None) -> Dict[str, Any]:
        """Greedy without ``rng``, else sampled with it."""
        run = self._simulate(seed, lambda vehicles: self._policy(vehicles, rng is None, rng),
                             self.pipeline.eval_spawn_interval if regime is None else regime.spawn_interval,
                             "frozen_eval", episode, *(() if regime is None else (regime,)))
        controller = run.controller
        found = dict(run.summary(), nonbaseline_rate=controller.get_runtime_metrics()["route_choice_nonzero_rate"],
                     routes_installed=controller._executor.metrics["route_changes_installed"])
        if regime is not None:
            found["manifest_sha256"] = run.ledger.manifest.manifest_hash()
        return found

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
        if self.regime is not None:
            raise PresetError("The S4 pilot has no frozen evaluation. Its gate uses the final checkpoint")
        with preserved_random_state():
            return self._frozen_eval(episode) if self.mixture is None else self._mixture_frozen_eval(episode)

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
        self._write_eval_row(summary, list(summary))
        print("[EP {:03d} FROZEN_EVAL] cost={:.1f} (A0t {:.1f}) guardrails failed={} non-baseline={:.1%} "
              "best={}".format(episode, summary["mean_cost"], summary["baseline_mean_cost"], key[0],
                               summary["nonbaseline_rate"], "yes" if improved else "no"))
        return summary

    def _write_eval_row(self, summary: Mapping[str, Any], fields: Sequence[str]) -> None:
        self._require_output(self.eval_csv)
        with open(self.eval_csv, "a" if self._eval_started else "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if not self._eval_started:
                writer.writeheader()
                self._eval_started = True
            writer.writerow(summary)

    def _score_regime(self, regime: Regime, episode: int) -> List[Dict[str, Any]]:
        """The greedy policy and the baseline of the regime on its selection scenarios."""
        rows = []
        for seed in self.eval_seeds if regime.pattern == 2 else regime.select_seeds:
            scored, baseline = self._evaluate(seed, episode, None, regime), self._baseline(seed, regime)
            if scored["manifest_sha256"] != baseline["manifest_sha256"]:
                raise MixtureIntegrityError("{} seed {}: the policy and {} had different demand".format(
                    regime.name, seed, regime.baseline))
            row = {"regime": regime.name, "seed": seed,
                   "stratum": self.classify(seed).stratum if regime.pattern == 2 else MULTI,
                   "nonbaseline_rate": scored["nonbaseline_rate"], "routes_installed": scored["routes_installed"]}
            for name in EVAL_METRICS:
                row[name], row["baseline_" + name] = scored[name], baseline[name]
            missing = [name for name in _REGIME_EVAL_FIELDS if row[name] is None or not math.isfinite(row[name])]
            if missing or scored.get("problems") or baseline.get("problems"):
                raise MixtureIntegrityError("{} seed {}: no usable {}".format(regime.name, seed, missing or "ledger"))
            self._log_provenance(**self.pipeline.run_identity(), purpose="frozen_eval_result", episode=episode,
                                 manifest_sha256=scored["manifest_sha256"], **row)
            rows.append(row)
        return rows

    def _require_reference(self, regime: Regime, cost: float) -> None:
        """A3 must cost here what it cost when the references were frozen, or the score means nothing."""
        expected = self.pipeline.s4_refs["costs"][regime.name]
        if abs(cost - expected) <= A3_TOLERANCE_S:
            return
        text = "{}: {} costs {!r} s in the loop and {!r} s in {}".format(
            regime.name, regime.baseline, cost, expected, self.pipeline.s4_refs["path"])
        if not self.pipeline.s4_smoke:
            raise MixtureIntegrityError(text)
        print("WARNING: " + text)

    def _mixture_frozen_eval(self, episode: int) -> Dict[str, Any]:
        """Like ``_frozen_eval`` for all regimes. The key is that of ``selection_score``."""
        pipeline = self.pipeline
        summary: Dict[str, Any] = {"episode": episode, "train_seed": self.train_seed, "sampled_mean_cost": None}
        per_seed, metrics = [], {}
        for regime in self.mixture.regimes:
            rows = self._score_regime(regime, episode)
            found = {name: self._summarize(rows, name) for name in _REGIME_EVAL_FIELDS}
            if regime.pattern == 3:
                self._require_reference(regime, found["baseline_mean_cost"])
            prefix = "" if regime.pattern == 2 else regime.name + "_"
            summary.update({prefix + name: value for name, value in found.items()}, **{prefix + "seeds": len(rows)})
            metrics[regime.name] = found
            per_seed += rows
        score = selection_score(metrics, pipeline.s4_refs["costs"], self.mixture)
        summary.update({"q_" + name: ratio for name, ratio in score["q"].items()}, score=score["score"],
                       gross_regimes=score["gross_regimes"], recipe_hash=self.trainer.training_provenance["recipe_hash"])
        improved, key = pipeline._save_best_frozen_checkpoint(episode, summary, per_seed, score_key=score["key"])
        summary.update(best_checkpoint_updated=int(improved), score_key=json.dumps(list(key)))
        self._write_eval_row(summary, MIXTURE_EVAL_FIELDS)
        print("[EP {:03d} FROZEN_EVAL] J={:.4f} gross regimes={} {} best={}".format(
            episode, score["score"], score["gross_regimes"],
            " ".join("{}={:.1f}".format(name, found["mean_cost"]) for name, found in metrics.items()),
            "yes" if improved else "no"))
        return summary
