"""Stage B (clean reward, PPO, parity) and Stage C (live features, authority, cadence) of Plan v3."""

import ast
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)
os.environ["SUMO_HOME"] = str(Path(os.environ["SUMO_HOME"]).resolve())

import train_rl
from controller.MAPPOController import resolve_run_config
from core import junction_decision_engine as engine_module
from core.candidate_metrics import CandidateMetrics
from core.clean_reward import CleanRewardConfig, discounted_seconds
from core.clean_training import DecisionNode, record_transitions
from core.coordination_throttle import DetourThrottleConfig, detour_should_fallback
from core.demand_manifest import CONTROLLED, TripRecord
from core.junction_decision_engine import JunctionDecisionEngine
from core.live_eta import EdgeObservation, LaneNetwork, LiveETAConfig, LiveETAEstimator
from core.mappo import (
    POPART_MIN_STD, MAPPOConfig, MAPPOTrainer, RunningMeanStd, load_mappo_checkpoint, residual_prior_logits,
)
from core.rl_training_pipeline import RLTrainingPipeline
from core.route_authority import rules_for
from core.run_config import (
    RUN_CONFIG_KEY, CheckpointCompatibilityError, EvalProtocolConfig, ModelInterfaceConfig, RunConfig,
    deterministic_edge_embedding,
)
from core.trip_ledger import Outcome, TripLedger

CPU = torch.device("cpu")
OBS, CENTRAL, ACTIONS = 6, 3, 4
C = 0.01


def make_trainer(**config):
    torch.manual_seed(5)
    np.random.seed(5)
    options = dict(actor_hidden_sizes=(16,), critic_hidden_sizes=(16,), update_epochs=1, minibatch_size=512,
                   min_transitions_per_update=1)
    options.update(config)
    return MAPPOTrainer(OBS, CENTRAL, ACTIONS, MAPPOConfig(**options), CPU)


def add(trainer, rng, reward=0.0, done=True, **options):
    """Record one decision sampled from the trainer's own policy, unless overridden."""
    observation, central = rng.normal(size=OBS), rng.normal(size=CENTRAL)
    chosen = trainer.select_action(observation, [0, 1, 2], central)
    fields = dict(
        observation=observation, central_observation=central, action=chosen.action,
        action_mask=chosen.action_mask, log_prob=chosen.log_prob, value=chosen.value, reward=reward,
        next_observation=rng.normal(size=OBS), next_central_observation=rng.normal(size=CENTRAL),
        done=done, old_probs=chosen.probs)
    fields.update(options)
    trainer.record_transition(**fields)


def fill(trainer, rng, count=32, **options):
    for _ in range(count):
        add(trainer, rng, reward=float(rng.normal()), **options)


def weights(module):
    return torch.cat([p.detach().reshape(-1).clone() for p in module.parameters()])


def adam_state(optimizer):
    return copy.deepcopy(optimizer.state_dict()["state"])


def assert_same_adam(actual, expected):
    assert actual.keys() == expected.keys()
    for index, state in expected.items():
        for name, value in state.items():
            assert torch.equal(torch.as_tensor(actual[index][name]), torch.as_tensor(value)), name


# ==========================================================================
# Clean reward (Option A)
# ==========================================================================
HORIZON = 100
# vehicle -> (exit time on the TraCI clock, arrival edge, vaporized, teleport start)
TRIPS = {
    "clean": (60, "goal", "", None),
    "assisted": (70, "goal", "", 50),
    "past": (55, "goal", "teleport", 55),
    "wrong": (40, "side", "", None),
    "removed": (45, "goal", "vaporizer", None),
    "stuck": (None, "", "", None),
}
OUTCOMES = {
    "clean": Outcome.ARRIVED_CLEAN, "assisted": Outcome.ARRIVED_AFTER_TELEPORT,
    "past": Outcome.TELEPORTED_PAST_DESTINATION, "wrong": Outcome.ARRIVED_WRONG_EDGE,
    "removed": Outcome.REMOVED_OTHER, "stuck": Outcome.UNFINISHED,
}
DECISIONS = (5, 12, 31)


def ledger_of_all_outcomes(tmp_path):
    ledger = TripLedger([TripRecord(vid, CONTROLLED, "start", "goal", 0.0) for vid in TRIPS], horizon=HORIZON)
    for now in range(1, HORIZON + 1):
        ledger.record_step(
            now, departed=list(TRIPS) if now == 1 else (),
            arrived=[vid for vid, trip in TRIPS.items() if trip[0] == now],
            teleport_started=[vid for vid, trip in TRIPS.items() if trip[3] == now])
    ledger.finalize_horizon(HORIZON, alive=["stuck"])
    rows = []
    for vid, (left, edge, vaporized, _) in TRIPS.items():
        rows.append('<tripinfo id="{}" depart="0" departDelay="0" arrival="{}" arrivalLane="{}" timeLoss="0" '
                    'waitingTime="0" vaporized="{}"/>'.format(
                        vid, -1 if left is None else left - 1, edge + "_0" if edge else "", vaporized))
    path = tmp_path / "tripinfo.xml"
    path.write_text("<tripinfos>{}</tripinfos>".format("".join(rows)))
    return ledger, path


def decision_nodes(counts=(3, 3, 3)):
    mask = np.array([1, 1, 1, 0], dtype=np.float32)
    return [
        DecisionNode(vid, time, np.full(OBS, time), np.zeros(CENTRAL), 0, count, mask, -1.0, 0.0,
                     probs=np.array([0.4, 0.3, 0.3, 0.0]) if count > 1 else None)
        for vid in TRIPS for time, count in zip(DECISIONS, counts)]


def recorded(tmp_path, gamma, counts=(3, 3, 3)):
    ledger, tripinfo = ledger_of_all_outcomes(tmp_path)
    ledger.reconcile(tripinfo)
    trainer = make_trainer(gamma=gamma)
    stats = record_transitions(trainer, decision_nodes(counts), ledger,
                               CleanRewardConfig(gamma=gamma, horizon=HORIZON), ("run", 0, 7))
    chains = {}
    for transition in trainer.buffer:
        chains.setdefault(transition.metadata["vehicle_id"], []).append(transition)
    return ledger, chains, stats


class TestCleanReward:
    def test_return_equals_ledger_cost_at_gamma_one(self, tmp_path):
        ledger, chains, _ = recorded(tmp_path, gamma=1.0)
        for vid, chain in chains.items():
            assert ledger.outcome(vid) is OUTCOMES[vid]
            expected = -C * (ledger.cost(vid).primary - DECISIONS[0])
            assert sum(t.reward for t in chain) == pytest.approx(expected, abs=1e-12)

    def test_every_failure_costs_as_much_as_being_stuck_at_gamma_below_one(self, tmp_path):
        gamma = 0.999
        _, chains, _ = recorded(tmp_path, gamma)
        returns = {}
        for vid, chain in chains.items():
            total, discount = 0.0, 1.0
            for transition in chain:
                total += discount * transition.reward
                discount *= gamma ** transition.discount_steps
            returns[vid] = total
        stuck = -C * (1 - gamma ** (HORIZON - DECISIONS[0])) / (1 - gamma)
        for vid in OUTCOMES:
            if vid != "clean":
                assert returns[vid] == pytest.approx(stuck, abs=1e-12), vid
        assert returns["clean"] == pytest.approx(-C * (1 - gamma ** 55) / (1 - gamma), abs=1e-12)

    def test_closed_form_of_one_interval(self):
        reward = CleanRewardConfig(gamma=0.9, horizon=10)
        assert discounted_seconds(3, 0.9) == pytest.approx(1 + 0.9 + 0.81)
        assert discounted_seconds(3, 1.0) == 3
        assert reward.interval_reward(2, 5) == pytest.approx(-C * 2.71)
        by_hand = -C * (2.71 + 0.9 ** 3 * sum(0.9 ** i for i in range(5)))
        assert reward.interval_reward(2, 5, failed=True) == pytest.approx(by_hand)

    def test_outcomes_must_be_reconciled_first(self, tmp_path):
        ledger, _ = ledger_of_all_outcomes(tmp_path)
        trainer = make_trainer()
        with pytest.raises(RuntimeError, match="Reconcile"):
            record_transitions(trainer, decision_nodes(), ledger, CleanRewardConfig(horizon=HORIZON), ("r",))
        assert not trainer.buffer

    def test_failing_is_never_cheaper_than_stalling(self):
        for gamma in (1.0, 0.999):
            reward = CleanRewardConfig(gamma=gamma, horizon=HORIZON, stall_extra=0.5)
            for stall_from in (0, 20, 60, 99):
                stalled = range(stall_from, HORIZON)
                stuck = reward.interval_reward(0, HORIZON, failed=True, stalled_at=stalled)
                for failed_at in range(1, HORIZON):
                    fails = reward.interval_reward(0, failed_at, failed=True, stalled_at=stalled)
                    assert fails <= stuck + 1e-12
                    if failed_at >= stall_from:  # Already stalled: both pay the same rate.
                        assert fails == pytest.approx(stuck, abs=1e-12)

    def test_stall_cost_counts_each_second_in_one_interval_only(self):
        reward = CleanRewardConfig(horizon=HORIZON, stall_extra=0.5)
        parts = reward.interval_reward(0, 10, stalled_at=range(5, 15)) + reward.interval_reward(
            10, 20, stalled_at=range(5, 15))
        assert parts == pytest.approx(-C * (20 + 0.5 * 10))

    def test_single_candidate_decisions_stay_in_the_chain(self, tmp_path):
        ledger, chains, stats = recorded(tmp_path, gamma=1.0, counts=(3, 1, 3))
        assert stats["genuine_decisions"] == 2 * len(TRIPS)
        for vid, chain in chains.items():
            assert [t.actor_eligible for t in chain] == [True, False, True]
            assert all(t.trajectory_member for t in chain)
            assert {t.trajectory_key for t in chain} == {("run", 0, 7, vid, 0)}
            assert [t.done for t in chain] == [False, False, True]
            assert sum(t.reward for t in chain) == pytest.approx(
                -C * (ledger.cost(vid).primary - DECISIONS[0]), abs=1e-12)


# ==========================================================================
# Legacy reward switches
# ==========================================================================
@pytest.fixture(scope="module")
def pipeline_factory(tmp_path_factory):
    def build(**options):
        root = tmp_path_factory.mktemp("pipeline")
        (root / "maps").mkdir()
        for name in ("myconfig.sumocfg", "maps/simple_nyc.net.xml"):
            (root / name).write_bytes((REPO / "configurations" / name).read_bytes())
        return RLTrainingPipeline(
            str(root / "myconfig.sumocfg"), str(root / "model.pt"), episodes=1, fast_training_profile=True, **options)
    return build


@pytest.fixture(scope="module")
def legacy_pipeline(pipeline_factory):
    return pipeline_factory()


def candidate(eta_delta=0.0, density=0.0, relief=0.0, baseline=False):
    features = np.zeros(11, dtype=np.float32)
    features[[2, 3, 4, 7, 9, 10]] = density, density, density, eta_delta, relief, relief
    return SimpleNamespace(features=features, metrics=None, is_baseline=baseline)


class TestDisableFlags:
    CASES = {
        "faster": candidate(eta_delta=-0.2), "relieving detour": candidate(eta_delta=0.2, relief=0.5),
        "useless detour": candidate(eta_delta=0.5), "denser": candidate(density=0.9, relief=-0.4),
    }

    def test_route_balance_is_exactly_zero(self, legacy_pipeline):
        pipeline = copy.copy(legacy_pipeline)
        base = candidate(density=0.4, baseline=True)

        def rewards():
            return {name: pipeline._route_candidate_balance_components([base, other], 1)["reward"]
                    for name, other in self.CASES.items()}

        assert all(value != 0.0 for value in rewards().values())
        pipeline.disable_route_balance()
        assert set(rewards().values()) == {0.0}

    def test_tail_delay_is_exactly_zero(self, legacy_pipeline):
        pipeline = copy.copy(legacy_pipeline)
        pipeline._tail_delay_threshold = lambda vehicle, edge: 100.0
        vehicle = SimpleNamespace(start_time=0.0)

        def costs():
            return (pipeline._tail_delay_penalty_increment(vehicle, "e", 500, 50),
                    pipeline._tail_arrival_penalty(vehicle, "e", 500))

        assert all(cost > 0 for cost in costs())
        pipeline.disable_tail_delay_penalty()
        assert costs() == (0.0, 0.0)


# ==========================================================================
# GAE chains and actor eligibility
# ==========================================================================
def advantages_of(trainer, rewards, values, next_values, dones, steps):
    return trainer._compute_gae(*(np.asarray(x, dtype=np.float32) for x in (
        rewards, values, next_values, dones, steps)))[0]


def put(trainer, eligible=True, key=None, vehicle="v", **options):
    trainer.record_transition(
        observation=np.zeros(OBS), central_observation=np.zeros(CENTRAL), action=0, action_mask=np.ones(ACTIONS),
        log_prob=0.0, value=0.0, reward=0.0, next_observation=np.zeros(OBS),
        next_central_observation=np.zeros(CENTRAL), done=False, metadata={"vehicle_id": vehicle},
        actor_eligible=eligible, trajectory_key=key, **options)


class TestTrajectories:
    REWARDS, VALUES = [-1.0, -2.0, -3.0, -4.0], [-9.0, -8.0, -7.0, -4.5]
    NEXT, DONES, STEPS = [-8.0, -7.0, -4.5, 99.0], [0, 0, 0, 1], [3, 5, 2, 4]

    def by_hand(self, gamma, lam, scale=None):
        gae, result = 0.0, []
        for i in reversed(range(4)):
            discount = gamma ** self.STEPS[i] * (1 - self.DONES[i])
            trace = lam if scale is None else lam ** (self.STEPS[i] / scale)
            gae = self.REWARDS[i] + discount * self.NEXT[i] - self.VALUES[i] + discount * trace * gae
            result.append(gae)
        return result[::-1]

    @pytest.mark.parametrize("scale", [None, 4.0])
    def test_singletons_carry_the_trace(self, scale):
        trainer = make_trainer(gamma=0.99, gae_lambda=0.9, gae_time_scale=scale)
        for eligible in (True, False, False, True):  # genuine, singleton, singleton, genuine, terminal
            put(trainer, eligible)
        actual = advantages_of(trainer, self.REWARDS, self.VALUES, self.NEXT, self.DONES, self.STEPS)
        assert actual == pytest.approx(self.by_hand(0.99, 0.9, scale), abs=2e-6)

    def test_forced_nodes_are_outside_the_chain(self):
        trainer = make_trainer(gamma=0.99, gae_lambda=0.9)
        for i in range(5):
            put(trainer, critic_only=i == 2)
        assert [(t.trajectory_member, t.actor_eligible) for t in trainer.buffer][2] == (False, False)

        def with_forced(values, forced):
            return values[:2] + [forced] + values[2:]

        actual = advantages_of(
            trainer, with_forced(self.REWARDS, 50.0), with_forced(self.VALUES, 1.0), with_forced(self.NEXT, 2.0),
            with_forced(self.DONES, 0), with_forced(self.STEPS, 1))
        assert np.delete(actual, 2) == pytest.approx(self.by_hand(0.99, 0.9), abs=2e-6)
        assert actual[2] == pytest.approx(50.0 + 0.99 * 2.0 - 1.0)

    def test_trajectory_key_separates_episodes_with_equal_vehicle_ids(self):
        trainer = make_trainer(gamma=1.0, gae_lambda=1.0)
        for episode in (0, 1, 0, 1):
            put(trainer, key=("run", 0, episode, "v", 0))
        actual = advantages_of(trainer, [1, 10, 100, 1000], [0] * 4, [0] * 4, [0, 0, 1, 1], [1] * 4)
        assert actual.tolist() == [101, 1010, 100, 1000]
        for transition in trainer.buffer:  # The legacy key would mix them.
            transition.trajectory_key = None
        assert advantages_of(trainer, [1, 10, 100, 1000], [0] * 4, [0] * 4, [0] * 4, [1] * 4)[0] == 1111

    def test_the_actor_does_not_see_ineligible_transitions(self):
        """Same genuine data, arbitrary singletons and forced nodes: identical actor."""
        def train(noise):
            trainer = make_trainer(update_epochs=3)
            rng, other = np.random.default_rng(1), np.random.default_rng(noise)
            for i in range(24):
                add(trainer, rng, reward=float(rng.normal()), metadata={"vehicle_id": "g{}".format(i)})
                junk = dict(observation=other.normal(size=OBS) * 9, log_prob=-float(other.uniform(1, 9)),
                            value=float(other.normal() * 50), reward=float(other.normal() * 50),
                            metadata={"vehicle_id": "x{}".format(i)}, old_probs=None)
                torch_state = torch.get_rng_state()
                if i % 2:
                    add(trainer, copy.deepcopy(rng), actor_eligible=False, **junk)
                else:
                    add(trainer, copy.deepcopy(rng), **dict(junk, critic_only=True, action=5))
                torch.set_rng_state(torch_state)
            np.random.seed(3)
            trainer.update()
            return trainer
        first, second = train(100), train(200)
        assert first.last_actor_samples == 24
        assert torch.equal(weights(first.actor), weights(second.actor))
        for name in ("last_entropy", "last_approx_kl", "last_clip_fraction", "last_policy_loss"):
            assert getattr(first, name) == getattr(second, name)
        assert not torch.equal(weights(first.critic), weights(second.critic))  # The critic does use them.

    def test_evaluate_critic_matches_select_action(self):
        trainer = make_trainer()
        trainer.value_normalizer.update(np.array([-50.0, -10.0, -30.0]))
        observation, central = np.arange(OBS), np.arange(CENTRAL)
        assert trainer.evaluate_critic(observation, central) == trainer.select_action(
            observation, [0, 1], central).value


# ==========================================================================
# KL rules
# ==========================================================================
class TestKL:
    def test_exact_kl_matches_the_formula(self):
        trainer = make_trainer(update_epochs=0)
        observations = np.random.default_rng(2).normal(size=(3, OBS)).astype(np.float32)
        old = np.array([[0.7, 0.2, 0.1, 0], [0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25]], dtype=np.float32)
        mask = (old > 0).astype(np.float32)
        with torch.no_grad():
            logits = trainer.actor(torch.tensor(observations)).double().numpy()
        expected = []
        for p, row, valid in zip(old.astype(float), logits, mask.astype(bool)):
            q = np.exp(row[valid]) / np.exp(row[valid]).sum()
            expected.append(float(np.sum(p[valid] * np.log(p[valid] / q))))
        batch = dict(
            observations=torch.tensor(observations), action_masks=torch.tensor(mask),
            prior_logits=torch.zeros(3, ACTIONS), old_probs=torch.tensor(old),
            actions=torch.zeros(3, dtype=torch.int64),
            old_log_probs=torch.log(torch.tensor(old[:, 0])), has_old_probs=torch.ones(3, dtype=torch.bool))
        assert trainer._behavior_kl(batch) == pytest.approx(expected, rel=1e-5)

        # Without stored probabilities: (r - 1) - log r, never negative.
        q0 = [np.exp(row[0]) / np.exp(row[valid]).sum() for row, valid in zip(logits, mask.astype(bool))]
        ratio = np.array(q0) / old[:, 0]
        estimate = trainer._behavior_kl(dict(batch, has_old_probs=torch.zeros(3, dtype=torch.bool)))
        assert estimate == pytest.approx(ratio - 1 - np.log(ratio), rel=1e-4, abs=1e-6)
        assert (estimate >= 0).all()

    def test_reported_kl_is_that_of_the_final_policy_over_all_eligible(self):
        trainer = make_trainer(update_epochs=2, target_kl=None, max_kl_rollback=None, actor_learning_rate=0.01)
        fill(trainer, np.random.default_rng(3))
        batch = list(trainer.buffer)
        trainer.update()
        kls = []
        for t in batch:
            new = trainer.select_action(t.observation, [0, 1, 2], t.central_observation).probs[:3].astype(float)
            old = t.old_probs[:3].astype(float)
            kls.append(np.sum(old * np.log(old / new)))
        assert trainer.last_approx_kl > 1e-4
        assert trainer.last_approx_kl == pytest.approx(np.mean(kls), rel=1e-3)
        assert trainer.last_kl_max == pytest.approx(max(kls), rel=1e-3)

    def scripted(self, kls, epochs=4, **config):
        """A primed trainer whose KL after each epoch is given."""
        trainer = make_trainer(update_epochs=epochs, max_kl_rollback=None, target_kl=None, actor_learning_rate=0.01)
        rng = np.random.default_rng(4)
        fill(trainer, rng)
        trainer.update()  # Gives Adam a history to lose.
        trainer.config = MAPPOConfig(**dict(vars(trainer.config), target_kl=0.015, max_kl_rollback=0.03, **config))
        fill(trainer, rng)
        script, seen = iter(kls), []
        run_epoch = trainer._run_epoch

        def spy(samples, eligible, train_actor, train_critic, logs):
            run_epoch(samples, eligible, train_actor, train_critic, logs)
            seen.append(SimpleNamespace(
                actor=train_actor, critic=train_critic, lr=trainer.actor_optimizer.param_groups[0]["lr"],
                weights=weights(trainer.actor), adam=adam_state(trainer.actor_optimizer)))

        trainer._run_epoch = spy
        trainer._behavior_kl = lambda batch: np.array([next(script, 0.0)])
        return trainer, seen

    def test_target_kl_stops_the_actor_but_not_the_critic(self):
        trainer, epochs = self.scripted([0.001, 0.02])
        trainer.update()
        assert [e.actor for e in epochs] == [True, True, False, False]
        assert all(e.critic for e in epochs)
        assert trainer.last_kl_rollbacks == 0 and trainer.last_critic_steps == 4 and trainer.last_actor_steps == 2
        assert torch.equal(weights(trainer.actor), epochs[1].weights)
        assert trainer.last_approx_kl == pytest.approx(0.02)

    def test_rollback_restores_weights_and_adam(self):
        trainer, epochs = self.scripted([0.001, 0.05])
        trainer.update()
        assert trainer.last_kl_rollbacks == 1
        assert not torch.equal(epochs[1].weights, epochs[0].weights)
        assert torch.equal(weights(trainer.actor), epochs[0].weights)
        assert_same_adam(adam_state(trainer.actor_optimizer), epochs[0].adam)
        assert [e.actor for e in epochs] == [True, True, False, False]

    def test_first_epoch_is_retried_once_at_half_the_rate(self):
        trainer, epochs = self.scripted([0.05, 0.001, 0.001, 0.001, 0.001])
        trainer.update()
        assert trainer.last_kl_rollbacks == 1
        assert [e.lr for e in epochs] == [0.01, 0.005, 0.005, 0.005, 0.005]
        assert [e.critic for e in epochs] == [True, False, True, True, True]  # No extra critic epoch.
        assert torch.equal(weights(trainer.actor), epochs[-1].weights)
        assert trainer.actor_optimizer.param_groups[0]["lr"] == 0.01  # Restored for the next update.

    def test_two_failed_attempts_leave_the_actor_untouched(self):
        trainer, epochs = self.scripted([0.05, 0.05])
        before, before_adam = weights(trainer.actor), adam_state(trainer.actor_optimizer)
        assert before_adam
        trainer.update()
        assert trainer.last_kl_rollbacks == 2
        assert torch.equal(weights(trainer.actor), before)
        assert_same_adam(adam_state(trainer.actor_optimizer), before_adam)
        assert trainer.last_critic_steps == 4

    def test_real_overshoot_is_rolled_back(self):
        trainer = make_trainer(actor_learning_rate=0.5, update_epochs=3)
        fill(trainer, np.random.default_rng(6))
        before = weights(trainer.actor)
        trainer.update()
        assert trainer.last_kl_rollbacks == 2
        assert torch.equal(weights(trainer.actor), before)
        assert trainer.last_approx_kl == pytest.approx(0.0, abs=1e-6)

    def test_minibatch_without_genuine_decisions_does_not_move_the_actor(self):
        trainer = make_trainer(actor_learning_rate=0.01, max_kl_rollback=None, target_kl=None)
        rng = np.random.default_rng(7)
        fill(trainer, rng)
        trainer.update()
        assert trainer.last_actor_steps == 1
        before, critic = weights(trainer.actor), weights(trainer.critic)
        before_adam = adam_state(trainer.actor_optimizer)
        fill(trainer, rng, actor_eligible=False)
        assert trainer.update() == 32
        assert torch.equal(weights(trainer.actor), before)  # Momentum alone would have moved it.
        assert_same_adam(adam_state(trainer.actor_optimizer), before_adam)
        assert not torch.equal(weights(trainer.critic), critic)
        assert trainer.last_actor_steps == 0 and trainer.last_approx_kl is None

    def test_only_minibatches_with_genuine_decisions_step_the_actor(self):
        trainer = make_trainer(minibatch_size=1, max_kl_rollback=None, target_kl=None)
        rng = np.random.default_rng(8)
        fill(trainer, rng, 3)
        fill(trainer, rng, 5, actor_eligible=False)
        trainer.update()
        assert (trainer.last_actor_steps, trainer.last_critic_steps) == (3, 8)


# ==========================================================================
# PopArt
# ==========================================================================
class TestPopArt:
    def primed(self):
        trainer = make_trainer(popart=True)
        rng = np.random.default_rng(9)
        fill(trainer, rng, 64)
        trainer.update()
        return trainer, rng

    @pytest.mark.parametrize("mean,spread", [(0.0, 1.0), (-20.0, 6.0), (3.0, 0.001)])
    def test_predictions_do_not_change(self, mean, spread):
        trainer, rng = self.primed()
        points = [(rng.normal(size=OBS), rng.normal(size=CENTRAL)) for _ in range(20)]
        before = [trainer.evaluate_critic(*point) for point in points]
        old = trainer.value_normalizer.state_dict()
        trainer._update_value_statistics(rng.normal(mean, spread, size=500))
        assert trainer.value_normalizer.state_dict() != old
        after = [trainer.evaluate_critic(*point) for point in points]
        assert np.abs(np.subtract(before, after)).max() < 1e-5

    def test_large_shift_resets_only_the_output_layer(self):
        trainer, rng = self.primed()
        state = trainer.critic_optimizer.state
        output = list(trainer.critic.network[-1].parameters())
        hidden = [p for p in trainer.critic.parameters() if all(p is not q for q in output)]
        before = {id(p): copy.deepcopy(state[p]) for p in hidden + output}

        normalizer = trainer.value_normalizer
        same = np.array([-1.0, 1.0] * 50) * normalizer.std + normalizer.mean
        trainer._update_value_statistics(same)
        assert not trainer.last_popart_reset
        assert all(torch.equal(state[p]["exp_avg"], before[id(p)]["exp_avg"]) for p in output)

        trainer._update_value_statistics(rng.normal(-40, 5, size=500))
        assert trainer.last_popart_reset
        for p in output:
            assert not state[p]["exp_avg"].any() and not state[p]["exp_avg_sq"].any() and float(state[p]["step"]) == 0
        for p in hidden:
            assert torch.equal(state[p]["exp_avg"], before[id(p)]["exp_avg"])
            assert float(state[p]["step"]) == float(before[id(p)]["step"]) > 0

    def test_standard_deviation_floor(self):
        stats = RunningMeanStd(min_std=POPART_MIN_STD)
        stats.update(np.full(100000, -3.0))
        assert stats.std == POPART_MIN_STD == 1e-2
        assert stats.denormalize(stats.normalize(np.array([-2.9]))) == pytest.approx(-2.9)

    def test_statistics_are_frozen_until_the_update(self):
        trainer, rng = self.primed()
        frozen = trainer.value_normalizer.state_dict()
        seen = []
        compute = trainer._compute_gae
        trainer._compute_gae = lambda *a: seen.append(trainer.value_normalizer.state_dict()) or compute(*a)
        fill(trainer, rng, 10)
        trainer.update()
        assert seen == [frozen]
        assert trainer.value_normalizer.count == pytest.approx(frozen["count"] + 10)


# ==========================================================================
# Residual ETA prior (F4)
# ==========================================================================
class TestResidualPrior:
    def test_off_by_default_and_bounded(self):
        assert residual_prior_logits([10, 20], ACTIONS, MAPPOConfig()) is None
        prior = residual_prior_logits([30, 20, 500], ACTIONS, MAPPOConfig(
            residual_prior_beta=0.05, allow_unregularized_prior=True))
        assert prior.tolist() == pytest.approx([-0.5, 0.0, -3.0, 0.0])

    def test_it_shifts_the_policy_and_its_kl_replaces_the_entropy_bonus(self):
        trainer = make_trainer(residual_prior_beta=0.05, residual_prior_kl_coef=1.0, entropy_coef=99.0,
                               entropy_coef_end=None)
        observation, central = np.ones(OBS), np.ones(CENTRAL)
        with_prior = trainer.select_action(observation, [0, 1, 2], central, candidate_etas_s=[30, 20, 500])
        plain = trainer.select_action(observation, [0, 1, 2], central)
        assert (with_prior.masked_logits - plain.masked_logits)[:3] == pytest.approx([-0.5, 0.0, -3.0], abs=1e-6)

        batch = dict(
            observations=torch.ones(1, OBS), action_masks=torch.tensor(with_prior.action_mask).reshape(1, -1),
            prior_logits=torch.tensor(with_prior.prior_logits).reshape(1, -1), actions=torch.tensor([1]),
            old_log_probs=torch.log(torch.tensor(with_prior.probs[[1]])), advantages=torch.zeros(1))
        loss, _ = trainer._actor_losses(batch)
        prior = np.exp([-0.5, 0.0, -3.0]) / np.exp([-0.5, 0.0, -3.0]).sum()
        policy = with_prior.probs[:3].astype(float)
        assert loss.item() == pytest.approx(float(np.sum(policy * np.log(policy / prior))), abs=1e-5)


# ==========================================================================
# Updates over several episodes with a frozen policy
# ==========================================================================
class TestFrozenPolicyBatching:
    def pipeline(self, legacy_pipeline, **options):
        pipeline = copy.copy(legacy_pipeline)
        pipeline.trainer = make_trainer()
        settings = dict(min_policy_decisions=100, max_episodes_per_update=4, min_flush_decisions=32,
                        episodes_since_update=0, dropped_transitions=0)
        for name, value in dict(settings, **options).items():
            setattr(pipeline, name, value)
        return pipeline

    def run(self, pipeline, episodes):
        rng, used = np.random.default_rng(10), []
        for index, (genuine, singletons) in enumerate(episodes):
            fill(pipeline.trainer, rng, genuine)
            fill(pipeline.trainer, rng, singletons, actor_eligible=False)
            pipeline.episodes_since_update += 1
            used.append(pipeline.maybe_update_policy(final=index == len(episodes) - 1))
        assert torch.isfinite(weights(pipeline.trainer.actor)).all()
        assert torch.isfinite(weights(pipeline.trainer.critic)).all()
        return used

    def test_waits_for_enough_genuine_decisions(self, legacy_pipeline):
        pipeline = self.pipeline(legacy_pipeline)
        before = weights(pipeline.trainer.actor)
        assert self.run(pipeline, [(60, 500), (39, 0)])[0] == 0  # Singletons do not count.
        pipeline = self.pipeline(legacy_pipeline)
        fill(pipeline.trainer, np.random.default_rng(1), 60)
        pipeline.maybe_update_policy()
        assert torch.equal(weights(pipeline.trainer.actor), before)
        fill(pipeline.trainer, np.random.default_rng(2), 40)
        assert pipeline.maybe_update_policy() == 100

    def test_no_starvation_and_no_nan_with_empty_episodes(self, legacy_pipeline):
        pipeline = self.pipeline(legacy_pipeline)
        assert self.run(pipeline, [(40, 0), (0, 0), (0, 3), (0, 0), (0, 0)]) == [0, 0, 0, 43, 0]
        assert pipeline.trainer.update_steps == 1

    def test_too_little_data_is_dropped_after_the_last_allowed_episode(self, legacy_pipeline):
        pipeline = self.pipeline(legacy_pipeline)
        assert self.run(pipeline, [(5, 0)] * 4 + [(0, 0), (12, 0), (0, 0)]) == [0] * 7
        assert pipeline.dropped_transitions == 20 + 12 and pipeline.trainer.update_steps == 0

    def test_end_of_training(self, legacy_pipeline):
        pipeline = self.pipeline(legacy_pipeline)
        assert self.run(pipeline, [(40, 1)]) == [41]
        pipeline = self.pipeline(legacy_pipeline)
        assert self.run(pipeline, [(31, 2)]) == [0]
        assert pipeline.dropped_transitions == 33 and not pipeline.trainer.buffer

    def test_only_empty_episodes(self, legacy_pipeline):
        pipeline = self.pipeline(legacy_pipeline)
        assert self.run(pipeline, [(0, 0)] * 6) == [0] * 6
        assert pipeline.trainer.update_steps == 0


# ==========================================================================
# Lanes, Layer A, authority, checkpoint ranking
# ==========================================================================
class TestLaneChoice:
    def request(self, monkeypatch, lane, serving, lanes=5):
        info = SimpleNamespace(
            edge_lane_ids={"A": ["A_{}".format(i) for i in range(lanes)]},
            lane_outgoing_edges_dict={"A_{}".format(i): {"r": "B"} if i in serving else {} for i in range(lanes)})
        calls = []
        monkeypatch.setattr(engine_module.traci, "vehicle",
                            SimpleNamespace(changeLane=lambda vid, index, duration: calls.append(index)))
        engine = JunctionDecisionEngine.__new__(JunctionDecisionEngine)
        engine.connection_info, engine.direction_choices = info, ["s", "r"]
        context = SimpleNamespace(lane_id="A_{}".format(lane), lane_index=lane, edge_id="A", vehicle_id="v")
        return engine.try_request_lane_change(context, 1), calls

    @pytest.mark.parametrize("lane,serving,expected", [(4, {0, 3}, 3), (0, {1, 4}, 1), (2, {1, 3}, 1), (3, {0, 1}, 1)])
    def test_nearest_serving_lane(self, monkeypatch, lane, serving, expected):
        assert self.request(monkeypatch, lane, serving) == ((True, True), [expected])

    def test_no_request_if_already_there_or_impossible(self, monkeypatch):
        assert self.request(monkeypatch, 2, {0, 2}) == ((False, True), [])
        assert self.request(monkeypatch, 2, set()) == ((False, False), [])

    def test_has_divertible_lane(self):
        engine = JunctionDecisionEngine.__new__(JunctionDecisionEngine)
        engine.direction_choices = ["s", "r", "l"]
        engine.connection_info = SimpleNamespace(outgoing_edges_dict={"A": {"s": "B", "r": "C"}})

        def check(actions, next_edge):
            return engine.has_divertible_lane(SimpleNamespace(edge_id="A", available_actions=actions), next_edge)

        assert check([0, 1], "B") is True
        assert check([0], "B") is False
        assert check([0], "C") is True
        assert check([2], "B") is False  # That direction leads nowhere.
        assert check([], "B") is False


def test_layer_a_can_judge_movement_queues():
    def route(queue, density):
        return CandidateMetrics(100.0, 10.0, 10.0, 2, movement_queue_ratio=queue, max_density_raw=density)

    queued = DetourThrottleConfig(use_movement_queue_ratio=True)
    assert detour_should_fallback(1, [route(0.6, 0.0), route(0.7, 0.0)], 0.0, queued)
    assert not detour_should_fallback(1, [route(0.9, 0.0), route(0.7, 0.0)], 0.0, queued)  # Real relief.
    assert not detour_should_fallback(1, [route(0.1, 0.0), route(0.2, 5.0)], 0.0, queued)  # Dense but moving.
    assert not detour_should_fallback(1, [route(0.6, 0.0), route(0.7, 0.0)], 0.0, queued, baseline_idx=1)
    with pytest.raises(ValueError, match="metrics"):
        detour_should_fallback(1, [np.zeros(11), np.zeros(11)], 0.0, queued)


def test_authority_rules():
    assert rules_for(False, False).epoch_edges == 5 and not rules_for(False, False).first_meaningful_branch
    assert rules_for(True, False).first_meaningful_branch and rules_for(True, False).epoch_edges == 5
    full = rules_for(True, True)
    assert (full.min_dwell_s, full.switch_gain_s, full.stall_wait_s, full.lane_support) == (20, 15, 60, True)
    assert rules_for(False, True).first_decision_edge == 5


def test_clean_checkpoints_rank_by_guardrails_then_cost(legacy_pipeline):
    def key(cost, **changes):
        base = dict(p90=900.0, stalled_veh_s=1000.0, teleports=5.0, bg_delay=80.0, unfinished=0.01)
        summary = {"mean_cost": cost, **{k: changes.get(k, v) for k, v in base.items()}}
        summary.update({"baseline_" + k: v for k, v in base.items()})
        return legacy_pipeline._frozen_eval_score_key(summary)

    assert key(400) < key(500)
    assert key(500) < key(400, teleports=9.0)  # A broken guardrail outweighs the cost.
    assert key(400, teleports=5.5) < key(500)  # Within the margin.
    assert key(500, teleports=9.0) < key(400, teleports=9.0, unfinished=0.2)


# ==========================================================================
# Configuration, checkpoints and embeddings
# ==========================================================================
class TestRunConfig:
    def test_embeddings_do_not_depend_on_edge_order_or_new_edges(self):
        first = ModelInterfaceConfig().with_edges(["a", "b", "c"]).edge_embeddings
        reordered = ModelInterfaceConfig().with_edges(["c", "new", "a", "b"]).edge_embeddings
        for edge in "abc":
            assert first[edge] == reordered[edge] == deterministic_edge_embedding(edge)
        assert len({first[e] for e in "abc"} | {reordered["new"]}) == 4

    def test_saved_embeddings_win_over_derived_ones(self, tmp_path):
        trained = ModelInterfaceConfig(edge_embeddings={"a": [0.5] * 8, "b": [0.25] * 8})
        trainer = make_trainer()
        trainer.run_config = RunConfig(trained, EvalProtocolConfig())
        trainer.save_checkpoint(str(tmp_path / "m.pt"))
        checkpoint = load_mappo_checkpoint(str(tmp_path / "m.pt"), CPU)[2]
        assert RunConfig.from_dict(checkpoint[RUN_CONFIG_KEY]) == trainer.run_config
        table = resolve_run_config(None, checkpoint, ["new", "b", "a"]).interface.edge_embeddings
        assert table["a"] == (0.5,) * 8 and table["b"] == (0.25,) * 8
        assert table["new"] == deterministic_edge_embedding("new")

    def test_mismatched_interface_is_rejected(self, tmp_path):
        trainer = make_trainer()
        trainer.run_config = RunConfig(ModelInterfaceConfig(), EvalProtocolConfig())
        trainer.save_checkpoint(str(tmp_path / "m.pt"))
        checkpoint = load_mappo_checkpoint(str(tmp_path / "m.pt"), CPU)[2]
        with pytest.raises(CheckpointCompatibilityError):
            resolve_run_config(RunConfig(ModelInterfaceConfig(loop_window=10), EvalProtocolConfig()), checkpoint, [])

    def test_old_checkpoints_still_load(self, tmp_path):
        """Written before run_config and the new MAPPOConfig fields existed."""
        trainer = make_trainer()
        path = str(tmp_path / "old.pt")
        trainer.save_checkpoint(path)
        payload = torch.load(path, weights_only=False)
        assert RUN_CONFIG_KEY not in payload
        for name in ("max_kl_rollback", "popart", "gae_time_scale", "residual_prior_beta", "residual_prior_clip",
                     "residual_prior_kl_coef"):
            del payload["config"][name]
        torch.save(payload, path)
        actor, _, checkpoint = load_mappo_checkpoint(path, CPU)
        assert torch.equal(weights(actor), weights(trainer.actor))
        assert resolve_run_config(None, checkpoint, ["a"]) is None  # The policy then uses 2000 / 10.

    def test_clean_pipeline_defaults(self, pipeline_factory):
        pipeline = pipeline_factory(reward_mode="clean")
        assert pipeline.run_config.interface.generator_mode == "G2" and pipeline.trainer.config.gamma == 1.0
        assert pipeline.runtime_sumocfg_path is None, "no shared runtime config"
        interface = pipeline.run_config.interface
        assert (interface.max_simulation_steps, interface.loop_window) == (4000, 12)
        assert interface.route_executor == "matched"
        assert pipeline.min_policy_decisions == 800 and pipeline.max_episodes_per_update == 4
        assert set(interface.edge_embeddings) == set(pipeline.connection_info.edge_list)
        with pytest.raises(ValueError, match="matched"):
            pipeline_factory(f3_cadence=True, live_eta=True)

    def test_command_line(self):
        parse = train_rl.build_parser().parse_args
        args = parse(["--reward-mode", "clean", "--schema-version", "v2", "--generator-mode", "G2", "--enable-live-eta",
                      "--first-meaningful-branch", "--enable-f3-cadence", "--popart", "--min-policy-decisions", "9",
                      "--max-episodes-per-update", "2", "--seed", "1", "--torch-seed", "2", "--backend", "traci",
                      "--allow-backend-fallback", "--disable-detour-throttle", "--disable-route-balance",
                      "--disable-tail-delay-penalty"])
        assert args.popart is True and args.min_policy_decisions == 9 and args.torch_seed == 2
        assert parse([]).reward_mode == "legacy" and parse([]).popart is None
        for bad in (["--enable-f3-cadence", "--enable-live-eta"], ["--reward-mode", "clean", "--enable-f3-cadence"]):
            with pytest.raises(SystemExit):
                train_rl.main(bad)


# ==========================================================================
# No positional access to candidate features
# ==========================================================================
def positional_feature_reads(source):
    """Lines that index a feature vector by position, also through a local variable."""
    tree = ast.parse(source)

    def is_vector(node, aliases):
        for child in ast.walk(node):
            if isinstance(child, ast.Attribute) and child.attr in ("features", "feats"):
                return True
            if isinstance(child, ast.Name) and (child.id in ("features", "feats", "feat") or child.id in aliases):
                return True
        return False

    lines = set()
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.Lambda))] + [tree]
    for function in functions:
        aliases = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and any(
                    isinstance(c, ast.Attribute) and c.attr == "features" for c in ast.walk(node.value)):
                aliases |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(function):
            if isinstance(node, ast.Subscript) and is_vector(node.value, aliases):
                if not (isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
                    lines.add(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize("path", [
    "core/rl_training_pipeline.py", "controller/MAPPOController.py", "core/coordination_throttle.py"])
def test_no_positional_feature_access(path):
    assert positional_feature_reads((REPO / path).read_text(encoding="utf-8-sig")) == []


@pytest.mark.parametrize("source,found", [
    ("x = features[7]", True), ("x = c.features[i]", True), ("x = np.asarray(c.features).reshape(-1)[7]", True),
    ("def f(c):\n    v = np.asarray(c.features)\n    return v[7]", True), ("x = c.features[2:4]", True),
    ("x = values['eta_delta']", False), ("x = candidate_features[int(i)]", False)])
def test_the_lint_itself(source, found):
    assert bool(positional_feature_reads(source)) is found


# ==========================================================================
# Live ETA: expected red-light wait
# ==========================================================================
NET_XML = """<net version="1.16" junctionCornerDetail="5">
    <location netOffset="0,0" convBoundary="0,0,300,0" origBoundary="0,0,300,0" projParameter="!"/>
    <edge id="A" from="a" to="b"><lane id="A_0" index="0" speed="10" length="100" shape="0,0 100,0"/></edge>
    <edge id="B" from="b" to="c"><lane id="B_0" index="0" speed="10" length="100" shape="100,0 200,0"/></edge>
    <edge id="D" from="c" to="d"><lane id="D_0" index="0" speed="10" length="100" shape="200,0 300,0"/></edge>
    <tlLogic id="b" type="static" programID="0" offset="0">
        <phase duration="30" state="G"/><phase duration="5" state="y"/><phase duration="55" state="r"/>
    </tlLogic>
    <junction id="a" type="dead_end" x="0" y="0" incLanes="" intLanes="" shape="0,0"/>
    <junction id="b" type="traffic_light" x="100" y="0" incLanes="A_0" intLanes="" shape="100,0"/>
    <junction id="c" type="priority" x="200" y="0" incLanes="B_0" intLanes="" shape="200,0"/>
    <junction id="d" type="dead_end" x="300" y="0" incLanes="D_0" intLanes="" shape="300,0"/>
    <connection from="A" to="B" fromLane="0" toLane="0" tl="b" linkIndex="0" dir="s" state="O"/>
    <connection from="B" to="D" fromLane="0" toLane="0" dir="s" state="M"/>
</net>"""
RED_WAIT = 0.5 * (1 - 30 / 90) ** 2 * 90  # 20 s


@pytest.fixture
def signal_net(tmp_path):
    import sumolib
    path = tmp_path / "signal.net.xml"
    path.write_text(NET_XML)
    return SimpleNamespace(
        full=sumolib.net.readNet(str(path), withPrograms=True), plain=sumolib.net.readNet(str(path)))


class TestSignalDelay:
    def estimator(self, net, include_signal_delay=True, **config):
        config["include_signal_delay"] = include_signal_delay
        return LiveETAEstimator(net=net, config=LiveETAConfig(**config))

    def delay(self, net, queue, **config):
        estimator = self.estimator(net, **config)
        for now in range(1, 31):
            estimator.update(now, edge_observations={"A": EdgeObservation(10.0, 0, 0)},
                             lane_halting={"A_0": queue, "B_0": 0}, discharges={})
        return estimator.queue_delay("A", "B")[0]

    def test_webster_uniform_delay(self, signal_net):
        network = LaneNetwork(net=signal_net.full)
        assert network.green_share("A", "B") == pytest.approx(1 / 3)
        assert network.signal_delay("A", "B") == pytest.approx(RED_WAIT) == pytest.approx(20.0)
        assert network.signal_delay("B", "D") == 0.0  # No signal.

    def test_off_by_default(self):
        assert LiveETAConfig().include_signal_delay is False

    def test_empty_road(self, signal_net):
        assert self.delay(signal_net.full, 0) == pytest.approx(RED_WAIT)
        assert self.delay(signal_net.full, 0, include_signal_delay=False) == 0.0

    def test_blend_never_double_counts(self, signal_net):
        previous = 0.0
        for queue in range(0, 13):
            plain = self.delay(signal_net.full, queue, include_signal_delay=False)
            blended = self.delay(signal_net.full, queue)
            assert max(plain, RED_WAIT) <= blended + 1e-9 <= plain + RED_WAIT + 2e-9
            assert blended >= previous
            previous = blended
        assert plain > 5 * RED_WAIT and blended == pytest.approx(plain, rel=0.01)

    def test_paths_and_searches_agree(self, signal_net):
        estimator = self.estimator(signal_net.full)
        eta, _ = estimator.path_eta(["A", "B", "D"])
        assert eta == pytest.approx(30 + RED_WAIT)
        assert estimator.arc_cost("A", "B") + estimator.arc_cost("B", "D") == pytest.approx(eta - 10)

    def test_warns_if_the_programs_are_missing(self, signal_net):
        with pytest.warns(RuntimeWarning, match="withPrograms"):
            estimator = self.estimator(signal_net.plain)
        assert estimator.queue_delay("A", "B")[0] == 0.0


def child_environment():
    return dict(os.environ, PYTHONPATH=str(REPO), PYTHONHASHSEED="0", OMP_NUM_THREADS="1")


def test_live_eta_calibration_on_three_dev_seeds(tmp_path):
    """The variant with red-light waiting against the default, on seeds 30000-30002.

    It improves level and slope, but it stays off by default because it made routing worse.
    The live ETA is not calibrated in either variant: under A0t the slope is below 0.7, and
    both traffic regimes must pass. This test must not be used to tune the estimator.
    """
    process = subprocess.run(
        [sys.executable, "eval_suite.py", "--mode", "dev-cal", "--arms", "A0t", "A4-G2", "--seeds", "30000", "30001",
         "30002", "--include-signal-delay", "--workers", "4", "--output-dir", str(tmp_path / "out")],
        cwd=REPO, env=child_environment(), capture_output=True, text=True, timeout=300)
    assert process.returncode == 0, process.stdout[-2000:] + process.stderr[-2000:]
    report = json.loads((tmp_path / "out" / "results.json").read_text())["report"]
    assert not report["problems"]
    before = {
        "A0t": dict(spearman=0.787, slope=0.492, low=-0.585, medium=-0.452),
        "A4-G2": dict(spearman=0.778, slope=0.786, low=-0.493, medium=-0.399),
    }
    for arm, old in before.items():
        live = report["calibration"]["arms"][arm]["route_followed"]["eta_live_s"]
        assert live["n"] > 2000
        assert live["spearman"] > old["spearman"]
        assert abs(math.log(live["slope"])) < abs(math.log(old["slope"]))
        for tercile in ("low", "medium"):
            assert abs(live["median_relative_bias"][tercile]) < 0.6 * abs(old[tercile])
    arms = report["calibration"]["arms"]
    assert arms["A4-G2"]["passes"] and arms["A0t"]["criteria"]["slope"] is False
    assert report["calibration"]["calibrated"] is False
    for arm in arms.values():
        assert arm["ranking"]["eta_live_s"]["ranking_pairs"] > 1000 and arm["ranking"]["coverage"] > 0.4


# ==========================================================================
# Training and deployment see and do the same
# ==========================================================================
class TestParity:
    def probe(self, mode, tmp_path):
        process = subprocess.run([sys.executable, "test/clean_rollout_probe.py", mode, str(tmp_path)],
                                 cwd=REPO, env=child_environment(), capture_output=True, text=True, timeout=300)
        lines = [line for line in process.stdout.splitlines() if line.startswith("PROBE ")]
        assert process.returncode == 0 and lines, process.stdout[-2000:] + process.stderr[-2000:]
        return json.loads(lines[-1][6:])

    @pytest.mark.parametrize("mode", ["clean", "full"])
    def test_clean_training_equals_deployment_of_its_checkpoint(self, mode, tmp_path):
        result = self.probe(mode, tmp_path)
        assert result["nodes"] == result["replayed"] > 100
        assert result["genuine"] > 50 and result["steps_with_decisions"] > 50
        assert result["identity_mismatches"] == result["mask_mismatches"] == result["greedy_mismatch"] == 0
        assert result["largest_observation_gap"] <= 1e-6
        assert result["probability_gap"] <= 1e-6
        assert result["installed_routes_equal"] and result["costs_equal"] and result["metrics_equal"]
        assert result["conservation_error"] < 1e-9
        if mode == "clean":
            assert result["routes_installed"] > 10

    def test_legacy_encoders_and_candidates_agree(self, tmp_path):
        result = self.probe("junction", tmp_path)
        assert result["states"] > 100
        assert result["largest_state_gap"] <= 1e-6
        assert result["largest_feature_gap"] <= 1e-6

    def test_legacy_training_sees_the_time_feature_of_schema_v2(self, tmp_path):
        result = self.probe("junction-v2", tmp_path)
        assert result["candidates"] > 100 and result["latest"] < result["earliest"] - 0.02
        assert result["largest_time_gap"] <= 2 / 4000  # Deployment uses the same step count.
