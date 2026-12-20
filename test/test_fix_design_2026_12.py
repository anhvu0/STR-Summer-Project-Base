"""Regression tests for docs/fix_design_2026-12.md (plan.md R10 episode keying, controller integrity)."""
import numpy as np
import pytest

from core.mappo import MAPPOConfig, MAPPOTrainer, MAPPOTransition
from core.vehicle_outcomes import IntegrityError, check_controller_integrity

OBS = 4


def _t(reward, value, done, episode, vid="v1", critic_only=False):
    z = np.zeros((1, OBS), dtype=np.float32)
    meta = {"vehicle_id": vid}
    if episode is not None:
        meta["episode_id"] = episode
    return MAPPOTransition(
        observation=z, central_observation=z, action=0, action_mask=np.ones(2, dtype=np.float32),
        log_prob=0.0, value=value, reward=reward, next_observation=z, next_central_observation=z,
        done=done, metadata=meta, critic_only=critic_only,
    )


def _advantages(trainer, buffer):
    trainer.buffer = list(buffer)
    rewards = np.array([t.reward for t in buffer], dtype=np.float32)
    values = np.array([t.value for t in buffer], dtype=np.float32)
    next_values = np.full(len(buffer), 0.5, dtype=np.float32)
    dones = np.array([t.done for t in buffer], dtype=np.float32)
    steps = np.ones(len(buffer), dtype=np.float32)
    adv, _ = trainer._compute_gae(rewards, values, next_values, dones, steps)
    return adv


def _trainer():
    return MAPPOTrainer(OBS, OBS, 2, config=MAPPOConfig())


def test_gae_does_not_chain_a_vehicle_id_across_episodes():
    # Episode 0 leaves veh v1 without a terminal flag (credit never patched); a retained buffer
    # then holds episode 1, which reuses the ID. Episode 0's advantages must not see episode 1.
    trainer = _trainer()
    ep0 = [_t(-1.0, 0.2, False, 0), _t(-1.0, 0.3, False, 0)]
    ep1 = [_t(+9.0, 0.1, False, 1), _t(+9.0, 0.1, True, 1)]
    alone = _advantages(trainer, ep0)
    mixed = _advantages(trainer, ep0 + ep1)
    np.testing.assert_allclose(mixed[:2], alone, rtol=0, atol=1e-6)


def test_gae_unchanged_when_buffer_holds_one_episode():
    trainer = _trainer()
    buf = [_t(-1.0, 0.2, False, 3), _t(-2.0, 0.3, True, 3), _t(0.5, 0.1, True, 3, vid="v2")]
    stamped = _advantages(trainer, buf)
    unstamped = _advantages(trainer, [_t(t.reward, t.value, t.done, None, t.metadata["vehicle_id"]) for t in buf])
    np.testing.assert_allclose(stamped, unstamped, rtol=0, atol=1e-7)


def test_missing_episode_stamp_raises_when_required():
    trainer = _trainer()
    trainer.require_episode_stamp = True
    with pytest.raises(RuntimeError):
        _advantages(trainer, [_t(-1.0, 0.2, True, None)])


HEALTHY_MAPPO = {
    "decision_requests": 100, "decisions_returned": 100,
    "controller_runtime_metrics": {"epoch_boundaries": 50, "candidate_epochs": 50,
                                   "multi_candidate_epochs": 30, "actor_applied_epochs": 50},
}


def test_healthy_mappo_run_passes():
    check_controller_integrity(HEALTHY_MAPPO, "mappo")


@pytest.mark.parametrize("field", ["candidate_epochs", "actor_applied_epochs"])
def test_mappo_zero_counter_fails(field):
    stats = dict(HEALTHY_MAPPO, controller_runtime_metrics=dict(HEALTHY_MAPPO["controller_runtime_metrics"], **{field: 0}))
    with pytest.raises(IntegrityError):
        check_controller_integrity(stats, "mappo")


def test_single_candidate_epochs_are_a_note_not_a_failure():
    # A corridor where every epoch offers one candidate is legitimate (impl review round 1).
    stats = dict(HEALTHY_MAPPO, controller_runtime_metrics=dict(
        HEALTHY_MAPPO["controller_runtime_metrics"], multi_candidate_epochs=0))
    notes = check_controller_integrity(stats, "mappo")
    assert any("two or more" in n for n in notes)


def test_mappo_that_never_reaches_an_epoch_fails():
    # A controller that returns nothing never counts an epoch boundary.
    stats = {"decision_requests": 100, "decisions_returned": 0, "controller_runtime_metrics": {}}
    with pytest.raises(IntegrityError):
        check_controller_integrity(stats, "mappo")


def test_dijkstra_that_returns_nothing_fails():
    with pytest.raises(IntegrityError):
        check_controller_integrity({"decision_requests": 10, "decisions_returned": 0}, "dijkstra_distance")


def test_traveltime_dijkstra_without_live_weights_fails():
    stats = {"decision_requests": 10, "decisions_returned": 10,
             "controller_runtime_metrics": {"dynamic_weight_reads": 0}}
    with pytest.raises(IntegrityError):
        check_controller_integrity(stats, "dijkstra_traveltime")
    stats["controller_runtime_metrics"]["dynamic_weight_reads"] = 5
    check_controller_integrity(stats, "dijkstra_traveltime")


@pytest.mark.parametrize("bad", [{"aborted": True}, {"outcome_vanished": 1}])
def test_aborted_or_vanished_run_fails_for_any_arm(bad):
    with pytest.raises(IntegrityError):
        check_controller_integrity(dict(HEALTHY_MAPPO, **bad), "other")


def test_controller_never_consulted_fails():
    stats = {"decision_requests": 0, "decisions_returned": 0, "outcome_intended": 10, "outcome_never_inserted": 0,
             "controller_runtime_metrics": {}}
    for arm in ("mappo", "dijkstra_distance", "dijkstra_traveltime"):
        with pytest.raises(IntegrityError):
            check_controller_integrity(stats, arm)
    check_controller_integrity(stats, "no_control")


def _analysis():
    import importlib.util, os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "Selfless_routing", "reproduce", "analyze_attribution.py")
    spec = importlib.util.spec_from_file_location("analyze_attribution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_holm_adjustment_matches_hand_computation():
    mod = _analysis()
    # p sorted: 0.01 (x3), 0.02 (x2 -> 0.04), 0.04 (x1); monotone step-down
    assert mod.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    adj = mod.holm([0.5, float("nan"), 0.01])
    assert adj[0] == pytest.approx(0.5) and adj[2] == pytest.approx(0.02) and np.isnan(adj[1])


def test_one_sided_direction_is_named_faster():
    from scipy import stats
    faster = [-5.0, -3.0, -4.0, -6.0, -2.0, -7.0, -1.0, -8.0]
    assert stats.wilcoxon(faster, alternative="less").pvalue < 0.01
    assert stats.wilcoxon([-x for x in faster], alternative="less").pvalue > 0.99
    assert _analysis().rank_biserial(faster) == pytest.approx(-1.0)
