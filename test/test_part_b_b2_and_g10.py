"""Part B: the attention actor (stage S3c, B2) and the queue externality with its replays (S2b, G1-0)."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:  # core.Util exits without it.
    import sumo
    os.environ["SUMO_HOME"] = sumo.SUMO_HOME

import torch  # noqa: E402

from core.externality import (  # noqa: E402
    ACCEPTED, REJECTED, RETAINED, ExternalityLog, ReceiverTopology, VehicleState, fifo_entries, removal_gains,
)
from core.live_eta import _Link  # noqa: E402
from core.mappo import (  # noqa: E402
    CandidateAttentionScorer, MAPPOActor, MAPPOConfig, MAPPOTrainer, _masked_logits, describe_checkpoint,
    load_mappo_checkpoint,
)
from core.provenance import OutputContainmentError, require_contained_output, sha256_file  # noqa: E402
from tools import part_b_eval as pe  # noqa: E402
from tools import part_b_replay as pr  # noqa: E402
from tools.stats_protocol import SeedProtocolError  # noqa: E402

FIXED_NET = "configurations/maps/simple_nyc_fixed.net.xml"
CHECKPOINT = "configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt"
CPU = torch.device("cpu")
BASE, K, D = 113, 4, 22  # Sizes of the champion: 201 = 113 + 4 * 22.


@pytest.fixture(autouse=True)
def in_repo(monkeypatch):
    monkeypatch.chdir(REPO)


def run_python(code, *args, **env):
    """The SUMO backend can be chosen once per process, so simulations never run in this one."""
    done = subprocess.run(
        [sys.executable, "-B", "-c", code, *map(str, args)], cwd=REPO, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", **env))
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[7:])


# ==========================================================================
# B2: the scorer
# ==========================================================================
def parameters(module):
    return sum(p.numel() for p in module.parameters())


def attention_actor(seed=0):
    torch.manual_seed(seed)
    return MAPPOActor(BASE + K * D, K, (256, 128), D, "attention").eval()


def observation(count, seed=0):
    """One observation with ``count`` candidates; the rest is padding."""
    values = np.random.default_rng(seed).normal(size=BASE + K * D).astype(np.float32)
    values[BASE + count * D:] = 0.0
    return torch.as_tensor(values).reshape(1, -1)


def mask(*valid):
    return torch.tensor([[i in valid for i in range(K)]])


def test_b2_has_as_many_parameters_as_the_mlp():
    attention, mlp = attention_actor(), MAPPOActor(BASE + K * D, K, (256, 128), D)
    assert (parameters(attention), parameters(mlp)) == (67865, 67841)
    assert parameters(CandidateAttentionScorer(BASE + D)) == 67865


def test_b2_is_permutation_equivariant():
    actor, x = attention_actor(), observation(K)
    order = [2, 0, 3, 1]
    routes = x[:, BASE:].reshape(1, K, D)
    permuted = torch.cat((x[:, :BASE], routes[:, order].reshape(1, -1)), dim=1)
    with torch.no_grad():
        assert torch.allclose(actor(permuted), actor(x)[:, order], atol=1e-5)
        scorer, inputs = actor.candidate_scorer, torch.randn(3, K, BASE + D)
        valid = torch.tensor([[1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.bool)
        assert torch.allclose(scorer(inputs[:, order], valid[:, order]), scorer(inputs, valid)[:, order], atol=1e-5)


def test_b2_compares_candidates_and_the_mlp_does_not():
    x = observation(K)
    changed = x.clone()
    changed[0, BASE + D:BASE + 2 * D] += 1.0  # Only candidate 1.
    with torch.no_grad():
        attention = attention_actor()
        assert not torch.allclose(attention(x)[0, 0], attention(changed)[0, 0], atol=1e-5)
        mlp = MAPPOActor(BASE + K * D, K, (256, 128), D)
        assert torch.equal(mlp(x)[0, [0, 2, 3]], mlp(changed)[0, [0, 2, 3]])


def test_b2_ignores_padding():
    scorer = attention_actor().candidate_scorer
    inputs, valid = torch.randn(2, K, BASE + D, requires_grad=True), torch.tensor([[1, 1, 0, 0]] * 2).bool()
    scores = scorer(inputs, valid)
    noise = inputs.detach().clone()
    noise[:, 2:] = 1.0e3
    assert torch.equal(scorer(noise, valid)[:, :2], scores[:, :2])
    assert torch.allclose(scorer(inputs[:, :2], valid[:, :2]), scores[:, :2], atol=1e-5), "nor does K matter"
    scores[:, :2].sum().backward()
    assert torch.all(inputs.grad[:, 2:] == 0) and torch.any(inputs.grad[:, :2] != 0)


def test_b2_scores_a_single_candidate():
    with torch.no_grad():
        logits = attention_actor()(observation(1), mask(0))
    assert torch.isfinite(logits).all()
    assert _masked_logits(logits, mask(0)).argmax().item() == 0


def test_b2_requires_that_the_mask_matches_the_candidates():
    actor, x = attention_actor(), observation(2)
    with torch.no_grad():
        assert torch.equal(actor(x, mask(0, 1)), actor(x)), "without a mask, padding is recognized"
        for wrong in (mask(0), mask(0, 1, 2)):
            with pytest.raises(ValueError, match="does not match"):
                actor(x, wrong)


def bare_policy(actor, config, deterministic=True):
    """``_act_route`` of a deployed policy, without a net."""
    from controller.MAPPOController import MAPPOPolicy
    policy = MAPPOPolicy.__new__(MAPPOPolicy)
    policy.actor, policy.device, policy.model_config, policy.route_k = actor, CPU, config, K
    policy.deterministic, policy._rng = deterministic, np.random.default_rng(0)
    return policy


@pytest.mark.parametrize("arch", ["mlp", "attention"])
def test_a_mask_without_any_action_is_refused_everywhere(arch):
    config = MAPPOConfig(actor_arch=arch, route_candidate_feature_dim=D)
    trainer = MAPPOTrainer(BASE + K * D, 5, K, config, CPU)
    x, nothing = observation(0), mask()
    with torch.no_grad():
        logits = trainer.actor(x, nothing)
    assert torch.isfinite(logits).all(), "the scorer itself is safe"
    message = "allows no action"
    with pytest.raises(ValueError, match=message):
        _masked_logits(logits, nothing)
    with pytest.raises(ValueError, match=message):
        trainer.select_action(x.numpy(), [], np.zeros(5))
    with pytest.raises(ValueError, match=message):
        trainer._policy_logits(x, nothing.float(), torch.zeros(1, K))
    for deterministic in (True, False):
        policy = bare_policy(trainer.actor, config, deterministic)
        for none_valid in ([], [K, K + 3]):
            with pytest.raises(ValueError, match=message):
                policy._act_route(x.numpy(), none_valid)


@pytest.mark.parametrize("arch", ["mlp", "attention"])
def test_training_and_deployment_give_the_same_logits(arch):
    config = MAPPOConfig(actor_arch=arch, route_candidate_feature_dim=D)
    trainer = MAPPOTrainer(BASE + K * D, 5, K, config, CPU)
    policy = bare_policy(trainer.actor, config)
    for count in range(1, K + 1):
        x = observation(count, seed=count).numpy()
        selection = trainer.select_action(x, range(count), np.zeros(5), deterministic=True)
        action, logits = policy._act_route(x, range(count))
        assert action == selection.action < count
        assert np.array_equal(logits, selection.masked_logits)


# ==========================================================================
# B2: configuration and checkpoints
# ==========================================================================
def test_actor_arch_is_checked():
    assert MAPPOConfig().actor_arch == "mlp"
    with pytest.raises(ValueError, match="actor_arch"):
        MAPPOConfig(actor_arch="transformer")
    with pytest.raises(ValueError, match="route_candidate_feature_dim"):
        MAPPOTrainer(10, 5, 4, MAPPOConfig(actor_arch="attention"), CPU)


def test_actor_arch_is_not_part_of_the_model_interface():
    from core.run_config import ModelInterfaceConfig
    assert "actor_arch" not in ModelInterfaceConfig.__dataclass_fields__


def test_train_rl_and_the_run_identity_know_the_architecture(tmp_path):
    import train_rl
    from core.rl_training_pipeline import RLTrainingPipeline
    parse = train_rl.build_parser().parse_args
    assert parse([]).actor_arch == "mlp" and parse(["--actor-arch", "attention"]).actor_arch == "attention"
    for arch in ("mlp", "attention"):
        pipeline = RLTrainingPipeline(
            "configurations/fixed/myconfig_fixed.sumocfg", str(tmp_path / arch / "policy.pt"), reward_mode="clean",
            target_pattern=2, schema_version="v2", live_eta=True, mappo_config=MAPPOConfig(actor_arch=arch))
        assert pipeline.run_identity()["actor_arch"] == arch
        assert pipeline.trainer.actor.actor_arch == arch, "also after the pipeline has set the feature size"


def filled_trainer(arch):
    torch.manual_seed(1)
    trainer = MAPPOTrainer(BASE + K * D, 5, K, MAPPOConfig(
        actor_arch=arch, route_candidate_feature_dim=D, critic_hidden_sizes=(16,), update_epochs=2,
        minibatch_size=16, min_transitions_per_update=8, max_kl_rollback=None), CPU)
    rng = np.random.default_rng(3)
    for number in range(48):
        x, central = observation(1 + number % K, seed=number).numpy(), rng.normal(size=5)
        s = trainer.select_action(x, range(1 + number % K), central)
        trainer.record_transition(
            observation=x, central_observation=central, action=s.action, action_mask=s.action_mask,
            log_prob=s.log_prob, value=s.value, reward=float(rng.normal()), next_observation=x,
            next_central_observation=central, done=True, old_probs=s.probs)
    return trainer


def test_b2_trains_and_survives_saving(tmp_path):
    trainer, path = filled_trainer("attention"), str(tmp_path / "policy.pt")
    before = [p.detach().clone() for p in trainer.actor.parameters()]
    assert trainer.update() == 48 and trainer.last_actor_steps > 0
    assert all(not torch.equal(a, b) for a, b in zip(before, trainer.actor.parameters())), "every layer learns"
    trainer.save_checkpoint(path)
    actor, _, checkpoint = load_mappo_checkpoint(path, CPU)
    assert actor.actor_arch == checkpoint["config"]["actor_arch"] == describe_checkpoint(path)["actor_arch"]
    assert isinstance(actor.candidate_scorer, CandidateAttentionScorer)
    with torch.no_grad():
        assert torch.equal(actor(observation(3), mask(0, 1, 2)), trainer.actor(observation(3), mask(0, 1, 2)))
    checkpoint["config"]["actor_arch"] = "mlp"
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError):
        load_mappo_checkpoint(path, CPU)


def test_old_checkpoints_load_as_before():
    digest = sha256_file(CHECKPOINT)
    actor, _, checkpoint = load_mappo_checkpoint(CHECKPOINT, CPU)
    info = describe_checkpoint(CHECKPOINT)
    assert "actor_arch" not in checkpoint["config"] and actor.actor_arch == info["actor_arch"] == "mlp"
    assert parameters(actor) == 67841
    assert info["interface_hash"] == pr.CHAMPION_INTERFACE_HASH

    # The network as it was computed before there was a choice.
    state = checkpoint["actor_state_dict"]
    x = torch.cat([observation(K, seed=s) for s in range(8)])
    h = torch.cat((x[:, None, :BASE].expand(-1, K, -1), x[:, BASE:].reshape(-1, K, D)), dim=-1).reshape(8 * K, -1)
    for layer in (0, 2, 4):
        name = "candidate_scorer.{}.".format(layer)
        h = torch.nn.functional.linear(h, state[name + "weight"], state[name + "bias"])
        h = torch.relu(h) if layer < 4 else h
    with torch.no_grad():
        assert torch.equal(actor(x), h.reshape(8, K))
        assert torch.equal(actor(x, torch.ones(8, K, dtype=torch.bool)), actor(x))
    assert sha256_file(CHECKPOINT) == digest


@pytest.fixture(scope="module")
def fixed_net():
    import sumolib
    return sumolib.net.readNet(str(REPO / FIXED_NET), withPrograms=True)


@pytest.mark.parametrize("arch", ["mlp", "attention"])
def test_randomize_actor_resets_everything(arch, tmp_path, fixed_net, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # A GPU has another random stream.
    from controller.MAPPOController import MAPPOPolicy
    from core.run_config import RUN_CONFIG_KEY
    from core.Util import ConnectionInfo
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    trainer = MAPPOTrainer(saved["state_size"], saved["central_observation_size"], K,
                           MAPPOConfig(actor_arch=arch, route_candidate_feature_dim=D), CPU)
    with torch.no_grad():
        for parameter in trainer.actor.parameters():
            parameter.add_(7.0)
    path = str(tmp_path / "policy.pt")
    trainer.save_checkpoint(path, run_config=saved[RUN_CONFIG_KEY])
    policy = MAPPOPolicy({}, ConnectionInfo(FIXED_NET), path, net=fixed_net, randomize_actor=True, randomize_seed=5)

    # The procedure of the archived A6 runs: the linear layers alone, in order.
    torch.manual_seed(5)
    norms = 0
    for module in policy.actor.candidate_scorer.modules():
        if isinstance(module, torch.nn.Linear):
            expected = torch.empty(module.weight.shape)
            torch.nn.init.kaiming_uniform_(expected, a=math.sqrt(5))
            assert torch.equal(module.weight, expected)
            assert torch.all(module.bias == 0)
        elif isinstance(module, torch.nn.LayerNorm):
            norms += 1
            assert torch.all(module.weight == 1) and torch.all(module.bias == 0)
    assert norms == (2 if arch == "attention" else 0)


SMOKE = """
import csv, json, sys, tempfile
from core.provenance import resolve_traci_backend, seed_all_rngs
resolve_traci_backend("libsumo", install=True)
seed_all_rngs(11)
sys.path.insert(0, "test")
from clean_rollout_probe import NET, build_pipeline
from controller.MAPPOController import MAPPOPolicy
from core.clean_training import CleanTrainingLoop
from core.ledger_runner import Scenario, run_scenario
from core.mappo import MAPPOConfig, describe_checkpoint
work = sys.argv[1]
pipeline = build_pipeline(
    work, reward_mode="legacy", route_executor="matched", episodes=2, schema_version="v2", live_eta=True,
    first_meaningful_branch=True, min_policy_decisions=20, run_seed=3,
    mappo_config=MAPPOConfig(actor_arch="attention", popart=True, minibatch_size=32))
loop = CleanTrainingLoop(pipeline)
loop.run()
with open(loop.episodes_csv, newline="") as handle:
    episodes = list(csv.DictReader(handle))
scenario = Scenario(pipeline.sumocfg_path, loop.net_path, 60, 30, 2, 0.5)
with tempfile.TemporaryDirectory(dir=work) as run_dir:
    run = run_scenario(scenario, loop.scenario_seed(0), run_dir, pipeline.connection_info,
                       lambda vehicles: MAPPOPolicy(vehicles, pipeline.connection_info, pipeline.model_output_path,
                                                    net_xml_file=NET), loop.config.protocol)
print("RESULT " + json.dumps({
    "status": [e["status"] for e in episodes], "steps": [int(e["actor_steps_accepted"] or 0) for e in episodes],
    "checkpoint": describe_checkpoint(pipeline.model_output_path), "deployed_arch": run.controller.actor.actor_arch,
    "decisions": run.controller._executor.metrics["decisions_with_choice"], "cost": run.summary()["mean_cost"],
    "logged_arch": sorted({json.loads(line)["actor_arch"] for line in open(loop.provenance_path)})}))
"""


def test_b2_smoke_two_episodes_then_deployment(tmp_path):
    """Real masks are checked against the padding in every forward pass, in training and in deployment."""
    result = run_python(SMOKE, tmp_path)
    assert result["status"] == ["ok", "ok"], "a mask mismatch would discard the episode"
    assert sum(result["steps"]) > 0
    assert result["checkpoint"]["actor_arch"] == result["deployed_arch"] == "attention"
    assert result["checkpoint"]["training"]["actor_arch"] == "attention" and result["logged_arch"] == ["attention"]
    assert result["decisions"] > 0 and result["cost"] > 0


# ==========================================================================
# Externality: a small network
# ==========================================================================
#   o -> a -> r -> t      b -> r      a and b have no common green phase at r
#        a -> s -> t      c -> s      c has no signal, so a and c share the server of s
class FakeNetwork:
    """The parts of ``LaneNetwork`` that the topology reads. Held from 8 s after entering an edge."""

    def __init__(self):
        links = [("o", "a", "", -1), ("a", "r", "J", 0), ("b", "r", "J", 1), ("a", "s", "J", 0), ("c", "s", "", -1),
                 ("r", "t", "", -1), ("s", "t", "", -1)]
        self._links = {(x, y): [_Link(x + "_0", "s", tls, index, y + "_0")] for x, y, tls, index in links}
        self._programs = {"J": [(30.0, "Gr"), (3.0, "yr"), (30.0, "rG")]}
        self.serving_lanes = {movement: (movement[0] + "_0",) for movement in self._links}
        edges = {edge for movement in self._links for edge in movement}
        self.length, self.edge_lanes = dict.fromkeys(edges, 50.0), {e: (e + "_0",) for e in edges}

    def free_flow_time(self, edge):
        return 5.0


HELD_AFTER = 8
VIA_R, VIA_S = ("o", "a", "r", "t"), ("o", "a", "s", "t")
Trip = namedtuple("Trip", "held crosses approach receiver leaves")
Trip.__new__.__defaults__ = ("a", "r", 10 ** 6)


def new_log(controlled, horizon=4000):
    return ExternalityLog(ReceiverTopology(network=FakeNetwork()), controlled, horizon)


def commit(log, vid, time=-100.0, **changes):
    """A decision that keeps the route through r although one through s is on offer."""
    options = dict(offered_routes=(VIA_R, VIA_S), executed_choice=0, status=RETAINED, held_route=VIA_R)
    return log.record_decision(vid, time, **{**options, **changes})


def play(log, trips, start, end, teleports=(), full=(), each=lambda second: None):
    """Drive the log. Every vehicle waits on its approach until ``crosses`` and then stays on the receiver."""
    teleports = dict(teleports)
    for u in range(start, end + 1):
        gone = {vid for vid, at in teleports.items() if at <= u}
        vehicles = {}
        for vid, trip in trips.items():
            if vid in gone or not trip.held - HELD_AFTER <= u < trip.leaves:
                continue
            waiting = u < trip.crosses
            vehicles[vid] = VehicleState((trip.approach if waiting else trip.receiver) + "_0",
                                         trip.receiver if waiting else "t")
        log.observe(u, vehicles, teleported=[vid for vid, at in teleports.items() if at == u],
                    arrived=[vid for vid, trip in trips.items() if trip.leaves == u and vid not in gone],
                    is_full=lambda receiver: u in full)
        each(u)
    return log


def test_servers_follow_the_signal_phases():
    topology = ReceiverTopology(network=FakeNetwork())
    servers = {s.server_id: s.approaches for s in topology.servers.values()}
    assert servers["r_0#0"] == ("a",) and servers["r_0#1"] == ("b",), "never green together"
    assert servers["s_0#0"] == ("a", "c"), "an approach without a signal can always go"
    assert set(topology.multi_feeder_receivers) == {"r_0", "s_0", "t_0"}
    assert topology.feasible_receivers(VIA_R) == {"a_0", "r_0", "t_0"}
    assert topology.active_server("a_0", "r").server_id == "r_0#0"
    assert topology.active_server("a_0", None) is None and topology.active_server("a_0", "b") is None


# ==========================================================================
# T1-2: Lemma 2
# ==========================================================================
def augmented_cost(log, vid, since, horizon, phi, beta, extra=0.0, failed=None, arrived=None, stalled=0):
    """-R/c of Plan v3, section 5.3, at gamma = 1. Kept here on purpose: there is no such reward yet."""
    charge = beta * log.booked(vid).value
    if failed is None:
        return arrived - since + extra * stalled + charge
    return failed - since + extra * stalled + charge + (1 + phi + extra) * (horizon - failed)


def test_t1_2_astras_counterexample():
    def world():
        log = new_log("ij")
        commit(log, "i", 3000.0)
        return log, {"i": Trip(3850, 3900), "j": Trip(3860, 3991)}

    log, trips = world()
    play(log, trips, 3840, 4000, teleports={"i": 3990})
    assert log.booked("i").value == 90
    assert augmented_cost(log, "i", 3900, 4000, 1, 1, failed=3990) == 200
    log, trips = world()
    play(log, dict(trips, i=trips["i"]._replace(leaves=3999)), 3840, 4000)
    assert log.booked("i").value == 91
    assert augmented_cost(log, "i", 3900, 4000, 1, 1, arrived=3999) == 190


@pytest.mark.parametrize("case", ["gap during red", "background first", "full receiver", "one second before"])
def test_t1_2_fixed_cases(case):
    log = new_log("ij")
    commit(log, "i")
    trips, options, expected = {"i": Trip(0, 10), "j": Trip(5, 70)}, {}, 60
    if case == "background first":
        trips["x"] = Trip(2, 30)  # Longest held until 30, and nobody pays for its delay.
        expected = 40
    elif case == "full receiver":
        options, expected = {"full": range(20, 45)}, 35
    elif case == "one second before":
        options, expected = {"teleports": {"i": 69}}, 59
    play(log, trips, -8, 100, **options)
    assert log.booked("i").value == expected
    assert log.charges_of("i")[0].full_seconds == (25 if case == "full receiver" else 0)


def random_trips(rng, end, names):
    """A queue in front of r with random service, and an i that crosses early on."""
    trips, crossed = {}, 0
    for ready, vid in sorted((int(rng.integers(0, end)), vid) for vid in names):
        crossed = max(crossed, ready) + int(rng.integers(1, 25))
        trips[vid] = Trip(ready, crossed, "a" if rng.random() < 0.8 else "b", "r")
    return trips


def test_t1_2_failing_never_pays_on_random_histories():
    rng, horizon, strict = np.random.default_rng(0), 160, 0
    for _ in range(400):
        names = ["i", *("v{}".format(n) for n in range(int(rng.integers(1, 9))))]
        controlled = {"i", *(vid for vid in names if rng.random() < 0.7)}
        trips = random_trips(rng, 100, names)
        trips["i"] = trips["i"]._replace(crosses=min(trips["i"].crosses, 120))
        failed = int(rng.integers(trips["i"].crosses + 1, horizon))
        full = set(np.flatnonzero(rng.random(horizon) < 0.1).tolist())
        phi = float(rng.random())
        beta, extra = phi * float(rng.random()), float(rng.choice([0.0, 0.5]))

        def run(trips, **options):
            log, curve = new_log(controlled, horizon), []
            commit(log, "i")
            play(log, trips, -HELD_AFTER, horizon, full=full,
                 each=lambda u: curve.append(log.booked("i", u).value), **options)
            assert all(0 <= b - a <= 1 for a, b in zip(curve, curve[1:])), "at most one second per second"
            assert log.booked("i").value - curve[-1] in (0, 1)
            return log

        fails = augmented_cost(run(trips, teleports={"i": failed}), "i", 0, horizon, phi, beta, extra, failed=failed)
        # Another future after the same history: i arrives or fails later, and the queue may stand still.
        future = {vid: trip if trip.crosses <= failed or rng.random() < 0.5 else trip._replace(crosses=10 ** 6)
                  for vid, trip in trips.items()}
        if rng.random() < 0.5:
            arrives = int(rng.integers(failed, horizon + 1))
            log = run(dict(future, i=future["i"]._replace(leaves=arrives)))
            goes_on = augmented_cost(log, "i", 0, horizon, phi, beta, extra, arrived=arrives, stalled=arrives - failed)
        else:
            later = int(rng.integers(failed, horizon + 1))
            goes_on = augmented_cost(run(future, teleports={"i": later}), "i", 0, horizon, phi, beta, extra,
                                     failed=later, stalled=later - failed)
        assert fails >= goes_on - 1e-9
        strict += fails > goes_on + 1e-9
    assert strict > 100, "the histories must not all be trivial"


def test_the_charge_depends_only_on_the_past():
    rng = np.random.default_rng(1)
    different = 0
    for _ in range(150):
        names = ["i", *("v{}".format(n) for n in range(6))]
        trips, split = random_trips(rng, 80, names), int(rng.integers(20, 140))
        # From ``split`` on, everything may differ: crossings, new vehicles, a full lane, a later decision.
        other = {vid: trip if trip.crosses < split else trip._replace(crosses=split + int(rng.integers(0, 60)))
                 for vid, trip in trips.items()}
        other["late"] = Trip(split + HELD_AFTER, split + 30)
        logs = []
        for number, (future, full) in enumerate(((trips, ()), (other, range(split, 160, 3)))):
            log = new_log([*names, "late"], 160)
            commit(log, "i")
            play(log, future, -HELD_AFTER, split - 1)
            if number:
                commit(log, "i", float(split), status=ACCEPTED, executed_choice=1, held_route=VIA_S)
            play(log, future, split, 160, full=full)
            logs.append(log)
        for t in range(split + 1):
            assert logs[0].booked("i", t)[:2] == logs[1].booked("i", t)[:2]
        different += logs[0].booked("i").value != logs[1].booked("i").value
    assert different > 30


# ==========================================================================
# T1-3: Lemma 3
# ==========================================================================
def test_t1_3_the_charge_is_the_delay_caused_in_a_fifo_queue():
    rng, horizon, positive, censored = np.random.default_rng(2), 150, 0, 0
    for _ in range(300):
        names = ["v{}".format(n) for n in range(int(rng.integers(2, 14)))]
        ready = {vid: int(rng.integers(0, 110)) for vid in names}
        slots = sorted(rng.choice(np.arange(1, 200), size=int(rng.integers(5, 40)), replace=False).tolist())
        controlled = {vid for vid in names if rng.random() < 0.7}
        entries = fifo_entries(ready, slots, horizon)
        trips = {vid: Trip(ready[vid], entries[vid] if entries[vid] < horizon else 10 ** 6) for vid in names}
        log = play(new_log(controlled, horizon), trips, -HELD_AFTER, horizon)
        for vid in controlled:
            if entries[vid] >= horizon:
                assert log.charges_of(vid) == ()
                continue
            gains = removal_gains(ready, slots, [vid], horizon)
            caused = sum(seconds for other, seconds in gains.items() if other in controlled)
            assert log.charges_of(vid)[0].value() == caused
            positive += caused > 0
            censored += caused > 0 and any(entries[o] >= horizon for o in names)
    assert positive > 100 and censored > 20


def test_slot_model_leaves_out_the_delay_among_the_removed():
    ready, slots = {"a": 0, "b": 1, "c": 2, "d": 3}, [10, 20, 30, 40]
    assert fifo_entries(ready, slots, 100) == {"a": 10, "b": 20, "c": 30, "d": 40}
    assert removal_gains(ready, slots, ["a", "b"], 100) == {"c": 20, "d": 20}
    assert fifo_entries(ready, slots, 35)["d"] == 35, "cut off at the horizon"
    assert fifo_entries({"a": 15}, slots, 100) == {"a": 20}, "a slot that nobody is ready for is lost"


# ==========================================================================
# T1-5: commitments
# ==========================================================================
def committed(*decisions, crosses=20):
    log = new_log("ij")
    for time, changes in decisions:
        commit(log, "i", float(time), **changes)
    play(log, {"i": Trip(0, crosses), "j": Trip(1, 60)}, -8, 80)
    assert len(log.charges_of("i")) == 1, "one crossing, one charge"
    booking = log.booked("i")
    assert booking.value == (0 if booking.decision_id is None else 60 - crosses)
    return booking.decision_id


TO_S = dict(status=ACCEPTED, executed_choice=1, held_route=VIA_S)
FORCED = dict(offered_routes=(VIA_R,))


@pytest.mark.parametrize("decisions, expected", [
    ([(-9, {})], 0),  # Kept its route although another one was on offer.
    ([(-9, {}), (5, {})], 1),  # The last chance pays.
    ([(-9, {}), (5, FORCED)], 0),  # A look without an alternative is no chance.
    ([(-9, FORCED)], None),  # Unavoidable.
    ([], None),
    ([(-9, dict(executed_choice=None))], 0),  # Kept by the switching rule of the executor.
    ([(-9, dict(TO_S, status=REJECTED, held_route=VIA_R))], None),  # It wanted to leave.
    ([(-9, {}), (5, dict(TO_S, status=REJECTED, held_route=VIA_R))], 0),
    ([(-9, {}), (5, TO_S), (9, dict(FORCED, status=ACCEPTED))], None),  # Superseded: the first one left r.
    ([(-9, {}), (5, TO_S), (9, dict(status=ACCEPTED))], 2),
    ([(-9, {}), (20, {})], 0),  # In the second of the crossing it is too late.
    ([(20, {})], None),
])
def test_t1_5_which_decision_pays(decisions, expected):
    assert committed(*decisions) == expected


def test_t1_5_accrual_goes_on_after_the_arrival():
    log = new_log("ij")
    commit(log, "i")
    play(log, {"i": Trip(0, 10, leaves=15), "j": Trip(1, 60)}, -8, 80)
    assert [log.booked("i", t).value for t in (10, 11, 15, 40, 60, 80)] == [0, 1, 5, 30, 50, 50]
    assert "i" not in log.failed_at


def test_t1_5_one_charge_per_vehicle_the_largest_and_then_the_earliest():
    def world(last):
        """i passes the queues in front of a and of r."""
        log = new_log("ijk")
        commit(log, "i", offered_routes=(VIA_R, ("o", "x")))
        for u in range(0, 101):
            vehicles = {"i": VehicleState("o_0", "a") if u < 20 else VehicleState("a_0", "r") if u < 40
                        else VehicleState("r_0", "t"),
                        "j": VehicleState("o_0", "a") if u < 35 else VehicleState("a_0", "s")}
            if u < last:
                vehicles["k"] = VehicleState("a_0", "r")
            log.observe(u, vehicles)
        return log

    log = world(70)
    assert [(c.receiver, c.value()) for c in log.charges_of("i")] == [("a_0", 15), ("r_0", 30)]
    assert (log.booked("i").value, log.booked("i").charge.receiver) == (30, "r_0"), "not the sum"
    assert log.booked("i", 40).charge.receiver == "a_0"
    tie = world(55)
    assert [c.value() for c in tie.charges_of("i")] == [15, 15] and tie.booked("i").charge.receiver == "a_0"


def test_log_accepts_only_consecutive_seconds_and_known_states():
    log = new_log("i")
    log.observe(5, {})
    with pytest.raises(ValueError, match="Expected second 6"):
        log.observe(7, {})
    with pytest.raises(ValueError, match="status"):
        commit(log, "i", status="maybe")


def test_edges_passed_within_one_second_are_crossed_too():
    log = new_log("i")
    log.observe(0, {"i": VehicleState("o_0", "a")})
    log.observe(1, {"i": VehicleState("r_0", "t", ("a", "r"))})
    assert [(p.approach, p.target, p.left) for p in log.passages] == [("o", "a", 1), ("a", "r", 1)]
    assert log.unexplained_moves == 0


# ==========================================================================
# Fixed NYC
# ==========================================================================
def test_topology_of_the_fixed_nyc_map(fixed_net):
    from core.demand_manifest import build_stratum_map
    assert sha256_file(FIXED_NET) == pe.FIXED_NYC_NET_SHA256
    topology = ReceiverTopology(fixed_net)
    movements = topology.network._links
    assert len(movements) == 203
    assert sum(len(topology.receivers(*m)) > 1 for m in movements) == 108
    multi = topology.multi_feeder_receivers
    assert len(multi) == 103
    shared = [s for s in topology.servers.values() if len(s.approaches) > 1]
    assert len(shared) == 5, "receivers with two approaches that are green together"
    strata = build_stratum_map(fixed_net)
    two_feeders = {edge for edge, stratum in strata.items() if stratum == "L_2f"}
    assert len(two_feeders) == 28 and not {s.receiver.rpartition("_")[0] for s in shared} & two_feeders

    # Every approach of a receiver belongs to exactly one of its servers.
    for receiver, approaches in topology.feeders.items():
        servers = [s for s in topology.servers.values() if s.receiver == receiver]
        assert sorted(a for s in servers for a in s.approaches) == sorted(approaches)
    # Whatever the lane, the active server lies on the route.
    for source, target in movements:
        for lane in topology.network.edge_lanes[source]:
            server = topology.active_server(lane, target)
            assert server == topology.active_server(lane, target) and source in server.approaches
            assert server.receiver in topology.feasible_receivers((source, target))
    route = next((a, b, d) for a, b in movements for c, d in movements if b == c and a != d)
    assert topology.feasible_receivers(route) == topology.receivers(*route[:2]) | topology.receivers(*route[1:])
    assert ReceiverTopology(fixed_net).servers == topology.servers


# ==========================================================================
# Replays
# ==========================================================================
@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(pe, "PART_B_ROOT", tmp_path / "runs_part_b")
    (tmp_path / "runs_part_b").mkdir()
    return tmp_path / "runs_part_b"


@pytest.fixture
def real_root(monkeypatch):
    """A new directory in the real ``runs_part_b/``: worker processes accept no other place."""
    monkeypatch.delenv("TMPDIR", raising=False)
    parent = pe.PART_B_ROOT / "tmp"
    parent.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="test_g10_", dir=parent))
    yield path
    shutil.rmtree(path)


def gate_command(output, *seeds):
    return ["--output-dir", str(output), "--checkpoint", CHECKPOINT, "--all-seeds", "--outcome-seeds", "1",
            "--controlled", "120", "--background", "40", "--workers", "2", "--seeds", *map(str, seeds)]


def test_replay_end_to_end(real_root, fixed_net):
    before = dict(os.environ)
    assert pr.main(gate_command(real_root / "g10", 34000)) == 0
    assert dict(os.environ) == before
    result = json.loads((real_root / "g10/cases/s34000/result.json").read_text())
    assert result["replay_identical"] and result["route_changes"] > 20
    assert result["coverage"]["unexplained_moves"] == 0 and 0 < result["coverage"]["avoidable_share"] <= 1
    accepted = [d for d in result["champion_decisions"] if d["status"] == "accepted"]
    assert len(accepted) == result["route_changes"]
    assert len({d["time"] for d in accepted}) > 10
    for decision in accepted:
        assert decision["installed_route"] == decision["offered_candidates"][decision["executed_choice"]]
        assert len(decision["offered_receiver_sets"]) == len(decision["offered_candidates"])

    cases = {case["kind"]: case for case in result["cases"]}
    assert set(cases) == set(pr.KINDS)
    assert cases[pr.HIGH]["booked"] >= cases[pr.LOW]["booked"] > 0 == cases[pr.PLACEBO]["booked"]
    assert cases[pr.HIGH]["vehicles"] == cases[pr.SWITCH_HIGH]["vehicles"]
    assert len(set(cases[pr.GROUP]["vehicles"])) == 4 and cases[pr.GROUP]["slot_prediction"] > 0
    topology = ReceiverTopology(fixed_net)
    for kind in pr.SWITCH_KINDS:
        assert cases[kind]["receiver"] not in topology.feasible_receivers(cases[kind]["interventions"][0]["route"])
    for kind, case in cases.items():
        (measured,) = case["outcomes"]
        assert measured["sumo_seed"] != result["selection_sumo_seed"]
        if kind == pr.PLACEBO and measured["problem"] is not None:  # Chosen on another SUMO seed.
            assert "was held on this seed" in measured["problem"]
        else:
            assert measured["problem"] is None
        assert measured["local_vehicles"] > 0
        assert measured["local"] == measured["local_same_feeder"] + measured["local_cross_feeder"]

    report = json.loads((real_root / "g10/gate_report.json").read_text())
    assert report["status"] == "UNRESOLVED" and report["beta_star"] is None
    assert "not the demand of the gate" in report["reasons"]
    with pytest.raises(pe.PreflightError, match="exists already"):
        pr.main(gate_command(real_root / "g10", 34000))


@pytest.mark.parametrize("seed", [40000, 44999, 50000, 59999])
def test_replays_refuse_test_seeds(seed, root, tmp_path):
    with pytest.raises(SeedProtocolError):
        pr.main(gate_command(root / "g10", seed))
    with pytest.raises(SeedProtocolError):
        pr.ScenarioWorld(pr.ScenarioSpec(seed), tmp_path)
    assert list(root.iterdir()) == []


def test_replays_write_only_inside_runs_part_b(root, tmp_path):
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    for outside in (tmp_path / "g10", root / "link/g10", REPO / "runs_deliverable_new_NYC/g10"):
        with pytest.raises(pe.PreflightError):
            pr.main(gate_command(outside, 34000))


@pytest.mark.parametrize("variable", [None, "outside", "canonical"])
@pytest.mark.parametrize("entry", ["world", "job", "worker", "run_worker"])
def test_direct_callers_cannot_leave_runs_part_b(entry, variable, root, tmp_path, monkeypatch):
    """The environment of the caller neither opens another directory nor turns the check off."""
    if variable is None:
        monkeypatch.delenv(pr.OUTPUT_ROOT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(pr.OUTPUT_ROOT_VARIABLE, os.path.realpath(
            tmp_path if variable == "outside" else root))
    environment = dict(os.environ)
    spec, outside = pr.ScenarioSpec(34000, checkpoint=CHECKPOINT), tmp_path / "g10"
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"spec": {"seed": 34000}, "base_dir": str(outside), "outcome_seeds": 0}))
    with pytest.raises(pe.PreflightError, match="must be inside"):
        if entry == "world":
            pr.ScenarioWorld(spec, outside)
        elif entry == "job":
            pr.run_scenario_job(spec, outside, 0)
        elif entry == "worker":
            pr.main(["--worker", str(job)])
        else:
            pr._run_worker(spec, outside, 0)
    assert set(tmp_path.iterdir()) == {job, root} and list(root.iterdir()) == []
    assert dict(os.environ) == environment


def test_every_directory_of_a_world_is_checked(root, tmp_path):
    world = pr.ScenarioWorld.__new__(pr.ScenarioWorld)  # Without a simulation backend.
    for base in (tmp_path, root / "link"):
        world.base_dir = base
        (root / "link").is_symlink() or (root / "link").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(pe.PreflightError):
            world._new_dir("demand")
    world.base_dir = root / "s1"
    with pytest.raises(pe.PreflightError):
        world._new_dir("../../demand")
    assert world._new_dir("demand") == root / "s1/demand"
    assert not (tmp_path / "demand").exists()


@pytest.mark.parametrize("entry", ["new_dir", "world", "job"])
def test_a_path_through_a_missing_directory_does_not_create_it(entry, root, tmp_path, monkeypatch):
    """Astra's counterexample: mkdir(parents=True) on <repo>/outside-missing/../runs_part_b/review/demand."""
    base = tmp_path / "outside-missing" / ".." / "runs_part_b" / "review"
    if entry == "new_dir":
        world = pr.ScenarioWorld.__new__(pr.ScenarioWorld)
        world.base_dir = base
        assert world._new_dir("demand") == root / "review/demand"
    else:
        import core.provenance
        import core.target_vehicles_generation_protocols as protocols
        used = []

        def generate(*args, run_dir, **options):
            used.append(run_dir)  # Without vehicles, the world ends here, before any simulation.

        monkeypatch.setattr(core.provenance, "resolve_traci_backend", lambda *args, **options: None)
        monkeypatch.setattr(protocols, "target_vehicles_generator",
                            lambda net: SimpleNamespace(generate_vehicles=generate))
        spec, world = pr.ScenarioSpec(34000, checkpoint=CHECKPOINT), pr.ScenarioWorld.__new__(pr.ScenarioWorld)
        with pytest.raises(RuntimeError, match="Demand generation failed"):
            world.__init__(spec, base) if entry == "world" else pr.run_scenario_job(spec, base, 0)
        assert used == [str(root / "review/demand")]
        assert entry == "job" or world.base_dir == root / "review"
    assert (root / "review/demand").is_dir()
    assert not (tmp_path / "outside-missing").exists() and list(tmp_path.iterdir()) == [root]


def test_core_functions_are_held_to_runs_part_b_too(root, tmp_path, monkeypatch):
    for value in (None, str(tmp_path)):
        monkeypatch.delenv(pr.OUTPUT_ROOT_VARIABLE, raising=False)
        if value:
            monkeypatch.setenv(pr.OUTPUT_ROOT_VARIABLE, value)
        with pr._canonical_output_root():
            require_contained_output(root / "inside")
            with pytest.raises(OutputContainmentError):
                require_contained_output(tmp_path / "outside")
        assert os.environ.get(pr.OUTPUT_ROOT_VARIABLE) == value


def test_replays_need_the_champion(tmp_path):
    info = pr.check_checkpoint(CHECKPOINT)
    assert (info["run_name"], info["train_seed"], info["reward_mode"]) == ("P2_F1F2_confirm", 201, "legacy")
    assert sorted(pr.CHAMPION_SHA256.values()) == [101, 102, 103, 201, 202, 203, 204, 205]
    trainer = MAPPOTrainer(BASE + K * D, 5, K, MAPPOConfig(route_candidate_feature_dim=D), CPU)
    trainer.save_checkpoint(str(tmp_path / "other.pt"))
    for options in ({}, {"allow_other_digest": True}):
        with pytest.raises(pe.PreflightError, match="champion"):
            pr.check_checkpoint(str(tmp_path / "other.pt"), **options)


@pytest.mark.parametrize("training, accepted", [
    ({}, True),
    (dict(run_name="T1_C100", reward_mode="clean", train_seed=101), False),
    (dict(run_name="T1_NRB", train_seed=102), False),  # Its reward mode is "legacy", too.
    (dict(run_name="P2_F1F2F3"), False),
    (dict(reward_mode="clean"), False),
    (None, False)])
def test_other_arms_are_not_the_champion(training, accepted, tmp_path):
    """They have the interface hash of the champion. The digest and the provenance each reject them."""
    checkpoint, path = torch.load(CHECKPOINT, map_location="cpu", weights_only=False), str(tmp_path / "policy.pt")
    checkpoint["training_provenance"] = None if training is None else {**checkpoint["training_provenance"], **training}
    torch.save(checkpoint, path)
    assert describe_checkpoint(path)["interface_hash"] == pr.CHAMPION_INTERFACE_HASH
    with pytest.raises(pe.PreflightError, match="unknown SHA-256"):
        pr.check_checkpoint(path)
    if accepted:  # So below, it is the changed field that is refused.
        assert pr.check_checkpoint(path, allow_other_digest=True)["run_name"] == "P2_F1F2_confirm"
        return
    with pytest.raises(pe.PreflightError, match="run_name"):
        pr.check_checkpoint(path, allow_other_digest=True)


def test_a_direct_job_needs_the_champion(root, tmp_path):
    (tmp_path / "other.pt").write_bytes(b"not a champion")
    with pytest.raises(pe.PreflightError, match="unknown SHA-256"):
        pr.run_scenario_job(pr.ScenarioSpec(34000, checkpoint=str(tmp_path / "other.pt")), root / "s", 0)
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("path", sorted((REPO / "runs_part_b/train").glob("*/T1_*/seed*/policy.best.pt")) or [None],
                         ids=lambda path: "none" if path is None else "{}-{}".format(*path.parts[-3:-1]))
def test_the_trained_track_1_arms_are_refused(path):
    if path is None:
        pytest.skip("Those checkpoints are not in git")
    assert describe_checkpoint(str(path))["interface_hash"] == pr.CHAMPION_INTERFACE_HASH
    for options in ({}, {"allow_other_digest": True}):
        with pytest.raises(pe.PreflightError, match="champion"):
            pr.check_checkpoint(str(path), **options)


def test_outcome_seeds_differ_from_the_selection_seed():
    for scenario in range(30650, 30750):
        assert len({pr.selection_sumo_seed(scenario), *pr.outcome_sumo_seeds(scenario, 10)}) == 11


class FakeApi:
    """Vehicles at given edges, for the replay controller."""

    def __init__(self):
        self.now, self.edges, self.gone, self.vehicle, self.simulation = 0.0, {}, [], self, self

    def getTime(self):
        return self.now

    def getIDList(self):
        return tuple(self.edges)

    def getRoadID(self, vid):
        return self.edges[vid]

    def unsubscribe(self, vid):
        pass

    def remove(self, vid):
        self.gone.append(vid)
        del self.edges[vid]


def drive(controller, api, seconds):
    """seconds: (time, {vehicle: edge}). Returns {time: decisions}."""
    asked = {}
    for now, edges in seconds:
        api.now, api.edges = float(now), {v: e for v, e in edges.items() if v not in api.gone}
        asked[now] = controller.make_decisions([], None)
        for vid, route in asked[now].items():
            controller.on_route_apply_result(vid, route, True, route)
    return {now: decisions for now, decisions in asked.items() if decisions}


def replay_controller(changes, interventions=()):
    api = FakeApi()
    observer = SimpleNamespace(route_changed=lambda vid: None, removed=lambda vid: None)
    return pr.ReplayController(changes, interventions, observer, pr.EdgeClock({"v", "w"}), api), api


CHANGES = [pr.RouteChange(0, 5.0, "v", pr.TripPoint("a", 1, 0.0), ("a", "b")),
           pr.RouteChange(1, 12.0, "v", pr.TripPoint("b", 1, 2.0), ("b", "c")),
           pr.RouteChange(2, 30.0, "v", pr.TripPoint("a", 2, 0.0), ("a", "d"))]
DRIVE = [(3, {"v": "o"}), (4, {"v": "a"}), (6, {"v": ":j"}), (7, {"v": "b"}), (8, {"v": "b"}), (9, {"v": "b"}),
         (20, {"v": "a"})]


def test_replay_makes_changes_at_their_point_of_the_trip():
    controller, api = replay_controller(CHANGES)
    assert drive(controller, api, DRIVE) == {4: {"v": ["a", "b"]}, 9: {"v": ["b", "c"]}, 20: {"v": ["a", "d"]}}
    assert controller.missed_share() == 0
    controller, api = replay_controller(CHANGES)  # Off b before the 2 s were over.
    assert drive(controller, api, [DRIVE[1], DRIVE[3], DRIVE[6]]) == {4: {"v": ["a", "b"]}, 20: {"v": ["a", "d"]}}
    assert controller.metrics["missed"] == 1 and controller.missed_share() == pytest.approx(1 / 3)


def test_interventions_replace_what_was_recorded():
    controller, api = replay_controller(CHANGES, [pr.RouteSwitch("v", pr.TripPoint("b", 1, 2.0), 12.0, ("b", "x"))])
    assert drive(controller, api, DRIVE) == {4: {"v": ["a", "b"]}, 9: {"v": ["b", "x"]}}
    assert controller.done == {"v": 9.0}
    controller, api = replay_controller(CHANGES, [pr.Removal("v", pr.TripPoint("b", 1))])
    assert drive(controller, api, DRIVE) == {4: {"v": ["a", "b"]}}
    assert api.gone == ["v"] and controller.done == {"v": 7.0} and controller.missed_share() == 0
    with pytest.raises(ValueError, match="one intervention"):
        replay_controller([], [pr.Removal("v", CHANGES[0].point), pr.RouteSwitch("v", CHANGES[0].point, 1.0, ("a",))])


def recording_controller(current):
    """A recorder whose policy asks for the second of two routes. Vehicle v is on a since 4."""
    def candidate(*edges):
        return SimpleNamespace(route_edges=list(edges), metrics=SimpleNamespace(eta_live_s=1.0))

    decision = SimpleNamespace(vehicle=SimpleNamespace(vehicle_id="v"), step=5.0, current_route=list(current),
                               candidates=[candidate(*VIA_R[1:]), candidate(*VIA_S[1:])])
    executor = SimpleNamespace(rules=SimpleNamespace(lane_support=False), selector=lambda decision: 1)
    executor._decide = lambda vehicle, step: decision.candidates[executor.selector(decision)].route_edges
    policy = SimpleNamespace(_executor=executor, on_route_apply_result=lambda *args: None)
    api, log, changed = FakeApi(), new_log("v"), []
    clock = pr.EdgeClock({"v"})
    api.edges, api.now = {"v": "a"}, 5.0
    clock.update(4.0, api)
    recorder = pr.RecordingController(policy, log, SimpleNamespace(route_changed=changed.append), clock, api)
    return recorder, executor._decide(decision.vehicle, 5.0), log, changed


def test_only_accepted_route_changes_are_replayed():
    recorder, route, log, changed = recording_controller(VIA_R[1:])
    recorder.on_route_apply_result("v", route, True, ["o", *route])
    assert recorder.changes == [pr.RouteChange(0, 5.0, "v", pr.TripPoint("a", 1, 1.0), VIA_S[1:])]
    assert [(d.status, d.held_route) for d in log.decisions] == [(ACCEPTED, VIA_S[1:])] and changed == ["v"]
    for actual in (None, list(VIA_R)):  # SUMO refused, or the old route is still there.
        recorder, route, log, changed = recording_controller(VIA_R[1:])
        recorder.on_route_apply_result("v", route, False, actual)
        assert recorder.changes == [] == changed
        assert [(d.status, d.held_route) for d in log.decisions] == [(REJECTED, VIA_R[1:])]


@pytest.mark.parametrize("accepted, actual", [(False, ["o", "a", "x"]), (False, list(VIA_S)), (True, list(VIA_R))])
def test_an_installed_route_that_fits_no_answer_is_an_error(accepted, actual):
    recorder, route, log, _ = recording_controller(VIA_R[1:])
    with pytest.raises(pr.ReplayError, match="SUMO installed"):
        recorder.on_route_apply_result("v", route, accepted, actual)
    assert recorder.changes == [] == log.decisions


def finished(controlled, trips, end=100, horizon=4000, **options):
    log = play(new_log(controlled, horizon), trips, -8, end, **options)
    log.finish()
    return log


def test_local_delay_ends_when_the_receiver_is_left():
    """Astra's counterexample: the same approach and crossing, but 70 s or 20 s until the receiver is left."""
    slow, fast = (finished("ij", {"j": Trip(8, 10, leaves=leaves)}) for leaves in (70, 20))
    for log, leaves in ((slow, 70), (fast, 20)):
        passage = log.passages[0]  # The next one is that from r to t.
        assert (passage.entered, passage.left, passage.receiver_exit, passage.exit_how) == (0, 10, leaves, "left")
    found = pr.local_delay_saved(slow, fast, "r_0", "a", {"i"})
    assert (found["local"], found["local_same_feeder"], found["local_vehicles"]) == (50, 50, 1)


@pytest.mark.parametrize("after", ["t_0", ":K_0_0", "r_1"])
def test_the_receiver_is_left_by_driving_on_or_by_changing_the_lane(after):
    log = new_log("j")
    for u in range(0, 31):
        lane = "a_0" if u < 10 else "r_0" if u < 25 else after
        log.observe(u, {"j": VehicleState(lane, {"a_0": "r", "t_0": None}.get(lane, "t"))})
    passage = log.passages[0]
    assert (passage.left, passage.receiver_exit, passage.exit_how, passage.passage_time) == (10, 25, "left", 25)


def test_receivers_passed_within_one_second_are_left_too():
    log = new_log("i")
    log.observe(0, {"i": VehicleState("o_0", "a")})
    log.observe(1, {"i": VehicleState("t_0", None, ("a", "r", "t"))})
    log.observe(2, {}, arrived=["i"])
    assert [(p.receiver, p.receiver_exit, p.exit_how) for p in log.passages] == [
        ("a_0", 1, "left"), ("r_0", 1, "left"), ("t_0", 2, "arrived")]
    log = new_log("i")
    log.observe(0, {"i": VehicleState("r_0", "t")})
    log.observe(1, {}, arrived=["i"])  # Never seen on t.
    assert [(p.receiver, p.receiver_exit, p.exit_how) for p in log.passages] == [("t_0", 1, "arrived")]


@pytest.mark.parametrize("trip, options, how, exit_how", [
    (Trip(8, 10), {}, "crossed", "horizon"),  # Still on the receiver at the end.
    (Trip(8, 500), {}, "horizon", "horizon"),
    (Trip(8, 10), {"teleports": {"j": 40}}, "crossed", "teleport"),
    (Trip(8, 90), {"teleports": {"j": 40}}, "teleport", "teleport")])
def test_who_does_not_get_through_waits_until_the_horizon(trip, options, how, exit_how):
    log = finished("j", {"j": trip}, end=100, horizon=150, **options)
    passage = log.passages[0]
    assert (passage.how, passage.exit_how, passage.receiver_exit, passage.passage_time) == (how, exit_how, 150, 150)
    through = finished("j", {"j": Trip(8, 10, leaves=20)}, end=100, horizon=150)
    assert pr.local_delay_saved(log, through, "r_0", "a", ())["local"] == 130


def test_an_unknown_exit_is_not_measured():
    done, still_open = finished("j", {"j": Trip(8, 10, leaves=20)}), new_log("j")
    play(still_open, {"j": Trip(8, 10)}, -8, 100)  # Without finish().
    found = pr.local_delay_saved(done, still_open, "r_0", "a", ())
    assert (found["local"], found["local_vehicles"], found["local_unmatched"]) == (None, 0, 1)
    lost = new_log("j")
    lost.observe(0, {"j": VehicleState("a_0", "r")})
    lost.observe(1, {"j": VehicleState("b_0", "r")})  # No connection leads there.
    assert lost.unexplained_moves == 1
    assert (lost.passages[0].how, lost.passages[0].passage_time) == ("unexplained", None)


def test_local_delay_counts_the_others_at_the_receiver():
    trips = {"i": Trip(0, 10), "j": Trip(1, 60, leaves=75), "k": Trip(2, 90, "b", leaves=95), "x": Trip(3, 95),
             "z": Trip(0, 80, "a", "s")}
    base = finished("ijkz", trips)
    changed = finished("ijkz", {**trips, "j": Trip(1, 25, leaves=45), "k": Trip(2, 97, "b", leaves=99),
                                "x": Trip(3, 5), "z": Trip(0, 9, "a", "s")})
    found = pr.local_delay_saved(base, changed, "r_0", "a", {"i"})
    assert (found["local"], found["local_same_feeder"], found["local_cross_feeder"]) == (26, 30, -4)
    assert (found["local_vehicles"], found["local_unmatched"]) == (2, 0)


def fake_run(log, done=()):
    """What ``outcome`` reads of a run."""
    cost = SimpleNamespace(ts1=0.0, ts2=0.0, primary=0.0)
    ledger = SimpleNamespace(cost=lambda vid: cost, background_delay=lambda: {"mean_delay": 1.0},
                             trips={vid: SimpleNamespace(teleport_count=0) for vid in log.controlled})
    controller = SimpleNamespace(done=dict.fromkeys(done, 50.0), missed_share=lambda: 0.0)
    return pr.SumoRun(controller, log, ledger, SimpleNamespace(first_divergence=lambda other: None), None)


def case_of(kind, vid="i"):
    return pr.Case(kind, (pr.Removal(vid, pr.TripPoint("a", 1)),), "r_0", "a", 0.0, 0.0, 0.0, ())


def test_a_placebo_that_was_held_on_the_outcome_seed_is_invalid():
    others = {"j": Trip(1, 60, leaves=75)}
    changed = fake_run(finished("ij", others), done="i")
    held = fake_run(finished("ij", {**others, "i": Trip(0, 10, leaves=20)}))
    free = fake_run(finished("ij", {**others, "i": Trip(11, 10, leaves=15)}))
    assert "i" in held.log.ever_held and "i" not in free.log.ever_held
    assert pr.outcome(held, changed, case_of(pr.PLACEBO))["problem"] == "placebo i was held on this seed"
    assert pr.outcome(free, changed, case_of(pr.PLACEBO))["problem"] is None
    assert pr.outcome(held, changed, case_of(pr.HIGH))["problem"] is None, "the others are held on purpose"


@pytest.mark.parametrize("kind", pr.KINDS)
def test_an_outcome_without_matched_passages_is_invalid(kind):
    base = fake_run(finished("ij", {"j": Trip(1, 60, "a", "s")}))
    measured = pr.outcome(base, fake_run(base.log, done="i"), case_of(kind))
    assert measured["local"] is None and measured["local_vehicles"] == 0
    assert measured["problem"] == "no local passage in both runs"


def test_too_many_unmatched_passages_are_a_problem():
    assert pr.local_problem({"local_vehicles": 9, "local_unmatched": 1}) is None
    assert "2 of 10" in pr.local_problem({"local_vehicles": 8, "local_unmatched": 2})
    assert pr.local_problem({}) is not None


# ==========================================================================
# Gate
# ==========================================================================
COVERED = {"status": "PASSED", "avoidable_share": 0.7}


def gate_results(effect=0.6, noise=10.0, placebo=0.0, switch=0.6, ts1=1.0, driver="booked", scenarios=40):
    rng, results = np.random.default_rng(4), []
    for number in range(scenarios):
        cases = []
        for kind in pr.KINDS:
            booked = 0.0 if kind == pr.PLACEBO else rng.uniform(*((150, 400) if "high" in kind else (5, 60)))
            x = {"booked": float(booked),
                 "queue_length": float(rng.integers(0, 9)), "own_wait": float(rng.integers(0, 90))}
            slope = switch if kind in pr.SWITCH_KINDS else effect
            y = slope * x[driver] * (30 if driver != "booked" else 1) + (placebo if kind == pr.PLACEBO else 0)
            outcomes = []
            for sumo_seed in pr.outcome_sumo_seeds(30650 + number, 3):
                local = y + float(rng.normal(0, noise))
                outcomes.append(dict(
                    sumo_seed=sumo_seed,
                    local=local, local_same_feeder=local, local_cross_feeder=0.0, ts1=ts1 * local, ts2=local,
                    option_a=local, bg_mean_delay=0.0, problem=None, local_vehicles=5, local_unmatched=0))
            cases.append(dict(x, kind=kind, strata=("signalized",), slot_prediction=x["booked"], outcomes=outcomes))
        results.append({"seed": 30650 + number, "replay_identical": True, "cases": cases})
    return results


def decide(results, coverage=COVERED, **options):
    return pr.evaluate_gate(results, coverage, samples=300, **options)


def test_gate_passes_only_if_everything_holds():
    report = decide(gate_results())
    assert report["status"] == "PASSED" and set(report["criteria"].values()) == {"PASSED"}
    assert report["beta_star"] == 0.5 and report["estimates"]["slope"]["value"] == pytest.approx(0.6, abs=0.05)
    assert decide(gate_results(effect=1.7))["beta_star"] == 1.0


@pytest.mark.parametrize("options, criterion", [
    (dict(effect=0.0), "slope"), (dict(effect=0.1), "slope"), (dict(effect=-0.5), "within_scenario_slope"),
    (dict(placebo=60.0), "placebo"), (dict(switch=-0.6), "switch_ranking"),
    (dict(switch=-0.6), "switch_ts1_sign"), (dict(ts1=-1.0), "ts1_sign"),
    (dict(driver="queue_length"), "beats_queue_length"), (dict(driver="own_wait"), "beats_own_wait")])
def test_gate_fails(options, criterion):
    report = decide(gate_results(**options))
    assert (report["status"], report["criteria"][criterion]) == ("FAILED", "FAILED")
    assert report["beta_star"] is None


def test_gate_does_not_decide_on_noise_or_missing_data():
    noisy = decide(gate_results(noise=1500.0))
    assert noisy["status"] == "UNRESOLVED" and noisy["criteria"]["precision"] == "UNRESOLVED"
    assert decide(gate_results(scenarios=39))["status"] == "UNRESOLVED"
    assert decide(gate_results(), blockers=["smoke test"])["status"] == "UNRESOLVED"
    assert decide([])["status"] == "UNRESOLVED"
    results = gate_results()
    for result in results[:5]:
        result["cases"][0]["outcomes"][1]["problem"] = "intervention did not take place"
    report = decide(results)
    assert report["status"] == "UNRESOLVED" and "high_removal: 12% not measured" in report["reasons"]
    broken = gate_results()
    broken[0]["replay_identical"] = False
    assert decide(broken)["status"] == "UNRESOLVED"


def set_switches(results, value):
    """``value(number, kind)`` -> (charge, local savings, TS1 savings) of every switch."""
    for number, result in enumerate(results):
        for case in result["cases"]:
            if case["kind"] in pr.SWITCH_KINDS:
                case["booked"], local, ts1 = value(number, case["kind"])
                for measured in case["outcomes"]:
                    measured.update(local=local, ts1=ts1)
    return results


def test_gate_fails_if_every_switch_pair_is_reversed():
    """Astra's counterexample: the scenarios differ so much that the pooled correlation is almost 1."""
    def value(number, kind):
        level, high = 10.0 * (number + 1), kind == pr.SWITCH_HIGH
        saved = 0.6 * level - (2.0 if high else 0.0)
        return level + (5.0 if high else 0.0), saved, saved

    report = decide(set_switches(gate_results(), value))
    assert report["switch_correlation"]["lower"] > 0.99 and report["switch_correlation_ts1"]["lower"] > 0.99
    assert report["estimates"]["switch_gain"]["value"] == pytest.approx(-2.0)
    failed = {name for name, verdict in report["criteria"].items() if verdict != "PASSED"}
    assert failed == {"switch_ranking", "switch_ts1_sign"}
    assert (report["status"], report["beta_star"], report["reasons"]) == ("FAILED", None, [])


def test_gate_needs_the_ts1_direction_of_the_switches():
    def value(number, kind):
        high = kind == pr.SWITCH_HIGH
        return (200.0, 120.0, 30.0) if high else (20.0, 12.0, 50.0)

    report = decide(set_switches(gate_results(), value))
    assert report["criteria"]["switch_ranking"] == "PASSED" == report["criteria"]["ts1_sign"]
    assert (report["criteria"]["switch_ts1_sign"], report["status"]) == ("FAILED", "FAILED")


def test_switch_pairs_must_be_complete_and_ranked():
    rows = [{"scenario": s, "kind": kind, "booked": booked, "saved": {7: y - 1, 8: y + 1}} for s, kind, booked, y in (
        (1, pr.SWITCH_HIGH, 9.0, 8.0), (1, pr.SWITCH_LOW, 2.0, 3.0), (2, pr.SWITCH_HIGH, 9.0, 8.0),
        (3, pr.SWITCH_LOW, 2.0, 3.0), (4, pr.SWITCH_HIGH, 2.0, 8.0), (4, pr.SWITCH_LOW, 2.0, 3.0))]
    assert pr.switch_pairs(rows) == [{"scenario": 1, "y": 5.0}]
    for other in ({}, {8: 3.0}, {9: 3.0, 10: 3.0}, {7: 2.0, 8: 4.0, 9: 3.0}):  # Not the SUMO seeds of the high switch.
        assert pr.switch_pairs([rows[0], dict(rows[1], saved=other)]) == []
    results = gate_results()
    for number, result in enumerate(results[:6]):  # 3 of 40 miss each kind, which alone would be allowed.
        kind = pr.SWITCH_KINDS[number % 2]
        result["cases"] = [case for case in result["cases"] if case["kind"] != kind]
    report = decide(results)
    assert report["status"] == "UNRESOLVED" and report["reasons"] == ["switch_pair: 15% not measured"]


@pytest.mark.parametrize("kind", pr.KINDS)
@pytest.mark.parametrize("defect", ["missing", "nothing matched", "not counted"])
def test_gate_needs_every_intervention(kind, defect):
    results = gate_results()
    for result in results:
        if defect == "missing":
            result["cases"] = [case for case in result["cases"] if case["kind"] != kind]
            continue
        for case in result["cases"]:
            for measured in case["outcomes"] if case["kind"] == kind else ():
                measured["local_vehicles"] = 0  # With a delay of 0.0 and without a problem, as before.
                if defect == "not counted":
                    del measured["local_vehicles"]
    report = decide(results)
    assert report["status"] == "UNRESOLVED" and report["beta_star"] is None
    assert "{}: 100% not measured".format(kind) in report["reasons"]


def test_gate_needs_the_planned_outcome_seeds_of_every_case():
    """Astra's counterexample: groups with 1 of 3 replicates, and switches without a common SUMO seed."""
    results = gate_results()
    assert decide(results)["status"] == "PASSED"
    for result in results:
        for case in result["cases"]:
            if case["kind"] == pr.GROUP:
                del case["outcomes"][1:]
            elif case["kind"] == pr.SWITCH_LOW:
                for measured in case["outcomes"]:
                    measured["sumo_seed"] += 1
    report = decide(results)
    assert report["status"] == "UNRESOLVED" and report["beta_star"] is None
    assert report["reasons"] == [
        "{}: 100% not measured".format(name) for name in (pr.GROUP, pr.SWITCH_LOW, "switch_pair")]
    assert report["criteria"]["switch_ranking"] == "UNRESOLVED" == report["criteria"]["switch_ts1_sign"]


@pytest.mark.parametrize("kind", pr.KINDS)
@pytest.mark.parametrize("defect", [
    "missing", "duplicate", "additional", "other seed", "no seed", "local", "ts1", "ts1 missing"])
def test_one_bad_replicate_makes_the_case_unmeasured(kind, defect):
    results = gate_results(scenarios=2)
    outcomes = next(case for case in results[0]["cases"] if case["kind"] == kind)["outcomes"]
    if defect == "missing":
        outcomes.pop()
    elif defect == "duplicate":
        outcomes[2] = dict(outcomes[1])
    elif defect == "additional":
        outcomes.append(dict(outcomes[1]))
    elif defect == "other seed":
        outcomes[2]["sumo_seed"] = pr.selection_sumo_seed(results[0]["seed"])
    elif defect == "no seed":
        del outcomes[2]["sumo_seed"]
    elif defect == "ts1 missing":
        del outcomes[2]["ts1"]
    else:
        outcomes[2][defect] = float("nan")
    for name in ("local", "ts1", "ts2"):  # The same cases are left out of every table.
        rows = pr.case_rows(results, name)
        assert len(rows) == 2 * len(pr.KINDS) - 1
        assert (results[0]["seed"], kind) not in {(row["scenario"], row["kind"]) for row in rows}


def test_the_number_of_outcome_seeds_is_that_of_the_plan():
    results = gate_results(scenarios=2)
    assert len(pr.case_rows(results)) == 2 * len(pr.KINDS)
    assert pr.case_rows(results, n_outcome_seeds=6) == [] == pr.case_rows(results, n_outcome_seeds=1)


def test_gate_counts_placebos_that_were_held():
    for invalid, status in ((4, "PASSED"), (5, "UNRESOLVED")):  # At most 10% of 40.
        results = gate_results()
        for result in results[:invalid]:
            case = next(case for case in result["cases"] if case["kind"] == pr.PLACEBO)
            case["outcomes"][2]["problem"] = "placebo v was held on this seed"
        assert decide(results)["status"] == status


def test_coverage_check():
    def result(avoidable):
        return {"coverage": {"avoidable_held_s": avoidable, "held_s": 100}}

    assert pr.coverage_verdict([result(50)] * 10)["status"] == "PASSED"
    failed = pr.coverage_verdict([result(49)] * 10)
    assert failed["status"] == "FAILED" and decide(gate_results(), failed)["status"] == "FAILED"
    assert pr.coverage_verdict([result(90)] * 9)["status"] == "UNRESOLVED"
