"""Stage S4-1 (T3_MIX Plan v3): seed pools, regimes, the Pattern 3 pilot and its stop rule."""

import itertools
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

import eval_suite
import train_rl
from core import training_mixture as tm
from core.clean_training import CleanTrainingLoop
from core.demand_manifest import BACKGROUND, CONTROLLED, DemandManifest, TripRecord
from core.provenance import OutputContainmentError, sha256_file
from core.rl_training_pipeline import RLTrainingPipeline
from tools import part_b_eval as pe
from tools import part_b_stats as pb
from tools import stats_protocol as sp

FIXED_CFG = "configurations/fixed/myconfig_fixed.sumocfg"
FIXED_NET = "configurations/maps/simple_nyc_fixed.net.xml"
CHAMPION = "configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt"  # Training seed 201.
POOLS = {
    "P3-TRAIN-H1": (25000, 26999), "P3-TRAIN-H2": (27000, 27999), "P3-TRAIN-H0": (28000, 28499),
    "P3-PILOT-TRAIN-H1": (28500, 28749), "P3-PILOT-TRAIN-H2": (28750, 28999), "P3-SELECT-H1": (29000, 29099),
    "P3-SELECT-H2": (29100, 29199), "P3-SELECT-H0": (29200, 29299), "P3-SPARE-1": (29300, 29399),
    "P3-PILOT-GATE-H1": (29400, 29449), "P3-PILOT-GATE-H2": (29450, 29499), "P3-SPARE-2": (29500, 29999)}
CLOSED_SEEDS = (40000, 44999, 50000, 59999)
# Lists like those of runs_part_b/seed_sets.json, which is not in the repository.
LISTS = {"VAL_COMPARE": list(range(32000, 32100)), "P2_300_REP": list(range(32400, 32500)),
         "B2_REP": list(range(33700, 33800))}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An empty stand-in for runs_part_b/."""
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("PART_B_OUTPUT_ROOT", raising=False)
    directory = tmp_path / "runs_part_b"
    directory.mkdir()
    for module in (pe, tm):
        monkeypatch.setattr(module, "PART_B_ROOT", directory)
    return directory


def files(path):
    return sorted(p.relative_to(path).as_posix() for p in Path(path).rglob("*"))


# ==========================================================================
# T3, T13: registry
# ==========================================================================
def test_t3_the_pools_are_those_of_the_plan_and_disjoint_from_everything():
    assert {name: (b.first, b.last) for name, b in sp.PATTERN3_SEED_POOLS.items()} == POOLS
    assert list(sp.SEED_BLOCKS) == ["TRAIN", "DEV-cal", "DEV", "VAL-select", "VAL-compare", "DEV-ext", "TEST"]
    assert sp.allocated_blocks() == (*sp.SEED_BLOCKS.values(), *sp.PATTERN3_SEED_POOLS.values())
    sp.validate_seed_blocks()
    seeds = [s for first, last in POOLS.values() for s in range(first, last + 1)]
    assert sorted(seeds) == list(range(25000, 30000))
    others = [(b.first, b.last) for b in sp.SEED_BLOCKS.values()]
    others += [*sp.USED_SEED_RANGES, *sp.SPENT_TEST_RANGES, *sp.RESERVED_TEST_RANGES]
    assert not any(first <= s <= last for first, last in others for s in (min(seeds), max(seeds)))
    assert not any(25000 <= first <= 29999 for first, _ in others)
    assert sp.block_of_seed(25000) is None, "no pattern 3 seed belongs to a block for pattern 2"


def test_t3_the_default_of_the_overlap_check_covers_the_pools(monkeypatch):
    monkeypatch.setitem(sp.PATTERN3_SEED_POOLS, "bad", sp.SeedBlock("bad", 29999, 30000))
    with pytest.raises(ValueError, match="overlap"):
        sp.validate_seed_blocks()
    sp.validate_seed_blocks(sp.SEED_BLOCKS.values())  # Explicit blocks are taken as they are.


@pytest.mark.parametrize("first, last", [(25000, 29999), (24000, 31000), *POOLS.values(), (25000, 25000), (29999, 29999)])
def test_t13_no_replacement_test_block_overlaps_a_pool(first, last):
    with pytest.raises(ValueError, match="overlap"):
        sp.validate_new_test_block(first, last)


def test_t13_a_free_range_is_still_allowed():
    assert sp.validate_new_test_block(60000, 60099).first == 60000


def test_require_pool():
    assert sp.require_pool([28500, 28749], "P3-PILOT-TRAIN-H1") == (28500, 28749)
    for seeds, pool, reason in (
            ([28750], "P3-PILOT-TRAIN-H1", "not in"), ([28500, 28500], "P3-PILOT-TRAIN-H1", "Duplicate"),
            ([], "P3-PILOT-TRAIN-H1", "No"), ([20000], "TRAIN", "Unknown"), ([29300], "P3-SPARE-1", "not for any use"),
            ([29500], "P3-SPARE-2", "not for any use"), ([-28500], "P3-PILOT-TRAIN-H1", "negative")):
        with pytest.raises(sp.SeedProtocolError, match=reason):
            sp.require_pool(seeds, pool)


def test_permutations_have_a_stream_per_pool():
    from core.provenance import derive_stream_seed
    import numpy as np
    order = sp.pattern3_permutation("P3-PILOT-TRAIN-H1", 111)
    expected = np.random.default_rng(derive_stream_seed(111, "p3-roster:P3-PILOT-TRAIN-H1")).permutation(250)
    assert order == tuple(28500 + int(i) for i in expected) and sorted(order) == list(range(28500, 28750))
    assert order == sp.pattern3_permutation("P3-PILOT-TRAIN-H1", 111) != sp.pattern3_permutation("P3-PILOT-TRAIN-H1", 112)
    offsets = [s - 28750 for s in sp.pattern3_permutation("P3-PILOT-TRAIN-H2", 111)]
    assert offsets != [s - 28500 for s in order]
    for pool in ("P3-SELECT-H1", "P3-PILOT-GATE-H1", "P3-SPARE-1", "TRAIN", "P3-TRAIN-H9"):
        with pytest.raises(sp.SeedProtocolError):
            sp.pattern3_permutation(pool, 111)


def test_s4_seed_sets():
    strata = ["M"] * 60 + ["L_2f"] * 27 + ["L_1f"] * 13

    def classify(seed):  # The lists have the right strata, and so have the first 105 seeds of 33400.
        offset = (seed - 33400 - 5) if 33400 <= seed <= 33538 else seed % 100
        return sp.ScenarioInfo("d", strata[offset] if 0 <= offset < 100 else "X")

    sets = sp.validate_s4_seed_sets(LISTS, classify)
    assert {name: (len(s), s[0], s[-1]) for name, s in sets.items() if "P2" not in name} == {
        "S4-PILOT-GATE-H1": (20, 29400, 29419), "S4-PILOT-GATE-H2": (20, 29450, 29469),
        "S4-SCREEN-P3": (40, 33200, 33239), "S4-RETRY-P3": (40, 33040, 33079), "S4-CONFIRM-P3": (60, 33240, 33299)}
    assert (sets["S4-SCREEN-P2A"], sets["S4-SCREEN-P2B"], sets["S4-RETRY-P2"]) == tuple(
        tuple(LISTS[name]) for name in ("VAL_COMPARE", "P2_300_REP", "B2_REP"))
    assert sets["S4-CONFIRM-P2"] == tuple(range(33405, 33505)), "the first ones of each stratum"
    for first, second in itertools.combinations(sets.values(), 2):
        assert not set(first) & set(second)
    for name, seeds in sets.items():
        block = "P3-PILOT-GATE-" + name[-2:] if "PILOT" in name else "VAL-compare"
        assert set(seeds) <= set(sp.allocated_blocks()[[b.name for b in sp.allocated_blocks()].index(block)].seeds)
    assert "S4-CONFIRM-P2" not in sp.validate_s4_seed_sets(LISTS), "it needs the map"

    for name, lists, reason in (
            ("S4-SCREEN-P2B", {}, "no list"), ("S4-SCREEN-P2B", {"P2_300_REP": [32400] * 100}, "Duplicate"),
            ("S4-SCREEN-P2B", {"P2_300_REP": range(32400, 32499)}, "99 seeds"),
            ("S4-SCREEN-P2B", {"P2_300_REP": LISTS["VAL_COMPARE"]}, "outside"),
            ("S4-RETRY-P2", {"B2_REP": range(40000, 40100)}, "TEST"), ("S4-CONFIRM-P2", LISTS, "needs the classifier"),
            ("other", LISTS, "Unknown")):
        with pytest.raises(sp.SeedProtocolError, match=reason):
            sp.resolve_seed_set(name, lists)
    with pytest.raises(sp.SeedProtocolError, match="strata"):
        sp.resolve_seed_set("S4-SCREEN-P2A", LISTS, lambda seed: sp.ScenarioInfo("d", "M"))


@pytest.mark.parametrize("bad, reason", [
    (50000, "TEST"), (40000, "TEST"), (-32000, "negative"), (32154, "outside"), (31000, "outside"), (29400, "outside"),
    (32001, "Duplicate")])
def test_a_listed_seed_is_checked_before_it_is_classified(bad, reason):
    seeds = [*range(32001, 32100), bad]
    with pytest.raises(sp.SeedProtocolError, match=reason):
        sp.resolve_seed_set("S4-SCREEN-P2A", {"VAL_COMPARE": seeds},
                            lambda seed: pytest.fail("seed {} was classified".format(seed)))


@pytest.mark.parametrize("first, last", [
    (28500, 28500), (28500, 28749), (29300, 29399), (29999, 30000), (24999, 25000), (20000, 20000), (31000, 31999),
    (34999, 35100), (10000, 39999), (8199, 8300)])
def test_an_allocated_block_is_never_recorded_as_test(tmp_path, first, last):
    lock = tmp_path / "new/lock.json"
    with pytest.raises(sp.SeedProtocolError, match="cannot be a TEST block.*overlap"):
        sp.record_test_opening(lock, sp.SeedBlock("x", first, last), {})
    assert files(tmp_path) == [], "not even a directory or the .lock file"


def test_a_free_block_is_still_recorded(tmp_path):
    sp.record_test_opening(tmp_path / "lock.json", sp.SeedBlock("x", 60000, 60099), {})
    assert [entry["first"] for entry in sp.opened_test_blocks(tmp_path / "lock.json")] == [60000]


@pytest.mark.parametrize("strict", [False, True])
def test_checkpoint_selection_never_uses_the_seeds_of_s4(strict):
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.strict, loop.classify = strict, lambda seed: pytest.fail("classified")
    for seed in (25000, 28500, 28750, 29000, 29300, 29400, 29450, 29500, 29999, 33040, 33200, 33240, 33400, 33700):
        loop.pipeline = type("Pipeline", (), {"frozen_eval_seeds": [seed], "eval_every": 1})
        with pytest.raises(sp.SeedProtocolError, match="Checkpoint selection must not use seed {}".format(seed)):
            loop._eval_seeds()
    if not strict:
        loop.pipeline = type("Pipeline", (), {"frozen_eval_seeds": [6000, 31000], "eval_every": 1})
        assert loop._eval_seeds() == (6000, 31000)


def test_s4_seed_sets_must_not_overlap(monkeypatch):
    monkeypatch.setitem(sp.S4_SEED_SETS, "S4-RETRY-P3", sp.S4_SEED_SETS["S4-RETRY-P3"]._replace(first=33239, last=33278))
    with pytest.raises(sp.SeedProtocolError, match="Seed 33239 is in S4-SCREEN-P3 and in S4-RETRY-P3"):
        sp.validate_s4_seed_sets(LISTS)


@pytest.mark.skipif(not sp.P2_SEED_LISTS.exists(), reason="the evaluations of Part B are not here")
def test_s4_seed_sets_on_the_real_lists_and_map():
    sets = sp.validate_s4_seed_sets(classify=sp.pattern2_classifier(str(REPO / FIXED_NET)))
    assert set(sets) == set(sp.S4_SEED_SETS) and all(len(s) == 100 for name, s in sets.items() if "P2" in name)


# ==========================================================================
# Regimes, T33
# ==========================================================================
def test_t33_the_regimes_can_be_imported_before_the_backend_is_chosen():
    code = "import sys, core.training_mixture; print([m for m in ('traci', 'libsumo', 'torch') if m in sys.modules])"
    found = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "[]"


def test_the_mixtures_are_those_of_the_plan():
    assert set(tm.MIXTURES) == {"t3_mix_v1", "t3_mix_v1b"}
    for name, caps in (("t3_mix_v1", (4, 4, 4)), ("t3_mix_v1b", (3, 2, 4))):
        mixture = tm.MIXTURES[name]
        assert mixture.cycle == ("H1", "P2", "H2", "P2", "H1", "P2", "H0", "P2")
        assert (mixture.episodes, mixture.eval_every) == (312, 104)
        slots = [mixture.slot(episode) for episode in range(312)]
        names = [regime.name for regime, _ in slots]
        assert {n: names.count(n) for n in set(names)} == {"P2": 156, "H1": 78, "H2": 39, "H0": 39}
        assert [names[e] for e in (103, 207, 311)] == ["P2"] * 3
        for regime in mixture.regimes:
            assert [i for r, i in slots if r == regime] == list(range(names.count(regime.name)))
        assert tuple(mixture.regime(n).max_minibatches for n in ("H1", "H2", "H0")) == caps
        assert mixture.regime("P2").max_minibatches is None and sum(r.weight for r in mixture.regimes) == 1
        for regime in mixture.regimes[1:]:
            sp.require_pool(regime.select_seeds, "P3-SELECT-" + regime.name)
            assert regime.train_pool == "P3-TRAIN-" + regime.name and regime.baseline == "A3"
        assert [len(r.select_seeds) for r in mixture.regimes] == [0, 16, 16, 8]
        with pytest.raises(ValueError):
            mixture.slot(312)
    loads = {n: (r.pattern, r.controlled, r.background, r.spawn_interval) for n, r in tm.P3_PILOT_REGIMES.items()}
    assert loads == {"H1": (3, 1200, 150, 0.1875), "H2": (3, 1600, 300, 0.28125)}
    with pytest.raises(AttributeError):
        tm.P3_PILOT_REGIMES["H1"].controlled = 1


# ==========================================================================
# T5: demand
# ==========================================================================
def manifest(controlled, background, destinations=2, unrouted_background=0, unrouted_controlled=0, seed=28500):
    def trips(kind, count, unrouted):
        return [TripRecord("{}{}".format(kind, i), kind, "origin", "d{}".format(i % destinations), i, "M", seed,
                           i >= unrouted, None if i >= unrouted else "dropped") for i in range(count)]
    return DemandManifest(tuple(trips(CONTROLLED, controlled, unrouted_controlled)
                                + trips(BACKGROUND, background, unrouted_background)), seed)


def test_t5_the_requested_load_and_several_destinations_are_needed():
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)  # The check needs nothing of it.
    for regime in (*tm.P3_PILOT_REGIMES.values(), tm.MIXTURES["t3_mix_v1"].regime("H0")):
        check, load = loop._check_manifest(28500, regime), (regime.controlled, regime.background)
        check(manifest(*load))
        partly_routed = manifest(*load, unrouted_background=5)
        check(partly_routed)
        assert loop._routed_share(partly_routed) == pytest.approx(1 - 5 / regime.background)
        for wrong, reason in (
                (manifest(load[0] - 1, load[1]), "requested"), (manifest(load[0], load[1] - 1), "requested"),
                (manifest(load[1], load[0]), "requested"), (manifest(*load, destinations=1), "single destination"),
                (manifest(*load, unrouted_controlled=1), "without a route")):
            with pytest.raises(sp.SeedProtocolError, match=reason):
                check(wrong)


# ==========================================================================
# The pilot, in a process with libsumo and PYTHONHASHSEED=0
# ==========================================================================
DRIVER = r'''
import contextlib, csv, io, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import core.training_mixture as tm
work = Path(sys.argv[1])
tm.PART_B_ROOT = work / "runs_part_b"
import train_rl
from core.provenance import resolve_traci_backend, seed_all_rngs
resolve_traci_backend("libsumo", install=True)
seed_all_rngs(901)
import core.clean_training
from core.clean_training import CleanTrainingLoop
from core.mappo import MAPPOConfig, describe_checkpoint
from core.rl_training_pipeline import RLTrainingPipeline

PPO = dict(clip_epsilon=0.05, update_epochs=4, min_transitions_per_update=2048, popart=True)
def build(name, seed=901, smoke=True, regime="H1", root=tm.PART_B_ROOT / "train", ppo={}, **options):
    model = os.path.join(root, "93ed94a7", name, "seed%s" % seed, "policy.pt")
    return RLTrainingPipeline(**dict(dict(
        sumocfg_path="configurations/fixed/myconfig_fixed.sumocfg", model_output_path=model, episodes=2 if smoke else 78,
        mappo_config=MAPPOConfig(**dict(PPO, **ppo)), route_executor="matched", schema_version="v2", live_eta=True,
        first_meaningful_branch=True, team_reward_alpha=1.0, team_reward_scale=0.30, eval_stochastic_samples=0,
        run_seed=seed, run_name=name, p3_pilot=regime, s4_smoke=smoke), **options))

def refusal(function):
    try:
        with contextlib.redirect_stderr(io.StringIO()) as shown:
            function()
    except SystemExit as error:
        return "exit {}: {}".format(error.code, shown.getvalue())
    except Exception as error:
        return "{}: {}".format(type(error).__name__, error)

def tree():
    return sorted(str(p.relative_to(work)) for p in work.rglob("*"))

def played(pipeline, genuine, forced=5, before=None, fail=None, after=None):
    """Run the training with made-up transitions instead of a simulation. ``rollout`` itself is real."""
    loop, trainer, seen = CleanTrainingLoop(pipeline), pipeline.trainer, []
    def simulate(seed, build_controller, spawn_interval, purpose, episode, regime):
        seen.append((episode, regime.name, seed))
        if before: before(loop, episode)
        if fail and episode == 1: raise fail
        return SimpleNamespace(
            summary=lambda: {"mean_cost": 1.0, "unfinished": 0.0, "teleports": 0, "problems": []},
            controller=SimpleNamespace(
                policy=SimpleNamespace(get_runtime_metrics=lambda: {"route_choice_nonzero_rate": 0.0}),
                metrics={"route_changes_installed": 0}, nodes=[], stalled_at={}),
            ledger=SimpleNamespace(manifest=SimpleNamespace(
                scenario_stratum="M", manifest_hash=lambda: "made up", background=[])))
    def record(trainer, nodes, ledger, reward, key, *rest):
        episode = key[-1]
        rng = np.random.default_rng(episode)
        with trainer.atomic_recording():
            for i in range(genuine[episode] + forced):
                real = i < genuine[episode]
                state, central = (rng.normal(size=n).astype(np.float32) for n in (
                    trainer.observation_size, trainer.central_observation_size))
                mask = np.array([1, real, 0, 0], np.float32)
                trainer.record_transition(
                    observation=state, central_observation=central, action=0, action_mask=mask,
                    log_prob=float(np.log(0.5)) if real else 0.0, value=0.0, reward=float(rng.normal()),
                    next_observation=state, next_central_observation=central, done=True, discount_steps=10, metadata={},
                    trajectory_key=(episode, i), actor_eligible=real,
                    old_probs=np.array([0.5, 0.5, 0, 0], np.float32) if real else None)
        if after: after(loop, episode)
        return {"decisions": genuine[episode] + forced, "genuine_decisions": genuine[episode]}
    loop._simulate, core.clean_training.record_transitions = simulate, record
    error = refusal(loop.run)
    rows = []
    if os.path.isfile(loop.episodes_csv) and not os.path.islink(loop.episodes_csv):
        with open(loop.episodes_csv, newline="") as handle:
            rows = list(csv.DictReader(handle))
    return dict(error=error, rows=rows, seen=seen, buffered=len(trainer.buffer), updates=trainer.update_steps,
                saved=os.path.exists(pipeline.model_output_path), entropy=trainer.last_entropy_coef,
                training=describe_checkpoint(pipeline.model_output_path)["training"]
                if os.path.exists(pipeline.model_output_path) else None)

result = {}
exec(sys.argv[2])
print("RESULT " + json.dumps(result))
'''


def drive(work, code, **environment):
    pytest.importorskip("libsumo")
    (work / "runs_part_b/tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=str(REPO), TMPDIR=str(work / "runs_part_b/tmp"))
    env.pop("PART_B_OUTPUT_ROOT", None)
    env.update(environment)
    process = subprocess.run([sys.executable, "-B", "-c", DRIVER, str(work), code], cwd=REPO, env=env,
                             capture_output=True, text=True, timeout=600)
    lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT ")]
    assert process.returncode == 0 and lines, process.stdout[-2000:] + process.stderr[-4000:]
    return json.loads(lines[-1][7:])


@pytest.fixture(scope="module")
def trainings(tmp_path_factory):
    """T15 and T16. Everything but the simulation is real."""
    return drive(tmp_path_factory.mktemp("s4"), '''
for count in (0, 31, 32, 799, 800):
    result[str(count)] = played(build("S4_PILOT_SMOKE_%d" % count), (900, count))
result["failed"] = played(build("S4_PILOT_SMOKE_failed"), (900, 900), fail=ValueError("boom"))
from core.trip_ledger import LedgerIntegrityError
result["ledger"] = played(build("S4_PILOT_SMOKE_ledger"), (900, 900), fail=LedgerIntegrityError(["bad"]))
result["not empty"] = played(build("S4_PILOT_SMOKE_kept"), (900, 900),
    after=lambda loop, episode: setattr(loop.pipeline, "maybe_update_policy", lambda final: 0))
def spoil(loop, episode):
    loop.schedule = (loop.schedule[0], 29400)
result["foreign seed"] = played(build("S4_PILOT_SMOKE_foreign"), (900, 900), after=spoil)
def repeat(loop, episode):
    loop.schedule = (loop.schedule[0],) * 2
result["repeated seed"] = played(build("S4_PILOT_SMOKE_repeated"), (900, 900), after=repeat)
def replace_seed(loop, episode):
    loop.schedule = (loop.schedule[0], loop.schedule[5])
result["replaced seed"] = played(build("S4_PILOT_SMOKE_replaced"), (900, 900), after=replace_seed)
def undone(loop, episode):
    trainer = loop.trainer
    trainer._behavior_kl = lambda batch: np.ones(len(batch["actions"]))
result["rolled back"] = played(build("S4_PILOT_SMOKE_kl"), (900, 900), after=undone)
''')


@pytest.mark.parametrize("genuine", [32, 799, 800])
def test_t15_enough_genuine_decisions_give_one_update_per_episode(trainings, genuine):
    found = trainings[str(genuine)]
    assert found["error"] is None and found["saved"] and (found["updates"], found["buffered"]) == (2, 0)
    assert [row["status"] for row in found["rows"]] == ["ok", "ok"]
    assert [(r["updated"], r["updates_episode"], r["buffer_before"], r["buffer_after"], r["dropped_transitions"])
            for r in found["rows"]] == [("1", "1", "0", "0", "0")] * 2
    assert [int(r["transitions_used"]) for r in found["rows"]] == [905, genuine + 5]
    assert [float(r["entropy_coef_effective"]) for r in found["rows"]] == pytest.approx([0.15, 0.05]), "still annealed"
    order = sp.pattern3_permutation("P3-PILOT-TRAIN-H1", 901)
    assert found["seen"] == [[0, "H1", order[0]], [1, "H1", order[1]]]
    assert {(r["regime"], r["controlled"], r["background"], r["spawn_interval"]) for r in found["rows"]} == {
        ("H1", "1200", "150", "0.1875")}


@pytest.mark.parametrize("genuine", [0, 31])
def test_t15_too_few_genuine_decisions_stop_the_run_after_the_row(trainings, genuine):
    found = trainings[str(genuine)]
    assert found["error"].startswith("MixtureIntegrityError") and "{} genuine decisions, fewer than 32".format(
        genuine) in found["error"]
    assert not found["saved"] and (found["updates"], found["buffered"]) == (1, 0)
    first, second = found["rows"]
    assert first["status"] == "ok" and second["status"].startswith("fatal: MixtureIntegrityError")
    assert (second["updated"], second["dropped_transitions"]) == ("0", str(genuine + 5))


@pytest.mark.parametrize("name, reason", [
    ("failed", "ValueError: boom"), ("ledger", "LedgerIntegrityError"), ("not empty", "left in the buffer"),
    ("foreign seed", "not in P3-PILOT-TRAIN-H1"), ("repeated seed", "is repeated"),
    ("replaced seed", "the planned one")])
def test_t16_any_failure_is_logged_and_stops_with_an_empty_buffer(trainings, name, reason):
    found = trainings[name]
    assert found["error"].startswith("MixtureIntegrityError") and reason in found["error"]
    assert found["rows"][-1]["status"].startswith("fatal: ") and reason in found["rows"][-1]["status"]
    assert found["buffered"] == 0 and not found["saved"] and found["updates"] < 2
    if name.endswith("seed"):
        assert len(found["seen"]) == 1 and found["rows"][1]["updated"] == "0", "noticed before the simulation"
        assert bool(found["rows"][1]["scenario_seed"]) == (name != "foreign seed")
    assert len(found["rows"]) == (1 if name == "not empty" else 2), "no later episode"


def test_a_direct_rollout_cannot_get_around_the_seed_checks(tmp_path):
    """The checks belong to rollout() and not to its caller."""
    found = drive(tmp_path, '''
def attempts(*calls, fresh=lambda: build("S4_PILOT_SMOKE")):
    loop, simulated = CleanTrainingLoop(fresh()), []
    def simulate(seed, *rest):
        simulated.append(seed)
        raise RuntimeError("simulated")
    loop._simulate = simulate
    return [[refusal(lambda: loop.rollout(*args, **options)), list(simulated)] for args, options in calls]
order = CleanTrainingLoop(build("S4_PILOT_SMOKE")).schedule
H1, H2 = tm.P3_PILOT_REGIMES["H1"], tm.P3_PILOT_REGIMES["H2"]
result["order"] = order[:2]
result["twice"] = attempts(((0,), {}), ((0,), {}), ((0, H1, order[0]), {}), ((1, H1, order[1]), {}))
for name, args, seed in (("swapped", (0,), order[5]), ("other episode", (1,), order[0]), ("skipped", (1,), None),
                         ("TEST", (0,), 50000), ("spent TEST", (0,), 40000), ("other pool", (0,), 28750),
                         ("beyond", (2,), order[2]), ("other regime", (0, H2), None)):
    result[name], = attempts((args, dict(scenario_seed=seed)))
def ordinary():
    return RLTrainingPipeline("configurations/fixed/myconfig_fixed.sumocfg", str(work / "policy.pt"),
                              route_executor="matched", target_pattern=2)
result["planned"] = CleanTrainingLoop(ordinary()).scenario_seed(0)
result["ordinary"] = attempts(((0,), {}), ((0,), {}), ((0,), dict(scenario_seed=7)), ((0,), dict(scenario_seed=50000)),
                              ((0, H1), {}), fresh=ordinary)
''')
    first, second = found["order"]
    ran = "RuntimeError: simulated"
    assert found["twice"][0] == [ran, [first]] and found["twice"][3] == [ran, [first, second]]
    for error, simulated in found["twice"][1:3]:
        assert error.startswith("MixtureIntegrityError") and "is repeated" in error and simulated == [first]
    for name, kind, reason in (
            ("swapped", "MixtureIntegrityError", "the planned one"), ("other episode", "MixtureIntegrityError", "the planned one"),
            ("skipped", "MixtureIntegrityError", "the planned one"), ("TEST", "SeedProtocolError", "TEST"),
            ("spent TEST", "SeedProtocolError", "TEST"), ("other pool", "SeedProtocolError", "not in P3-PILOT-TRAIN-H1"),
            ("beyond", "SeedProtocolError", "not part of this run"), ("other regime", "MixtureIntegrityError", "regime H2")):
        error, simulated = found[name]
        assert (error or "").startswith(kind) and reason in error and simulated == [], (name, error)
    # Other training: only TEST seeds, and the regimes of S4, are refused.
    seeds = [found["planned"]] * 2 + [7]
    assert found["ordinary"][:3] == [[ran, seeds[:n]] for n in (1, 2, 3)]
    for (error, simulated), reason in zip(found["ordinary"][3:], ("TEST", "regime H1")):
        assert reason in error and simulated == seeds


def test_a_rolled_back_actor_is_reported_and_no_failure(trainings):
    found = trainings["rolled back"]
    assert found["error"] is None and found["updates"] == 2
    assert [(r["updated"], r["critic_only_update"], r["actor_steps_accepted"]) for r in found["rows"]] == [
        ("1", "1", "0")] * 2
    assert {r["critic_only_update"] for r in trainings["800"]["rows"]} == {"0"}


def test_the_checkpoint_says_what_it_is(trainings):
    training = trainings["800"]["training"]
    assert (training["p3_pilot"], training["s4_smoke"], training["promotable"], training["episodes"],
            training["scenario_block"], training["scenarios"]) == ("H1", True, False, 2, "P3-PILOT-TRAIN-H1", 250)
    assert re.fullmatch("[0-9a-f]{64}", training["recipe_hash"])
    assert training["recipe_hash"] == trainings["32"]["training"]["recipe_hash"], "another run name"


def test_the_preset_is_exact_for_constructor_and_command_line(tmp_path):
    """T10 for the pilot, and T35: nothing is written before a refusal."""
    found = drive(tmp_path, '''
before = tree()
pipeline = build("S4_PILOT_H1_E78", 111, False)
result["good"] = [pipeline.p3_pilot, pipeline.num_target_vehicles, pipeline.max_discarded_episodes, pipeline.spawn_interval]
result["schedule"] = [CleanTrainingLoop(pipeline).scenario_seed(e) for e in range(78)]
result["beyond"] = refusal(lambda: CleanTrainingLoop(pipeline).scenario_seed(78))
result["no eval"] = refusal(lambda: CleanTrainingLoop(pipeline).frozen_eval(0))
result["loop overwrite"] = refusal(lambda: CleanTrainingLoop(pipeline, overwrite=True))
result["claim overwrite"] = refusal(lambda: pipeline.claim_output_paths(True))
pipeline.disable_route_balance()
result["balance off"] = refusal(lambda: CleanTrainingLoop(pipeline))
pipeline = build("S4_PILOT_H1_E78", 111, False)
loop = CleanTrainingLoop(pipeline)
pipeline.disable_tail_delay_penalty()
result["tail off"] = refusal(loop.run)
result["constructor"] = {str(options): refusal(lambda: build(**dict(dict(name="S4_PILOT_H1_E78", seed=111, smoke=False), **options)))
    for options in (
        dict(route_executor="junction"), dict(route_executor=None), dict(regime="H0"), dict(seed=101), dict(seed=113), dict(seed=None),
        dict(regime="H2"), dict(seed=901), dict(smoke=True), dict(name="S4_PILOT_SMOKE", seed=901, smoke=True, regime="H2"),
        dict(name="S4_PILOT_SMOKE", smoke=False), dict(episodes=312),
        dict(eval_every=26), dict(eval_stochastic_samples=3), dict(frozen_eval_seeds=[31000]), dict(frozen_eval_seeds=[50000]),
        dict(frozen_eval_seeds=[40000]), dict(overwrite=True), dict(strict_protocol=False), dict(schema_version="v1"),
        dict(live_eta=False), dict(f3_cadence=True), dict(first_meaningful_branch=False), dict(include_signal_delay=True),
        dict(pin_live_shortest=False), dict(generator_mode="G1"), dict(team_reward_alpha=0.0), dict(team_reward_scale=0.12),
        dict(team_reward_mode="shared"), dict(destination_reward=10.0), dict(reward_mode="clean"), dict(min_policy_decisions=20),
        dict(min_flush_decisions=1), dict(detour_throttle=True), dict(ppo=dict(minibatch_size=1024)), dict(ppo=dict(popart=False)),
        dict(ppo=dict(gamma=1.0)), dict(ppo=dict(actor_arch="attention")), dict(sumocfg_path="configurations/myconfig.sumocfg"),
        dict(root=work / "outside"), dict(best_model_output_path=str(tm.PART_B_ROOT / "best.pt")), dict(run_name="other"))}
OK = ("--sumocfg configurations/fixed/myconfig_fixed.sumocfg --p3-pilot H1 --reward-mode legacy --route-executor matched "
      "--schema-version v2 --enable-live-eta --first-meaningful-branch --episodes 78 --eval-every 0 "
      "--eval-stochastic-samples 0 --seed 111 --run-name S4_PILOT_H1_E78 --runs-root %s/train" % tm.PART_B_ROOT).split()
RLTrainingPipeline.run = lambda self: result["cli"].append([self.p3_pilot, self.num_target_vehicles, self.num_random_vehicles])
result["cli"] = []
result["cli good"] = [refusal(lambda: train_rl.main(OK + more)) for more in ([], ["--num-target-vehicles", "1200"])]
result["cli bad"] = {" ".join(more): refusal(lambda: train_rl.main(OK + more)) for more in (
    ["--overwrite"], ["--torch-seed", "1"], ["--model-output", "%s/x.pt" % tm.PART_B_ROOT], ["--backend", "traci"],
    ["--best-model-output", "%s/x.pt" % tm.PART_B_ROOT], ["--eval-seeds", "31000"], ["--allow-backend-fallback"],
    ["--num-target-vehicles", "1600"], ["--spawn-interval", "1"], ["--target-pattern", "1"], ["--eval-every", "26"],
    ["--eval-stochastic-samples", "3"], ["--route-executor", "junction"], ["--disable-route-balance"], ["--seed", "101"],
    ["--disable-tail-delay-penalty"], ["--clip-epsilon", "0.2"], ["--minibatch-size", "1024"], ["--s4-smoke"],
    ["--no-popart"], ["--no-strict-protocol"], ["--enable-f3-cadence"], ["--runs-root", str(work / "outside")],
    ["--eval-seeds", "50000"], ["--eval-policy", "stochastic"])}
result["smoke alone"] = refusal(lambda: train_rl.main(["--s4-smoke", "--run-name", "x"]))
SMOKE = OK + "--s4-smoke --episodes 2 --seed 901 --run-name S4_PILOT_SMOKE".split()
result["cli smoke"] = [refusal(lambda: train_rl.main(SMOKE + ["--p3-pilot", regime])) for regime in ("H1", "H2")]
def recipe(name, seed, smoke, regime):
    pipeline = build(name, seed, smoke, regime)
    training = CleanTrainingLoop(pipeline).trainer.training_provenance
    assert training["recipe_hash"] == tm.recipe_hash(pipeline, tm.P3_PILOT_REGIMES[regime])
    assert "recipe_hash" not in pipeline.run_identity()
    return training["recipe_hash"], training["schedule_sha256"]
result["recipes"] = [recipe(*run) for run in (
    ("S4_PILOT_H1_E78", 111, False, "H1"), ("S4_PILOT_H1_other", 112, False, "H1"), ("S4_PILOT_H2_E78", 113, False, "H2"),
    ("S4_PILOT_H2_E78", 114, False, "H2"), ("S4_PILOT_SMOKE", 901, True, "H1"))]
result["written"] = [p for p in tree() if p not in before and not p.startswith("runs_part_b/tmp/")]  # Torch's cache.
''')
    assert found["good"] == ["H1", 1200, 0, 0.1875]
    assert found["schedule"] == list(sp.pattern3_permutation("P3-PILOT-TRAIN-H1", 111)[:78])
    assert "not part of this run" in found["beyond"] and "no frozen evaluation" in found["no eval"]
    assert "never overwrites" in found["loop overwrite"] and "never overwrites" in found["claim overwrite"]
    assert "route_balance_reward_scale is 0.0" in found["balance off"]
    assert "tail_delay_linear_penalty is 0.0" in found["tail off"]
    accepted = [name for name, error in found["constructor"].items() if error is None]
    assert not accepted
    assert "route_executor='matched'" in found["constructor"]["{'route_executor': 'junction'}"]
    for seeds in ("[50000]", "[40000]"):
        assert "TEST seeds" in found["constructor"]["{'frozen_eval_seeds': " + seeds + "}"]
    assert found["cli good"] == [None, None] and found["cli"] == [["H1", 1200, 150]] * 3  # The last one is a smoke run.
    assert all((error or "").startswith("exit 2") for error in found["cli bad"].values()), found["cli bad"]
    assert "needs --p3-pilot" in found["smoke alone"]
    assert found["cli smoke"][0] is None and "a smoke run is only for H1, not H2" in found["cli smoke"][1]
    (h1, a), (h1_again, b), (h2, _), (h2_again, _), (smoke, _) = found["recipes"]
    assert h1 == h1_again and a != b, "the schedule of a training seed is not part of the recipe"
    assert h2 == h2_again and len({h1, h2, smoke}) == 3
    assert found["written"] == [], "refused before any file exists"


def test_the_environment_is_part_of_the_preset(tmp_path):
    code = 'result["error"] = refusal(lambda: build("S4_PILOT_SMOKE"))'
    assert "PYTHONHASHSEED" in drive(tmp_path, code, PYTHONHASHSEED="1")["error"]
    assert "TMPDIR" in drive(tmp_path, code, TMPDIR=str(tmp_path))["error"]


def test_tmpdir_must_be_an_existing_directory_and_is_never_made(root, tmp_path, monkeypatch):
    (root / "tmp").mkdir()
    (root / "file").write_text("")
    (root / "link").symlink_to(root / "tmp")
    before = files(tmp_path)

    def problems(value):
        monkeypatch.setenv("TMPDIR", str(value))
        return [p for p in tm._environment_problems() if p.startswith("TMPDIR")]

    assert problems(root / "tmp") == [] == problems("{}/tmp/".format(root))
    for value, reason in ((root / "missing", "existing directory"), (root / "file", "existing directory"),
                          (root / "link", "symlink"), ("{}/link/".format(root), "symlink"), (root, "outside"),
                          (tmp_path, "outside"), (root / "tmp/../tmp", "'..'"), ("", "must be set")):
        found, = problems(value)
        assert reason in found, value
    assert files(tmp_path) == before


@pytest.mark.parametrize("regime, smoke, seed, episodes, name, reason", [
    ("H1", True, 901, 2, "S4_PILOT_SMOKE_a", None), ("H2", True, 901, 2, "S4_PILOT_SMOKE_a", "only for H1"),
    ("H1", True, 111, 2, "S4_PILOT_SMOKE", "training seed"), ("H1", True, 901, 78, "S4_PILOT_SMOKE", "episodes is 78"),
    ("H1", True, 901, 2, "S4_PILOT_H1", "starts with"), ("H2", False, 113, 78, "S4_PILOT_H2_E78", None)])
def test_a_smoke_run_is_only_for_h1(regime, smoke, seed, episodes, name, reason):
    found = tm._run_problems(regime, smoke, seed, episodes, name)
    assert found == [] if reason is None else len(found) == 1 and reason in found[0]


def recipe_pipeline(**changes):
    """Everything that a recipe reads, without a real pipeline."""
    from types import SimpleNamespace
    from core.mappo import MAPPOConfig
    config = SimpleNamespace(interface_hash=lambda: changes.pop("interface", "i"), protocol_hash=lambda: "p",
                             protocol=SimpleNamespace(net_sha256=changes.pop("net", "n")))
    return SimpleNamespace(**dict(dict(
        tm.REWARD_PRESET, **tm.LOOP_PRESET, mappo_config=MAPPOConfig(**dict(tm.PPO_PRESET, **changes.pop("ppo", {}))),
        run_config=config, s4_smoke=False, episodes=78, run_seed=111, run_name="a", model_output_path="a/policy.pt"),
        **changes))


def test_the_recipe_hash_covers_the_experiment_and_not_the_run():
    h1 = tm.P3_PILOT_REGIMES["H1"]
    recipe, expected = tm.recipe_dict(recipe_pipeline(), h1), tm.recipe_hash(recipe_pipeline(), h1)
    assert json.loads(json.dumps(recipe)) == recipe, "plain JSON"
    assert set(recipe["reward"]) == set(tm.REWARD_PRESET) and set(recipe["ppo"]) == set(tm.PPO_PRESET)
    for same in (dict(run_seed=112, run_name="b", model_output_path="b/policy.pt"), dict(team_reward_alpha=1),
                 dict(ppo=dict(actor_hidden_sizes=[256, 128])), dict(overwrite=True)):
        assert tm.recipe_hash(recipe_pipeline(**same), h1) == expected, same
    others = [dict({name: value + 1 for name, value in [item]}) for item in tm.REWARD_PRESET.items()
              if isinstance(item[1], float)]
    others += [dict(team_reward_mode="shared"), dict(ppo=dict(gamma=1.0)), dict(ppo=dict(actor_arch="attention")),
               dict(min_policy_decisions=20), dict(episodes=2), dict(s4_smoke=True), dict(interface="j"), dict(net="m")]
    hashes = [tm.recipe_hash(recipe_pipeline(**changes), h1) for changes in others]
    hashes += [tm.recipe_hash(recipe_pipeline(), preset) for preset in (tm.P3_PILOT_REGIMES["H2"], *tm.MIXTURES.values())]
    assert len({expected, *hashes}) == len(hashes) + 1


def test_the_preset_equals_the_one_of_p2_300():
    path = REPO / "runs_part_b/train/93ed94a7/P2_300/seed101/policy.pt"
    if not path.exists():
        pytest.skip("P2_300 is not here")
    from core.mappo import MAPPOConfig, load_mappo_checkpoint
    from dataclasses import asdict
    import torch
    checkpoint = load_mappo_checkpoint(str(path), device=torch.device("cpu"))[2]
    assert asdict(MAPPOConfig.from_checkpoint(checkpoint["config"])) == tm.PPO_PRESET
    saved = checkpoint["run_config"]
    assert saved["interface_hash"] == tm.INTERFACE_SHA256 and saved["protocol"] == tm.PROTOCOL_PRESET


# ==========================================================================
# T25: containment
# ==========================================================================
def test_t25_the_output_check(root, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    (root / "real").mkdir()
    (root / "inner").symlink_to(root / "real")
    tm.require_s4_output(root / "new/a.pt", root / "real/b")
    for path in (outside / "a", root, root / "../a", tmp_path / "runs_part_b_2/a", root / "link/a", root / "link",
                 root / "inner/a", REPO / "runs_deliverable_new_NYC/a", "relative/a"):
        with pytest.raises(OutputContainmentError):
            tm.require_s4_output(root / "good", path)
    # A link that the text of the path removes again: abspath and realpath agree, or the target is inside.
    (root / "deep/er").mkdir(parents=True)
    (root / "sibling").symlink_to(root / "real")
    (root / "far").symlink_to(root / "deep/er")
    (root / "dangling").symlink_to(root / "not_yet")
    assert os.path.realpath(root / "sibling/../a") == os.path.abspath(root / "sibling/../a")
    for path, reason in ((root / "sibling/../a", "'..'"), (root / "far/../a", "'..'"), (root / "real/../a", "'..'"),
                         (root / "real/../../runs_part_b/a", "'..'"), (root / "dangling", "symlink"),
                         (root / "dangling/a", "symlink"), ("{}/inner/./a".format(root), "symlink")):
        with pytest.raises(OutputContainmentError, match=re.escape(reason)):
            tm.require_s4_output(path)
    with monkeypatch.context() as patch:
        patch.chdir(tmp_path)
        tm.require_s4_output("runs_part_b/new/a.pt", "./runs_part_b//real/b")
        with pytest.raises(OutputContainmentError, match="symlink"):
            tm.require_s4_output("runs_part_b/inner/a")
    monkeypatch.setenv("PART_B_OUTPUT_ROOT", str(root / "real"))
    tm.require_s4_output(root / "real/b")
    with pytest.raises(OutputContainmentError):  # A narrower root of the environment counts too.
        tm.require_s4_output(root / "new/a.pt")
    monkeypatch.delenv("PART_B_OUTPUT_ROOT")
    monkeypatch.setattr(tm, "PART_B_ROOT", root / "link")
    with pytest.raises(OutputContainmentError, match="symlink"):
        tm.require_s4_output(root / "link/a")


def test_t25_nothing_is_written_through_a_symlink_or_over_another_run(tmp_path):
    found = drive(tmp_path, '''
import shutil
outside = work / "outside"
outside.mkdir()
train = tm.PART_B_ROOT / "train"
(train / "93ed94a7").mkdir(parents=True)
(train / "93ed94a7/S4_PILOT_SMOKE_link").symlink_to(outside)
result["linked name"] = refusal(lambda: build("S4_PILOT_SMOKE_link"))
pipeline = build("S4_PILOT_SMOKE_late")
loop = CleanTrainingLoop(pipeline)
(train / "93ed94a7/S4_PILOT_SMOKE_late").symlink_to(outside)
result["before the claim"] = refusal(loop.run)
result["same through pipeline"] = refusal(pipeline.run)
for name in ("clean_episodes.csv", "clean_provenance.jsonl"):
    def swap(loop, episode, name=name):
        path = train / "93ed94a7" / loop.pipeline.run_name / "seed901" / ("policy." + name)
        path.unlink(); path.symlink_to(outside / name)
        if name.endswith("jsonl"): loop._log_provenance(status="x")
    result[name] = played(build("S4_PILOT_SMOKE_" + name[6:10]), (900, 900), after=swap)["error"]
def swap_model(loop, episode):
    if episode == 1: os.symlink(outside / "policy.pt", loop.pipeline.model_output_path)
result["checkpoint"] = played(build("S4_PILOT_SMOKE_model"), (900, 900), after=swap_model)["error"]
def swap_runs(loop, episode):
    os.symlink(outside, loop.runs_dir)
    CleanTrainingLoop._simulate(loop, 28500, None, 1.0, "train", episode, loop.regime)  # The real one.
result["runs"] = played(build("S4_PILOT_SMOKE_runs"), (900, 900), after=swap_runs)["error"]
result["outside"] = sorted(p.name for p in outside.iterdir())
first = played(build("S4_PILOT_SMOKE"), (900, 900))["error"]
content = {p: p.read_bytes() for p in (train / "93ed94a7/S4_PILOT_SMOKE").rglob("*") if p.is_file()}
result["second run"] = [first, refusal(build("S4_PILOT_SMOKE").run)]
result["unchanged"] = content == {p: p.read_bytes() for p in (train / "93ed94a7/S4_PILOT_SMOKE").rglob("*") if p.is_file()}
''')
    for name in ("linked name", "before the claim", "same through pipeline", "clean_episodes.csv", "checkpoint"):
        assert found[name].startswith("OutputContainmentError"), (name, found[name])
    for name in ("clean_provenance.jsonl", "runs"):
        assert "OutputContainmentError" in found[name], (name, found[name])
    assert found["outside"] == []
    assert found["second run"][0] is None and found["second run"][1].startswith("OutputClaimError")
    assert found["unchanged"]


# ==========================================================================
# T14, T35: isolation of the scenarios
# ==========================================================================
def test_t14_the_seeds_of_every_stage_are_disjoint():
    used = {"pilot training " + name: set(sp.PATTERN3_SEED_POOLS[r.train_pool].seeds)
            for name, r in tm.P3_PILOT_REGIMES.items()}
    for regime in tm.MIXTURES["t3_mix_v1"].regimes[1:]:
        used["training " + regime.name] = set(sp.PATTERN3_SEED_POOLS[regime.train_pool].seeds)
        used["selection " + regime.name] = set(regime.select_seeds)
    used.update((name, set(seeds)) for name, seeds in sp.validate_s4_seed_sets(LISTS).items())
    for (first, a), (second, b) in itertools.combinations(used.items(), 2):
        assert not a & b, (first, second)


def evaluation(output, *options, purpose="s4_pilot", regime="H1", seeds=("--seed-set", "S4-PILOT-GATE-H1"), arms=("A3",),
               load=(1200, 150, 0.1875)):
    return [str(item) for item in (
        "--purpose", purpose, "--regime", regime, "--pattern", 3, "--controlled", load[0], "--background", load[1],
        "--spawn-interval", load[2], "--net", FIXED_NET, "--output-dir", output, *seeds, "--arms", *arms, *options)]


@pytest.mark.parametrize("changes, reason", [
    (dict(seeds=("--seeds", "29400-29419")), "needs --seed-set"),
    (dict(seeds=("--seed-set", "S4-PILOT-GATE-H1", "--seeds", "29400")), "exclude each other"),
    (dict(seeds=()), "Pass --seeds"),
    (dict(seeds=("--seed-set", "S4-SCREEN-P3")), "not for purpose s4_pilot"),
    (dict(seeds=("--seed-set", "S4-CONFIRM-P3")), "not for purpose s4_pilot"),
    (dict(seeds=("--seed-set", "S4-PILOT-GATE-H2")), "Seed set S4-PILOT-GATE-H2 needs"),
    (dict(regime="H2"), "Seed set S4-PILOT-GATE-H1 needs"), (dict(load=(450, 150, 0.5)), "Seed set S4-PILOT-GATE-H1 needs"),
    (dict(purpose="pilot"), "not for purpose pilot"), (dict(purpose="zeroshot"), "not for purpose zeroshot"),
    *((dict(purpose=purpose, seeds=("--seeds", seed)), "is kept for")
      for purpose in ("zeroshot", "repeat", "pilot") for seed in (25000, 28500, 29000, 29300, 29400, 33040, 33200, 33299)),
    *((dict(purpose=purpose, seeds=("--seeds", seed)), "TEST seeds|needs --seed-set")
      for purpose in ("s4_pilot", "zeroshot") for seed in CLOSED_SEEDS)])
def test_t14_t35_the_driver_refuses_other_scenarios(root, monkeypatch, changes, reason):
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    with pytest.raises(SystemExit, match="REFUSED.*(" + reason + ")"):
        pe.main(evaluation(root / "new", **changes))
    assert files(root) == []


def test_the_pilot_gate_is_planned_and_checked_again_before_it_runs(root, monkeypatch, capsys):
    assert pe.main(evaluation(root / "new", "--dry-run", arms=("A3", "A0t"))) == 0
    assert "40 runs, 2 arms, 20 scenarios" in capsys.readouterr().out
    campaign = pe.build_campaign(pe.build_parser().parse_args(evaluation(root / "new")))
    assert campaign.plan["seed_set"] == "S4-PILOT-GATE-H1" and campaign.plan["seeds"] == list(range(29400, 29420))
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    for seed, plan, reason in ((40000, {}, "TEST"), (50000, {}, "TEST"), (29420, {}, "not those"), (29400, {}, "not those"),
                               (29400, {"purpose": "zeroshot"}, "not for purpose"),
                               (29400, {"purpose": "zeroshot", "seed_set": None}, "kept for")):
        runs = tuple(run._replace(spec=replace(run.spec, scenario_seed=seed)) for run in campaign.runs[:1])
        with pytest.raises(ValueError, match=reason):
            pe.execute(pe.Campaign({**campaign.plan, **plan}, runs), root / "new", 1)
    assert files(root) == []


def test_execute_checks_the_policies_and_the_load_again(root, tmp_path, monkeypatch):
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    pilot, other = as_pilot(tmp_path / "pilot.pt", 111), as_pilot(tmp_path / "other.pt", 111, note="other")
    good = pe.build_campaign(pe.build_parser().parse_args(evaluation(
        root / "new", "--finalist-checkpoints", pilot, arms=("L*", "A3"))))
    pe._check_runs(good)
    entry, = good.plan["checkpoints"]

    def changed(plan={}, only=lambda run: True, **spec):
        return pe.Campaign({**good.plan, **plan}, tuple(
            run._replace(spec=replace(run.spec, **spec)) if only(run) else run for run in good.runs))

    def learned(run):
        return run.label == "L*"

    def refused(campaign, reason):
        with pytest.raises(pe.PreflightError, match=reason):
            pe.execute(campaign, root / "new", 1)
        assert files(root) == []

    # Only the runs, only the plan, or both.
    refused(changed(only=learned, checkpoint=other), "checkpoint of the run")
    refused(changed(only=lambda run: not learned(run), checkpoint=pilot), "not those that the plan lists")
    refused(changed(only=learned, checkpoint=None), "not those that the plan lists")
    refused(changed(dict(checkpoints=[dict(entry, path=other)]), learned, checkpoint=other), "checkpoints changed")
    refused(changed(dict(checkpoints=[dict(entry, sha256="0" * 64)])), "checkpoints changed")
    refused(changed(dict(checkpoints=[dict(entry, interface_hash="x")])), "checkpoints changed")
    refused(changed(dict(checkpoints=[])), "checkpoint of the run")
    refused(changed(dict(finalist="F1F2F3")), "checkpoints changed")
    for name, value in dict(pattern=2, controlled=450, background=300, spawn_interval=0.5).items():
        refused(changed({name: value}), "needs regime")
        refused(changed(**{name: value}), name + " of the run")
        refused(changed({name: value}, **{name: value}), "needs regime")
    refused(changed(dict(regime="H2")), "needs regime")
    refused(changed(dict(sumo_seeds=3)), "needs regime")
    refused(changed(horizon=100), "horizon of the run")
    refused(changed(train_seed=112), "not those that the plan lists")
    refused(changed(only=learned, arm="A5"), "arm of the run|not those that the plan lists")
    refused(pe.Campaign(good.plan, good.runs + good.runs[:1]), "not those that the plan lists")

    # The file itself changes after the plan was made, or is gone.
    as_pilot(pilot, 111, note="replaced")
    refused(good, "checkpoints changed")
    for changes, reason in ((dict(s4_smoke=True), "not promotable"), (dict(p3_pilot=None), "not promotable")):
        as_pilot(pilot, 111, **changes)
        refused(good, reason)
    os.unlink(pilot)
    refused(good, "cannot be read")

    # A pilot policy that is smuggled into a plan for another purpose.
    zeroshot = pe.build_campaign(pe.build_parser().parse_args(evaluation(
        root / "new", "--finalist-checkpoints", CHAMPION, arms=("L*",), purpose="zeroshot", seeds=("--seeds", "33000"))))
    as_pilot(pilot, 201)
    runs = tuple(run._replace(spec=replace(run.spec, checkpoint=pilot)) for run in zeroshot.runs)
    entry = dict(zeroshot.plan["checkpoints"][0], path=pilot, sha256=sha256_file(pilot))
    refused(pe.Campaign({**zeroshot.plan, "checkpoints": [entry]}, runs), "Only purpose s4_pilot")


@pytest.mark.parametrize("seed", CLOSED_SEEDS)
def test_t35_closed_test_seeds_are_refused_by_every_new_function(seed):
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.regime, loop.schedule = tm.P3_PILOT_REGIMES["H1"], (seed,)
    loop.pipeline = type("Pipeline", (), {"episodes": 1})
    for refused in (lambda: sp.require_pool([seed], "P3-PILOT-TRAIN-H1"), lambda: loop.scenario_seed(0),
                    lambda: loop.rollout(0, scenario_seed=seed), lambda: loop.rollout(0),
                    lambda: pe.check_seed_use("s4_pilot", "S4-PILOT-GATE-H1", [seed]),
                    lambda: pe.check_seed_use("zeroshot", None, [seed]),
                    lambda: sp.resolve_seed_set("S4-SCREEN-P2A", {"VAL_COMPARE": [seed] * 100}),
                    lambda: sp.validate_new_test_block(seed, seed)):
        with pytest.raises(ValueError, match="TEST|overlap|reserved"):
            refused()


# ==========================================================================
# Which policies may be evaluated
# ==========================================================================
def as_pilot(path, seed, regime="H1", **changes):
    """The archived champion, labelled as the policy of a pilot."""
    import torch
    checkpoint = torch.load(REPO / CHAMPION, map_location="cpu", weights_only=False)
    checkpoint["training_provenance"].update(dict(
        train_seed=seed, run_name="S4_PILOT_{}_E78".format(regime), p3_pilot=regime, s4_smoke=False, promotable=False,
        episodes=78), **changes)
    checkpoint["update_steps"] = checkpoint["training_provenance"]["episodes"]
    torch.save(checkpoint, path)
    return str(path)


def test_smoke_policies_are_refused_and_pilots_only_have_their_gate(root, tmp_path):
    def plan(path, **options):
        argv = evaluation(root / "new", "--finalist-checkpoints", path, arms=("L*", "A3"), **options)
        return pe.build_campaign(pe.build_parser().parse_args(argv)).plan["checkpoints"]

    other = dict(purpose="zeroshot", seeds=("--seeds", "33000"))
    pilot = as_pilot(tmp_path / "pilot.pt", 111)
    assert plan(pilot)[0]["train_seed"] == 111
    assert plan(pilot, regime="H2", seeds=("--seed-set", "S4-PILOT-GATE-H2"), load=(1600, 300, 0.28125)), "transfer"
    assert plan(CHAMPION)[0]["train_seed"] == plan(CHAMPION, **other)[0]["train_seed"] == 201
    with pytest.raises(pe.PreflightError, match="Only purpose s4_pilot"):
        plan(pilot, **other)
    for changes in (dict(s4_smoke=True), dict(s4_smoke=True, promotable=True), dict(p3_pilot=None)):
        smoke = as_pilot(tmp_path / "smoke.pt", 901, **changes)
        for options in ({}, other):
            with pytest.raises(pe.PreflightError, match="not promotable"):
                plan(smoke, **options)


# ==========================================================================
# The stop rule
# ==========================================================================
def test_the_stop_rule_has_inclusive_limits():
    for h1, h2, decision in ((40.0, 120.0, "CONTINUE"), (-5.0, 0.0, "CONTINUE"), (40.01, 0.0, "STOP_PILOT"),
                             (0.0, 120.01, "STOP_PILOT"), (90.0, 200.0, "STOP_PILOT")):
        assert pb.classify_s4_pilot({"H1": h1, "H2": h2}) == decision
    for bad in ({"H1": 0.0}, {"H1": 0.0, "H2": float("nan")}, {"H1": 0.0, "H2": 0.0, "H0": 0.0}):
        with pytest.raises(ValueError):
            pb.classify_s4_pilot(bad)


@pytest.fixture
def gate(root, monkeypatch):
    """Made-up evaluations of the pilot gate, which skip the validator and have no checkpoint files."""
    evaluations, policies = {}, {}

    def make(name, regime, gaps, run="S4_PILOT_{}_E78", trained_on=None, arms=("L*", "A3", "A0t"), policy={}, hashes={},
             **changes):
        load, seeds = tm.P3_PILOT_REGIMES[regime], sp.resolve_seed_set("S4-PILOT-GATE-" + regime)
        trained_on = trained_on or regime

        def rows(arm, train_seed, cost):
            return [{"arm": arm, "run_id": "{}-{}-{}".format(arm, train_seed, s), "scenario_seed": s,
                     "sumo_replicate": 0, "policy_seed": 0, "train_seed": train_seed, "stratum": "MULTI",
                     "destination": "scenario:{}".format(s), "mean_cost": cost + 3.0 * (s % 7), "problems": [],
                     "run": {"checkpoint": "x.pt" if arm == "L*" else None}} for s in seeds]

        found = [row for seed, gap in gaps.items() for row in rows("L*", seed, 500.0 + gap)]
        found += [row for arm, cost in (("A3", 500.0), ("A0t", 900.0)) if arm in arms for row in rows(arm, 0, cost)]
        checkpoints = [{"train_seed": seed, "sha256": hashes.get(seed, "{}-{}".format(trained_on, seed)), "path": "x"}
                       for seed in gaps]
        plan = {"purpose": "s4_pilot", "regime": regime, "pattern": 3, "controlled": load.controlled,
                "background": load.background, "spawn_interval": load.spawn_interval, "horizon": 4000,
                "time_to_teleport": 300, "backend": "libsumo", "trip_ledger_sha256": "x", "arms": list(arms),
                "seeds": list(seeds), "seed_set": "S4-PILOT-GATE-" + regime, "replicates": {str(s): 1 for s in seeds},
                "checkpoints": checkpoints, "net": {"sha256": pe.FIXED_NYC_NET_SHA256}}
        directory = root / name
        directory.mkdir()
        evaluations[str(directory)] = pb.Evaluation(directory, dict(plan, **changes), tuple(found))
        policies[id(checkpoints)] = [dict(
            dict(run_name=run.format(trained_on), p3_pilot=trained_on, s4_smoke=False, episodes=78, updates=78, path="x",
                 sha256=c["sha256"], train_seed=c["train_seed"]), **policy) for c in checkpoints]
        return directory

    monkeypatch.setattr(pb, "load_evaluation", lambda directory, allow_other_net=False: evaluations[str(directory)])
    monkeypatch.setattr(pb, "_demand_problems", lambda rows: [])
    monkeypatch.setattr(pb, "_describe_policies", lambda plan: policies[id(plan["checkpoints"])])
    monkeypatch.setattr(pb, "evaluation_sha256", lambda evaluation: "made up")
    return make


@pytest.mark.parametrize("h1, h2, decision, second", [
    ({111: 30.0, 112: 50.0}, {113: 119.0}, "CONTINUE", False),
    ({111: 35.0, 112: 50.0}, {113: 50.0}, "STOP_PILOT", False),
    ({111: 10.0, 112: 20.0}, {113: 150.0}, "STOP_PILOT", True),
    ({111: 10.0, 112: 20.0}, {113: 150.0, 114: 80.0}, "CONTINUE", False),
    ({111: 10.0, 112: 20.0}, {113: 150.0, 114: 100.0}, "STOP_PILOT", False),
    ({111: 90.0, 112: 90.0}, {113: 150.0}, "STOP_PILOT", False)])
def test_the_decision_of_the_pilot(gate, root, capsys, h1, h2, decision, second):
    first, other = gate("h1", "H1", h1), gate("h2", "H2", h2)
    output = root / "decision.json"
    assert pb.main(["--s4-pilot", "H1", str(first), "--s4-pilot", "H2", str(other), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert (report["decision"], report["second_h2_seed_needed"], report["final"]) == (decision, second, not second)
    assert report["regimes"]["H1"]["mean_gap_s"] == pytest.approx(sum(h1.values()) / 2)
    assert report["regimes"]["H2"]["gap_by_training_seed"] == pytest.approx({str(k): v for k, v in h2.items()})
    assert report["regimes"]["H1"]["arm_costs"]["A0t"] == pytest.approx(report["regimes"]["H1"]["reference_cost"] + 400)
    shown = capsys.readouterr().out
    assert "S4 pilot: " + decision in shown and ("Train seed 114" in shown) == second
    with pytest.raises(SystemExit, match="exists already"):
        pb.main(["--s4-pilot", "H1", str(first), "--s4-pilot", "H2", str(other), "--output", str(output)])


@pytest.mark.parametrize("h1, first", [(0.0, 119.0), (0.0, 120.0), (41.0, 150.0), (41.0, 50.0)])
def test_a_second_h2_seed_needs_a_reason(gate, root, h1, first):
    """Otherwise a bad second seed could turn a pilot that passed into STOP_PILOT, or a good one save a failed one."""
    one = gate("h1", "H1", {111: h1, 112: h1})
    for index, second in enumerate((900.0, -900.0)):
        both = gate("h2_{}".format(index), "H2", {113: first, 114: second})
        for argv in (["--s4-pilot", "H1", str(one), "--s4-pilot", "H2", str(both)],
                     ["--s4-pilot", "H2", str(both), "--s4-pilot", "H1", str(one)]):
            with pytest.raises(SystemExit, match="REFUSED.*seed 114 is not authorized"):
                pb.main([*argv, "--output", str(root / "decision.json")])
    assert not (root / "decision.json").exists()


def test_a_second_h2_seed_is_accepted_at_the_limit_of_h1(gate):
    dirs = {"H1": gate("h1", "H1", {111: 40.0, 112: 40.0}), "H2": gate("h2", "H2", {113: 120.5, 114: 100.0})}
    report = pb.evaluate_s4_pilot(dirs)
    assert (report["decision"], report["final"]) == ("CONTINUE", True)


@pytest.mark.skipif(not (REPO / "runs_part_b/train/93ed94a7/P2_300").exists(), reason="P2_300 is not here")
def test_the_pinned_p2_300_checkpoints_are_the_real_ones():
    for seed, digest in pb.P2_300_CHECKPOINTS.items():
        assert sha256_file(REPO / "runs_part_b/train/93ed94a7/P2_300/seed{}/policy.best.pt".format(seed)) == digest


def test_the_p2_300_context_needs_its_three_pinned_checkpoints(gate):
    pins = {101: "a96f895c46936ce34e8c288cc014e2f801f21545590e8cb75c8a837c413568c0",
            102: "002e2a28aac64eb1a543b995c20ee79cda800585848fb81be6ba24612ad66cf9",
            103: "6b06099969c15104a7bdc1720ca0e79b4f3dbef3b6c9bf561c346ef447928816"}
    assert pb.P2_300_CHECKPOINTS == pins
    dirs = {"H1": gate("h1", "H1", {111: 0.0, 112: 0.0}), "H2": gate("h2", "H2", {113: 0.0})}

    def context(name, seeds=(101, 102, 103), hashes=pins, run="P2_300"):
        directory = gate(name, "H1", dict.fromkeys(seeds, 1.0), run=run, trained_on="P2", arms=("L*",), hashes=hashes)
        return pb.evaluate_s4_pilot(dirs, [("P2_300", "H1", directory)])["context"]

    assert len(context("good")) == 1
    for name, wrong in dict(
            two=dict(seeds=(101, 102)), four=dict(seeds=(101, 102, 103, 104)), others=dict(seeds=(104, 105, 106)),
            swapped=dict(hashes={**pins, 101: pins[102], 102: pins[101]}), file=dict(hashes={**pins, 103: "policy.pt"}),
            name=dict(run="P2_F1F2")).items():
        with pytest.raises(ValueError, match="does not have exactly the policies of P2_300"):
            context(name, **wrong)


def test_context_is_reported_and_never_decides(gate, root):
    dirs = {"H1": gate("h1", "H1", {111: 0.0, 112: 0.0}), "H2": gate("h2", "H2", {113: 0.0})}
    p2 = gate("p2", "H1", dict.fromkeys((101, 102, 103), 900.0), run="P2_300", trained_on="P2", arms=("L*",),
              hashes=pb.P2_300_CHECKPOINTS)
    transfer = gate("transfer", "H2", {111: 700.0, 112: 700.0}, trained_on="H1", arms=("L*",))
    argv = [item for name, path in dirs.items() for item in ("--s4-pilot", name, str(path))]
    argv += ["--s4-context", "P2_300", "H1", str(p2), "--s4-context", "H1_TRANSFER", "H2", str(transfer)]
    assert pb.main([*argv, "--output", str(root / "decision.json")]) == 0
    report = json.loads((root / "decision.json").read_text())
    assert report["decision"] == "CONTINUE"
    assert [(c["context"], c["regime"], round(c["mean_gap_s"])) for c in report["context"]] == [
        ("P2_300", "H1", 900), ("H1_TRANSFER", "H2", 700)]
    for wrong in (("P2_300", "H2", transfer), ("H1_TRANSFER", "H1", p2), ("other", "H1", p2), ("P2_300", "H2", p2)):
        with pytest.raises(ValueError):
            pb.evaluate_s4_pilot(dirs, [wrong])


@pytest.mark.parametrize("h1, h2, reason", [
    (dict(gaps={111: 0.0}), {}, "needs training seeds"), (dict(gaps={111: 0.0, 113: 0.0}), {}, "needs training seeds"),
    ({}, dict(gaps={114: 0.0}), "needs training seeds"), (dict(policy={"s4_smoke": True}), {}, "not the final policy"),
    (dict(policy={"updates": 40}), {}, "not the final policy"), (dict(trained_on="H2"), {}, "not the final policy"),
    (dict(purpose="pilot"), {}, "needs an evaluation with purpose s4_pilot"), (dict(controlled=450), {}, "controlled of"),
    (dict(seed_set=None), {}, "seed_set of"), (dict(seeds=[29400]), {}, "seeds of"),
    (dict(replicates={}), {}, "replicates of"), (dict(arms=("L*", "A0t")), {}, "no runs of A3"),
    (dict(arms=("A3", "A0t")), {}, "no runs of L"), (dict(regime_label="H2"), {}, "is regime")])
def test_an_incomplete_pilot_gives_no_decision(gate, root, h1, h2, reason):
    label = h1.pop("regime_label", None) if "regime_label" in h1 else None
    first = gate("h1", "H1", **dict(dict(gaps={111: 0.0, 112: 0.0}), **h1))
    if label:
        pb.load_evaluation(first).plan["regime"] = label
    second = gate("h2", "H2", **dict(dict(gaps={113: 0.0}), **h2))
    output = root / "decision.json"
    with pytest.raises(SystemExit, match="REFUSED.*" + re.escape(reason)):
        pb.main(["--s4-pilot", "H1", str(first), "--s4-pilot", "H2", str(second), "--output", str(output)])
    assert not output.exists()


def test_the_options_of_the_decision(gate, root):
    first = str(gate("h1", "H1", {111: 0.0, 112: 0.0}))
    for argv, reason in (
            (["--s4-pilot", "H1", first], "need --output"), (["--s4-pilot", "H1", first, first], "either"),
            (["--s4-pilot", "H1", first, "--output", str(root / "o")], "needs an evaluation of each"),
            (["--s4-pilot", "H1", first, "--s4-pilot", "H1", first, "--output", str(root / "o")], "given twice"),
            ([first, "--s4-context", "P2_300", "H1", first], "needs --s4-pilot")):
        with pytest.raises(SystemExit, match="REFUSED.*" + reason):
            pb.main(argv)


def test_the_gate_from_real_simulations(root, tmp_path, monkeypatch):
    """Driver, validator and stop rule together, with a small load and two scenarios per regime."""
    pytest.importorskip("libsumo")
    small = {name: replace(r, controlled=20, background=10, spawn_interval=0.5) for name, r in tm.P3_PILOT_REGIMES.items()}
    for module in (pe, pb):
        monkeypatch.setattr(module, "P3_PILOT_REGIMES", small)
    for name in ("H1", "H2"):
        chosen = sp.S4_SEED_SETS["S4-PILOT-GATE-" + name]
        monkeypatch.setitem(sp.S4_SEED_SETS, chosen.name, chosen._replace(last=chosen.first + 1))
    paths = {seed: as_pilot(tmp_path / "{}.pt".format(seed), seed, regime)
             for seed, regime in ((111, "H1"), (112, "H1"), (113, "H2"))}
    for name, regime, seeds, arms in (("h1", "H1", (111, 112), ("L*", "A3", "A0t")), ("h2", "H2", (113,), ("L*", "A3", "A0t")),
                                      ("transfer", "H2", (111, 112), ("L*",))):
        assert pe.main(evaluation(
            root / name, "--workers", 6, "--finalist-checkpoints", *(paths[s] for s in seeds), regime=regime, arms=arms,
            seeds=("--seed-set", "S4-PILOT-GATE-" + regime), load=(20, 10, 0.5))) == 0
    argv = ["--s4-pilot", "H1", str(root / "h1"), "--s4-pilot", "H2", str(root / "h2"),
            "--s4-context", "H1_TRANSFER", "H2", str(root / "transfer")]
    assert pb.main([*argv, "--output", str(root / "decision.json")]) == 0
    report = json.loads((root / "decision.json").read_text())
    rows = json.loads((root / "h1/results.json").read_text())["results"]

    def mean(arm):
        costs = [row["mean_cost"] for row in rows if row["arm"] == arm]
        return sum(costs) / len(costs)

    assert report["regimes"]["H1"]["mean_gap_s"] == pytest.approx(mean("L*") - mean("A3"))
    assert report["decision"] in ("CONTINUE", "STOP_PILOT") and len(report["context"]) == 1
    # The ordinary report of a pilot evaluation gives no verdict.
    assert pb.main([str(root / "h1"), "--draws", "1000"]) == 0
    assert all(c["category"] is None for c in json.loads((root / "h1/gate_report.json").read_text())["comparisons"])
    as_pilot(paths[111], 111, note="another file")
    with pytest.raises(pb.ValidationError, match="not the evaluated checkpoint"):
        pb.evaluate_s4_pilot({"H1": root / "h1", "H2": root / "h2"})


# ==========================================================================
# Other training does not change
# ==========================================================================
def test_the_new_options_are_off_by_default(tmp_path):
    args = train_rl.build_parser().parse_args([])
    assert args.p3_pilot is None and args.s4_smoke is False
    pipeline = RLTrainingPipeline(FIXED_CFG, str(tmp_path / "policy.pt"), route_executor="matched", target_pattern=2)
    loop = CleanTrainingLoop(pipeline)
    assert pipeline.p3_pilot is None and loop.regime is None and pipeline.max_discarded_episodes == 5
    assert loop.schedule == sp.training_permutation(sp.train_roster(loop.classify), 0) and loop.scenario_seed(3) == loop.schedule[3]
    assert not {"p3_pilot", "promotable", "s4_smoke", "episodes", "regime", "recipe_hash"} & set(pipeline.trainer.training_provenance)
    assert "p3_pilot" not in pipeline.run_identity()
    with pytest.raises(ValueError, match="needs p3_pilot"):
        RLTrainingPipeline(FIXED_CFG, str(tmp_path / "policy.pt"), s4_smoke=True)
