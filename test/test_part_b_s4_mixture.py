"""Stage S4-4 (T3_MIX Plan v3): the mixture, its selection and record, and the freeze and gate tools of S4."""

import csv
import itertools
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_part_b_s4_pilot import CHAMPION, CLOSED_SEEDS, FIXED_NET, REPO, drive, files, manifest, root  # noqa: F401

import eval_suite
from core import training_mixture as tm
from core.clean_training import (
    EPISODE_FIELDS, EVAL_METRICS, MIXTURE_EVAL_FIELDS, MIXTURE_FIELDS, REGIME_FIELDS, CleanTrainingLoop)
from core.mappo import MAPPOConfig, describe_checkpoint
from core.provenance import sha256_file
from tools import part_b_eval as pe
from tools import part_b_stats as pb
from tools import stats_protocol as sp
from tools.stats_protocol import FAILED, NOT_ESTABLISHED, PASSED

V1, V1B = tm.MIXTURES["t3_mix_v1"], tm.MIXTURES["t3_mix_v1b"]
P2_300_BEST = REPO / "runs_part_b/train/93ed94a7/P2_300/seed101/policy.best.pt"
needs_p2_300 = pytest.mark.skipif(not P2_300_BEST.exists(), reason="P2_300 is not here")


# What --freeze-s4-refs stores of the P2_300 policies.
P2_ENTRY = {"policies": "P2_300", "checkpoints": {str(k): v for k, v in tm.P2_300_CHECKPOINTS.items()},
            "cost_by_training_seed": {"101": 509.431, "102": 511.389, "103": 525.744}}


def write_refs(directory, costs=None, p2_seeds=tuple(range(31000, 31040)), name="s4_refs.json", mixture=V1, p2={}, **changes):
    """A file like that of --freeze-s4-refs. ``p2`` changes its entry for P2."""
    costs = costs or {"P2": 515.521, "H1": 295.0, "H2": 310.0, "H0": 160.0}
    refs = {"version": 1, "purpose": "s4_refs", "net_sha256": tm.FIXED_NYC_NET_SHA256, "references": {
        r.name: {"cost": costs[r.name], "arm": "L*" if r.pattern == 2 else "A3",
                 "seeds": list(p2_seeds if r.pattern == 2 else r.select_seeds)} for r in mixture.regimes}}
    refs["references"]["P2"].update(dict(P2_ENTRY, **p2))
    refs = dict(refs, **changes)
    refs["refs_sha256"] = tm.content_sha256(refs)
    (Path(directory) / name).write_text(json.dumps(refs))
    return Path(directory) / name


# ==========================================================================
# The mixture in a process with libsumo and PYTHONHASHSEED=0
# ==========================================================================
# Loads are small, and the frozen evaluation uses one P2 scenario per stratum.
MIX = r'''
import dataclasses, hashlib, random
import torch
import eval_suite
P2_SEEDS = (31000, 31006, 31011)
def small():
    """Loads and selection lists that a test can simulate. The cycle and the seed pools stay."""
    loads = dict(P2=(60, 20, 0.5), H1=(75, 25, 0.5), H2=(80, 20, 0.5), H0=(50, 10, 0.5))
    for name, m in list(tm.MIXTURES.items()):
        tm.MIXTURES[name] = dataclasses.replace(m, regimes=tuple(dataclasses.replace(
            r, controlled=loads[r.name][0], background=loads[r.name][1], spawn_interval=loads[r.name][2],
            select_seeds=r.select_seeds[:1]) for r in m.regimes))
    CleanTrainingLoop._eval_seeds = lambda self: P2_SEEDS
    tm.P2_SELECT_SEEDS = P2_SEEDS
def write_refs(costs=None, name="s4_refs.json", p2_seeds=None):
    m = tm.MIXTURES["t3_mix_v1"]
    p2_seeds = p2_seeds or P2_SEEDS
    refs = {"version": 1, "purpose": "s4_refs", "net_sha256": tm.FIXED_NYC_NET_SHA256, "references": {
        r.name: {"cost": (costs or {}).get(r.name, 300.0), "arm": "A3",
                 "seeds": list(p2_seeds if r.pattern == 2 else r.select_seeds)} for r in m.regimes}}
    refs["references"]["P2"].update(cost=515.521, arm="L*", policies="P2_300", checkpoints=tm.P2_300_CHECKPOINTS,
                                    cost_by_training_seed=tm.S4_P2_SCORES)
    refs = json.loads(json.dumps(refs))
    refs["refs_sha256"] = tm.content_sha256(refs)
    tm.PART_B_ROOT.mkdir(exist_ok=True)
    (tm.PART_B_ROOT / name).write_text(json.dumps(refs))
def mix(name="S4_SMOKE", seed=901, smoke=True, mixture="t3_mix_v1", **options):
    p2 = tm.MIXTURES["t3_mix_v1"].regime("P2")
    return build(name, seed, smoke, None, **dict(dict(
        mixture=mixture, episodes=16 if smoke else 312, eval_every=8 if smoke else 104, target_pattern=2,
        num_target_vehicles=p2.controlled, num_random_vehicles=p2.background, spawn_interval=p2.spawn_interval,
        eval_spawn_interval=p2.spawn_interval), **options))
def folder(pipeline):
    return Path(os.path.dirname(pipeline.model_output_path))
def table(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))
def digest(trainer):
    """Weights, optimizers, PopArt, config and every random state."""
    def plain(value):
        if isinstance(value, torch.Tensor): return value.numpy().tobytes().hex()
        if isinstance(value, dict): return sorted((str(k), plain(v)) for k, v in value.items())
        if isinstance(value, (list, tuple)): return [plain(v) for v in value]
        return repr(value)
    state = [trainer.actor.state_dict(), trainer.critic.state_dict(), trainer.actor_optimizer.state_dict(),
             trainer.critic_optimizer.state_dict(), trainer.value_normalizer.state_dict(), dataclasses.asdict(trainer.config),
             random.getstate(), np.random.get_state()[1].tobytes().hex(), torch.get_rng_state(), len(trainer.buffer),
             trainer.update_steps, trainer.transitions_collected]
    return hashlib.sha256(json.dumps([plain(s) for s in state]).encode()).hexdigest()
'''

SCORES = r'''
small()
write_refs()
METRICS = {name: 0.0 for name in core.clean_training.EVAL_METRICS}
costs = {"P2": [515.521] * 20, "H1": [300.0] * 20, "H2": [300.0] * 20, "H0": [300.0] * 20}
def scored(self, seed, episode, rng=None, regime=None):
    assert rng is None and regime is not None
    cost = costs[regime.name][episode // 8]
    return dict(METRICS, mean_cost=cost, clean_arrivals=1.0, manifest_sha256="m", nonbaseline_rate=0.5, routes_installed=1)
CleanTrainingLoop._evaluate = scored
CleanTrainingLoop._baseline = lambda self, seed, regime=None: dict(
    METRICS, mean_cost=300.0, clean_arrivals=1.0, manifest_sha256="m")
'''


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """Everything is real but the simulations: demand, transitions and evaluation scores are made up."""
    return drive(tmp_path_factory.mktemp("mix"), MIX + SCORES + '''
SIZES = [3000, 900, 5000, 900, 3000, 900, 500, 900] * 2
def run(name, sizes=SIZES, **options):
    hooks = {k: options.pop(k) for k in ("before", "fail", "after") if k in options}
    pipeline = mix(name, **options)
    found = played(pipeline, sizes, **hooks)
    completion = folder(pipeline) / "completion.json"
    found["completion"] = json.loads(completion.read_text()) if completion.exists() else None
    found["eval"] = table(folder(pipeline) / "policy.clean_frozen_eval.csv") if (
        folder(pipeline) / "policy.clean_frozen_eval.csv").exists() else []
    best = pipeline.best_model_output_path
    found["best"] = core.provenance.sha256_file(best) if os.path.exists(best) else None
    found["best episode"] = json.load(open(best + ".meta.json"))["episode"] if found["best"] else None
    found["config"] = [dataclasses.asdict(pipeline.trainer.config)["minibatch_size"], pipeline.trainer.config == pipeline.mappo_config]
    found["stored config"] = torch.load(best, weights_only=False)["config"]["minibatch_size"] if found["best"] else None
    return found
result["ok"] = run("S4_SMOKE_ok")
result["v1b"] = run("S4_SMOKE_v1b", mixture="t3_mix_v1b")
costs["H1"] = [330.0, 310.0]
result["improves"] = run("S4_SMOKE_better")
costs["H1"] = [300.0, 310.0]
result["worse"] = run("S4_SMOKE_worse")
costs["H1"] = [300.0, float("nan")]
result["nan"] = run("S4_SMOKE_nan")
costs["H1"] = [300.0] * 2
result["few"] = run("S4_SMOKE_few", [900] * 6 + [31] + [900] * 9)
from core.trip_ledger import LedgerIntegrityError
result["failed"] = run("S4_SMOKE_failed", fail=LedgerIntegrityError(["bad"]))
def spoil(loop, episode):
    if episode == 2: loop.schedules["P2"] = (loop.schedules["P2"][0], loop.schedules["P2"][7], *loop.schedules["P2"][2:])
result["replaced P2 seed"] = run("S4_SMOKE_replaced", after=spoil)
def repeat(loop, episode):
    if episode == 2: loop.schedules["P2"] = (loop.schedules["P2"][0],) * 8
result["repeated P2 seed"] = run("S4_SMOKE_repeated", after=repeat)
def change_refs(loop, episode):
    if episode == 15: (tm.PART_B_ROOT / "other.json").write_text("{}")
write_refs(name="other.json")
result["changed refs"] = run("S4_SMOKE_refs", after=change_refs, s4_refs_path=str(tm.PART_B_ROOT / "other.json"))
def record_first(loop, episode):
    if episode == 15: (folder(loop.pipeline) / "completion.json").write_text("mine")
pipeline = mix("S4_SMOKE_foreign")
result["foreign record"] = [played(pipeline, SIZES, after=record_first)["error"], (folder(pipeline) / "completion.json").read_text()]
done = mix("S4_SMOKE_done")
folder(done).mkdir(parents=True)
(folder(done) / "completion.json").write_text("mine")
result["done already"] = [refusal(CleanTrainingLoop(done).run), sorted(p.name for p in folder(done).iterdir())]
result["second run"] = refusal(mix("S4_SMOKE_ok").run)

# The cap is undone after an error too, and P2 has none.
loop = CleanTrainingLoop(mix("S4_SMOKE_cap"))
trainer, saved, sizes = loop.trainer, loop.trainer.config, {}
for name in ("H1", "H2", "H0", "P2"):
    sizes[name] = []
    for count in (1, 511, 2048, 2049, 8000):
        trainer.buffer = [None] * count
        with loop._regime_minibatch(loop.mixture.regime(name)) as size:
            assert trainer.config.minibatch_size == size and dataclasses.replace(trainer.config, minibatch_size=512) == saved
        sizes[name].append(size)
        assert trainer.config is saved
try:
    with loop._regime_minibatch(loop.mixture.regime("H1")):
        raise KeyError("stop")
except KeyError:
    result["restored"] = trainer.config is saved
result["sizes"] = sizes
''')


def test_t4_every_update_has_exactly_one_regime(made_up):
    found = made_up["ok"]
    assert found["error"] is None and found["saved"] and (found["updates"], found["buffered"]) == (16, 0)
    assert [row["regime"] for row in found["rows"]] == list(V1.cycle) * 2
    assert [int(row["transitions_used"]) for row in found["rows"]] == [n + 5 for n in (
        [3000, 900, 5000, 900, 3000, 900, 500, 900] * 2)], "also H0 with fewer than 800 genuine decisions"
    assert {(r["updates_episode"], r["buffer_before"], r["buffer_after"], r["dropped_transitions"], r["status"])
            for r in found["rows"]} == {("1", "0", "0", "0", "ok")}
    assert [r["regime_index"] for r in found["rows"]] == ["0", "0", "0", "1", "1", "2", "0", "3", "2", "4", "1", "5", "3",
                                                         "6", "1", "7"]
    entropy = [float(r["entropy_coef_effective"]) for r in found["rows"]]
    assert entropy == pytest.approx([0.15 - 0.10 * e / 15 for e in range(16)]), "annealed over the whole run"


def test_t2_p2_has_its_usual_schedule_in_a_run(made_up):
    order = {r.name: sp.pattern3_permutation(r.train_pool, 901) for r in V1.regimes if r.pattern == 3}
    order["P2"] = sp.training_permutation(sp.train_roster(pe.fixed_net_classifier()), 901)
    assert made_up["ok"]["seen"] == [[e, V1.slot(e)[0].name, order[V1.slot(e)[0].name][V1.slot(e)[1]]] for e in range(16)]


def test_t27_the_cap_of_minibatches(made_up):
    used = {r["regime"]: int(r["minibatch_size_used"]) for r in made_up["ok"]["rows"]}
    assert used == {"P2": 512, "H1": math.ceil(3005 / 4), "H2": math.ceil(5005 / 4), "H0": 512}
    used = {r["regime"]: int(r["minibatch_size_used"]) for r in made_up["v1b"]["rows"]}
    assert used == {"P2": 512, "H1": math.ceil(3005 / 3), "H2": math.ceil(5005 / 2), "H0": 512}
    assert made_up["ok"]["config"] == [512, True] and made_up["ok"]["stored config"] == 512
    assert made_up["restored"] and made_up["few"]["config"] == [512, True]
    capped = [512, 512, 512, 513, 2000]
    assert made_up["sizes"] == {"H1": capped, "H2": capped, "H0": capped, "P2": [512] * 5}


def test_t27_no_epoch_has_more_steps_than_the_cap():
    for count in range(1, 8001):
        for mixture in (V1, V1B):
            for regime in mixture.regimes[1:]:
                size = max(512, math.ceil(count / regime.max_minibatches))
                assert math.ceil(count / size) <= regime.max_minibatches


@pytest.mark.parametrize("name, reason, rows", [
    ("few", "31 genuine decisions, fewer than 32", 7), ("failed", "LedgerIntegrityError", 2),
    ("replaced P2 seed", "the planned one", 4), ("repeated P2 seed", "is repeated", 4)])
def test_a_failure_is_logged_before_it_stops_the_mixture(made_up, name, reason, rows):
    found = made_up[name]
    assert found["error"].startswith("MixtureIntegrityError") and reason in found["error"]
    assert len(found["rows"]) == rows and found["rows"][-1]["status"].startswith("fatal: ")
    assert found["buffered"] == 0 and not found["saved"] and found["completion"] is None


def test_the_record_of_a_complete_run(made_up):
    found, record = made_up["ok"], made_up["ok"]["completion"]
    assert record["best_checkpoint_sha256"] == found["best"] and record["completed_episodes"] == 16
    assert record["regime_counts"] == record["update_counts"] == {"P2": 8, "H1": 4, "H2": 2, "H0": 2}
    accepted = {name: sum(int(r["actor_steps_accepted"]) for r in found["rows"] if r["regime"] == name)
                for name in ("P2", "H1", "H2", "H0")}
    assert record["accepted_actor_steps_by_regime"] == accepted and sum(accepted.values()) > 0
    share = accepted["P2"] / sum(accepted.values())
    assert record["p2_accepted_step_share"] == share and record["balance_ok"] == (0.45 <= share <= 0.60)
    assert (record["dropped_transitions"], record["promotable"], record["smoke"]) == (0, False, True)
    training = found["training"]
    assert record["recipe_hash"] == training["recipe_hash"] == found["eval"][0]["recipe_hash"]
    assert (training["mixture"], training["s4_smoke"], training["promotable"], training["episodes"]) == (
        "t3_mix_v1", True, False, 16)
    assert set(training["schedule_sha256"]) == {"P2", "H1", "H2", "H0"} and training["s4_refs_sha256"]
    assert made_up["v1b"]["training"]["recipe_hash"] != training["recipe_hash"]
    assert made_up["worse"]["training"]["recipe_hash"] == training["recipe_hash"]


def test_a_record_is_only_written_by_a_complete_and_unchanged_run(made_up):
    assert "PresetError" in made_up["changed refs"]["error"] and made_up["changed refs"]["completion"] is None
    error, content = made_up["foreign record"]
    assert error.startswith("FileExistsError") and content == "mine"
    error, left = made_up["done already"]
    assert "already completed" in error and left == ["completion.json"], "refused before any file is claimed"
    assert made_up["second run"].startswith(("OutputClaimError", "PresetError"))


def test_t19_the_best_checkpoint_of_a_run(made_up):
    assert made_up["ok"]["best episode"] == 7, "a tie keeps the earlier checkpoint"
    assert [r["best_checkpoint_updated"] for r in made_up["ok"]["eval"]] == ["1", "0"]
    assert made_up["improves"]["best episode"] == 15 and made_up["worse"]["best episode"] == 7
    assert made_up["nan"]["error"].startswith("MixtureIntegrityError") and not made_up["nan"]["saved"]
    assert made_up["nan"]["completion"] is None and len(made_up["nan"]["rows"]) == 16, "the episodes are logged"
    first = made_up["improves"]["eval"][0]
    assert float(first["q_H1"]) == pytest.approx(1.1)
    assert float(first["score"]) == pytest.approx(1 + 0.25 * 0.1 + 0.25 * 0.05)
    assert json.loads(first["score_key"]) == [0, float(first["score"])]


def test_t29_the_columns_are_declared(made_up):
    rows, evals = made_up["ok"]["rows"], made_up["ok"]["eval"]
    assert set((*EPISODE_FIELDS, *REGIME_FIELDS, *MIXTURE_FIELDS)) <= set(rows[0]) and "problems" not in rows[0]
    assert tuple(evals[0]) == MIXTURE_EVAL_FIELDS and len(set(MIXTURE_EVAL_FIELDS)) == len(MIXTURE_EVAL_FIELDS)
    old = ["episode", "train_seed", "seeds", "nonbaseline_rate", "routes_installed", "mean_cost", "baseline_mean_cost",
           "sampled_mean_cost", "best_checkpoint_updated", "score_key"]
    assert set(old) <= set(evals[0]), "P2 has the columns of any other training"
    assert all(evals[0]["{}_{}".format(r, m)] for r in ("H1", "H2", "H0") for m in EVAL_METRICS)
    for row in rows:
        assert all(row[name] != "" for name in ("popart_mean", "popart_std", "popart_count", "popart_reset", "return_mean",
                                                "return_std", "explained_variance_pre", "decision_reward_sum"))


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """Two real smoke runs with small loads, one of them without its frozen evaluations."""
    code = MIX + '''
small()
write_refs()
pipeline = mix("S4_SMOKE_real")
loop, digests, estimators = CleanTrainingLoop(pipeline), [], []
real_eval, real_estimator, real_rollout = CleanTrainingLoop.frozen_eval, eval_suite.build_estimator, CleanTrainingLoop.rollout
def frozen_eval(self, episode):
    if WITHOUT:
        return pipeline._save_best_frozen_checkpoint(episode, {}, [], score_key=(0, float(-episode)))
    before = digest(self.trainer)
    found = real_eval(self, episode)
    digests.append([before, digest(self.trainer)])
    return found
def build_estimator(*args):
    estimators.append(real_estimator(*args))
    return estimators[-1]
checks = []
def rollout(self, *args):
    found = real_rollout(self, *args)
    checks.append([found["return_total"], found["decision_reward_sum"] + found["step_reward_sum"], len(self.trainer.buffer)])
    return found
CleanTrainingLoop.frozen_eval, eval_suite.build_estimator, CleanTrainingLoop.rollout = frozen_eval, build_estimator, rollout
result["error"] = refusal(loop.run)
result["rows"], result["digests"], result["checks"] = table(loop.episodes_csv), digests, checks
result["estimators"] = [len(estimators), len({id(e) for e in estimators})]
if not WITHOUT:
    result["eval"] = table(loop.eval_csv)
    result["baselines"] = {"%s %d" % (key[0].name, key[1]): value for key, value in loop._baseline_cache.items()}
    result["log"] = [json.loads(line) for line in open(loop.provenance_path)]
    result["completion"] = json.loads((folder(pipeline) / "completion.json").read_text())
    result["best"] = pipeline.best_model_output_path
    info = describe_checkpoint(result["best"])
    result["info"] = {k: info[k] for k in ("interface_hash", "recipe_hash", "stored_device", "promotable", "sha256")}
    # The same seed in two regimes is two baselines.
    one, other = loop.mixture.regime("H1"), dataclasses.replace(loop.mixture.regime("H0"), select_seeds=(29000,))
    result["same seed"] = [loop._baseline(29000, r)["mean_cost"] for r in (one, other)]
    result["entries"] = sum(key[1] == 29000 for key in loop._baseline_cache)
    # A full run stops if A3 does not cost what it cost when it was frozen.
    pipeline.s4_smoke = False
    result["other A3"] = refusal(lambda: loop._require_reference(one, 300.0 + 2e-6))
    result["same A3"] = refusal(lambda: loop._require_reference(one, 300.0 + 5e-7))
'''
    with ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(drive, tmp_path_factory.mktemp("real"), "WITHOUT = {}\n".format(without) + code)
                for without in (False, True)]
        return [run.result() for run in runs]


def test_a_real_smoke_run(simulated):
    found, _ = simulated
    assert found["error"] is None, found["error"]
    assert [r["regime"] for r in found["rows"]] == list(V1.cycle) * 2 and {r["status"] for r in found["rows"]} == {"ok"}
    assert {(r["regime"], r["controlled"], r["stratum"] == "MULTI") for r in found["rows"]} == {
        ("P2", "60", False), ("H1", "75", True), ("H2", "80", True), ("H0", "50", True)}
    for row in found["rows"]:
        for name in MIXTURE_FIELDS:
            assert math.isfinite(float(row[name])), (name, row["episode"])
        assert float(row["explained_variance_pre"]) <= 1 and -1 <= float(row["return_cost_corr"]) <= 1
    assert found["completion"]["regime_counts"] == {"P2": 8, "H1": 4, "H2": 2, "H0": 2}
    assert found["info"]["interface_hash"] == tm.INTERFACE_SHA256, "T9"
    assert (found["info"]["stored_device"], found["info"]["promotable"]) == ("cpu", False)
    assert found["info"]["recipe_hash"] == found["completion"]["recipe_hash"]
    assert found["info"]["sha256"] == found["completion"]["best_checkpoint_sha256"]
    results = [e for e in found["log"] if e["purpose"] == "frozen_eval_result"]
    assert len(results) == 2 * 6 and {e["regime"] for e in results} == {"P2", "H1", "H2", "H0"}


def test_the_reward_parts_add_up(simulated):
    """All that is left of the return is the reward for how a trip ended, at most 55 per vehicle."""
    for total, parts, buffered in simulated[0]["checks"]:
        assert buffered > 0 and abs(total - parts) <= 55.0 * 80 and total != parts


def test_t7_t20_the_evaluation_changes_nothing(simulated):
    with_eval, without = simulated
    assert with_eval["error"] is None and without["error"] is None
    for rows in (with_eval["rows"], without["rows"]):
        for row in rows:
            row.pop("wall_seconds", None)
    assert with_eval["rows"] == without["rows"]
    assert len(with_eval["digests"]) == 2 and all(before == after for before, after in with_eval["digests"])
    assert with_eval["digests"][0] != with_eval["digests"][1], "the digest sees a training"


def test_t6_baselines_belong_to_a_regime_and_a3_has_a_new_estimator(simulated):
    found = simulated[0]
    count, different = found["estimators"]
    assert count == different == 3, "one for each A3 run, and no run twice in two evaluations"
    assert set(found["baselines"]) == {"P2 31000", "P2 31006", "P2 31011", "H1 29000", "H2 29100", "H0 29200"}
    assert found["entries"] == 2 and found["same seed"][0] != found["same seed"][1]


def test_an_a3_that_differs_from_the_frozen_one_ends_a_full_run(simulated):
    assert simulated[0]["other A3"].startswith("MixtureIntegrityError") and simulated[0]["same A3"] is None


def small_mixtures(monkeypatch):
    """In this process, the loads of ``small`` above."""
    loads = {"P2": (60, 20, 0.5), "H1": (75, 25, 0.5), "H2": (80, 20, 0.5), "H0": (50, 10, 0.5)}
    for name, m in list(tm.MIXTURES.items()):
        monkeypatch.setitem(tm.MIXTURES, name, replace(m, regimes=tuple(replace(
            r, controlled=loads[r.name][0], background=loads[r.name][1], spawn_interval=loads[r.name][2],
            select_seeds=r.select_seeds[:1]) for r in m.regimes)))
    return loads


def test_t21_a3_in_the_loop_is_a3_of_the_evaluation(simulated, root, monkeypatch):
    pytest.importorskip("libsumo")
    loads = small_mixtures(monkeypatch)
    for name, seed in (("H1", 29000), ("H0", 29200)):
        assert pe.main(command(root / name, name, loads[name], "A3")) == 0
        evaluation = pb.load_evaluation(root / name)
        row, = evaluation.rows
        found = simulated[0]["baselines"]["{} {}".format(name, seed)]
        assert row["scenario_seed"] == seed and row["mean_cost"] == found["mean_cost"] == pb.arm_cost(evaluation, "A3")
        for field in ("manifest_sha256", *EVAL_METRICS, "mean_cost_ts1", "mean_cost_ts2", "p50_cost"):
            assert row[field] == found[field], field


def command(output, regime, load, *arms, purpose="s4_reference", options=()):
    pattern = 2 if regime.startswith("P2") else 3
    return [str(item) for item in (
        "--purpose", purpose, "--regime", regime, "--pattern", pattern, "--controlled", load[0], "--background", load[1],
        "--spawn-interval", load[2], "--net", FIXED_NET, "--output-dir", output, "--arms", *arms, *options)]


# ==========================================================================
# T2, T10, T18, T32, T34: presets
# ==========================================================================
@pytest.fixture(scope="module")
def presets(tmp_path_factory):
    return drive(tmp_path_factory.mktemp("presets"), MIX + '''
P2_SEEDS = tuple(range(31000, 31040))
write_refs()
before = tree()
def plan(seed, name, mixture="t3_mix_v1"):
    pipeline = mix(name, seed, False, mixture)
    loop = CleanTrainingLoop(pipeline)
    training = pipeline.trainer.training_provenance
    return dict(episodes=[[loop._episode_regime(e).name, loop.scenario_seed(e)] for e in range(312)],
                eval_seeds=loop.eval_seeds, recipe=training["recipe_hash"], schedules=training["schedule_sha256"],
                promotable=training["promotable"], discarded=pipeline.max_discarded_episodes,
                beyond=refusal(lambda: loop.scenario_seed(312)), blocks=training["scenario_blocks"],
                expected=tm.expected_recipe_hash(tm.MIXTURES[mixture], pipeline.s4_refs["sha256"]))
result["plans"] = {str(seed): plan(seed, "T3_MIX_V1") for seed in (101, 102, 103)}
result["v1b"] = plan(104, "T3_MIX_V1B", "t3_mix_v1b")
base = dict(name="T3_MIX_V1", seed=101, smoke=False)
result["refused"] = {str(options): refusal(lambda: CleanTrainingLoop(mix(**dict(base, **options)))) for options in (
    dict(seed=104), dict(seed=901), dict(seed=111), dict(seed=301), dict(seed=308), dict(seed=None), dict(mixture="t3_mix_v2"),
    dict(mixture="t3_mix_v1b"), dict(smoke=True), dict(name="S4_SMOKE"), dict(name=None), dict(episodes=304), dict(eval_every=52),
    dict(eval_every=0), dict(eval_stochastic_samples=3), dict(eval_deterministic=False), dict(frozen_eval_seeds=[31000]),
    dict(frozen_eval_seeds=[50000]), dict(frozen_eval_seeds=[40000]), dict(overwrite=True), dict(strict_protocol=False),
    dict(route_executor="junction"), dict(schema_version="v1"), dict(live_eta=False), dict(f3_cadence=True),
    dict(first_meaningful_branch=False), dict(include_signal_delay=True), dict(generator_mode="G1"), dict(pin_live_shortest=False),
    dict(team_reward_alpha=0.0), dict(team_reward_scale=0.12), dict(team_reward_mode="shared"), dict(reward_mode="clean"),
    dict(min_policy_decisions=20), dict(min_flush_decisions=1), dict(target_pattern=3), dict(num_target_vehicles=1200),
    dict(num_random_vehicles=300), dict(spawn_interval=0.1875), dict(eval_spawn_interval=1.0), dict(p3_pilot="H1"),
    dict(ppo=dict(minibatch_size=1024)), dict(ppo=dict(popart=False)), dict(ppo=dict(gamma=1.0)), dict(ppo=dict(clip_epsilon=0.2)),
    dict(ppo=dict(actor_arch="attention")), dict(sumocfg_path="configurations/myconfig.sumocfg"), dict(root=work / "outside"),
    dict(best_model_output_path=str(tm.PART_B_ROOT / "best.pt")), dict(s4_refs_path=str(tm.PART_B_ROOT / "missing.json")),
    dict(s4_refs_path=str(work / "outside.json")))}
result["loop overwrite"] = refusal(lambda: CleanTrainingLoop(mix(**base), overwrite=True))
write_refs(name="fewer.json", p2_seeds=P2_SEEDS[:-1])
result["other P2 scenarios"] = refusal(lambda: CleanTrainingLoop(mix(**base, s4_refs_path=str(tm.PART_B_ROOT / "fewer.json"))))
late = CleanTrainingLoop(mix(**base))
late.pipeline.disable_tail_delay_penalty()
result["changed later"] = refusal(late.run)
late = CleanTrainingLoop(mix(**base))
late.schedules["H1"] = late.schedules["H1"][1:] + late.schedules["H1"][:1]
result["other schedule"] = refusal(late.run)
OK = ("--sumocfg configurations/fixed/myconfig_fixed.sumocfg --mixture t3_mix_v1 --reward-mode legacy --route-executor matched "
      "--schema-version v2 --enable-live-eta --first-meaningful-branch --episodes 312 --eval-every 104 "
      "--eval-stochastic-samples 0 --seed 101 --run-name T3_MIX_V1 --runs-root %s/train --s4-refs %s/s4_refs.json"
      % (tm.PART_B_ROOT, tm.PART_B_ROOT)).split()
ran = []
RLTrainingPipeline.run = lambda self: ran.append([self.mixture, self.run_seed, self.episodes, self.s4_smoke])
SMOKE = "--s4-smoke --seed 901 --episodes 16 --eval-every 8 --run-name S4_SMOKE".split()
result["cli good"] = [refusal(lambda: train_rl.main(OK + more)) for more in ([], SMOKE)]
result["ran"] = ran
result["cli bad"] = {" ".join(map(str, more)): refusal(lambda: train_rl.main(OK + list(more))) for more in (
    ["--overwrite"], ["--torch-seed", "1"], ["--model-output", "%s/x.pt" % tm.PART_B_ROOT], ["--backend", "traci"],
    ["--best-model-output", "%s/x.pt" % tm.PART_B_ROOT], ["--eval-seeds", "31000"], ["--allow-backend-fallback"],
    ["--num-target-vehicles", "1200"], ["--spawn-interval", "1"], ["--target-pattern", "3"], ["--eval-every", "50"],
    ["--eval-stochastic-samples", "3"], ["--eval-policy", "stochastic"], ["--route-executor", "junction"], ["--episodes", "300"],
    ["--disable-route-balance"], ["--disable-tail-delay-penalty"], ["--seed", "301"], ["--seed", "104"], ["--clip-epsilon", "0.2"],
    ["--minibatch-size", "1024"], ["--no-popart"], ["--no-strict-protocol"], ["--enable-f3-cadence"], ["--p3-pilot", "H1"],
    ["--runs-root", str(work / "outside")], ["--mixture", "other"], ["--s4-smoke"], SMOKE[:-1] + ["T3_MIX"],
    ["--s4-refs", str(tm.PART_B_ROOT / "missing.json")])}
result["ran after"] = len(ran)
# Seeds 301 to 308 need the plan with the user's approval.
def confirmation(**changes):
    plan = dict(dict(purpose="s4_confirmation_plan", user_approved=True, mixture="t3_mix_v1",
                     training_seeds=[301, 302, 303, 304, 305]), **changes)
    (tm.PART_B_ROOT / "s4_confirmation_plan.json").write_text(json.dumps(plan))
    return [refusal(lambda: mix("T3_MIX_CONFIRM", seed, False)) for seed in (301, 305, 306)]
result["approved"] = confirmation()
result["not approved"] = [confirmation(**c) for c in (
    dict(user_approved=False), dict(user_approved="true"), dict(user_approved=1), dict(mixture="t3_mix_v1b"),
    dict(training_seeds=[301, 302, 303]), dict(training_seeds=list(range(301, 310))), dict(training_seeds=[301, 303, 304, 305, 306]))]
def control_run(name, seed, **options):
    episodes, eval_every = tm.CONTROL_LENGTHS[name]
    return build(name, seed, False, None, **dict(dict(
        episodes=episodes, eval_every=eval_every, target_pattern=2, num_target_vehicles=450, num_random_vehicles=150,
        spawn_interval=0.5, eval_spawn_interval=0.5), **options))
def control(name, seed):
    return refusal(lambda: control_run(name, seed))
confirmation()
result["controls"] = {"%s %s" % key: control(*key) for key in (
    ("P2_300_CTRL", 104), ("P2_300_CTRL", 106), ("P2_300_CTRL", 101), ("P2_F1F2_CPU", 301), ("P2_F1F2_CPU", 306), ("P2_F1F2_CPU", 101))}
result["control settings"] = {}
for key in (("P2_300_CTRL", 104), ("P2_F1F2_CPU", 301)):
    training = CleanTrainingLoop(control_run(*key)).trainer.training_provenance
    result["control settings"][key[0]] = [training["control_settings"], tm.expected_control_settings(key[0])]
result["other controls"] = {str(options): refusal(lambda: control_run("P2_300_CTRL", 104, **options)) for options in (
    dict(episodes=150), dict(eval_every=50), dict(eval_every=0), dict(num_target_vehicles=1200), dict(num_random_vehicles=300),
    dict(spawn_interval=0.1875), dict(eval_spawn_interval=1.0), dict(target_pattern=3), dict(team_reward_alpha=0.0),
    dict(team_reward_scale=0.12), dict(reward_mode="clean"), dict(eval_stochastic_samples=3), dict(eval_deterministic=False),
    dict(frozen_eval_seeds=[31000]), dict(live_eta=False), dict(f3_cadence=True), dict(strict_protocol=False),
    dict(min_policy_decisions=20), dict(ppo=dict(gamma=1.0)), dict(sumocfg_path="configurations/myconfig.sumocfg"))}
CONTROL = ("--sumocfg configurations/fixed/myconfig_fixed.sumocfg --reward-mode legacy --route-executor matched --schema-version v2 "
           "--enable-live-eta --first-meaningful-branch --episodes 300 --eval-every 100 --eval-stochastic-samples 0 --seed 104 "
           "--run-name P2_300_CTRL --runs-root %s/train" % tm.PART_B_ROOT).split()
result["control cli"] = [refusal(lambda: train_rl.main(CONTROL + more)) for more in (
    [], ["--eval-every", "50"], ["--spawn-interval", "1"])]
late = CleanTrainingLoop(control_run("P2_300_CTRL", 104))
late.pipeline.disable_tail_delay_penalty()
result["control changed later"] = refusal(late.run)
late = control_run("P2_300_CTRL", 104)
late.disable_route_balance()
result["control changed before the loop"] = refusal(lambda: CleanTrainingLoop(late))
(tm.PART_B_ROOT / "s4_confirmation_plan.json").unlink()
result["control without a plan"] = control("P2_F1F2_CPU", 301)
result["control outside"] = refusal(lambda: control_run("P2_300_CTRL", 104, root=work / "outside"))
result["control overwrite"] = refusal(lambda: control_run("P2_300_CTRL", 104).claim_output_paths(True))
(tm.PART_B_ROOT / "fewer.json").unlink()
result["written"] = [p for p in tree() if p not in before and not p.startswith("runs_part_b/tmp/")]
''')


def test_t2_the_curriculum_of_a_full_run(presets):
    for seed, plan in {**presets["plans"], "104": presets["v1b"]}.items():
        names = [name for name, _ in plan["episodes"]]
        assert {n: names.count(n) for n in set(names)} == {"P2": 156, "H1": 78, "H2": 39, "H0": 39}
        assert [names[e] for e in (103, 207, 311)] == ["P2"] * 3
        order = sp.training_permutation(sp.train_roster(pe.fixed_net_classifier()), int(seed))
        assert [s for n, s in plan["episodes"] if n == "P2"] == list(order[:156]), "episode j is that of P2_300"
        for name in ("H1", "H2", "H0"):
            seeds = [s for n, s in plan["episodes"] if n == name]
            assert len(set(seeds)) == len(seeds) and sp.require_pool(seeds, "P3-TRAIN-" + name)
            assert seeds == list(sp.pattern3_permutation("P3-TRAIN-" + name, int(seed))[:len(seeds)])
        assert plan["eval_seeds"] == list(range(31000, 31040)) and plan["promotable"] is True and plan["discarded"] == 0
        assert "not part of this run" in plan["beyond"] and plan["blocks"]["P2"] == "TRAIN"


@needs_p2_300
def test_t2_the_pattern_2_part_is_the_one_that_p2_300_really_had(presets):
    for seed in (101, 102, 103):
        with open(REPO / "runs_part_b/train/93ed94a7/P2_300/seed{}/policy.clean_episodes.csv".format(seed), newline="") as handle:
            old = [int(row["scenario_seed"]) for row in csv.DictReader(handle)]
        assert [s for n, s in presets["plans"][str(seed)]["episodes"] if n == "P2"] == old[:156]


def test_t18_the_recipe_does_not_depend_on_the_training_seed(presets):
    plans = list(presets["plans"].values())
    assert len({p["recipe"] for p in plans}) == 1 and presets["v1b"]["recipe"] != plans[0]["recipe"]
    assert all(p["recipe"] == p["expected"] for p in (*plans, presets["v1b"])), "the hash that the gate expects"
    for name in ("P2", "H1", "H2", "H0"):
        assert len({p["schedules"][name] for p in plans}) == 3


def test_t10_every_other_setting_is_refused_before_a_file_exists(presets):
    assert not [options for options, error in presets["refused"].items() if error is None]
    assert not [options for options, error in presets["cli bad"].items() if not (error or "").startswith("exit 2")]
    assert presets["cli good"] == [None, None]
    assert presets["ran"] == [["t3_mix_v1", 101, 312, False], ["t3_mix_v1", 901, 16, True], [None, 104, 300, False]] and presets["ran after"] == 2
    for seeds in ("[50000]", "[40000]"):  # T35
        assert "TEST seeds" in presets["refused"]["{'frozen_eval_seeds': " + seeds + "}"]
    for name, reason in (("loop overwrite", "never overwrites"), ("other P2 scenarios", "other VAL-select scenarios"),
                         ("changed later", "tail_delay"), ("other schedule", "schedule of H1")):
        assert reason in presets[name], (name, presets[name])
    assert presets["written"] == []


def test_t32_the_confirmation_seeds_need_an_approved_plan(presets):
    first, last, beyond = presets["approved"]
    assert first is None and last is None and "not part of the confirmation plan" in beyond
    assert all(error for errors in presets["not approved"] for error in errors)
    assert "approval" in presets["refused"]["{'seed': 301}"]
    accepted = {name for name, error in presets["controls"].items() if error is None}
    assert accepted == {"P2_300_CTRL 104", "P2_300_CTRL 106", "P2_F1F2_CPU 301"}
    assert "approval" in presets["control without a plan"]
    assert presets["control outside"].startswith("OutputContainmentError"), "T25"
    assert "never overwrites" in presets["control overwrite"]


def test_a_control_only_trains_with_the_settings_of_p2_300(presets):
    for options, error in presets["other controls"].items():
        assert (error or "").startswith("PresetError"), (options, error)
    good, *bad = presets["control cli"]
    assert good is None and "eval_every is 50" in bad[0] and "spawn_interval is 1.0" in bad[1]
    assert "tail_delay" in presets["control changed later"]
    assert "route_balance" in presets["control changed before the loop"]
    for name, (stored, expected) in presets["control settings"].items():
        assert stored == expected and stored["loop"]["eval_every"] == {"P2_300_CTRL": 100, "P2_F1F2_CPU": 50}[name]
        assert stored["episodes"] == {s.control: s.control_episodes for s in pb.S4_STAGES.values()}[name]
        assert stored["load"] == {"target_pattern": 2, "num_target_vehicles": 450, "num_random_vehicles": 150,
                                  "spawn_interval": 0.5, "eval_spawn_interval": 0.5}


@needs_p2_300
def test_t34_the_ppo_config_is_that_of_p2_300():
    import torch
    for seed in (101, 102, 103):
        path = str(P2_300_BEST).replace("seed101", "seed{}".format(seed))
        stored = torch.load(path, map_location="cpu", weights_only=False)
        assert asdict(MAPPOConfig.from_checkpoint(stored["config"])) == tm.PPO_PRESET
        info = describe_checkpoint(path)
        assert (info["sha256"], info["stored_device"]) == (pb.P2_300_CHECKPOINTS[seed], "cpu")
        assert info["recipe_hash"] is None and info["promotable"] is None


# ==========================================================================
# T8, T12, T19: score
# ==========================================================================
REFS = {"P2": 500.0, "H1": 300.0, "H2": 400.0, "H0": 200.0}


def score(clean={}, unfinished={}, **ratios):
    return tm.selection_score({name: {
        "mean_cost": REFS[name] * ratios.get(name, 1.0), "clean_arrivals": clean.get(name, 1.0),
        "unfinished": unfinished.get(name, 0.0)} for name in REFS}, REFS, V1)


def test_t8_t19_the_score():
    assert score()["score"] == pytest.approx(1.0) and score()["key"] == (0, score()["score"])
    assert score(P2=1.015)["score"] == pytest.approx(1 + 0.5 * 0.015), "no penalty up to 1.5%"
    assert score(P2=1.02)["score"] == pytest.approx(1 + 0.5 * 0.02 + 2 * 0.005)
    for name, weight in (("H1", 0.25), ("H2", 0.125), ("H0", 0.125)):
        assert score(**{name: 1.05})["score"] == pytest.approx(1 + weight * 0.05)
        assert score(**{name: 1.15})["score"] == pytest.approx(1 + weight * 0.15 + weight * 0.10)
        assert score(**{name: 0.9})["score"] == pytest.approx(1 - weight * 0.1)
    assert score(H1=1.1, P2=0.98)["q"] == pytest.approx({"P2": 0.98, "H1": 1.1, "H2": 1.0, "H0": 1.0})
    # Gross failures first, whatever the cost. The limits themselves are allowed.
    assert score(clean={"H1": 0.975}, unfinished={"H2": 0.005})["gross_regimes"] == 0
    assert score(clean={"H1": 0.9749}, unfinished={"H1": 0.01, "P2": 0.0051})["gross_regimes"] == 2
    assert score(P2=1.10)["key"] < score(P2=0.90, unfinished={"H0": 0.01})["key"]


def test_the_limits_of_a_gross_failure_survive_rounding():
    shares = [np.mean([0.0, 0.0, 0.015]), 1 - 1194 / 1200, 6 / 1200, 0.005 + 9e-13]
    assert max(shares) > 0.005, "above the limit only by rounding"
    for share in shares:
        assert score(clean={"H1": 1194 / 1200}, unfinished={"H1": float(share)})["gross_regimes"] == 0
    assert score(clean={"H1": 0.975 - 9e-13})["gross_regimes"] == 0
    assert score(clean={"H1": 0.975 - 2e-12})["gross_regimes"] == 1 == score(unfinished={"H1": 0.005 + 2e-12})["gross_regimes"]
    assert score(clean={"H1": 1169 / 1200})["gross_regimes"] == 1 == score(unfinished={"H1": 7 / 1200})["gross_regimes"]


@pytest.mark.parametrize("costs, references, reason", [
    ({"H1": 1e300}, {"H1": 1e-300}, "H1: cost .* is not finite"), ({"P2": 1e300}, {"P2": 1e-300}, "P2: cost .* is not finite"),
    ({"P2": 1.7e308}, {"P2": 1.0}, "the score is inf"), ({"H1": 10 ** 400}, {}, "H1: no score")])
def test_an_overflow_gives_no_score(costs, references, reason):
    metrics = {name: {"mean_cost": costs.get(name, 300.0), "clean_arrivals": 1.0, "unfinished": 0.0} for name in REFS}
    with pytest.raises(tm.MixtureIntegrityError, match=reason):
        tm.selection_score(metrics, dict(REFS, **references), V1)


@pytest.mark.parametrize("metric, value", [
    (name, value) for name in ("mean_cost", "clean_arrivals", "unfinished") for value in (None, float("nan"), float("inf"), "1")]
    + [("mean_cost", 0.0), ("clean_arrivals", 97.5), ("unfinished", -0.1), ("mean_cost", True)])
def test_t19_no_score_from_a_missing_or_impossible_number(metric, value):
    metrics = {name: {"mean_cost": 300.0, "clean_arrivals": 1.0, "unfinished": 0.0} for name in REFS}
    metrics["H1"][metric] = value
    with pytest.raises(tm.MixtureIntegrityError, match="H1"):
        tm.selection_score(metrics, REFS, V1)
    del metrics["H1"]
    with pytest.raises(tm.MixtureIntegrityError, match="regimes"):
        tm.selection_score(metrics, REFS, V1)


def test_t8_the_old_key_is_used_without_a_score(tmp_path):
    from core.rl_training_pipeline import RLTrainingPipeline
    pipeline = RLTrainingPipeline("configurations/fixed/myconfig_fixed.sumocfg", str(tmp_path / "policy.pt"),
                                  route_executor="matched", target_pattern=2)
    summary = {prefix + name: 1.0 for name in ("mean_cost", *sp.GUARDRAIL_MARGINS) for prefix in ("", "baseline_")}
    assert pipeline._save_best_frozen_checkpoint(0, summary, []) == (True, (0.0, 1.0, 1.0))
    assert pipeline._save_best_frozen_checkpoint(1, summary, [])[0] is False


def test_t12_p3_has_the_plain_mean_and_p2_the_weighted_one(monkeypatch):
    """The production lists: no P3 seed is classified."""
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.mixture, loop.strict, loop.eval_seeds = V1, True, pe.reference_seeds("P2")
    classify = pe.fixed_net_classifier()

    def only_p2(seed):
        assert 31000 <= seed <= 31039, seed
        return classify(seed)

    loop.classify, loop._log_provenance = only_p2, lambda **entry: None
    loop.pipeline = SimpleNamespace(run_identity=dict, s4_smoke=False)
    seen = []

    def cost(seed):  # Not linear in the seed, so weighted and plain means differ.
        return 300.0 + (seed % 100) ** 2 + (400.0 if 31000 <= seed <= 31039 and classify(seed).stratum == "L_2f" else 0.0)

    def result(seed, value):
        seen.append(seed)
        return dict(dict.fromkeys(EVAL_METRICS, value), nonbaseline_rate=0.1, routes_installed=2, manifest_sha256=str(seed))

    loop._evaluate = lambda seed, episode, rng, regime: result(seed, cost(seed))
    loop._baseline = lambda seed, regime: result(seed, 2.0 * cost(seed))
    for name, seeds in (("H1", range(29000, 29016)), ("H2", range(29100, 29116)), ("H0", range(29200, 29208)),
                        ("P2", range(31000, 31040))):
        seen.clear()
        rows = loop._score_regime(V1.regime(name), 0)
        assert seen == [s for s in seeds for _ in range(2)] and len(rows) == len(seeds)
        plain = float(np.mean([cost(s) for s in seeds]))
        if name == "P2":
            means = {h: np.mean([cost(s) for s in seeds if classify(s).stratum == h]) for h in sp.NYC_WEIGHTS}
            expected = sum(weight * means[h] for h, weight in sp.NYC_WEIGHTS.items())
            assert abs(expected - plain) > 1
        else:
            expected = plain
            assert {row["stratum"] for row in rows} == {"MULTI"}
        assert loop._summarize(rows, "mean_cost") == pytest.approx(expected)
        assert loop._summarize(rows, "baseline_mean_cost") == pytest.approx(2 * expected)

    loop._baseline = lambda seed, regime: dict(result(seed, 1.0), manifest_sha256="other")
    with pytest.raises(tm.MixtureIntegrityError, match="different demand"):
        loop._score_regime(V1.regime("H1"), 0)
    for broken in (dict(bg_delay=None), dict(p90=float("nan")), dict(problems=["bad"])):
        loop._baseline = lambda seed, regime: result(seed, 1.0)
        loop._evaluate = lambda seed, episode, rng, regime: dict(result(seed, 1.0), **broken)
        with pytest.raises(tm.MixtureIntegrityError, match="no usable"):
            loop._score_regime(V1.regime("H1"), 0)


def test_the_diagnostics_of_the_critic():
    """By hand: two vehicles, gamma 0.5, one of them with two decisions."""
    def step(vid, reward, seconds, done, value):
        return SimpleNamespace(trajectory_key=("run", vid), metadata={"vehicle_id": vid}, reward=reward,
                               discount_steps=seconds, done=done, value=value)
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.trainer = SimpleNamespace(config=SimpleNamespace(gamma=0.5), buffer=[
        step("a", 1.0, 2, False, 2.0), step("a", 4.0, 1, True, 4.0), step("b", -3.0, 5, True, -2.0)])
    ledger = SimpleNamespace(cost=lambda vid: SimpleNamespace(primary={"a": 10.0, "b": 90.0}[vid]))
    found = loop._return_diagnostics(ledger)
    returns = np.array([1.0 + 0.25 * 4.0, 4.0, -3.0])
    assert found["return_mean"] == pytest.approx(returns.mean()) and found["return_std"] == pytest.approx(returns.std())
    assert found["explained_variance_pre"] == pytest.approx(1 - np.var([0.0, 0.0, -1.0]) / returns.var())
    assert found["return_cost_corr"] == pytest.approx(-1.0)
    loop.trainer.buffer = []
    assert loop._return_diagnostics(ledger) == {}


def test_the_demand_of_a_mixture_is_checked_at_p2_too():
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.classify = lambda seed: SimpleNamespace(stratum="M")
    check = loop._check_manifest(20001, V1.regime("P2"))
    check(manifest(450, 150, destinations=1))
    for wrong, reason in ((manifest(449, 150), "requested"), (manifest(450, 150, unrouted_controlled=1), "without a route")):
        with pytest.raises(sp.SeedProtocolError, match=reason):
            check(wrong)
    loop.classify = lambda seed: SimpleNamespace(stratum="L_1f")
    with pytest.raises(sp.SeedProtocolError, match="stratum"):
        loop._check_manifest(20001, V1.regime("P2"))(manifest(450, 150))


# ==========================================================================
# References and completion.json
# ==========================================================================
def test_the_reader_of_the_references(root, tmp_path):
    path = write_refs(root)
    found = tm.load_s4_refs(None, V1)
    assert found["sha256"] == sha256_file(path) and found["costs"]["P2"] == 515.521
    assert found["p2_seeds"] == tuple(range(31000, 31040))
    outside = write_refs(tmp_path)
    cases = [(outside, "outside")]
    cases += [(write_refs(root, name="{}.json".format(i), **changes), reason) for i, (changes, reason) in enumerate((
        (dict(purpose="other"), "not the references"), (dict(net_sha256="x"), "another net"), (dict(references={}), "regimes"),
        (dict(costs={"P2": 515.521, "H1": 0.0, "H2": 1.0, "H0": 1.0}), "H1: cost")))]
    edited = json.loads(path.read_text())
    edited["references"]["H1"]["cost"] += 1
    (root / "edited.json").write_text(json.dumps(edited))
    (root / "link.json").symlink_to(path)
    cases += [(root / "edited.json", "changed after"), (root / "link.json", "symlink"), (root / "missing.json", "FileNotFound")]
    small = replace(V1, regimes=tuple(replace(r, select_seeds=r.select_seeds[:3]) for r in V1.regimes))
    cases += [(write_refs(root, name="few.json", mixture=small), "other scenarios")]
    for wrong, reason in cases:
        with pytest.raises(tm.PresetError, match=reason):
            tm.load_s4_refs(wrong, V1)


TAMPERED_REFERENCES = [
    (dict(p2=dict(arm="A3")), "P2: arm"), (dict(p2=dict(arm="A0t")), "P2: arm"), (dict(p2=dict(policies="P2_F1F2")), "P2: arm"),
    (dict(p2=dict(cost=1.0)), "P2: cost"), (dict(p2=dict(cost=515.54)), "P2: cost"), (dict(p2=dict(cost=-515.521)), "P2: cost"),
    (dict(p2=dict(cost="515.521")), "P2: cost"),
    (dict(p2=dict(checkpoints={})), "pinned checkpoints"),
    (dict(p2=dict(checkpoints=dict(P2_ENTRY["checkpoints"], **{"101": "0" * 64}))), "pinned checkpoints"),
    (dict(p2=dict(checkpoints={str(k + 3): v for k, v in tm.P2_300_CHECKPOINTS.items()})), "pinned checkpoints"),
    (dict(p2=dict(cost_by_training_seed={"101": 509.431, "102": 511.389})), "costs by training seed"),
    (dict(p2=dict(cost_by_training_seed={"101": 511.389, "102": 509.431, "103": 525.744})), "costs by training seed"),
    *((dict(costs=dict({"P2": 515.521, "H1": 295.0, "H2": 310.0, "H0": 160.0}, **{name: value})), name + ": cost")
      for name in pb.S4_P3 for value in (0.0, -1.0, None, True))]


@pytest.mark.parametrize("changes, reason", TAMPERED_REFERENCES)
def test_tampered_references_are_refused_even_with_a_new_digest(root, changes, reason):
    path = write_refs(root, **changes)
    for mixture in (V1, V1B):
        with pytest.raises(tm.PresetError, match=reason):
            tm.load_s4_refs(path, mixture)
    with pytest.raises(ValueError, match=reason):
        pb._spec_content(path, root / "l2_selection.json")


def test_references_without_the_fields_of_p2_are_refused(root):
    for name in ("arm", "policies", "checkpoints", "cost_by_training_seed"):
        refs = json.loads(write_refs(root).read_text())
        del refs["references"]["P2"][name], refs["refs_sha256"]
        (root / "less.json").write_text(json.dumps(dict(refs, refs_sha256=tm.content_sha256(refs))))
        with pytest.raises(tm.PresetError, match=name):
            tm.load_s4_refs(root / "less.json", V1)


def test_the_p2_scenarios_of_the_references_must_be_exactly_val_select(root):
    good = list(range(31000, 31040))
    assert tm.P2_SELECT_SEEDS == tuple(good) == pe.reference_seeds("P2"), "the pinned list is that of the real net"
    malformed, other = "non-empty list of integers", "other VAL-select scenarios"
    cases = [(seeds, malformed) for seeds in (
        None, [], True, 31000, "31000", {"31000": 1}, [None], [True, *good[1:]], [float(s) for s in good], [str(s) for s in good],
        [good])]
    cases += [(seeds, other) for seeds in (
        [*good, good[-1]], [*good[:-1], good[0]], [*good[:-1], 40000], [40000], good[:-1], [*good, 31040], good[::-1])]
    for seeds, reason in cases:
        path = write_refs(root, p2=dict(seeds=seeds))
        for mixture in (V1, V1B):
            with pytest.raises(tm.PresetError, match=reason):
                tm.load_s4_refs(path, mixture)
    refs = json.loads(write_refs(root).read_text())
    del refs["references"]["P2"]["seeds"], refs["refs_sha256"]
    path = root / "no_seeds.json"
    path.write_text(json.dumps(dict(refs, refs_sha256=tm.content_sha256(refs))))
    with pytest.raises(tm.PresetError, match="KeyError.*seeds"):
        tm.load_s4_refs(path, V1)


def test_the_specification_refuses_tampered_references(world):
    for name, changes, reason in (("a", dict(p2=dict(arm="A3")), "P2: arm"), ("b", dict(p2=dict(cost=1.0)), "P2: cost"),
                                  ("c", dict(p2_seeds=tuple(range(31000, 31039))), "other VAL-select scenarios")):
        refs = write_refs(world.root, name=name + ".json", **changes)
        with pytest.raises(ValueError, match=reason):
            pb.freeze_s4_spec(refs, world.root / "l2_selection.json", world.root / (name + "_spec.json"))
        assert not (world.root / (name + "_spec.json")).exists()


def record_of(checkpoint, mixture="t3_mix_v1", seed=101, name="T3_MIX_V1", recipe="a" * 64, smoke=False, steps=None):
    m = tm.resolve_mixture(mixture, smoke)
    counts = m.episode_counts()
    return tm.completion_record(m, smoke, seed, name, recipe, sha256_file(checkpoint), counts, counts, 0,
                                steps or {"P2": 52, "H1": 24, "H2": 12, "H0": 12})


def as_mixture(directory, seed=101, mixture="t3_mix_v1", recipe="a" * 64, name="T3_MIX_V1", complete=True, **changes):
    """The archived champion, labelled as the best policy of a mixture, with its record."""
    import torch
    checkpoint = torch.load(REPO / CHAMPION, map_location="cpu", weights_only=False)
    checkpoint["training_provenance"].update(dict(
        train_seed=seed, run_name=name, mixture=mixture, s4_smoke=False, promotable=True, episodes=312, recipe_hash=recipe),
        **changes)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "policy.best.pt"
    torch.save(checkpoint, path)
    (directory / "completion.json").unlink(missing_ok=True)
    if complete:
        (directory / "completion.json").write_text(json.dumps(record_of(path, mixture, seed, name, recipe)))
    return str(path)


def test_completion_json(root, tmp_path):
    best = tmp_path / "policy.best.pt"
    best.write_bytes(b"policy")
    record = record_of(best)
    assert record["p2_accepted_step_share"] == 0.52 and record["balance_ok"] is True and record["promotable"] is True
    for mixture, p2, ok in (("t3_mix_v1", 45, True), ("t3_mix_v1", 44, False), ("t3_mix_v1", 60, True), ("t3_mix_v1", 61, False),
                            ("t3_mix_v1b", 53, True), ("t3_mix_v1b", 52, False), ("t3_mix_v1b", 68, True), ("t3_mix_v1b", 69, False)):
        steps = {"P2": p2, "H1": 100 - p2, "H2": 0, "H0": 0}
        assert record_of(best, mixture, steps=steps)["balance_ok"] is ok, (mixture, p2)
    assert record_of(best, steps={"P2": 0, "H1": 0, "H2": 0, "H0": 0})["p2_accepted_step_share"] is None
    counts = V1.episode_counts()
    for wrong in (dict(regime_counts=dict(counts, H1=77)), dict(update_counts=dict(counts, P2=155)), dict(dropped_transitions=1)):
        with pytest.raises(tm.MixtureIntegrityError):
            tm.completion_record(**dict(dict(
                mixture=V1, smoke=False, train_seed=101, run_name="x", recipe="a" * 64, best_checkpoint_sha256="b" * 64,
                regime_counts=counts, update_counts=counts, dropped_transitions=0,
                accepted_actor_steps={"P2": 1, "H1": 0, "H2": 0, "H0": 0}), **wrong))

    (root / "run").mkdir()
    tm.write_completion(root / "run/completion.json", record)
    assert json.loads((root / "run/completion.json").read_text()) == record
    (root / "link").symlink_to(root / "run")
    for path in (root / "run/completion.json", tmp_path / "completion.json", root / "link/other.json"):  # T25
        with pytest.raises((OSError, ValueError, RuntimeError)):
            tm.write_completion(path, record)
    assert not (tmp_path / "completion.json").exists() and not (root / "run/other.json").exists()


def test_a_record_must_belong_to_its_checkpoint(tmp_path):
    path = Path(as_mixture(tmp_path / "a"))
    training = describe_checkpoint(str(path))["training"]
    assert tm.load_completion(path, training)["completion_sha256"] == sha256_file(path.parent / "completion.json")
    record = json.loads((path.parent / "completion.json").read_text())
    for changes, reason in ((dict(train_seed=102), "train_seed"), (dict(recipe_hash="c" * 64), "recipe_hash"),
                            (dict(best_checkpoint_sha256="c" * 64), "another checkpoint"), (dict(balance_ok=False), "balance_ok"),
                            (dict(completed_episodes=311), "completed_episodes"), (dict(promotable=False), "promotable"),
                            (dict(run_name="x"), "run_name"), (dict(mixture="t3_mix_v1b"), "balance_ok|mixture")):
        (path.parent / "completion.json").write_text(json.dumps(dict(record, **changes)))
        with pytest.raises(tm.MixtureIntegrityError, match=reason):
            tm.load_completion(path, training)
    (path.parent / "completion.json").unlink()
    with pytest.raises(tm.MixtureIntegrityError, match="no usable completion.json"):
        tm.load_completion(path, training)


# ==========================================================================
# T9, T17: which checkpoints belong together
# ==========================================================================
def relabelled(path, seed, config={}, **training):
    import torch
    checkpoint = torch.load(REPO / CHAMPION, map_location="cpu", weights_only=False)
    checkpoint["training_provenance"].update(train_seed=seed, **training)
    checkpoint["config"].update(config)
    torch.save(checkpoint, path)
    return str(path)


def test_t9_t17_a_finalist_is_one_recipe(tmp_path):
    first = relabelled(tmp_path / "1.pt", 1)
    assert eval_suite.describe_finalist([first, relabelled(tmp_path / "2.pt", 2)])["bundle"] == "F1F2"
    for changes, reason in ((dict(config=dict(clip_epsilon=0.2)), "PPO config"), (dict(config=dict(update_epochs=9)), "PPO config"),
                            (dict(run_name="other"), "run_name"), (dict(reward_mode="clean"), "reward_mode"),
                            (dict(frozen_eval_seeds=[1]), "frozen_eval_seeds"), (dict(recipe_hash="a" * 64), "with and without")):
        with pytest.raises(SystemExit, match=reason):
            eval_suite.describe_finalist([first, relabelled(tmp_path / "3.pt", 3, **changes)])
    one, other = as_mixture(tmp_path / "a", 101), as_mixture(tmp_path / "b", 102)
    assert set(eval_suite.describe_finalist([one, other])["checkpoints"]) == {101, 102}
    with pytest.raises(SystemExit, match="with and without"):
        eval_suite.describe_finalist([one, first])
    with pytest.raises(SystemExit, match="different recipe hashes"):
        eval_suite.describe_finalist([one, as_mixture(tmp_path / "c", 103, recipe="b" * 64)])
    import torch
    old = torch.load(first, map_location="cpu", weights_only=False)
    del old["config"]["max_kl_rollback"]  # Older than this field, which then has its default.
    old["config"].pop("actor_arch", None)
    old["training_provenance"]["train_seed"] = 4
    torch.save(old, tmp_path / "4.pt")
    assert len(eval_suite.describe_finalist([first, str(tmp_path / "4.pt")])["checkpoints"]) == 2


def test_describe_finalist_itself_refuses_incomplete_and_smoke_policies(tmp_path):
    """The command line of eval_suite has no other check."""
    def refused(path, reason, **options):
        with pytest.raises(SystemExit, match=reason):
            eval_suite.describe_finalist([path], **options)

    good = as_mixture(tmp_path / "a")
    assert set(eval_suite.describe_finalist([good])["checkpoints"]) == {101}
    for changes, reason in (
            (dict(complete=False), "no usable completion.json"), (dict(promotable=False), "not promotable"),
            (dict(promotable=None), "not promotable"), (dict(s4_smoke=True), "not promotable"),
            (dict(mixture=None, promotable=False), "not promotable"), (dict(mixture=None, s4_smoke=True), "not promotable")):
        name = changes.pop("mixture", "t3_mix_v1")
        path = as_mixture(tmp_path / "b", **changes)
        if name is None:
            path = relabelled(tmp_path / "no_mixture.pt", 101, promotable=changes.get("promotable"), s4_smoke=changes.get("s4_smoke", False))
        for allowed in (False, True):
            refused(path, reason, allow_non_promotable=allowed)
    path = as_mixture(tmp_path / "c")
    record = json.loads((tmp_path / "c/completion.json").read_text())
    for changes, reason in ((dict(best_checkpoint_sha256="0" * 64), "another checkpoint"), (dict(recipe_hash="c" * 64), "recipe_hash"),
                            (dict(promotable=False), "promotable"), (dict(completed_episodes=311), "completed_episodes")):
        (tmp_path / "c/completion.json").write_text(json.dumps(dict(record, **changes)))
        refused(path, reason)
    smoke = record_of(path, smoke=True)  # A valid record, but of a smoke run.
    (tmp_path / "c/completion.json").write_text(json.dumps(smoke))
    refused(path, "smoke")
    refused(relabelled(tmp_path / "old_name.pt", 101, s4_mixture="t3_mix_v1", promotable=True), "completion.json")

    pilot = relabelled(tmp_path / "pilot.pt", 111, p3_pilot="H1", promotable=False, s4_smoke=False)
    refused(pilot, "Only purpose s4_pilot")
    assert set(eval_suite.describe_finalist([pilot], allow_non_promotable=True)["checkpoints"]) == {111}


def test_the_command_line_of_eval_suite_refuses_an_incomplete_mixture(tmp_path, monkeypatch):
    no_simulation(monkeypatch)
    monkeypatch.chdir(REPO)
    argv = ["--mode", "attribution", "--arms", "L*", "--seeds", "30000", "--dry-run", "--finalist-checkpoints"]
    assert eval_suite.main([*argv, as_mixture(tmp_path / "a")]) == 0
    for changes, reason in ((dict(complete=False), "completion.json"), (dict(promotable=False), "not promotable")):
        with pytest.raises(SystemExit, match=reason):
            eval_suite.main([*argv, as_mixture(tmp_path / "a", **changes)])


def test_only_the_pilot_purpose_allows_a_policy_that_is_not_promotable(monkeypatch):
    seen = {}

    def describe(paths, train_seeds, allow_non_promotable=False):
        seen[purpose] = allow_non_promotable
        raise SystemExit("stop")

    monkeypatch.setattr(eval_suite, "describe_finalist", describe)
    for purpose in pe.PURPOSES:
        with pytest.raises(pe.PreflightError, match="stop"):
            pe._describe_checkpoints(["x"], None, purpose)
    assert [purpose for purpose, allowed in seen.items() if allowed] == ["s4_pilot"]


@needs_p2_300
def test_t17_the_archived_policies_cannot_be_mixed():
    paths = {name: sorted(REPO.glob("{}/seed*/policy.best.pt".format(directory))) for name, directory in (
        ("P2_300", "runs_part_b/train/93ed94a7/P2_300"), ("B2", "runs_part_b/train/93ed94a7/B2_ATTN"),
        ("P2_F1F2", "runs_deliverable_new_NYC/train/93ed94a7/P2_F1F2"))}
    for name in ("P2_300", "P2_F1F2"):
        eval_suite.describe_finalist(list(map(str, paths[name][:3])))
    for a, b in itertools.combinations([name for name in paths if len(paths[name]) >= 2], 2):
        with pytest.raises(SystemExit, match="trained differently"):
            eval_suite.describe_finalist([str(paths[a][0]), str(paths[b][1])])


# ==========================================================================
# The driver
# ==========================================================================
def no_simulation(monkeypatch):
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))


LOADS = {r.name: (r.controlled, r.background, r.spawn_interval) for r in V1.regimes}


def planned(output, regime, *arms, purpose="s4_reference", options=(), load=None):
    argv = command(output, regime, load or LOADS["P2" if regime.startswith("P2") else regime], *arms, purpose=purpose,
                   options=options)
    return pe.build_campaign(pe.build_parser().parse_args(argv)).plan


def test_the_references_have_the_scenarios_of_the_selection(root, monkeypatch):
    no_simulation(monkeypatch)
    assert planned(root / "a", "H1", "A3")["seeds"] == list(range(29000, 29016))
    assert planned(root / "a", "H2", "A3")["seeds"] == list(range(29100, 29116))
    assert planned(root / "a", "H0", "A3", options=("--seeds", "29200-29207"))["seeds"] == list(range(29200, 29208))
    plan = planned(root / "a", "P2", "L*", options=("--sumo-seeds", 1, "--finalist-checkpoints", CHAMPION))
    assert plan["seeds"] == list(range(31000, 31040)) and set(plan["replicates"].values()) == {1}
    for args, options, reason in (
            (("P2",), (), "needs regime"), (("P2",), ("--sumo-seeds", 3), "needs regime"),
            (("H1",), ("--sumo-seeds", 2), "needs regime"), (("H1",), ("--seeds", "29000-29014"), "not those of the reference"),
            (("H1",), ("--seeds", "33000"), "not those of the reference"), (("H1",), ("--seed-set", "S4-SCREEN-P3"), "not for purpose"),
            *((("H1",), ("--seeds", seed), "TEST") for seed in CLOSED_SEEDS)):
        with pytest.raises(ValueError, match=reason):
            planned(root / "a", *args, "A3", options=options)
    with pytest.raises(ValueError, match="needs regime"):
        planned(root / "a", "H1", "A3", load=LOADS["H0"])
    argv = command(root / "a", "H3", LOADS["H1"], "A3")
    with pytest.raises(SystemExit, match="REFUSED"):
        pe.main(argv)
    assert files(root) == []


def test_the_seed_sets_of_the_gates(root, monkeypatch):
    no_simulation(monkeypatch)

    def plan(purpose, name, regime, **options):
        return planned(root / "a", regime, "A3", purpose=purpose, options=("--seed-set", name), **options)

    assert plan("s4_screen", "S4-SCREEN-P3", "H2")["seeds"] == list(range(33200, 33240))
    if sp.P2_SEED_LISTS.exists():
        found = plan("s4_screen", "S4-SCREEN-P2A", "P2A")
        assert len(found["seeds"]) == 100 and set(found["replicates"].values()) == {1, 3}
        assert len(plan("s4_retry", "S4-RETRY-P2", "P2")["seeds"]) == 100
        with pytest.raises(pe.PreflightError, match="needs regime"):
            plan("s4_screen", "S4-SCREEN-P2A", "P2B")
    for args, reason in ((("s4_screen", "S4-RETRY-P3", "H1"), "not for purpose"), (("s4_retry", "S4-SCREEN-P3", "H1"), "not for"),
                         (("s4_screen", "S4-SCREEN-P3", "P2"), "needs regime"),
                         (("s4_confirm", "S4-CONFIRM-P3", "H1"), "approval"), (("s4_confirm", "S4-CONFIRM-P2", "P2"), "approval")):
        with pytest.raises(ValueError, match=reason):  # T32
            plan(*args)
    with pytest.raises(pe.PreflightError, match="needs --seed-set"):
        planned(root / "a", "H1", "A3", purpose="s4_screen", options=("--seeds", "33200-33239"))

    (root / tm.CONFIRMATION_PLAN_NAME).write_text(json.dumps({
        "purpose": "s4_confirmation_plan", "user_approved": True, "mixture": "t3_mix_v1", "training_seeds": list(range(301, 306))}))
    assert plan("s4_confirm", "S4-CONFIRM-P3", "H1")["seeds"] == list(range(33240, 33300))
    with pytest.raises(pe.PreflightError, match="s4_seed_sets.json is not usable"):
        plan("s4_confirm", "S4-CONFIRM-P2", "P2")
    confirm = sp.resolve_seed_set("S4-CONFIRM-P2", classify=pe.fixed_net_classifier())
    write_seed_sets(root, confirm)
    assert plan("s4_confirm", "S4-CONFIRM-P2", "P2")["seeds"] == list(confirm)
    write_seed_sets(root, confirm[:-1])
    with pytest.raises(pe.PreflightError, match="not the list that was frozen"):
        plan("s4_confirm", "S4-CONFIRM-P2", "P2")


def write_seed_sets(directory, confirm):
    sets = {"version": 1, "purpose": "s4_seed_sets", "net_sha256": tm.FIXED_NYC_NET_SHA256, "sets": {"S4-CONFIRM-P2": list(confirm)}}
    (directory / pe.S4_SEED_SETS_NAME).write_text(json.dumps(dict(sets, sets_sha256=tm.content_sha256(sets))))


def test_a_mixture_needs_its_record_and_a_smoke_run_is_refused(root, tmp_path, monkeypatch):
    no_simulation(monkeypatch)

    def plan(path):
        return planned(root / "a", "H1", "L*", "A3", purpose="s4_screen",
                       options=("--seed-set", "S4-SCREEN-P3", "--finalist-checkpoints", path))

    path = as_mixture(tmp_path / "a")
    entry, = plan(path)["checkpoints"]
    assert entry["completion_sha256"] == sha256_file(Path(path).parent / "completion.json")
    assert (entry["recipe_hash"], entry["promotable"], entry["stored_device"]) == ("a" * 64, True, describe_checkpoint(path)["stored_device"])
    champion, = plan(CHAMPION)["checkpoints"]
    assert (champion["recipe_hash"], champion["promotable"], champion["completion_sha256"]) == (None, None, None)
    for changes, reason in ((dict(complete=False), "no usable completion.json"), (dict(s4_smoke=True, promotable=False), "not promotable"),
                            (dict(s4_smoke=True), "not promotable"), (dict(promotable=None), "not promotable"),
                            (dict(promotable=False), "not promotable")):
        with pytest.raises(pe.PreflightError, match=reason):
            plan(as_mixture(tmp_path / "a", **changes))
    with pytest.raises(pe.PreflightError, match="not belong"):
        path = as_mixture(tmp_path / "a")
        relabel = json.loads((tmp_path / "a/completion.json").read_text())
        (tmp_path / "a/completion.json").write_text(json.dumps(dict(relabel, best_checkpoint_sha256="0" * 64)))
        plan(path)


def test_the_large_evaluations_need_free_disk_space(root, monkeypatch):
    no_simulation(monkeypatch)
    argv = command(root / "a", "H1", LOADS["H1"], "A3", purpose="s4_screen", options=("--seed-set", "S4-SCREEN-P3"))
    campaign = pe.build_campaign(pe.build_parser().parse_args(argv))
    monkeypatch.setattr(pe.shutil, "disk_usage", lambda path: SimpleNamespace(free=pe.MIN_FREE_BYTES - 1))
    with pytest.raises(SystemExit, match="REFUSED.*20 GB of free disk"):
        pe.main(argv)
    with pytest.raises(pe.PreflightError, match="free disk"):
        pe.execute(campaign, root / "a", 1)
    assert files(root) == []
    for purpose in ("s4_retry", "s4_confirm"):
        with pytest.raises(pe.PreflightError, match="free disk"):
            pe.require_free_disk(purpose)
    pe.require_free_disk("zeroshot")


@pytest.mark.parametrize("seed", CLOSED_SEEDS)
def test_t35_closed_seeds_are_refused(seed, root):
    loop = CleanTrainingLoop.__new__(CleanTrainingLoop)
    loop.mixture, loop.classify = V1, pe.fixed_net_classifier()
    loop.schedules, loop.pipeline = {r.name: (seed,) for r in V1.regimes}, SimpleNamespace(episodes=312)
    for refused in (lambda: loop.scenario_seed(0), lambda: loop.scenario_seed(1), lambda: loop.rollout(0), lambda: loop.rollout(1),
                    lambda: loop.rollout(1, scenario_seed=seed),
                    *(lambda purpose=purpose: pe.check_seed_use(purpose, None, [seed], "P2")
                      for purpose in ("s4_reference", "s4_screen", "s4_retry", "s4_confirm"))):
        with pytest.raises(ValueError, match="TEST|reserved"):
            refused()


# ==========================================================================
# T26: decision table
# ==========================================================================
@pytest.mark.parametrize("attempt", [1, 2])
def test_t26_all_64_combinations_have_one_outcome(attempt):
    outcomes = {}
    for values in itertools.product((False, True), repeat=6):
        s1, s2, s3, s4, s5, balance = values
        rows = [(not s5, "STOP_SAFETY"), (s5 and not (s1 and s2), "STOP_P3"),
                (s5 and s1 and s2 and not (s3 and s4), "RETRY_V1B" if attempt == 1 else "STOP_P2"),
                (all(values[:5]) and not balance, "REVIEW_BALANCE"), (all(values), "ASK_CONFIRMATION")]
        expected, = [outcome for applies, outcome in rows if applies]
        found = pb.classify_s4_screen(dict(zip(pb.SCREEN_CRITERIA, values[:5])), balance, attempt)
        assert found == expected
        outcomes[found] = outcomes.get(found, 0) + 1
    assert outcomes == {"STOP_SAFETY": 32, "STOP_P3": 24, "RETRY_V1B" if attempt == 1 else "STOP_P2": 6,
                        "REVIEW_BALANCE": 1, "ASK_CONFIRMATION": 1}


def test_t26_only_real_answers_are_accepted():
    good = dict.fromkeys(pb.SCREEN_CRITERIA, True)
    for criteria, balance, attempt in ((dict(good, S1=None), True, 1), (dict(good, S1=1), True, 1), ({"S1": True}, True, 1),
                                       (good, None, 1), (good, True, 3)):
        with pytest.raises(ValueError):
            pb.classify_s4_screen(criteria, balance, attempt)


# ==========================================================================
# T22, T30: criteria
# ==========================================================================
BEST = pb.S4_BEST_REPLANNERS


def result(estimate, joint=None, seeds=None, ts=None, **guardrails):
    entries = {name: {"status": PASSED, "estimate": 0.0, "margin": 1.0} for name in pb.GUARDRAILS}
    for name, value in guardrails.items():
        if value == "missing":
            del entries[name]
        else:
            entries[name]["status"] = value
    seeds = seeds or [estimate] * 3
    return {"primary": {"estimate": estimate, "joint": joint or [estimate - 5, estimate + 5],
                        "seed_means": {"difference": {str(101 + i): v for i, v in enumerate(seeds)}}},
            "ts1": {"estimate": estimate if ts is None else ts}, "ts2": {"estimate": estimate if ts is None else ts},
            "guardrails": entries, "not_inferential": []}


def screen(p2=("P2A", "P2B")):
    comparisons = {r: {BEST[r]: result(2.0), "control": result(-100.0)} for r in pb.S4_P3}
    comparisons.update({r: {"control": result(1.0), **{arm: result(-30.0) for arm in pb.S4_REPLANNERS}} for r in p2})
    costs = {r: {"L*": 302.0, BEST[r]: 300.0, "control": 402.0} for r in pb.S4_P3}
    return comparisons, costs


def passed(comparisons, costs):
    return {name: c["passed"] for name, c in pb.s4_screen_criteria(comparisons, costs, BEST).items()}


def test_the_criteria_of_the_screen():
    assert passed(*screen()) == dict.fromkeys(pb.SCREEN_CRITERIA, True)

    def failing(regime, other, entry):
        comparisons, costs = screen()
        comparisons[regime][other] = entry
        return [name for name, ok in passed(comparisons, costs).items() if not ok]

    for regime, limit in (("H0", 8.0), ("H1", 15.0), ("H2", 30.0)):
        assert failing(regime, BEST[regime], result(limit)) == [] and failing(regime, BEST[regime], result(limit + 0.01)) == ["S1"]
    for regime in ("H1", "H2"):
        assert failing(regime, "control", result(-50.0, seeds=[-100, -50, 0.0])) == ["S2"]
        assert failing(regime, "control", result(-50.0, seeds=[-100, -50, -0.1])) == []
    assert failing("H0", "control", result(50.0)) == [], "H0 only has S1 and S5"
    for regime in ("P2A", "P2B"):
        assert failing(regime, "control", result(7.5, seeds=[20.0, 1.0, 1.5])) == []
        assert failing(regime, "control", result(7.51)) == ["S3"] == failing(regime, "control", result(0.0, seeds=[20.1, -10, -10]))
        for arm in ("A4*-F1F2", "A3"):
            assert failing(regime, arm, result(-10.0, joint=[-20.0, 0.0])) == ["S4"]
        assert failing(regime, "A4*-F1F2F3", result(-0.1, joint=[-20.0, 9.0])) == []
        assert failing(regime, "A4*-F1F2F3", result(0.0)) == ["S4"]
    for regime, others in screen()[0].items():
        for other, entry in others.items():
            for name in pb.GUARDRAILS:
                base = entry["primary"]["estimate"]
                assert failing(regime, other, result(base, **{name: FAILED})) == ["S5"]
                assert failing(regime, other, result(base, **{name: NOT_ESTABLISHED})) == []
                assert failing(regime, other, result(base, **{name: None})) == ["S5"] == failing(
                    regime, other, result(base, **{name: "missing"}))


@pytest.mark.parametrize("control, candidate, vs_best, vs_control, ok, share", [
    (400.0, 330.0, 14.0, -70.0, True, 0.7), (400.0, 330.1, 14.0, -69.9, False, 0.699), (330.0, 309.0, 9.0, -21.0, True, 0.7),
    (329.9, 314.0, 14.0, -15.0, True, None), (329.9, 316.0, 16.0, -13.0, False, None), (310.0, 311.0, 11.0, 1.0, False, None),
    (300.0, 300.0, 0.0, 0.0, True, None), (280.0, 279.0, -21.0, -1.0, True, None), (280.0, 285.0, -15.0, 5.0, False, None)])
def test_t30_closure_and_its_fallback(control, candidate, vs_best, vs_control, ok, share):
    """Against a best replanner at 300 s. The training seeds are all below zero, so only closure decides."""
    comparisons, costs = screen()
    comparisons["H1"] = {"A3": result(vs_best), "control": result(vs_control, seeds=[-1.0] * 3)}
    costs["H1"] = {"L*": candidate, "A3": 300.0, "control": control}
    check = pb.s4_screen_criteria(comparisons, costs, BEST)["S2"]["checks"]["H1 closure"]
    assert check["passed"] is ok and (check["rule"] == "closure") == (share is not None)
    if share is not None:
        assert check["value"] == pytest.approx(share, abs=1e-3)


def confirmation(change=lambda comparisons: None, stalled=-1.0, holm=None):
    comparisons = {r: {BEST[r]: result(2.0), "control": result(-100.0)} for r in pb.S4_P3}
    comparisons["P2"] = {"control": result(1.0), **{arm: result(-30.0) for arm in pb.S4_REPLANNERS}}
    change(comparisons)
    holm = holm or {r: {"reject": True, "interval": [-120.0, -80.0]} for r in ("H1", "H2")}
    found = pb.s4_confirm_criteria(comparisons, holm, stalled, BEST)
    return [name for name, c in found.items() if not c["passed"]]


def test_t22_what_blocks_the_confirmation():
    def put(regime, other, entry):
        return lambda comparisons: comparisons[regime].update({other: entry})

    assert confirmation() == []
    bad = (FAILED, NOT_ESTABLISHED, None, "missing")
    for name, status in itertools.product(pb.GUARDRAILS, bad):
        option_b = name in ("stalled_veh_s", "teleports", "bg_delay") and status == NOT_ESTABLISHED
        assert confirmation(put("P2", "control", result(1.0, **{name: status}))) == ([] if option_b else ["C5"]), (name, status)
        for arm in pb.S4_REPLANNERS:
            assert confirmation(put("P2", arm, result(-30.0, **{name: status}))) == ["C5"]
        for regime in pb.S4_P3:
            assert confirmation(put(regime, "control", result(-100.0, **{name: status}))) == ["C5"]
            expected = [] if status == NOT_ESTABLISHED else ["C6"]
            assert confirmation(put(regime, BEST[regime], result(2.0, **{name: status}))) == expected
    # Option B: point estimates within the margins.
    assert confirmation(stalled=0.0) == [] and confirmation(stalled=0.01) == ["C5"]
    for name in ("teleports", "bg_delay"):
        entry = result(1.0, **{name: NOT_ESTABLISHED})
        entry["guardrails"][name]["estimate"] = 1.0
        assert confirmation(put("P2", "control", entry)) == []
        entry["guardrails"][name]["estimate"] = 1.01
        assert confirmation(put("P2", "control", entry)) == ["C5"]

    assert confirmation(put("P2", "control", result(1.0, joint=[-5.0, 15.0]))) == ["C1"]
    assert confirmation(put("P2", "control", result(1.0, ts=7.6))) == ["C1"]
    assert confirmation(put("H1", "control", result(-100.0, ts=0.0))) == ["C2"]
    for wrong in ({"reject": False, "interval": [-120.0, 0.0]}, {"reject": False, "interval": [-120.0, -1.0]}):
        assert confirmation(holm={"H1": wrong, "H2": {"reject": True, "interval": [-9.0, -1.0]}}) == ["C2"]
    assert confirmation(put("P2", "A3", result(-30.0, joint=[-60.0, 0.0]))) == ["C3"]
    assert confirmation(put("P2", "A4*-F1F2F3", result(0.0))) == ["C3"]
    assert confirmation(put("P2", "A4*-F1F2", result(-30.0, ts=0.0))) == ["C3"]
    assert confirmation(put("P2", "A3", result(-30.0, ts=0.4))) == [], "only reported"
    assert confirmation(put("H0", "control", result(1.0, joint=[-5.0, 8.0]))) == ["C4"]


def test_the_verdicts_of_the_confirmation():
    good = dict.fromkeys(pb.CONFIRM_CRITERIA, True)
    assert pb.classify_s4_confirmation(good, True) == "CONFIRMED_MATCHES"
    assert pb.classify_s4_confirmation(good, False) == "CONFIRMED_IMPROVES"
    for name in pb.CONFIRM_CRITERIA:
        assert pb.classify_s4_confirmation(dict(good, **{name: False}), True) == "NOT_CONFIRMED"
    with pytest.raises(ValueError):
        pb.classify_s4_confirmation(dict(good, C7=True), True)


# ==========================================================================
# T23: Holm
# ==========================================================================
def p3_rows(arm, costs, regime="H1"):
    """``costs[train_seed]`` is one cost per scenario."""
    return [{"arm": arm, "run_id": "{}-{}-{}".format(arm, k, i), "scenario_seed": 33200 + i, "train_seed": k,
             "stratum": "MULTI", "destination": "scenario:{}".format(33200 + i), "mean_cost": float(c),
             "run": {"checkpoint": "x"}} for k, values in costs.items() for i, c in enumerate(values)]


def test_t23_paired_holm_by_hand():
    """Without scenario noise the interval over the training seeds decides: mean -+ t(2) sd / sqrt(3)."""
    from scipy import stats
    differences = {"H1": np.array([-25.0, -30.0, -35.0]), "H2": np.array([-4.0, -10.0, 2.0])}
    samples, p_values = {}, {}
    for name, values in differences.items():
        control = p3_rows("L*", {101 + k: [400.0] * 20 for k in range(3)})
        candidate = p3_rows("L*", {101 + k: [400.0 + v] * 20 for k, v in enumerate(values)})
        samples[name] = candidate, control
        p_values[name] = pb.estimate_metric(
            pb.PAIRED, pb._values(candidate, "mean_cost", 3), pb._values(control, "mean_cost", 3), pb.MULTI_WEIGHTS, 2000).p_value
    t_p = {name: 2 * stats.t.sf(abs(v.mean()) / (v.std(ddof=1) / math.sqrt(3)), 2) for name, v in differences.items()}
    assert p_values == pytest.approx(t_p), "the interval over the seeds is the wider one"
    found = pb.paired_holm(samples, p_values, 0.05, 2000)
    assert t_p["H1"] < 0.025 and found["H1"]["reject"] and found["H1"]["confidence"] == pytest.approx(0.975)
    assert t_p["H2"] > 0.05 and not found["H2"]["reject"] and found["H2"]["confidence"] == pytest.approx(0.95)
    for name, level in (("H1", 0.975), ("H2", 0.95)):
        v = differences[name]
        half = stats.t.ppf(0.5 + level / 2, 2) * v.std(ddof=1) / math.sqrt(3)
        assert found[name]["interval"] == pytest.approx([v.mean() - half, v.mean() + half])
    assert found["H2"]["interval"][0] <= 0 <= found["H2"]["interval"][1]
    assert found["H1"]["p_adjusted"] == pytest.approx(2 * t_p["H1"])
    # If not even the smallest p-value is rejected, both intervals contain zero.
    weak = pb.paired_holm({"H1": samples["H2"], "H2": samples["H2"]}, {"H1": 0.03, "H2": 0.04}, 0.05, 2000)
    assert all(not e["reject"] and e["interval"][0] <= 0 <= e["interval"][1] for e in weak.values())


# ==========================================================================
# T24, T30: the gate on made-up evaluations
# ==========================================================================
OFFSETS = {"A4*-F1F2": 30.0, "A3": 30.0, "A4*-F1F2F3": 20.0, "A0t": 200.0}  # At P2, above the control.


@pytest.fixture
def world(root, monkeypatch):
    """A frozen specification and a function that makes evaluations, which skip the validator."""
    if not sp.P2_SEED_LISTS.exists():
        pytest.skip("the seed lists of Part B are not here")
    write_refs(root)
    classify = pe.fixed_net_classifier()
    write_seed_sets(root, sp.resolve_seed_set("S4-CONFIRM-P2", classify=classify))
    regimes = {r: {"reference": BEST[r], "controlled": LOADS[r][0], "background": LOADS[r][1], "spawn_interval": LOADS[r][2],
                   "net_sha256": tm.FIXED_NYC_NET_SHA256} for r in pb.S4_P3}
    (root / "l2_selection.json").write_text("{}")
    monkeypatch.setattr(pb, "load_l2_selection", lambda path: {"regimes": regimes})
    monkeypatch.setattr(pb, "verify_l2_selection", lambda path: {"regimes": regimes})
    evaluations, policies = {}, {}
    monkeypatch.setattr(pb, "load_evaluation", lambda directory, allow_other_net=False: evaluations[str(directory)])
    monkeypatch.setattr(pb, "_demand_problems", lambda rows: [])
    monkeypatch.setattr(pb, "evaluation_sha256", lambda evaluation: tm.content_sha256({"d": evaluation.directory.name, "n": len(evaluation.rows)}))
    monkeypatch.setattr(pb, "_s4_policies", lambda plan, grandfathered=False: policies[id(plan["checkpoints"])])
    recipes = {name: tm.expected_recipe_hash(m, tm.load_s4_refs(None, m)["sha256"]) for name, m in tm.MIXTURES.items()}

    def make(directory, where, learned, stage="screen", arms=(), shas=None, policy={}, balance=True, bump={}, **changes):
        """``learned``: cost of L* above the base of the regime, by training seed, or None."""
        spec = pb.S4_STAGES[stage]
        seeds = sp.resolve_seed_set(spec.seed_sets[where], classify=classify)
        pattern = 3 if where in pb.S4_P3 else 2
        load = LOADS["P2" if pattern == 2 else where]
        rows, replicates = [], {str(s): 3 if pattern == 2 and classify(s).stratum.startswith("L_") else 1 for s in seeds}

        def add(arm, train_seed, offset):
            for s in seeds:
                info = classify(s) if pattern == 2 else None
                noise = ((s * 7919 + 31 * train_seed + sum(map(ord, arm))) % 13 - 6) * 0.2
                cost = (500.0 if pattern == 2 else 300.0) + 2.0 * (s % 9) + noise + offset
                for replicate in range(replicates[str(s)]):
                    row = {"arm": arm, "run_id": "{}-{}-{}-{}".format(arm, train_seed, s, replicate), "scenario_seed": s,
                           "sumo_replicate": replicate, "policy_seed": 0, "train_seed": train_seed,
                           "stratum": info.stratum if info else "MULTI", "problems": [],
                           "destination": info.destination if info else "scenario:{}".format(s),
                           "run": {"checkpoint": "x.pt" if arm == "L*" else None},
                           "mean_cost": cost, "mean_cost_ts1": cost, "mean_cost_ts2": cost, "p90": 900.0 + noise,
                           "stalled_veh_s": 50000.0 + noise, "teleports": 1.0, "bg_delay": 100.0, "unfinished": 0.0}
                    rows.append({**row, **{name: row[name] + value for name, value in bump.items() if arm == "L*"}})

        for seed, offset in (learned or {}).items():
            add("L*", seed, offset)
        for arm, offset in dict(arms).items():
            add(arm, 0, offset)
        name = directory if isinstance(directory, str) else directory.name
        checkpoints = [{"train_seed": seed, "sha256": (shas or {}).get(seed, "{}-{}".format(name.split("_")[-1], seed)), "path": "x"}
                       for seed in learned or {}]
        plan = {"purpose": spec.purpose, "regime": where, "pattern": pattern, "controlled": load[0], "background": load[1],
                "spawn_interval": load[2], "horizon": 4000, "time_to_teleport": 300, "backend": "libsumo", "trip_ledger_sha256": "x",
                "arms": [*(["L*"] if learned else []), *dict(arms)], "seeds": list(seeds), "seed_set": spec.seed_sets[where],
                "sumo_seeds": None, "replicates": replicates, "checkpoints": checkpoints,
                "net": {"sha256": pe.FIXED_NYC_NET_SHA256}}
        path = root / name
        path.mkdir(exist_ok=True)
        evaluations[str(path)] = pb.Evaluation(path, dict(plan, **changes), tuple(rows))
        mixture = {"screen": "t3_mix_v1", "retry": "t3_mix_v1b", "confirm": "t3_mix_v1"}[stage]
        policies[id(checkpoints)] = [dict(dict(
            train_seed=c["train_seed"], stored_train_seed=c["train_seed"], sha256=c["sha256"], path="x", run_name="T3_MIX",
            mixture=mixture, smoke=False, recipe_hash=recipes[mixture], stored_device="cpu", promotable=True, interface_hash="i",
            completion={"completion_sha256": "c", "p2_accepted_step_share": 0.5, "balance_ok": balance,
                        "accepted_actor_steps_by_regime": {}}), **policy) for c in checkpoints]
        return str(path)

    old = dict(purpose="val_screen", regime="P2_VAL", seed_set=None)
    control = dict(policy=dict(run_name="P2_300", mixture=None, recipe_hash=None, promotable=None, completion=None))
    make("val_compare_P2_300", "P2A", {101: 0, 102: 1, 103: 2}, shas=pb.P2_300_CHECKPOINTS, **old, **control)
    make("val_compare_ref", "P2A", {101: 0, 102: 1, 103: 2}, shas=pb.P2_F1F2_CHECKPOINTS, arms=OFFSETS, **old,
         policy=dict(control["policy"], stored_device="cuda:0", run_name="P2_F1F2"))
    pb.freeze_s4_spec(root / "s4_refs.json", root / "l2_selection.json", root / "s4_spec.json")

    def screen_dirs(mix={}, control_changes={}, p3_gap=5.0, stage="screen", replace_dir=None):
        """Evaluations that pass everything. ``mix[regime]`` changes the candidate's evaluation there."""
        first = {"screen": 101, "retry": 104, "confirm": 301}[stage]
        seeds = range(first, first + (5 if stage == "confirm" else 3))
        planned, dirs = pb.S4_STAGES[stage], []
        shas = pb.P2_300_CHECKPOINTS if stage == "screen" else {s: "control-{}".format(s) for s in seeds}
        for regime in planned.seed_sets:
            p3 = regime in pb.S4_P3
            candidate = {s: (p3_gap if p3 else 0.0) + 0.5 * i for i, s in enumerate(seeds)}
            arms = {BEST[regime]: 0.0, "A0t": 200.0} if p3 else OFFSETS
            options = dict(dict(learned=candidate, arms=arms, shas={s: "mix-{}".format(s) for s in seeds}, stage=stage),
                           **mix.get(regime, {}))
            dirs.append(("candidate", regime, make("{}_{}_mix".format(stage, regime), regime, **options)))
            if regime != "P2A":
                policy = dict(control["policy"], run_name=planned.control)
                options = dict(dict(learned={s: (100.0 if p3 else 0.0) + 0.7 * i for i, s in enumerate(seeds)}, shas=shas,
                                    stage=stage, policy=policy), **control_changes.get(regime, {}))
                dirs.append(("control", regime, make("{}_{}_control".format(stage, regime), regime, **options)))
        return dirs

    def decide(stage, dirs):
        return pb.run_s4_gate(stage, root / "s4_spec.json", dirs, draws=1000)

    return SimpleNamespace(root=root, make=make, dirs=screen_dirs, decide=decide, evaluations=evaluations, recipes=recipes,
                           control=control)


def test_the_screen_from_the_command_line(world, capsys):
    argv = [item for role, regime, path in world.dirs() for item in ("--s4-dir", role, regime, path)]
    output = world.root / "decision.json"
    argv = ["--s4-gate", "screen", "--s4-spec", str(world.root / "s4_spec.json"), *argv, "--draws", "1000", "--output", str(output)]
    assert pb.main(argv) == 0
    report = json.loads(output.read_text())
    assert report["decision"] == "ASK_CONFIRMATION" and report["blockers"] == [] and report["balance_ok"] is True
    assert "ASK_CONFIRMATION" in capsys.readouterr().out
    assert set(report["holm_vs_control"]) == {"H1", "H2"} and all(e["interval"][1] < 0 for e in report["holm_vs_control"].values())
    assert {r: m["reference"] for r, m in report["matching"].items()} == BEST
    assert all(m["confidence"] == pytest.approx(1 - 0.05 / 3) for m in report["matching"].values())
    context, = report["context"]
    assert context["run_names"] == ["P2_F1F2"] and context["device_confounded"] is True and context["regime"] == "P2A"
    assert report["criteria"]["S2"]["checks"]["H1 closure"]["value"] == pytest.approx(0.95, abs=0.02)
    with pytest.raises(SystemExit, match="exists already"):
        pb.main(argv)


@pytest.mark.parametrize("options, decision", [
    (dict(p3_gap=40.0), "STOP_P3"), (dict(mix={"P2B": dict(learned={101: 9.0, 102: 9.0, 103: 9.0})}), "RETRY_V1B"),
    (dict(mix={"P2A": dict(learned={101: 25.0, 102: -5.0, 103: -5.0})}), "RETRY_V1B"),
    (dict(mix={r: dict(balance=False) for r in ("H0", "H1", "H2", "P2A", "P2B")}), "REVIEW_BALANCE"),
    (dict(mix={"H2": dict(bump={"unfinished": 0.05})}), "STOP_SAFETY"),
    (dict(mix={"P2B": dict(bump={"p90": 200.0}, learned={101: 99.0, 102: 99.0, 103: 99.0})}, p3_gap=90.0), "STOP_SAFETY")])
def test_the_decisions_of_the_screen(world, options, decision):
    report = world.decide("screen", world.dirs(**options))
    assert report["valid"] and report["decision"] == decision, report.get("problems") or report["blockers"]
    assert bool(report["blockers"]) == (decision != "REVIEW_BALANCE")


def finished(monkeypatch):
    monkeypatch.setattr(pb, "_require_finished_control", lambda path, episodes: None)


def test_the_retry_is_the_second_attempt(world, monkeypatch):
    finished(monkeypatch)
    assert world.decide("retry", world.dirs(stage="retry"))["decision"] == "ASK_CONFIRMATION"
    worse = {"P2": dict(learned={104: 9.0, 105: 9.0, 106: 9.0})}
    assert world.decide("retry", world.dirs(stage="retry", mix=worse))["decision"] == "STOP_P2"


def test_the_gate_checks_every_fresh_control(world, monkeypatch):
    seen = []

    def check(path, episodes):
        seen.append(episodes)
        raise ValueError("this control is not finished")

    monkeypatch.setattr(pb, "_require_finished_control", check)
    report = world.decide("retry", world.dirs(stage="retry"))
    assert (report["decision"], report["problems"], seen) == ("INVALID", ["this control is not finished"], [300])


def test_the_confirmation_needs_the_approved_plan(world, monkeypatch):
    finished(monkeypatch)
    dirs = world.dirs(stage="confirm")
    report = world.decide("confirm", dirs)
    assert report["decision"] == "INVALID" and "approval" in report["problems"][0]
    (world.root / tm.CONFIRMATION_PLAN_NAME).write_text(json.dumps({
        "purpose": "s4_confirmation_plan", "user_approved": True, "mixture": "t3_mix_v1", "training_seeds": list(range(301, 306))}))
    report = world.decide("confirm", dirs)
    assert report["decision"] == "CONFIRMED_MATCHES", report.get("problems") or report["blockers"]
    assert report["ts_restricted"] is False and report["safety_not_established_vs_control"] == [] and "C7" in report["not_assessed"]
    far = {"H2": dict(learned={s: 25.0 for s in range(301, 306)})}
    assert world.decide("confirm", world.dirs(stage="confirm", mix=far))["decision"] == "CONFIRMED_IMPROVES"
    far = {"P2": dict(learned={s: 16.0 for s in range(301, 306)})}
    assert world.decide("confirm", world.dirs(stage="confirm", mix=far))["decision"] == "NOT_CONFIRMED"


@pytest.mark.parametrize("options, reason", [
    (dict(mix={"H1": dict(shas={101: "a", 102: "b", 103: "c"})}), "candidate has different checkpoints"),
    (dict(control_changes={"H1": dict(shas={101: "a", 102: "b", 103: "c"})}), "not the pinned P2_300"),
    (dict(mix={"H1": dict(policy=dict(stored_device="cuda:0"))}), "not trained on the CPU"),
    (dict(mix={"H1": dict(policy=dict(recipe_hash="0" * 64))}), "frozen recipe"),
    (dict(mix={"H1": dict(policy=dict(recipe_hash=None))}), "frozen recipe"),
    (dict(mix={"H1": dict(policy=dict(promotable=False))}), "frozen recipe"),
    (dict(mix={"H1": dict(policy=dict(smoke=True))}), "frozen recipe"),
    (dict(mix={"H1": dict(policy=dict(completion=None))}), "frozen recipe"),
    (dict(mix={"H1": dict(policy=dict(mixture="t3_mix_v1b"))}), "frozen recipe"),
    (dict(mix={"H1": dict(learned={101: 0.0, 102: 1.0})}), "needs training seeds"),
    (dict(mix={"H1": dict(purpose="zeroshot")}), "purpose of the evaluation"),
    (dict(mix={"H1": dict(regime="H2")}), "regime of the evaluation"),
    (dict(mix={"H1": dict(seeds=list(range(33200, 33239)))}), "seeds of the evaluation"),
    (dict(mix={"H1": dict(seed_set="S4-RETRY-P3")}), "seed_set of the evaluation"),
    (dict(mix={"H1": dict(controlled=450)}), "controlled of the evaluation"),
    (dict(mix={"P2B": dict(replicates={})}), "replicates of the evaluation"),
    (dict(mix={"H1": dict(arms={"A0t": 1.0})}), "needs runs of A3"),
    (dict(mix={"P2B": dict(arms={"A3": 1.0})}), "needs runs of A4"),
    (dict(control_changes={"H0": dict(trip_ledger_sha256="other")}), "trip_ledger_sha256 differs")])
def test_t24_whatever_does_not_fit_is_invalid(world, options, reason):
    report = world.decide("screen", world.dirs(**options))
    assert (report["valid"], report["decision"]) == (False, "INVALID") and "criteria" not in report
    assert any(re.search(reason, problem) for problem in report["problems"]), report["problems"]


@pytest.mark.parametrize("regime", ["P2A", "P2B", "H0", "H1", "H2"])
@pytest.mark.parametrize("changes", [dict(completion_sha256="d"), dict(balance_ok=False), dict(p2_accepted_step_share=0.51)])
def test_one_other_completion_record_in_any_regime_is_invalid(world, regime, changes):
    completion = dict({"completion_sha256": "c", "p2_accepted_step_share": 0.5, "balance_ok": True,
                       "accepted_actor_steps_by_regime": {}}, **changes)
    report = world.decide("screen", world.dirs(mix={regime: dict(policy=dict(completion=completion))}))
    assert (report["valid"], report["decision"]) == (False, "INVALID")
    assert "different completion records" in report["problems"][0] and regime in report["problems"][0]


def test_t24_the_list_of_evaluations_must_be_complete(world, tmp_path):
    dirs = world.dirs()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    cases = [(dirs[1:], "Missing"), (dirs[:-1], "Missing"), (dirs + dirs[:1], "given twice"),
             (dirs + [("control", "P2A", dirs[0][2])], "comes from the specification"), (dirs + [("judge", "H1", dirs[0][2])], "Unknown role"),
             (dirs + [("candidate", "P2", dirs[0][2])], "Unknown role or regime"), ([("candidate", "H0", outside), *dirs[1:]], "inside"),
             ([("candidate", "H0", dirs[1][2]), ("control", "H0", dirs[0][2]), *dirs[2:]], "frozen recipe|runs of|pinned")]
    for wrong, reason in cases:
        report = world.decide("screen", wrong)
        assert report["decision"] == "INVALID" and re.search(reason, report["problems"][0]), report["problems"]
    output = world.root / "invalid.json"
    argv = [item for role, regime, path in dirs[1:] for item in ("--s4-dir", role, regime, str(path))]
    assert pb.main(["--s4-gate", "screen", "--s4-spec", str(world.root / "s4_spec.json"), *argv, "--output", str(output)]) == 1
    assert json.loads(output.read_text())["decision"] == "INVALID"


def test_the_grandfathered_evaluations_count_only_unchanged(world):
    dirs = world.dirs()
    old = world.evaluations[str(world.root / "val_compare_P2_300")]
    assert "recipe_hash" not in old.plan["checkpoints"][0], "from before S4"
    world.evaluations[str(world.root / "val_compare_P2_300")] = replace(old, rows=old.rows[:-1])
    assert "changed since the specification" in world.decide("screen", dirs)["problems"][0]
    world.evaluations[str(world.root / "val_compare_P2_300")] = old
    # No other evaluation gets the exemption: an old plan as P2B is refused by its purpose.
    dirs = [(role, regime, str(world.root / "val_compare_P2_300") if (role, regime) == ("control", "P2B") else path)
            for role, regime, path in dirs]
    assert "of the evaluation is not as planned" in world.decide("screen", dirs)["problems"][0]


def test_the_specification_is_frozen(world, monkeypatch):
    path = world.root / "s4_spec.json"
    spec = pb.load_s4_spec(path)
    assert spec["recipe_hashes"] == world.recipes and spec["best_replanners"] == BEST
    assert spec["s4_refs"]["sha256"] == sha256_file(world.root / "s4_refs.json")
    assert spec["seed_sets"]["S4-SCREEN-P3"] == list(range(33200, 33240)) and len(spec["seed_sets"]) == 9
    assert spec["grandfathered"]["control"]["checkpoints"] == {str(k): v for k, v in pb.P2_300_CHECKPOINTS.items()}
    with pytest.raises(OSError):
        pb.freeze_s4_spec(world.root / "s4_refs.json", world.root / "l2_selection.json", path)
    edited = json.loads(path.read_text())
    edited["thresholds"]["S3_max_mean_s"] = 99.0
    (world.root / "edited.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="changed after it was frozen"):
        pb.load_s4_spec(world.root / "edited.json")
    del edited["spec_sha256"]  # With a new digest: the code has other limits.
    (world.root / "rehashed.json").write_text(json.dumps(pb._frozen(edited, "spec_sha256")))
    with pytest.raises(ValueError, match="thresholds differ"):
        pb.load_s4_spec(world.root / "rehashed.json")
    (world.root / "l2_selection.json").write_text("{ }")
    with pytest.raises(ValueError, match="l2_selection differ"):
        pb.load_s4_spec(path)
    (world.root / "l2_selection.json").write_text("{}")
    write_refs(world.root, {"P2": 515.521, "H1": 296.0, "H2": 310.0, "H0": 160.0})
    with pytest.raises(ValueError, match="recipe_hashes.*s4_refs differ"):
        pb.load_s4_spec(path)
    assert world.decide("screen", world.dirs())["decision"] == "INVALID"


# ==========================================================================
# Freezing the references
# ==========================================================================
@pytest.fixture
def references(root, monkeypatch):
    evaluations = {}
    monkeypatch.setattr(pb, "load_evaluation", lambda directory, allow_other_net=False: evaluations[str(directory)])
    monkeypatch.setattr(pb, "evaluation_sha256", lambda evaluation: "e" * 64)
    monkeypatch.setattr(pb, "_s4_policies", lambda plan, grandfathered=False: [{"stored_device": plan.get("device", "cpu"), "path": "x"}])
    classify = pe.fixed_net_classifier()

    def make(scores={101: 509.431, 102: 511.389, 103: 525.744}, a3=dict(H1=295.0, H2=310.0, H0=160.0), **changes):
        dirs = {}
        for name in tm.S4_REGIMES:
            seeds, rows = pe.reference_seeds(name), []
            policies = scores if name == "P2" else {0: a3[name]}
            for k, value in policies.items():
                for s in seeds:
                    info = classify(s) if name == "P2" else None
                    rows.append({"arm": "L*" if info else "A3", "run_id": "{}-{}".format(k, s), "scenario_seed": s, "train_seed": k,
                                 "stratum": info.stratum if info else "MULTI", "mean_cost": value,
                                 "destination": info.destination if info else "scenario:{}".format(s),
                                 "run": {"checkpoint": "x" if info else None}})
            regime = V1.regime(name)
            plan = {"purpose": "s4_reference", "regime": name, "pattern": regime.pattern, "controlled": regime.controlled,
                    "background": regime.background, "spawn_interval": regime.spawn_interval, "seeds": list(seeds),
                    "replicates": {str(s): 1 for s in seeds}, "arms": ["L*" if name == "P2" else "A3"], "trip_ledger_sha256": "t",
                    "checkpoints": [dict(train_seed=k, sha256=v) for k, v in pb.P2_300_CHECKPOINTS.items()] if name == "P2" else []}
            directory = root / ("refs_" + name)
            directory.mkdir(exist_ok=True)
            evaluations[str(directory)] = pb.Evaluation(directory, dict(plan, **changes.get(name, {})), tuple(rows))
            dirs[name] = directory
        return dirs
    return make


def test_the_references_are_frozen_once(root, references, capsys):
    argv = [item for name, path in references().items() for item in ("--freeze-s4-refs", name, str(path))]
    assert pb.main(argv) == 0
    found = tm.load_s4_refs(None, V1)
    assert found["costs"] == pytest.approx({"P2": (509.431 + 511.389 + 525.744) / 3, "H1": 295.0, "H2": 310.0, "H0": 160.0})
    assert found["p2_seeds"] == tuple(range(31000, 31040))
    confirm = pe.load_s4_seed_sets()["S4-CONFIRM-P2"]
    assert confirm == sp.resolve_seed_set("S4-CONFIRM-P2", classify=pe.fixed_net_classifier()) and len(confirm) == 100
    before = {p: p.read_bytes() for p in root.glob("*.json")}
    with pytest.raises(SystemExit, match="exists already"):
        pb.main(argv)
    assert before == {p: p.read_bytes() for p in root.glob("*.json")} and len(before) == 2
    (root / "s4_refs.json").unlink()
    assert pb.main(argv) == 0, "the same frozen seed list may stay"
    (root / "s4_refs.json").unlink()
    write_seed_sets(root, confirm[:-1])
    with pytest.raises(SystemExit, match="other seeds"):
        pb.main(argv)
    assert not (root / "s4_refs.json").exists()


@pytest.mark.parametrize("options, reason", [
    (dict(scores={101: 509.431, 102: 511.389, 103: 525.76}), "does not reproduce"),
    (dict(scores={101: 509.42, 102: 511.40, 103: 525.744}), "does not reproduce"),
    (dict(P2=dict(checkpoints=[dict(train_seed=101, sha256="x")])), "pinned checkpoints"), (dict(P2=dict(device="cuda:0")), "CPU"),
    (dict(P2=dict(replicates={})), "replicates"), (dict(H1=dict(purpose="zeroshot")), "purpose"),
    (dict(H1=dict(controlled=450)), "controlled"), (dict(H2=dict(seeds=[29100])), "seeds"), (dict(H0=dict(arms=["A0t"])), "no runs of A3"),
    (dict(H0=dict(trip_ledger_sha256="u")), "trip ledger")])
def test_wrong_references_are_not_frozen(root, references, options, reason):
    with pytest.raises(ValueError, match=reason):
        pb.freeze_s4_refs(references(**options), root / "s4_refs.json")
    assert not list(root.glob("*.json"))
    with pytest.raises(ValueError, match="each of"):
        pb.freeze_s4_refs({"P2": root}, root / "s4_refs.json")


# ==========================================================================
# T11, and the files behind a plan
# ==========================================================================
def test_t11_track_3_refuses_the_purposes_of_s4():
    for purpose in ("s4_reference", "s4_screen", "s4_retry", "s4_confirm", "s4_pilot"):
        with pytest.raises(ValueError, match="needs an evaluation with purpose zeroshot"):
            pb._check_regime("H1", "x", {"regime": "H1", "purpose": purpose, "pattern": 3}, "zeroshot")


def test_the_checkpoint_files_are_read_again(tmp_path):
    path = as_mixture(tmp_path / "a")
    info = describe_checkpoint(path)
    entry = {"train_seed": 101, "path": path, "sha256": info["sha256"], "interface_hash": info["interface_hash"],
             "recipe_hash": "a" * 64, "stored_device": info["stored_device"], "promotable": True,
             "completion_sha256": sha256_file(tmp_path / "a/completion.json")}
    policy, = pb._s4_policies({"checkpoints": [entry]})
    assert (policy["mixture"], policy["completion"]["balance_ok"], policy["promotable"]) == ("t3_mix_v1", True, True)
    for name in ("sha256", "recipe_hash", "stored_device", "promotable", "completion_sha256", "interface_hash"):
        for wrong in (dict(entry, **{name: "x"}), {k: v for k, v in entry.items() if k != name}):
            with pytest.raises(pb.ValidationError, match=name):
                pb._s4_policies({"checkpoints": [wrong]})
    (tmp_path / "a/completion.json").unlink()
    with pytest.raises(tm.MixtureIntegrityError):
        pb._s4_policies({"checkpoints": [entry]})
    champion = describe_checkpoint(str(REPO / CHAMPION))
    old = {"train_seed": 201, "path": CHAMPION, "sha256": champion["sha256"], "interface_hash": champion["interface_hash"]}
    assert pb._s4_policies({"checkpoints": [old]}, True)[0]["recipe_hash"] is None
    with pytest.raises(pb.ValidationError, match="recipe_hash"):
        pb._s4_policies({"checkpoints": [old]})


CONTROL_FILES = ("policy.best.pt", "policy.best.pt.meta.json", "policy.pt", "policy.clean_episodes.csv",
                 "policy.clean_frozen_eval.csv")


def edit_csv(path, change):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = change(rows) or rows
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def control_copy(tmp_path):
    """Makes copies of P2_300, seed 103, whose best policy is not its last one, as a fresh control."""
    import shutil
    import torch
    source, count = P2_300_BEST.parent.parent / "seed103", itertools.count()

    def make(name="P2_300_CTRL", settings={}, config={}, run_config={}, **training):
        directory = tmp_path / str(next(count))
        directory.mkdir()
        for file in CONTROL_FILES:
            shutil.copy(source / file, directory / file)
        for file in ("policy.best.pt", "policy.pt"):
            stored = torch.load(directory / file, map_location="cpu", weights_only=False)
            stored["training_provenance"].update(dict(
                run_name=name, control_settings=dict(tm.expected_control_settings("P2_300_CTRL"), **settings)), **training)
            stored["config"].update(config)
            stored["run_config"].update(run_config)
            torch.save(stored, directory / file)
        return directory / "policy.best.pt"
    return make


@needs_p2_300
def test_a_control_must_have_finished(tmp_path, control_copy):
    import shutil
    source = P2_300_BEST.parent
    for seed in (101, 102, 103):
        pb._require_finished_control(source.parent / "seed{}".format(seed) / "policy.best.pt", 300)
    pb._require_finished_control(control_copy(), 300)
    with pytest.raises(ValueError, match="did not finish 150"):
        pb._require_finished_control(P2_300_BEST, 150)
    for name in ("policy.best.pt", "policy.clean_episodes.csv"):
        shutil.copy(source / name, tmp_path / name)
    with pytest.raises(ValueError, match="did not finish"):  # No final policy.
        pb._require_finished_control(tmp_path / "policy.best.pt", 300)
    os.unlink(tmp_path / "policy.clean_episodes.csv")
    with pytest.raises(ValueError, match="no log"):
        pb._require_finished_control(tmp_path / "policy.best.pt", 300)


@needs_p2_300
def test_a_control_must_have_the_settings_of_p2_300(control_copy):
    good = tm.expected_control_settings("P2_300_CTRL")
    for options, reason in (
            (dict(settings=dict(load=dict(good["load"], num_target_vehicles=1200.0))), "stored load"),
            (dict(settings=dict(load=dict(good["load"], spawn_interval=1.0))), "stored load"),
            (dict(settings=dict(reward=dict(good["reward"], team_reward_alpha=0.0))), "stored reward"),
            (dict(settings=dict(loop=dict(good["loop"], eval_every=50.0))), "stored loop"),
            (dict(settings=dict(episodes=150.0)), "stored episodes"), (dict(control_settings=None), "stored version, stored episodes"),
            (dict(reward_mode="clean"), "reward mode"), (dict(frozen_eval_seeds=[31000]), "selection scenarios"),
            (dict(strict_protocol=False), "strict protocol"), (dict(net_sha256="x"), "net"), (dict(route_executor="junction"), "executor"),
            (dict(config=dict(clip_epsilon=0.2)), "PPO config"), (dict(run_config=dict(interface_hash="x")), "interface"),
            (dict(run_config=dict(protocol=dict(tm.PROTOCOL_PRESET, horizon=100))), "protocol"),
            (dict(name="P2_300"), "not a control"), (dict(name="other"), "not a control")):
        with pytest.raises(ValueError, match=reason):
            pb._require_finished_control(control_copy(**options), 300)


@needs_p2_300
def test_a_control_must_be_the_selected_policy(control_copy):
    import shutil

    def refused(best, reason):
        with pytest.raises(ValueError, match=reason):
            pb._require_finished_control(best, 300)

    best = control_copy()
    refused(best.parent / "policy.pt", "not the selected policy.best.pt")
    shutil.copy(best.parent / "policy.pt", best)  # The last policy under the name of the best one.
    refused(best, "not the policy of episode 99")
    best.unlink()
    refused(best.parent / "policy.pt", "not the selected policy.best.pt")

    def log(file, change, reason):
        best = control_copy()
        edit_csv(best.parent / file, change)
        refused(best, reason)

    def each(**values):
        return lambda rows: [row.update(values) for row in rows] and None

    log("policy.clean_frozen_eval.csv", lambda rows: rows[:-1], "evaluated after the episodes")
    log("policy.clean_frozen_eval.csv", lambda rows: rows[0].update(episode="49"), "evaluated after the episodes")
    log("policy.clean_frozen_eval.csv", lambda rows: rows[2].update(score_key="[0.0, 1.0, 1.0]"), "contradicts itself")
    log("policy.clean_frozen_eval.csv", lambda rows: rows[1].update(best_checkpoint_updated="1"), "contradicts itself")
    log("policy.clean_frozen_eval.csv", lambda rows: rows[1].update(score_key="[0.0, NaN, 1.0]"), "not finite")
    log("policy.clean_episodes.csv", each(train_seed="104"), "another training seed")
    log("policy.clean_episodes.csv", lambda rows: rows[7].update(status="discarded: x"), "did not finish")
    log("policy.clean_episodes.csv", lambda rows: rows[7].update(episode="6"), "did not finish")
    for name in ("policy.clean_frozen_eval.csv", "policy.best.pt.meta.json"):
        best = control_copy()
        (best.parent / name).unlink()
        refused(best, "no usable record of its selection")
    best = control_copy()
    meta = json.loads((best.parent / "policy.best.pt.meta.json").read_text())
    (best.parent / "policy.best.pt.meta.json").write_text(json.dumps(dict(meta, episode=299)))
    refused(best, "contradicts itself")


def test_the_options_of_the_new_modes(root):
    for argv, reason in ((["--s4-gate", "screen"], "need each other"), (["--s4-spec", "x"], "give either"),
                         (["--s4-gate", "screen", "--s4-spec", "x", "--s4-dir", "candidate", "H1", "x"], "need --output"),
                         (["--freeze-s4-spec", "--s4-gate", "screen"], "give either"), (["x", "--s4-refs", "y"], "needs --freeze-s4-spec")):
        with pytest.raises(SystemExit, match="REFUSED.*" + reason):
            pb.main(argv)
