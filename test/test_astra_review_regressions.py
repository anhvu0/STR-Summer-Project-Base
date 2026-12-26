"""The 16 regression tests that the final review of Plan v3 asked for, in its order.

Tests 3, 5 and 14 share real SUMO trainings from ``clean_rollout_probe.py``.
"""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import controller.MatchedControllers as matched_module
import core.STR_SUMO as str_sumo_module
import eval_suite
import tools.stats_protocol as sp
from core.clean_reward import CleanRewardConfig
from core.clean_training import CleanTrainingLoop, record_transitions
from core.demand_manifest import CONTROLLED, TripRecord
from core.realized_times import TraversalTimes
from core.route_authority import rules_for, rules_for_bundle
from core.route_candidate_generator import RouteCandidateGenerator
from core.trip_ledger import LedgerIntegrityError, Outcome, TripLedger
from test_stage_a_attribution import NYC, FakeVehicles, TestMatchedExecutor, nyc, plan, vehicle  # noqa: F401
from test_stage_bc_ppo_and_policy import (  # noqa: F401
    HORIZON, TestFrozenPolicyBatching, child_environment, decision_nodes, ledger_of_all_outcomes, legacy_pipeline,
    make_trainer, pipeline_factory)

# Imported names that pytest must not collect a second time.
executor_fixture, batching_fixture = TestMatchedExecutor(), TestFrozenPolicyBatching()
del TestMatchedExecutor, TestFrozenPolicyBatching

REPO = Path(__file__).resolve().parent.parent
BUNDLES = ("F1F2", "F1F3", "F2F3", "F1F2F3")


# ==========================================================================
# Helpers
# ==========================================================================
def reconciled(tmp_path, events, arrival=99, horizon=200):
    """Ledger of one vehicle that departs at 1. ``arrival`` is what tripinfo says, None for no row."""
    ledger = TripLedger([TripRecord("v", CONTROLLED, "start", "goal", 0.0)], horizon=horizon)
    ledger.record_step(1, departed=["v"])
    for time, event in events:
        ledger.record_step(time, **event)
    ledger.finalize_horizon(horizon)
    row = "" if arrival is None else (
        '<tripinfo id="v" depart="0" departDelay="0" arrival="{}" arrivalLane="goal_0" timeLoss="0" '
        'waitingTime="0" vaporized=""/>'.format(arrival))
    path = tmp_path / "tripinfo.xml"
    path.write_text("<tripinfos>{}</tripinfos>".format(row))
    ledger.reconcile(path)
    return ledger


def estimate(mean, noise=1.0, train_seeds=(0,)):
    rng = np.random.default_rng(0)
    rows = [sp.PairedDifference(mean + noise * rng.normal(), "M", "d%d" % (s % 8), s, k)
            for s in range(40) for k in train_seeds]
    return sp.stratified_estimate(rows, {"M": 1.0}, draws=1000)


@pytest.fixture(scope="module")
def trainings(tmp_path_factory):
    """Short real trainings, each in its own process."""
    pytest.importorskip("libsumo")

    def run(mode):
        process = subprocess.run(
            [sys.executable, "test/clean_rollout_probe.py", mode, str(directories[mode])],
            cwd=REPO, env=child_environment(), capture_output=True, text=True, timeout=400)
        lines = [line for line in process.stdout.splitlines() if line.startswith("PROBE ")]
        assert process.returncode == 0 and lines, process.stdout[-2000:] + process.stderr[-3000:]
        return json.loads(lines[-1][6:])

    modes = ("train", "train-eval", "train-l0", "ledger-error")
    directories = {mode: tmp_path_factory.mktemp(mode) for mode in modes}  # Not thread-safe, so not in run().
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(modes, pool.map(run, modes)))


@pytest.fixture(scope="module")
def matched_checkpoint(pipeline_factory, tmp_path_factory):
    """An untrained F1F2 policy of the matched executor, saved like a trained one."""
    pipeline = pipeline_factory(
        reward_mode="clean", target_pattern=2, live_eta=True, first_meaningful_branch=True, run_seed=11)
    CleanTrainingLoop(pipeline)  # Sets the provenance.
    path = str(tmp_path_factory.mktemp("matched") / "policy.pt")
    pipeline.trainer.save_checkpoint(path)
    return path


# ==========================================================================
# 1 to 4: ledger and buffer
# ==========================================================================
@pytest.mark.parametrize("evidence", [
    {"teleport_ended": ["v"]}, {"teleporting": ["v"]}, {"teleport_ended": ["v"], "teleporting": ["v"]}])
def test_r01_teleport_without_a_start_is_never_a_clean_arrival(tmp_path, evidence):
    ledger = reconciled(tmp_path, [(50, evidence), (100, {"arrived": ["v"]})])
    assert ledger.trips["v"].has_teleport_evidence and ledger.trips["v"].teleport_count == 0
    assert ledger.outcome("v") is Outcome.UNRESOLVED
    assert ledger.check()
    # A complete teleport is an ordinary outcome, and so is none at all.
    complete = [(50, {"teleport_started": ["v"], "teleporting": ["v"]}), (52, {"teleport_ended": ["v"]}),
                (100, {"arrived": ["v"]})]
    ledger = reconciled(tmp_path, complete)
    assert ledger.outcome("v") is Outcome.ARRIVED_AFTER_TELEPORT and ledger.check() == []
    ledger = reconciled(tmp_path, [(100, {"arrived": ["v"]})])
    assert ledger.outcome("v") is Outcome.ARRIVED_CLEAN and ledger.check() == []


@pytest.mark.parametrize("arrival", [60, 150, None])
def test_r02_contradictory_or_missing_tripinfo_is_fatal(tmp_path, arrival):
    ledger = reconciled(tmp_path, [(100, {"arrived": ["v"]})], arrival)
    assert ledger.outcome("v") is Outcome.UNRESOLVED
    with pytest.raises(LedgerIntegrityError) as caught:
        ledger.require_integrity()
    assert caught.value.problems == ledger.check() != []


def test_r03_failed_reconciliation_stops_training_and_reporting(trainings):
    result = trainings["ledger-error"]  # Real SUMO, so run_scenario itself has to raise.
    assert "made up" in result["error"]
    assert result["updates"] == result["buffered"] == result["collected"] == 0
    assert [row["status"].split(":")[0] for row in result["episodes"]] == ["fatal"], "no second episode"
    assert result["checkpoint"] is None and len(result["kept_runs"]) == 1, "the files of the bad run are kept"
    assert result["provenance"][0]["status"].startswith("failed: LedgerIntegrityError")

    rows = [{"run_id": arm + str(seed), "arm": arm, "scenario_seed": seed, "sumo_replicate": 0, "policy_seed": 0,
             "stratum": "M", "destination": "d", "problems": [], "mean_cost": cost + seed}
            for arm, cost in (("A4-G2", 400), ("A4f", 420)) for seed in range(4)]
    assert eval_suite.build_report("attribution", rows, [])["contrasts"]
    rows[0].update(problems=["v: arrival times differ"])
    bad = eval_suite.build_report("attribution", rows, eval_suite.check_results(rows))
    assert "contrasts" not in bad and bad["suppressed"]
    unstable = [dict(r, problems=[], trajectory_hash=h, event_hash="e") for r in rows for h in ("a", "b")]
    assert "contrasts" not in eval_suite.build_report("attribution", unstable, []), "S1 counts as well"


def test_r04_recording_is_all_or_nothing(tmp_path, monkeypatch):
    ledger, tripinfo = ledger_of_all_outcomes(tmp_path)
    ledger.reconcile(tripinfo)
    trainer, reward = make_trainer(gamma=1.0), CleanRewardConfig(horizon=HORIZON)
    record_transitions(trainer, decision_nodes(), ledger, reward, ("first",))
    before, collected = list(trainer.buffer), trainer.transitions_collected
    genuine, original, calls = trainer.genuine_decisions_buffered, trainer.record_transition, []

    def fails_on_the_fifth(**row):
        calls.append(row)
        if len(calls) == 5:
            raise ValueError("boom")
        original(**row)

    monkeypatch.setattr(trainer, "record_transition", fails_on_the_fifth)
    with pytest.raises(ValueError, match="boom"):
        record_transitions(trainer, decision_nodes(), ledger, reward, ("second",))
    assert len(calls) == 5 and len(before) == len(trainer.buffer) > 5
    assert all(a is b for a, b in zip(trainer.buffer, before))
    assert (trainer.transitions_collected, trainer.genuine_decisions_buffered) == (collected, genuine)


# ==========================================================================
# 5 to 7: scenarios and checkpoints
# ==========================================================================
def test_r05_training_uses_only_eligible_train_scenarios(pipeline_factory, trainings):
    loops = [CleanTrainingLoop(pipeline_factory(reward_mode="clean", target_pattern=2, run_seed=seed))
             for seed in (1, 1, 2)]
    classify = loops[0].classify
    schedules = [[loop.scenario_seed(episode) for episode in range(6000)] for loop in loops]
    assert set(schedules[0]) == {s for s in range(20000, 25000) if classify(s).stratum != "X"}
    assert schedules[0] == schedules[1] != schedules[2] and set(schedules[0]) == set(schedules[2])
    assert len(set(schedules[0][:4900])) == 4900, "no scenario twice before all were used"

    in_x = next(s for s in range(20000, 25000) if classify(s).stratum == "X")
    good = schedules[0][0]
    loops[0]._check_manifest(good)(SimpleNamespace(scenario_stratum=classify(good).stratum))
    for seed, stratum in ((in_x, "X"), (good, "X"), (good, None)):
        with pytest.raises(sp.SeedProtocolError):
            loops[0]._check_manifest(seed)(SimpleNamespace(scenario_stratum=stratum))

    # And in real trainings, with both seeds on record.
    for mode in ("train", "train-eval", "train-l0"):
        result = trainings[mode]
        assert [r["status"] for r in result["episodes"]] == ["ok", "ok"], mode
        runs = [entry for entry in result["provenance"] if entry["purpose"] == "train"]
        assert [int(r["scenario_seed"]) for r in result["episodes"]] == [r["scenario_seed"] for r in runs]
        assert all(20000 <= r["scenario_seed"] < 25000 and r["stratum"] in sp.PRIMARY_STRATA for r in runs)
        assert {r["train_seed"] for r in result["provenance"]} == {3}
        assert result["checkpoint"]["training"]["train_seed"] == 3
        assert result["shared_configs"] == [] and result["kept_runs"] == []


def test_r05b_l0_differs_from_the_clean_arms_only_in_its_reward(trainings):
    legacy, clean = trainings["train-l0"], trainings["train"]
    same = ("executor", "generator", "schema", "live_eta", "first_meaningful_branch", "f3_cadence", "interface_hash")
    assert {k: legacy["checkpoint"][k] for k in same} == {k: clean["checkpoint"][k] for k in same}
    assert (clean["checkpoint"]["executor"], clean["checkpoint"]["generator"]) == ("matched", "G2")
    assert legacy["checkpoint"]["training"]["reward_mode"] == "legacy" and legacy["updates"] > 0
    first = legacy["episodes"][0], clean["episodes"][0]
    for name in ("scenario_seed", "manifest_sha256", "decisions", "genuine_decisions", "mean_cost"):
        assert first[0][name] == first[1][name], "the first episode has the same policy"
    assert first[0]["return_total"] != first[1]["return_total"]


def test_r06_checkpoint_selection_rejects_other_seeds(pipeline_factory, trainings):
    def seeds(chosen, **options):
        return CleanTrainingLoop(pipeline_factory(
            reward_mode="clean", target_pattern=2, eval_every=1, frozen_eval_seeds=chosen, **options)).eval_seeds

    chosen = seeds(None)
    classify = sp.pattern2_classifier(NYC)
    assert len(chosen) == 40 and all(31000 <= s < 32000 for s in chosen)
    assert {classify(s).stratum for s in chosen} == set(sp.PRIMARY_STRATA)
    only_m = [s for s in chosen if classify(s).stratum == "M"][:3]
    for bad, reason in ((range(6000, 6030), "already used"), (range(40000, 40003), "TEST"), ([32000], "VAL-select"),
                        (only_m, "no scenario in strata")):
        with pytest.raises(sp.SeedProtocolError, match=reason):
            seeds(list(bad))
    with pytest.raises(sp.SeedProtocolError, match="TEST"):
        seeds([40000], strict_protocol=False)
    assert seeds([6000], strict_protocol=False) == (6000,), "only on request"

    # The score is the stratified primary endpoint.
    evaluation = trainings["train-eval"]["evals"][0]
    assert evaluation["seeds"] == "3" and trainings["train-eval"]["best_checkpoint"]
    pairs = [("L_2f", 100.0), ("L_2f", 200.0), ("L_1f", 300.0), ("M", 50.0)]
    assert sp.stratified_mean(pairs) == pytest.approx((28 * 150 + 14 * 300 + 81 * 50) / 123)
    with pytest.raises(ValueError):
        sp.stratified_mean(pairs[:3])


def test_r07_matched_checkpoints_never_run_on_one_edge_routes(matched_checkpoint, monkeypatch, nyc):  # noqa: F811
    monkeypatch.chdir(REPO)
    import main
    import phase2c_stochastic_deploy as phase2c
    legacy = str(REPO / eval_suite.PHASE2B_CHECKPOINT)

    def no_demand(*args, **kwargs):
        raise AssertionError("demand was generated before the checkpoint was checked")

    monkeypatch.setattr(main, "get_controlled_vehicles", no_demand)
    monkeypatch.setattr(phase2c, "build_pipeline", no_demand)

    def parsed(*argv):
        args = main.build_parser().parse_args(argv)
        main.prepare_evaluation(args, args.model_path)
        return args.use_ledger

    assert parsed("--checkpoint", matched_checkpoint) is True, "turned on by itself"
    assert parsed("--checkpoint", matched_checkpoint, "--use-ledger") is True
    assert (parsed("--checkpoint", legacy), parsed("--checkpoint", legacy, "--use-ledger")) == (False, True)
    with pytest.raises(ValueError, match="matched executor"):
        parsed("--checkpoint", matched_checkpoint, "--no-use-ledger")
    with pytest.raises(sp.SeedProtocolError):
        parsed("--checkpoint", legacy, "--seeds", "40000")

    with pytest.raises(ValueError, match="matched executor"):
        phase2c.main(["--checkpoint", matched_checkpoint, "--no-use-ledger"])
    args = phase2c.build_parser().parse_args(["--checkpoint", matched_checkpoint])
    phase2c.prepare_evaluation(args)
    assert args.use_ledger is True

    # The simulation refuses it as well, whoever builds it.
    policy = eval_suite.build_controller(
        "L*", nyc.info, nyc.net, {}, NYC, finalist="F1F2", checkpoint=matched_checkpoint)
    with pytest.raises(ValueError, match="full"):
        str_sumo_module.StrSumo(policy, nyc.info, {})
    str_sumo_module.StrSumo(policy, nyc.info, {}, explicit_route_only=True)


# ==========================================================================
# 8 to 10: claims
# ==========================================================================
def test_r08_only_a_proven_improvement_may_be_claimed():
    guardrails = {name: estimate(-1.0, 0.1) for name in sp.GUARDRAIL_MARGINS}

    def verdict(primary, teleport=None, **options):
        teleport = primary if teleport is None else teleport
        options.setdefault("matched_reference_verified", True)
        return sp.check_guardrails(
            guardrails, {"stalled_veh_s": 1000.0}, primary, {"TS1": teleport, "TS2": teleport}, **options)

    better = estimate(-20.0)
    assert verdict(better)["claim_allowed"]
    slower = verdict(estimate(20.0))
    assert slower["s11_passed"] and slower["all_guardrails_passed"] and not slower["claim_allowed"]
    assert "primary interval below zero" in slower["claim_blockers"]
    unclear = estimate(-2.0, 40.0)
    assert unclear.lower < 0 < unclear.upper
    assert not verdict(unclear, better)["claim_allowed"]
    assert not verdict(better, estimate(3.0))["claim_allowed"]
    assert not verdict(better, seed_t_upper=0.5)["claim_allowed"]
    assert not verdict(better, matched_reference_verified=False)["claim_allowed"]
    assert not verdict(better, fresh_confirmation_seeds_verified=False)["claim_allowed"]


@pytest.mark.parametrize("bundle", BUNDLES)
def test_r09_a4_star_takes_the_rules_of_the_finalist(bundle, nyc, pipeline_factory):  # noqa: F811
    f2, f3 = "F2" in bundle, "F3" in bundle
    reference = eval_suite.build_controller("A4*", nyc.info, nyc.net, {}, NYC, finalist=bundle)
    assert reference.rules == rules_for(f2, f3) == rules_for_bundle(bundle)
    assert (reference.rules.first_meaningful_branch, reference.rules.switch_gain_s > 0) == (f2, f3)
    assert {r.finalist for r in plan("--mode", "attribution", "--finalist", bundle, "--seeds", 30200)} == {bundle}
    learner = pipeline_factory(reward_mode="clean", live_eta=True, first_meaningful_branch=f2, f3_cadence=f3)
    interface = learner.run_config.interface
    assert rules_for(interface.first_meaningful_branch, interface.f3_cadence) == reference.rules


def test_r09b_the_checkpoint_decides_the_rules(matched_checkpoint, nyc, tmp_path):  # noqa: F811
    copies = []
    for seed in range(5):
        payload = torch.load(matched_checkpoint, weights_only=False)
        payload["training_provenance"]["train_seed"] = 100 + seed
        copies.append(str(tmp_path / "seed{}.pt".format(seed)))
        torch.save(payload, copies[-1])
    runs = plan("--mode", "finalist", "--finalist-checkpoints", *copies)
    assert {r.finalist for r in runs} == {"F1F2"} and len({r.run_id for r in runs}) == len(runs)
    assert {r.train_seed for r in runs if r.arm == "L*"} == set(range(100, 105))
    assert {r.checkpoint for r in runs if r.arm == "A4*"} == {None}
    assert {sp.block_of_seed(r.scenario_seed) for r in runs} == {"VAL-compare"}
    with pytest.raises(SystemExit):
        plan("--mode", "finalist", "--finalist-checkpoints", *copies, "--finalist", "F1F3")
    with pytest.raises(ValueError, match="rules"):
        eval_suite.build_controller("L*", nyc.info, nyc.net, {}, NYC, finalist="F1F3", checkpoint=copies[0])


def finalist_results(effect=-30.0, seeds=range(101, 106), reference_rules="F1F2", seed_noise=1.0):
    rng, results = np.random.default_rng(4), []
    strata = ["L_2f"] * 6 + ["L_1f"] * 6 + ["M"] * 12
    offsets = {k: seed_noise * rng.normal() for k in seeds}
    for scenario, stratum in enumerate(strata):
        base = 400 + 50 * rng.normal()
        for arm, train_seed, shift in [("A4*", 0, 0.0)] + [("L*", k, effect + offsets[k]) for k in seeds]:
            cost = base + shift + rng.normal()
            bundle = "F1F2" if arm == "L*" else reference_rules
            results.append({
                "run_id": "{}_{}_{}".format(arm, scenario, train_seed), "arm": arm, "scenario_seed": scenario,
                "sumo_replicate": 0, "policy_seed": 0, "train_seed": train_seed,
                "run": {"checkpoint": "c.pt" if arm == "L*" else None}, "problems": [], "stratum": stratum,
                "destination": "d{}{}".format(stratum, scenario % 4), "mean_cost": cost, "mean_cost_ts1": cost,
                "mean_cost_ts2": cost, "p90": 900.0, "stalled_veh_s": 1000.0, "teleports": 1, "bg_delay": 60.0,
                "unfinished": 0.0, "rules": asdict(rules_for_bundle(bundle)), "eta_settings": {"version": "x"}})
    # Like the TEST block, which has scenarios of stratum X. They have no weight.
    unweighted = [dict(r, run_id=r["run_id"] + "_x", scenario_seed=100 + r["scenario_seed"], stratum="X",
                       destination="dX", mean_cost=r["mean_cost"] + 500, p90=9000.0)
                  for r in results if r["scenario_seed"] < 2]
    return results + unweighted


def test_r10_confirmation_seeds_reach_the_statistics():
    results = finalist_results()
    pairs = eval_suite.paired_differences(results, "L*", "A4*")
    assert {p.train_seed for p in pairs} == set(range(101, 106)) and len(pairs) == 5 * 26
    by_hand = {(r["arm"], r["scenario_seed"], r["train_seed"]): r["mean_cost"] for r in results}
    for p in pairs:
        assert p.difference == pytest.approx(
            by_hand["L*", p.scenario, p.train_seed] - by_hand["A4*", p.scenario, 0])
    claim = eval_suite.evaluate_claim(results, screening_seeds=[1, 2, 3], draws=500)
    assert set(claim["primary"]["train_seed_means"]) == {str(k) for k in range(101, 106)}
    assert claim["claim_allowed"] and claim["seed_t_upper"] < 0, claim["claim_blockers"]

    def blockers(rows, screening=(1, 2, 3)):
        return eval_suite.evaluate_claim(rows, screening_seeds=screening, draws=500)["claim_blockers"]

    assert blockers(results, (1, 103)) == blockers(results, None) == ["fresh confirmation seeds verified"]
    assert blockers(finalist_results(seeds=range(101, 104))) == ["fresh confirmation seeds verified"]
    assert blockers(finalist_results(reference_rules="F1F2F3")) == ["matched reference verified"]
    assert "training-seed t interval below zero" in blockers(finalist_results(seed_noise=60.0))
    # A learned reference is compared with the candidate of the same training seed.
    both = results + [dict(r, arm="other", mean_cost=r["mean_cost"] + 7) for r in results if r["arm"] == "L*"]
    assert {round(p.difference, 6) for p in eval_suite.paired_differences(both, "L*", "other")} == {-7.0}


# ==========================================================================
# 11 to 13: branches, updates, stall liability
# ==========================================================================
SOURCE, GOAL, NEAR, OTHER = "110489637#0", "1027130509#0", "852992111#0", "34080062#0"


@pytest.mark.parametrize("live", [False, True])
def test_r11_the_hidden_nyc_branch_is_offered(nyc, live):  # noqa: F811
    allowed = set(nyc.info.lane_outgoing_edges_dict["110489637#0_0"].values())
    assert allowed == {NEAR, OTHER}
    estimator = eval_suite.build_estimator(nyc.info, nyc.net) if live else None
    generator = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2", live_eta_estimator=estimator)

    def offered(first_edges):
        return generator.get_candidates(SOURCE, GOAL, lambda e: 0.0, allowed_first_edges=first_edges)

    routes = offered(allowed)
    assert {c.route_edges[1] for c in routes} == allowed and len(routes) == 4
    assert [c.is_baseline for c in routes] == [True, False, False, False] and routes[0].route_edges[1] == NEAR
    diverted = offered(allowed - {NEAR})  # What a vehicle stalled before the first turn gets.
    assert {c.route_edges[1] for c in diverted} == {OTHER}
    assert [c.is_baseline for c in diverted].count(True) == 1 and diverted[0].is_baseline
    assert diverted[0].metrics.length_delta_m == 0.0, "features refer to the new baseline"


def test_r11b_a_stalled_vehicle_takes_that_branch(nyc, monkeypatch):  # noqa: F811
    estimator = eval_suite.build_estimator(nyc.info, nyc.net)
    controller = eval_suite.build_controller("A4*", nyc.info, nyc.net, {}, NYC, estimator)
    route = controller.generator.get_candidates(
        SOURCE, GOAL, lambda e: 0.0, allowed_first_edges={NEAR})[0].route_edges
    world = FakeVehicles(monkeypatch, lane=SOURCE + "_0", lane_index=0, speed=0.0)
    world.route, world.waiting = list(route), 61.0
    estimator.update = lambda *args, **kwargs: False
    actual = estimator.path_eta
    estimator.path_eta = lambda edges: (actual(edges)[0] + 900.0 * (NEAR in edges), actual(edges)[1])
    asked = []
    generate = controller.generator.get_candidates
    controller.generator.get_candidates = lambda *args, **kwargs: asked.append(kwargs) or generate(*args, **kwargs)
    controller._edge["v"], controller._edges_since_decision["v"] = SOURCE, 0
    controller._decided.add("v")
    decision = controller.make_decisions([vehicle(SOURCE, GOAL)], None)
    assert decision["v"][:2] == [SOURCE, OTHER]
    assert asked[0]["allowed_first_edges"] == {OTHER}, "excluded before the candidates were generated"
    assert controller.metrics["stalled_no_option"] == 0


def test_r12_four_undersized_episodes_are_dropped_at_once(legacy_pipeline, capsys):  # noqa: F811
    pipeline = batching_fixture.pipeline(legacy_pipeline, min_policy_decisions=800)
    rng = np.random.default_rng(1)
    from test_stage_bc_ppo_and_policy import fill
    for episode in range(1, 5):
        fill(pipeline.trainer, rng, 7)
        pipeline.episodes_since_update += 1
        assert pipeline.maybe_update_policy() == 0
        assert len(pipeline.trainer.buffer) == (7 * episode if episode < 4 else 0)
    assert pipeline.episodes_since_update == 0 and pipeline.dropped_transitions == 28
    assert "dropped 28 transitions with 28 genuine decisions" in capsys.readouterr().out
    for _ in range(4):  # The next four start from zero and have just enough.
        fill(pipeline.trainer, rng, 8)
        pipeline.episodes_since_update += 1
        used = pipeline.maybe_update_policy()
    assert used == 32 and pipeline.episodes_since_update == 0


@pytest.mark.parametrize("gamma", [1.0, 0.999])
@pytest.mark.parametrize("observed_stall", [(), range(20, 58)])
def test_r13_driving_on_after_a_teleport_is_not_cheaper_than_stalling(tmp_path, gamma, observed_stall):
    ledger, tripinfo = ledger_of_all_outcomes(tmp_path)  # "assisted" teleports at 50 and arrives at 70.
    ledger.reconcile(tripinfo)
    trainer = make_trainer(gamma=gamma)
    reward = CleanRewardConfig(gamma=gamma, horizon=HORIZON, stall_extra=0.5)
    before = [t for t in observed_stall if t < 50]
    record_transitions(trainer, decision_nodes(), ledger, reward, ("run",), {
        "assisted": observed_stall, "stuck": [*before, *range(50, HORIZON)]})
    returns = {}
    for vid in ("assisted", "stuck"):
        total, discount = 0.0, 1.0
        for t in trainer.buffer:
            if t.metadata["vehicle_id"] == vid:
                total, discount = total + discount * t.reward, discount * gamma ** t.discount_steps
        returns[vid] = total
    assert returns["assisted"] == pytest.approx(returns["stuck"], abs=1e-12)
    start = 5
    by_hand = -0.01 * sum(gamma ** (t - start) * (1.5 if t >= 50 or t in before else 1.0)
                          for t in range(start, HORIZON))
    assert returns["assisted"] == pytest.approx(by_hand, abs=1e-12), "stalled seconds after it count once"


# ==========================================================================
# 14 to 16: random streams, route confirmation, calibration
# ==========================================================================
def test_r14_frozen_evaluation_does_not_change_the_training(trainings):
    plain, evaluated = trainings["train"], trainings["train-eval"]
    assert plain["updates"] == evaluated["updates"] > 0
    assert len(evaluated["evals"]) == 2 and not plain["evals"]
    assert evaluated["weights"] == plain["weights"]
    assert evaluated["random_state"] == plain["random_state"]

    # Minibatches have their own stream, so not even the global one matters.
    from test_stage_bc_ppo_and_policy import fill, weights
    results = []
    for disturb in (False, True):
        trainer = make_trainer(minibatch_size=8, update_epochs=3)
        fill(trainer, np.random.default_rng(2), 64)
        state = np.random.get_state()[1].copy()
        if disturb:
            np.random.seed(99)
            state = np.random.get_state()[1].copy()
        trainer.update()
        assert (np.random.get_state()[1] == state).all()
        results.append(weights(trainer.actor))
    assert torch.equal(*results)


@pytest.mark.parametrize("answer", ["rejects", "ignores", "accepts"])
def test_r15_only_a_confirmed_route_counts(monkeypatch, answer):
    """The real StrSumo loop on a fake TraCI that takes, refuses or silently ignores a route."""
    FakeVehicles(monkeypatch)
    controller = executor_fixture.controller(matched_module.FINALIST_RULES, queue_on_b=30)
    world, seeded = SimpleNamespace(step=0, route=("A", "B", "D", "E")), []
    controller.on_route_installed = seeded.append

    class Refused(Exception):
        pass

    def set_route(vid, route):
        if answer == "rejects":
            raise Refused("no connection")
        if answer == "accepts":
            world.route = tuple(route)

    present = lambda: ["v"] if world.step < 2 else []
    api = SimpleNamespace(
        TraCIException=Refused, exceptions=SimpleNamespace(TraCIException=Refused),
        simulationStep=lambda: setattr(world, "step", world.step + 1),
        simulation=SimpleNamespace(
            getMinExpectedNumber=lambda: int(world.step < 2), getTime=lambda: float(world.step),
            getArrivedIDList=lambda: [], getDepartedIDList=lambda: []),
        vehicle=SimpleNamespace(
            getIDList=present, getRoadID=lambda v: "A", getSpeed=lambda v: 8.0, setColor=lambda v, c: None,
            subscribe=lambda v, names: None, setRoute=set_route, setVia=None,
            changeTarget=None, getRoute=lambda v: world.route,
            getAllSubscriptionResults=lambda: {}),
        edge=SimpleNamespace(getLastStepVehicleNumber=lambda e: 0, subscribe=lambda e, names: None,
                             getAllSubscriptionResults=lambda: {}))
    monkeypatch.setattr(str_sumo_module, "traci", api)
    info = controller.connection_info
    info.edge_index_dict = {edge: i for i, edge in enumerate(info.edge_list)}
    info.edge_vehicle_count = dict.fromkeys(info.edge_list, 0)
    car = vehicle("", "E")
    car.deadline, car.local_destination, car.start_time = 1000, "", 0.0
    seen = {}
    report = controller.on_route_apply_result

    def spy(vid, requested, accepted, actual):
        report(vid, requested, accepted, actual)
        if not seen:
            seen.update(accepted=accepted, installed=controller.metrics["route_changes_installed"],
                        failed=controller.metrics["route_changes_failed"], switched=vid in controller._last_switch,
                        decided=vid in controller._decided, pending=vid in controller._requested)

    controller.on_route_apply_result = spy
    str_sumo_module.StrSumo(controller, info, {"v": car}, explicit_route_only=True).run(
        verbose=False, print_runtime_summary=False)
    taken = answer == "accepts"
    assert seen == dict(accepted=taken, installed=int(taken), failed=int(not taken), switched=taken, decided=taken,
                        pending=False)
    assert bool(seeded) is taken, "reservations only for installed routes"


def test_r16_calibration_needs_ranked_decisions_in_both_regimes():
    rng = np.random.default_rng(3)

    def result(arm, slope=1.0, pairs=60):
        followed = [{"eta_live_s": t, "eta_ff_s": t, "realized_s": slope * t * (1 + 0.05 * rng.normal()),
                     "network_halting": float(i % 9), "followed": True}
                    for i, t in enumerate(rng.uniform(50, 500, 90))]
        decisions = [{"candidates": [
            {"eta_live_s": 100.0, "eta_ff_s": 1.0, "realized_s": 110.0},
            {"eta_live_s": 150.0, "eta_ff_s": 1.0, "realized_s": 140.0 if i % 5 else 90.0}]} for i in range(pairs)]
        return {"arm": arm, "run_id": arm, "problems": [], "calibration": followed, "calibration_decisions": decisions}

    def report(*results):
        return eval_suite.calibration_report(results)

    good = report(result("A0t"), result("A4-G2"))
    assert good["calibrated"] and good["arms"]["A0t"]["ranking"]["eta_live_s"]["ranking_accuracy"] == 0.8
    assert not report(result("A4-G2"))["calibrated"], "one regime is not enough"
    assert not report(result("A0t", slope=0.5), result("A4-G2"))["calibrated"]
    silent = report(result("A0t", pairs=0), result("A4-G2"))
    assert silent["arms"]["A0t"]["criteria"] == dict(spearman=True, slope=True, bias=True, ranking=False)
    assert not silent["calibrated"], "no ranked pair is no evidence"
    failed = report(dict(result("A0t"), problems=["bad"]), result("A4-G2"))
    assert not failed["calibrated"]

    # Realized times of all candidates of one decision, from the traffic of the same run.
    traffic = TraversalTimes(window_s=60)
    drive = lambda *edges: [traffic.observe(t, {"x": e}) for t, e in edges]
    drive((0, "a"), (10, ":j"), (12, "b"), (40, "d"))
    traffic.observe(55, {}, arrived=["x"])
    traffic.observe(5, {"y": "a"}), traffic.observe(20, {"y": "c"}), traffic.observe(30, {"y": "d"})
    traffic.observe(42, {}, teleported=["y"]), traffic.observe(44, {}, arrived=["y"])
    taken, not_taken = ["a", "b", "d"], ["a", "c", "d"]
    assert traffic.path_time(taken, 0) == 12 + 28 + 15
    assert traffic.path_time(not_taken, 0) == 15 + 10 + 15, "y teleported off its last edge, x timed it"
    assert traffic.path_time(taken, 500) is None and traffic.path_time(["a", "z"], 0) is None
    decision, = traffic.realized_decisions([{"time": 0, "candidates": [{"route": taken}, {"route": not_taken}]}])
    assert [c["realized_s"] for c in decision["candidates"]] == [55, 40]


# ==========================================================================
# Fixes without a test of their own on the list
# ==========================================================================
def test_test_block_opens_only_once(tmp_path):
    lock = tmp_path / "opened.json"
    with pytest.raises(sp.SeedProtocolError, match="spent"):
        sp.record_test_opening(lock, sp.SEED_BLOCKS["TEST"], {"mode": "finalist"})
    assert not lock.exists(), "the first TEST block is spent, also for a new lock file"
    first = sp.validate_new_test_block(60000, 64999)
    sp.record_test_opening(lock, first, {"mode": "finalist"})
    with pytest.raises(sp.SeedProtocolError, match="already opened"):
        sp.record_test_opening(lock, first, {})
    with pytest.raises(ValueError):
        sp.validate_new_test_block(44000, 46000)
    fresh = sp.validate_new_test_block(65000, 65999)
    sp.record_test_opening(lock, fresh, {})
    assert [entry["first"] for entry in sp.opened_test_blocks(lock)] == [60000, 65000]
    with pytest.raises(sp.SeedProtocolError):
        eval_suite.run_many([eval_suite.RunSpec("A0", 40000)], tmp_path / "out")
    with pytest.raises(SystemExit, match="already opened"):
        eval_suite.main(["--mode", "attribution", "--arms", "A0", "--seeds", "40000", "--open-test-block",
                         "--test-lock", str(lock), "--output-dir", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()


def test_an_opened_test_block_gives_a_report(matched_checkpoint, monkeypatch, tmp_path):
    """The complete command on a replacement TEST block, with made-up results. Simulates nothing."""
    template = {r["arm"]: r for r in finalist_results()}
    classify, simulated = sp.pattern2_classifier(NYC), []

    def fake_run_many(runs, output_dir, workers, timeout, progress, test_block_opened):
        assert test_block_opened and lock.exists()
        simulated.extend(runs)
        rows = []
        for run in runs:
            info, cost = classify(run.scenario_seed), 400.0 + run.scenario_seed % 7 - 30.0 * (run.arm == "L*")
            rows.append(dict(template["L*" if run.arm == "L*" else "A4*"], **run.identity(), stratum=info.stratum,
                             destination=info.destination, mean_cost=cost, mean_cost_ts1=cost, mean_cost_ts2=cost))
        return rows

    monkeypatch.setattr(eval_suite, "run_many", fake_run_many)
    lock, copies = tmp_path / "opened.json", []
    for k in range(5):
        copies.append(str(tmp_path / "seed{}.pt".format(k)))
        shutil.copy(matched_checkpoint, copies[-1])
    output = tmp_path / "out"
    command = ["--mode", "finalist", "--open-test-block", "--test-lock", str(lock), "--output-dir", str(output),
               "--finalist-checkpoints", *copies, "--train-seeds", "101", "102", "103", "104", "105",
               "--screening-seeds", "1", "2", "3", "--new-test-block", "60000", "64999",
               "--seeds", *map(str, range(60100, 60180))]
    output.mkdir()
    with pytest.raises(FileExistsError):
        eval_suite.main(command)
    assert not lock.exists() and not simulated, "a used directory must not cost the block"

    output.rmdir()
    assert eval_suite.main(command) == 0
    assert "X" in {classify(run.scenario_seed).stratum for run in simulated}
    report = json.loads((output / "results.json").read_text())["report"]
    assert report["claim"]["primary"]["estimate"] == pytest.approx(-30.0)

    # An error in the statistics leaves the simulated results on disk.
    lock.unlink()
    monkeypatch.setattr(eval_suite, "build_report", lambda *args: 1 / 0)
    command[command.index(str(output))] = str(tmp_path / "broken")
    with pytest.raises(ZeroDivisionError):
        eval_suite.main(command)
    saved = json.loads((tmp_path / "broken" / "results.json").read_text())
    assert saved["report"]["incomplete"] and len(saved["results"]) * 2 == len(simulated)


def test_policy_arms_run_in_the_suite(matched_checkpoint, tmp_path):
    """One short real run for every kind of arm with a network."""
    pytest.importorskip("libsumo")
    short = eval_suite.RunSpec("A8", 30200, controlled=100, background=50, horizon=900, finalist="F1F2")
    runs = [short, replace(short, arm="A8m"), replace(short, arm="L*", checkpoint=matched_checkpoint, train_seed=11)]
    results = eval_suite.run_many(runs, tmp_path / "out", workers=3, timeout=400)
    assert not eval_suite.check_results(results), [r.get("error") for r in results]
    assert all(r["trips"] == 100 and r["mean_cost"] > 0 for r in results)
    assert len({r["manifest_sha256"] for r in results}) == 1


def test_membership_without_the_live_pin_equals_that_without_an_estimator(nyc):  # noqa: F811
    estimator = eval_suite.build_estimator(nyc.info, nyc.net)
    estimator.update(0, lane_halting=dict.fromkeys(estimator.network.group_of_lane, 0))
    estimator.update = None
    for index, state in enumerate(estimator._groups.values()):
        state.queue = 40.0 if index % 3 == 0 else 0.0

    def routes(**options):
        generator = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2", **options)
        rng = np.random.default_rng(5)
        pairs = [rng.choice(nyc.info.edge_list, 2, replace=False) for _ in range(80)]
        return [[c.route_edges for c in generator.get_candidates(str(a), str(b), lambda e: 0.0)] for a, b in pairs]

    plain = routes()
    assert routes(live_eta_estimator=estimator, pin_live_shortest=False) == plain
    assert routes(live_eta_estimator=estimator) != plain


def test_legacy_replay_restores_the_old_defects(nyc, monkeypatch):  # noqa: F811
    monkeypatch.chdir(REPO)
    from controller.MAPPOController import MAPPOPolicy
    from core.run_config import CheckpointCompatibilityError, RunConfig
    monkeypatch.setattr("controller.MAPPOController.traci", SimpleNamespace(
        lane=SimpleNamespace(getLastStepOccupancy={"low": 0.5, "high": 50.0}.get)))

    def build(**options):
        return MAPPOPolicy({}, nyc.info, eval_suite.PHASE2B_CHECKPOINT, net_xml_file=NYC, net=nyc.net, **options)

    now, old = build(), build(legacy_replay=True)
    assert (now._lane_occupancy("low"), now._lane_occupancy("high")) == (0.005, 0.5)
    assert (old._lane_occupancy("low"), old._lane_occupancy("high")) == (0.5, 0.5)
    assert old.decision_engine.legacy_replay and old._throttle_config.legacy_saturation_veto
    assert not now.decision_engine.legacy_replay and not now._throttle_config.legacy_saturation_veto
    assert not build(legacy_replay=True, legacy_layer_a_veto=False)._throttle_config.legacy_saturation_veto
    with pytest.raises(CheckpointCompatibilityError, match="allow_legacy_upgrade"):
        build(run_config=RunConfig())


def test_trainer_rejects_inconsistent_eligibility():
    from test_stage_bc_ppo_and_policy import add
    trainer, rng = make_trainer(), np.random.default_rng(0)
    one, none = np.array([1, 0, 0, 0.0]), np.zeros(4)
    add(trainer, rng, action_mask=one, action=0)
    assert trainer.buffer[-1].actor_eligible is False
    for mask in (one, none):
        with pytest.raises(ValueError):
            add(trainer, rng, action_mask=mask, action=0, actor_eligible=True)
    with pytest.raises(ValueError):
        add(trainer, rng, action_mask=none, action=0)
    assert len(trainer.buffer) == 1


def test_demand_without_background_traffic(tmp_path):
    from core.target_vehicles_generation_protocols import target_vehicles_generator
    vehicles, manifest = target_vehicles_generator(NYC).generate_vehicles(
        5, 0, 2, None, NYC, spawn_interval=0.5, seed=30200, run_dir=str(tmp_path), full_initial_route=True,
        exclude_same_edge=True, return_manifest=True)
    assert len(vehicles) == len(manifest.controlled) == 5 and not manifest.background


def test_discounted_return_and_time_feature(tmp_path):
    ledger, tripinfo = ledger_of_all_outcomes(tmp_path)
    ledger.reconcile(tripinfo)
    stats = {}
    for gamma in (1.0, 0.999):
        stats[gamma] = record_transitions(make_trainer(gamma=gamma), decision_nodes(), ledger,
                                          CleanRewardConfig(gamma=gamma, horizon=HORIZON), ("run",))
    assert stats[1.0]["discounted_return_total"] == pytest.approx(stats[1.0]["return_total"])
    seconds = {"clean": 55}
    expected = -0.01 * sum((1 - 0.999 ** seconds.get(vid, 95)) / 0.001 for vid in (
        "clean", "assisted", "past", "wrong", "removed", "stuck"))
    assert stats[0.999]["discounted_return_total"] == pytest.approx(expected)
    assert stats[0.999]["return_total"] < stats[0.999]["discounted_return_total"]
    from core.candidate_metrics import time_to_cap
    assert (time_to_cap(0, 4000), time_to_cap(1000, 4000), time_to_cap(5000, 4000)) == (1.0, 0.75, 0.0)
