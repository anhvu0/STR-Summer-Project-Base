"""Part B, stage S1a: driver, statistics and TEST guards of the multi-O/D stress test (T3-1 to T3-6)."""

import copy
import csv
import itertools
import json
import os
import shutil
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import eval_suite
from core.provenance import OutputContainmentError, create_isolated_run_dir, sha256_file
from tools import part_b_eval as pe
from tools import part_b_stats as pb
from tools import stats_protocol as sp
from tools.stats_protocol import FAILED, NOT_ESTABLISHED, PASSED, PairedDifference

REPO = Path(__file__).resolve().parent.parent
FIXED_NET = "configurations/maps/simple_nyc_fixed.net.xml"
CHECKPOINT = "configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt"  # Training seed 201.
ORIGINAL_NET = "configurations/maps/simple_nyc.net.xml"
REAL_LOCK = REPO / "configurations/TEST_BLOCK_OPENED.json"
ARMS = ("L*", "A4*-F1F2", "A4*-F1F2F3", "A4-G2", "A0t", "A0-leg")
SEED = 34000


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An empty stand-in for runs_part_b/."""
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(pe, "PART_B_ROOT", tmp_path / "runs_part_b")
    (tmp_path / "runs_part_b").mkdir()
    return tmp_path / "runs_part_b"


def command(output, *options, seeds=(SEED,), arms=ARMS):
    argv = ["--purpose", "zeroshot", "--regime", "H0", "--pattern", "3", "--controlled", "20", "--background", "10",
            "--net", FIXED_NET, "--workers", "5", "--output-dir", output, "--seeds", *seeds, "--arms", *arms]
    if "L*" in arms:
        argv += ["--finalist-checkpoints", CHECKPOINT]
    return [str(item) for item in (*argv, *options)]


def tree(path):
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*"))


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    """One real small evaluation: six arms on one Pattern 3 scenario of the Fixed NYC map."""
    pytest.importorskip("libsumo")
    base = tmp_path_factory.mktemp("part_b") / "runs_part_b"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPO)
        patch.delenv("TMPDIR", raising=False)
        patch.setattr(pe, "PART_B_ROOT", base)
        before = dict(os.environ)
        assert pe.main(command(base / "small")) == 0
        assert dict(os.environ) == before, "the settings of the workers must not stay"
    return base / "small"


# ==========================================================================
# T3-1: demand
# ==========================================================================
def test_t3_1_all_arms_get_the_same_reachable_pattern_3_demand(evaluated):
    from core.demand_manifest import DemandManifest, build_feeder_map, edges_reaching, load_net
    evaluation = pb.load_evaluation(evaluated)
    assert {row["arm"] for row in evaluation.rows} == set(ARMS) and len(evaluation.rows) == len(ARMS)
    assert len({row["run_id"] for row in evaluation.rows}) == len(ARMS)
    assert len({row["manifest_sha256"] for row in evaluation.rows}) == 1
    assert {(row["stratum"], row["destination"]) for row in evaluation.rows} == {("MULTI", "scenario:34000")}
    manifests = [DemandManifest.load(evaluated / row["run_dir"] / "demand_manifest.json") for row in evaluation.rows]
    assert all(m.trips == manifests[0].trips for m in manifests)

    trips, feeders = manifests[0].controlled, build_feeder_map(load_net(FIXED_NET))
    assert len(trips) == 20 and all(t.routed for t in trips)
    assert len({t.destination_edge for t in trips}) > 5, "pattern 3 has many destinations"
    for trip in trips:
        assert trip.origin_edge != trip.destination_edge
        assert trip.origin_edge in edges_reaching(trip.destination_edge, feeders)


def test_t3_1_bundles_have_their_own_directories_and_rules(evaluated):
    rows = {row["arm"]: row for row in json.loads((evaluated / "results.json").read_text())["results"]}
    assert rows["A4*-F1F2"]["run_dir"] == "sub_A4star-F1F2/A4star_s34000_r0_p0_h0"
    assert rows["A4*-F1F2F3"]["run_dir"] == "sub_A4star-F1F2F3/A4star_s34000_r0_p0_h0"
    assert rows["A4*-F1F2"]["run_id"] == "A4star-F1F2_s34000_r0_p0_h0"
    assert (rows["A4*-F1F2"]["rules"]["switch_gain_s"], rows["A4*-F1F2F3"]["rules"]["switch_gain_s"] > 0) == (0, True)
    # The legacy arm starts on one edge. Nothing else about its demand differs.
    different = {name for name in pb.SHARED_HASHES + pb.INITIAL_ROUTE_HASHES
                 if rows["A0-leg"][name] != rows["A0t"][name]}
    assert different == set(pb.INITIAL_ROUTE_HASHES)


def test_the_plan_and_the_calibration_are_complete(evaluated):
    plan = json.loads((evaluated / "plan.json").read_text())
    assert (plan["purpose"], plan["regime"], plan["pattern"], plan["controlled"], plan["background"],
            plan["spawn_interval"], plan["seeds"]) == ("zeroshot", "H0", 3, 20, 10, 0.5, [SEED])
    assert plan["net"] == {"path": FIXED_NET, "sha256": sha256_file(REPO / FIXED_NET)}
    entry, = plan["checkpoints"]
    assert (entry["train_seed"], entry["stored_train_seed"], entry["sha256"]) == (
        201, 201, sha256_file(REPO / CHECKPOINT))
    payload = json.loads((evaluated / "results.json").read_text())
    rows = {row["arm"]: row for row in payload["results"]}
    for arm, found in payload["report"]["calibration"].items():
        assert found["counts"]["controlled"]["requested"] == 20 and found["counts"]["background"]["requested"] == 10
        assert found["mean_cost"] == pytest.approx(rows[arm]["mean_cost"])
        assert found["clean_arrival_pct"] == pytest.approx(100 * rows[arm]["clean_arrivals"])
        assert found["unfinished_pct"] == pytest.approx(100 * rows[arm]["unfinished"])
        assert found["rho"] == pytest.approx(found["mean_cost"] / found["mean_ff"]) and found["rho"] > 1
        assert 0 <= found["insertion_delay_share"] < 1 and 0 < found["peak_active_vehicles"] <= 30
        assert found["p95_clean_arrival_s"] <= found["max_clean_arrival_s"]
    with open(evaluated / "results.csv", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == len(ARMS)
    assert {row["net_sha256"] for row in (*table, *rows.values())} == {pe.FIXED_NYC_NET_SHA256}, "H3"


def test_calibration_counts():
    def trip(kind, scheduled, departed, left, outcome, cost):
        return {"vehicle_class": kind, "scheduled_depart": scheduled, "departed_at": departed, "exit_time": left,
                "outcome": outcome, "cost": cost, "origin_edge": "a", "destination_edge": "b"}
    ledger = {"summary": {"horizon": 100.0}, "trips": [
        trip("controlled", 0, 10, 50, "ARRIVED_CLEAN", 50), trip("controlled", 0, 20, None, "UNFINISHED", 100),
        trip("controlled", 40, None, None, "NOT_INSERTED", 60), trip("controlled", 0, 50, 90, "ARRIVED_AFTER_TELEPORT", 100),
        trip("background", 0, 15, 30, "ARRIVED_CLEAN", 30), trip("background", 0, None, None, "NOT_ROUTED", 100)]}
    found = pe.summarize_calibration([pe.run_calibration(ledger, lambda origin, destination: 31.0)])
    assert found["counts"] == {"controlled": {"requested": 4, "routed": 4, "inserted": 3, "finished": 2},
                               "background": {"requested": 2, "routed": 1, "inserted": 1, "finished": 1}}
    assert (found["clean_arrival_pct"], found["unfinished_pct"], found["rho"]) == (25, 50, 77.5 / 31)
    assert found["mean_insertion_delay"] == (10 + 20 + 60 + 50) / 4
    assert found["insertion_delay_share"] == pytest.approx(35 / 77.5)
    assert found["max_clean_arrival_s"] == 50
    assert found["peak_active_vehicles"] == 3, "at 50 one vehicle leaves before the next one enters"


# ==========================================================================
# T3-2: validation
# ==========================================================================
def edit(path, change):
    payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload))


def in_row(arm, **values):
    def change(directory):
        edit(directory / "results.json", lambda p: next(
            r for r in p["results"] if r["arm"] == arm).update(values))
    return change


def in_rows(function):
    return lambda directory: edit(directory / "results.json", lambda p: function(p["results"]))


def in_provenance(arm, function):
    def change(directory):
        rows = json.loads((directory / "results.json").read_text())["results"]
        run_dir = next(r for r in rows if r["arm"] == arm)["run_dir"]
        edit(directory / run_dir / "provenance.json", function)
    return change


def in_both(arm, field, value):
    """A run that really had another demand: the row and its provenance agree."""
    def change(directory):
        in_row(arm, **{field: value})(directory)
        in_provenance(arm, lambda p: p["extra"].update({field: value}))(directory)
    return change


def in_both_rules(arm, **values):
    """Rules that really were in effect, but that are not those of the label."""
    def change(directory):
        edit(directory / "results.json", lambda p: next(
            r for r in p["results"] if r["arm"] == arm)["rules"].update(values))
        in_provenance(arm, lambda p: p["extra"]["rules"].update(values))(directory)
    return change


def in_calibration(arm, **values):
    return lambda directory: edit(
        directory / "results.json", lambda p: p["report"]["calibration"][arm].update(values))


def in_plan(function):
    return lambda directory: edit(directory / "plan.json", function)


BROKEN = {
    "missing run": (in_rows(lambda rows: rows.pop()), "missing run"),
    "duplicate run": (in_rows(lambda rows: rows.append(rows[0])), "duplicate run"),
    "unplanned run": (in_rows(lambda rows: rows[0].update(scenario_seed=34001)), "unplanned run"),
    "failed run": (in_row("A0t", problems=["worker failed (1)"]), "failed run"),
    "shorter plan": (in_plan(lambda p: p["runs"].pop()), "not its full matrix"),
    "net": (in_provenance("A0t", lambda p: p["file_hashes"].update(net="0" * 64)), "net SHA-256"),
    "checkpoint": (in_provenance("L*", lambda p: p["file_hashes"].update(checkpoint="0" * 64)), "checkpoint SHA-256"),
    "interface": (in_provenance("L*", lambda p: p["config_hashes"].update(interface="0" * 64)), "interface hash"),
    "training seed of the run": (in_provenance("L*", lambda p: p["extra"]["run"].update(train_seed=202)),
                                 "train_seed in the provenance"),
    "training seed of the checkpoint": (in_plan(lambda p: p["checkpoints"][0].update(stored_train_seed=202)),
                                        "stored training seed"),
    "one checkpoint twice": (in_plan(lambda p: p["checkpoints"].append(dict(p["checkpoints"][0], train_seed=202))),
                             "used for several training seeds"),
    "ledger code": (in_provenance("A0t", lambda p: p.update(trip_ledger_sha256="0")), "trip ledger SHA-256"),
    "manifest": (in_both("A0-leg", "manifest_sha256", "other"), "scenario 34000: manifest_sha256 differs"),
    "manifest of the row only": (in_row("A0t", manifest_sha256="other"), "manifest_sha256 is 'other'"),
    "deadlines": (in_both("A0-leg", "controlled_deadlines_sha256", "other"), "controlled_deadlines_sha256 differs"),
    "background": (in_both("A4*-F1F2", "background_routes_sha256", "other"), "background_routes_sha256 differs"),
    "initial routes": (in_both("A4*-F1F2", "controlled_init_routes_sha256", "other"),
                       "controlled_init_routes_sha256 differs among the matched arms"),
    "bundle": (in_provenance("A4*-F1F2", lambda p: p["extra"]["run"].update(finalist="F1F2F3")),
               "finalist in the provenance"),
    "load": (in_provenance("A0t", lambda p: p["extra"]["run"].update(controlled=450)), "controlled in the provenance"),
    "nan": (in_row("A0t", mean_cost=float("nan")), "mean_cost is not finite"),
    "none": (in_row("A0t", bg_delay=None), "bg_delay is not finite"),
    "changed cost": (in_row("A0t", mean_cost=1.0), "mean_cost is 1.0"),
    "no provenance": (lambda d: (d / "sub_main/A0t_s34000_r0_p0_h0/provenance.json").unlink(), "unreadable provenance"),
    "inconsistent plan": (in_plan(lambda p: p.update(replicates={})), "is inconsistent"),
    "spent seed": (in_plan(lambda p: p.update(seeds=[40000])), "spent"),
    "reserved seed": (in_plan(lambda p: p.update(seeds=[50000])), "reserved"),
    "negative seed": (in_plan(lambda p: p.update(seeds=[-34000])), "negative"),
    # C4
    "stratum": (in_row("A0t", stratum="M"), "expected ('MULTI', 'scenario:34000')"),
    "destination": (in_row("A0t", destination="scenario:1"), "expected ('MULTI', 'scenario:34000')"),
    "the same wrong cluster in all rows": (
        in_rows(lambda rows: [row.update(destination="scenario:1") for row in rows]), "expected ('MULTI',"),
    # H3
    "another net": (in_plan(lambda p: p["net"].update(path=ORIGINAL_NET, sha256=sha256_file(REPO / ORIGINAL_NET))),
                    "must be Fixed NYC"),
    "replaced net file": (in_plan(lambda p: p["net"].update(path=ORIGINAL_NET)), "is not the net of the evaluation"),
    "net of the row": (in_row("A0t", net_sha256="0" * 64), "net SHA-256 of the row"),
    "row without a net": (in_rows(lambda rows: rows[0].pop("net_sha256")), "net SHA-256 of the row is None"),
    # H4
    "interface of the row": (in_row("A4-G2", interface_hash="0" * 64), "interface hash of the row"),
    "interface of the learned row": (in_row("L*", interface_hash="0" * 64), "interface hash of the row"),
    "ledger code of the row": (in_row("A0t", trip_ledger_sha256="0"), "trip ledger SHA-256 of the row"),
    "rules of the row": (in_rows(lambda rows: rows[1]["rules"].update(min_dwell_s=1.0)), "rules of the row"),
    "F1F2 with the gain of F3": (in_both_rules("A4*-F1F2", switch_gain_s=15.0), "switch_gain_s=15.0, expected 0.0"),
    "F1F2 without F2": (in_both_rules("A4*-F1F2", first_meaningful_branch=False),
                        "first_meaningful_branch=False, expected True"),
    "F1F2F3 without F3": (in_both_rules("A4*-F1F2F3", switch_gain_s=0.0), "switch_gain_s=0.0, expected 15.0"),
    # All rules count, not only whether F2 and F3 are on.
    **{"{} with {}={}".format(arm, field, value): (
        in_both_rules(arm, **{field: value}), "{}={!r}, expected".format(field, value))
        for arm, field, value in (
            ("A4*-F1F2F3", "switch_gain_s", 7.0), ("A4*-F1F2F3", "epoch_edges", 5),
            ("A4*-F1F2F3", "min_dwell_s", 0.0),
            ("A4*-F1F2F3", "lane_support", False), ("A4*-F1F2F3", "stall_wait_s", None),
            ("A4*-F1F2", "epoch_edges", 1), ("A4-G2", "min_dwell_s", 20.0), ("A0t", "lane_support", True),
            ("A0-leg", "retry_on_edge_s", 1.0), ("L*", "epoch_edges", 1), ("A4-G2", "unknown_rule", 1))},
    "a missing rule": (lambda d: (
        in_rows(lambda rows: next(r for r in rows if r["arm"] == "A4-G2")["rules"].pop("stall_retry_s"))(d),
        in_provenance("A4-G2", lambda p: p["extra"]["rules"].pop("stall_retry_s"))(d)), "stall_retry_s='missing'"),
    "rules of the provenance only": (
        in_provenance("A4*-F1F2F3", lambda p: p["extra"]["rules"].update(epoch_edges=5)),
        "in the provenance are wrong"),
    "another bundle of L*": (lambda d: (
        in_plan(lambda p: next(r for r in p["runs"] if r["arm"] == "L*").update(finalist="F1F2F3"))(d),
        in_provenance("L*", lambda p: p["extra"]["run"].update(finalist="F1F2F3"))(d)), "bundle of the plan"),
    "rho": (in_calibration("A4-G2", rho=9999.0), "calibration A4-G2 rho is 9999.0"),
    "insertion share": (in_calibration("A0t", insertion_delay_share=0.0), "calibration A0t insertion_delay_share"),
    "clean share of the summary": (in_calibration("A0t", clean_arrival_pct=99.9),
                                   "calibration A0t clean_arrival_pct"),
    "counts of the summary": (in_calibration("A0t", counts={}), "calibration A0t counts"),
    "no calibration": (lambda d: edit(d / "results.json", lambda p: p["report"].pop("calibration")),
                       "calibration: has"),
    "clean arrivals of the row": (in_row("A0t", clean_arrivals=2.0), "clean_arrivals is 2.0"),
    "unfinished of row and result": (lambda d: (
        in_row("A0t", unfinished=0.9)(d),
        edit(d / "sub_main/A0t_s34000_r0_p0_h0/result.json", lambda p: p.update(unfinished=0.9))),
        "unfinished is 0.9"),
    "trip ledger of another run": (lambda d: edit(
        d / "sub_main/A0t_s34000_r0_p0_h0/trip_ledger.json", lambda p: p["summary"].update(manifest_sha256="0")),
        "by the trip ledgers"),
    "no trip ledger": (lambda d: (d / "sub_main/A0t_s34000_r0_p0_h0/trip_ledger.json").unlink(),
                       "unusable trip ledger"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_t3_2_the_validator_rejects(name, evaluated, tmp_path):
    change, message = BROKEN[name]
    copied = tmp_path / "copy"
    shutil.copytree(evaluated, copied)
    pb.load_evaluation(copied)  # Good before the change.
    change(copied)
    with pytest.raises(pb.ValidationError) as error:
        pb.load_evaluation(copied)
    assert any(message in problem for problem in error.value.problems), error.value.problems


def test_t3_2_the_command_line_compares_nothing_if_invalid(evaluated, root, capsys):
    shutil.copytree(evaluated, root / "small")
    # Valid, but one training seed and one scenario give no verdict, so the exit code is 1.
    assert pb.main([str(root / "small"), "--draws", "1000"]) == 1
    report = json.loads((root / "small/gate_report.json").read_text())
    assert set(report["calibration"]) == set(ARMS) and "insertion_delay_share" in report["calibration"]["A0t"]
    assert report["valid"] and [c["reference"] for c in report["comparisons"]] == list(ARMS[1:])
    assert all(c["category"] is None and c["not_inferential"] for c in report["comparisons"])
    with pytest.raises(SystemExit, match="must be inside"):
        pb.main([str(evaluated)])
    in_row("A0t", mean_cost=1.0)(root / "small")
    before = contents(root)
    assert pb.main([str(root / "small"), "--output", str(root / "new.json")]) == 1
    assert "nothing is compared and no report is written" in capsys.readouterr().out
    assert contents(root) == before, "H2: an invalid evaluation writes nothing"


def contents(path):
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_h2_a_report_is_a_new_file_inside(evaluated, root, tmp_path):
    shutil.copytree(evaluated, root / "small")
    (root / "archive_manifest.json").write_text("precious")
    (tmp_path / "outside").mkdir()
    (root / "link").symlink_to(tmp_path / "outside")
    (root / "inner").symlink_to(root / "small")
    (root / "dangling.json").symlink_to(root / "target.json")
    run_dir = root / "small/sub_main/A0t_s34000_r0_p0_h0"
    before = contents(tmp_path)
    for output, reason in (
            (root / "archive_manifest.json", "exists already"), (run_dir / "provenance.json", "exists already"),
            (run_dir / "result.json", "exists already"), (root / "small/plan.json", "exists already"),
            (root / "small/results.csv", "exists already"), (root / "small", "exists already"),
            (tmp_path / "outside/new.json", "must be inside"), (root / "link/new.json", "must be inside"),
            (root / "../new.json", "must be inside"), (root / "inner/new.json", "symlink"),
            (root / "dangling.json", "symlink"), (root / "nowhere/new.json", "not a directory")):
        with pytest.raises(SystemExit, match="REFUSED.*" + reason):
            pb.main([str(root / "small"), "--draws", "1000", "--output", str(output)])
    assert contents(tmp_path) == before
    pb.main([str(root / "small"), "--draws", "1000", "--output", str(root / "report.json")])
    written = (root / "report.json").read_bytes()
    with pytest.raises(SystemExit, match="exists already"):
        pb.main([str(root / "small"), "--draws", "1000", "--output", str(root / "report.json")])
    assert contents(tmp_path) == dict(before, **{"runs_part_b/report.json": written})


def test_h2_a_file_that_appears_meanwhile_is_not_replaced(evaluated, root, monkeypatch):
    shutil.copytree(evaluated, root / "small")

    def slow_report(*args):
        (root / "new.json").write_text("someone else's")
        return {"valid": True}

    monkeypatch.setattr(pb, "gate_report", slow_report)
    with pytest.raises(SystemExit, match="REFUSED"):
        pb.main([str(root / "small"), "--output", str(root / "new.json")])
    assert (root / "new.json").read_text() == "someone else's"


def test_c4_pattern_2_clusters_are_those_of_the_classifier(root):
    pytest.importorskip("libsumo")
    assert pe.main(command(root / "p2", "--pattern", "2", arms=("A0t",), seeds=(30200, 30201))) == 0
    evaluation = pb.load_evaluation(root / "p2")
    assert {row["stratum"] for row in evaluation.rows} <= set(sp.STRATA)
    good = (root / "p2/results.json").read_text()
    for values in ({"stratum": "L_1f"}, {"destination": "somewhere"}):
        (root / "p2/results.json").write_text(good)
        in_row("A0t", **values)(root / "p2")
        with pytest.raises(pb.ValidationError, match="stratum and destination of scenario 30200"):
            pb.load_evaluation(root / "p2")


# ==========================================================================
# T3-3: output paths and other refusals
# ==========================================================================
def test_t3_3_paths_outside_are_refused_before_anything_is_created(root, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    (root / "dangling").symlink_to(outside / "not_yet")
    (root / "used").mkdir()
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    before = tree(tmp_path)
    for path, reason in (
            (outside / "new", "inside"), (root, "inside"), (root / "../escape", "inside"),
            (tmp_path / "runs_part_b_other/new", "inside"), (root / "link/new", "inside"), (root / "link", "inside"),
            (root / "dangling", "inside"), (root / "used", "exists"), (REPO / "runs_deliverable_new_NYC/new", "inside")):
        for options in ((), ("--dry-run",)):
            with pytest.raises(SystemExit, match="REFUSED.*" + reason):
                pe.main(command(path, *options, arms=("A0t",)))
    monkeypatch.setenv("TMPDIR", str(outside))
    with pytest.raises(SystemExit, match="TMPDIR must be inside"):
        pe.main(command(root / "new", arms=("A0t",)))
    monkeypatch.delenv("TMPDIR")
    assert tree(tmp_path) == before

    monkeypatch.setattr(pe, "PART_B_ROOT", root / "link")
    with pytest.raises(SystemExit, match="is a symlink"):
        pe.main(command(root / "link/new", arms=("A0t",)))
    assert tree(tmp_path) == before


def test_a_dry_run_shows_the_plan_and_creates_nothing(root, capsys):
    shutil.rmtree(root)
    assert pe.main(command(root / "new", "--dry-run", seeds=("34000-34002",))) == 0
    shown = capsys.readouterr().out
    assert "18 runs, 6 arms, 3 scenarios" in shown and "seeds: 34000 34001 34002" in shown
    assert "sub_A4star-F1F2/  3 run directories" in shown and "sub_main/  12 run directories" in shown
    assert not root.exists()


def test_the_plan_is_on_disk_before_the_first_run_and_workers_get_a_safe_environment(root, monkeypatch):
    seen = []

    def fake_run_many(runs, output_dir, workers, timeout, progress):
        plan = json.loads((root / "new/plan.json").read_text())
        assert len(plan["runs"]) == 2 and plan["arms"] == ["A4*-F1F2", "A4*-F1F2F3"]
        assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["PART_B_OUTPUT_ROOT"] == os.path.realpath(root)
        assert os.environ["TMPDIR"] == str(root / "tmp") and (root / "tmp").is_dir()
        seen.append((Path(output_dir).name, {run.finalist for run in runs}))
        return [dict(run.identity(), problems=["made up"]) for run in runs]

    monkeypatch.setattr(eval_suite, "run_many", fake_run_many)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert pe.main(command(root / "new", arms=("A4*-F1F2", "A4*-F1F2F3"))) == 1, "failed runs"
    assert seen == [("sub_A4star-F1F2", {"F1F2"}), ("sub_A4star-F1F2F3", {"F1F2F3"})]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and "TMPDIR" not in os.environ
    with pytest.raises(SystemExit, match="exists"):
        pe.main(command(root / "new", arms=("A0t",)))


@pytest.mark.parametrize("options, arms, reason", [
    ((), ("A4*",), "needs a bundle"), ((), ("A0t", "A0t"), "Duplicate arms"), ((), ("A99",), "Unknown arm"),
    (("--finalist-checkpoints", CHECKPOINT), ("A0t",), "need each other"),
    (("--train-seeds", "202"), ("L*",), "was trained with seed 201"),
    (("--finalist-checkpoints", CHECKPOINT, CHECKPOINT, "--train-seeds", "201", "202"), ("L*",), "trained with seed"),
    (("--net", "nowhere.net.xml"), ("A0t",), "does not exist"), (("--workers", "0"), ("A0t",), "between 1 and 12"),
    (("--workers", "13"), ("A0t",), "between 1 and 12"), (("--workers", "99"), ("A0t",), "between 1 and 12"),
    (("--policy-seeds", "0"), ("A0t",), "at least 1"), (("--net", ORIGINAL_NET), ("A0t",), "must be Fixed NYC"),
    (("--seeds", "-34000"), ("A0t",), "Negative"),
    (("--seeds", "34000", "34000-34001"), ("A0t",), "Duplicate scenario seeds"),
])
def test_wrong_options_are_refused(root, options, arms, reason):
    with pytest.raises(SystemExit, match=reason):
        pe.main(command(root / "new", *options, arms=arms))
    assert not list(root.iterdir())


def campaign_for(root, *options, arms=("A0t",), **settings):
    argv = command(root / "new", *options, arms=arms)
    return pe.build_campaign(pe.build_parser().parse_args(argv), **settings)


def test_h1_execute_checks_the_directory_itself(root, tmp_path, monkeypatch):
    """Without main(), which checks it too."""
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    campaign, outside = campaign_for(root), tmp_path / "outside"
    outside.mkdir()
    (root / "real").mkdir()
    (root / "link").symlink_to(outside)
    (root / "inner").symlink_to(root / "real")
    before = tree(tmp_path)
    for path in (outside / "new", root / "link/new", root / "inner/new", root / "../new", root, root / "real"):
        with pytest.raises(pe.PreflightError):
            pe.execute(campaign, path, 1)
    assert tree(tmp_path) == before


@pytest.mark.parametrize("swap_at", ("mkdir", "between the runs", "after the runs"))
def test_h1_a_directory_that_becomes_a_symlink_is_noticed(root, tmp_path, monkeypatch, swap_at):
    outside, moved = tmp_path / "outside", tmp_path / "moved"
    outside.mkdir()
    campaign = campaign_for(root, arms=("A4*-F1F2", "A4*-F1F2F3"))

    def swap():
        (root / "new").rename(moved)
        (root / "new").symlink_to(outside)

    calls = []

    def fake_run_many(runs, *args):
        calls.append(runs)
        if len(calls) == (1 if swap_at == "between the runs" else 2):
            swap()
        return [dict(run.identity(), problems=["made up"]) for run in runs]

    monkeypatch.setattr(eval_suite, "run_many", fake_run_many)
    if swap_at == "mkdir":  # Right after the directory was made, before plan.json.
        real_mkdir = Path.mkdir
        monkeypatch.setattr(Path, "mkdir", lambda self, *a, **k: (
            real_mkdir(self, *a, **k), swap() if self == root / "new" else None)[0])
    with pytest.raises(pe.PreflightError):
        pe.execute(campaign, root / "new", 1)
    assert not list(outside.iterdir())
    assert len(calls) == {"mkdir": 0, "between the runs": 1, "after the runs": 2}[swap_at]


@pytest.fixture
def contained(root, monkeypatch):
    monkeypatch.setenv("PART_B_OUTPUT_ROOT", os.path.realpath(root))
    return root


def test_h1_run_directories_stay_inside(contained, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (contained / "link").symlink_to(outside)
    (contained / "real").mkdir()
    (contained / "inner").symlink_to(contained / "real")
    before = tree(tmp_path)
    for base in (outside, contained / "link", contained / "link/new", contained / "inner", contained / "../outside",
                 tmp_path / "runs_part_b_other"):
        with pytest.raises(OutputContainmentError):
            create_isolated_run_dir(base, "run")
        with pytest.raises(OutputContainmentError):
            eval_suite.run_many([run(30200)], base)
    assert tree(tmp_path) == before, "nothing is made before the refusal"
    assert create_isolated_run_dir(contained / "real/new", "run").is_dir()

    # The root itself became a symlink after the variable was set.
    contained.rename(tmp_path / "moved")
    contained.symlink_to(outside)
    with pytest.raises(OutputContainmentError, match="must be a real absolute path"):
        create_isolated_run_dir(contained / "again", "run")
    assert not list(outside.iterdir())
    for value in ("", "runs_part_b"):
        monkeypatch.setenv("PART_B_OUTPUT_ROOT", value)
        with pytest.raises(OutputContainmentError, match="must be a real absolute path"):
            create_isolated_run_dir(tmp_path / "again", "run")
    monkeypatch.delenv("PART_B_OUTPUT_ROOT")
    assert create_isolated_run_dir(contained / "again", "run").is_dir(), "without the variable nothing changes"


def test_h1_a_swap_while_the_directory_is_made_is_noticed(contained, tmp_path, monkeypatch):
    outside, real_mkdir = tmp_path / "outside", Path.mkdir
    outside.mkdir()

    def mkdir(self, *args, **kwargs):
        real_mkdir(self, *args, **kwargs)
        if self == contained / "sub":  # Between the directory of the campaign and that of the run.
            self.rename(tmp_path / "moved")
            self.symlink_to(outside)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(OutputContainmentError):
        create_isolated_run_dir(contained / "sub", "run")
    assert not list(outside.iterdir())


def test_h1_the_log_and_the_worker_check_the_directory_again(contained, tmp_path, monkeypatch):
    from core import provenance
    outside, spec = tmp_path / "outside", run(30200)
    outside.mkdir()
    real_create = provenance.create_isolated_run_dir

    def create_and_swap(base, run_id):
        made = real_create(base, run_id)
        made.rename(tmp_path / "moved")
        made.symlink_to(outside)
        return made

    monkeypatch.setattr(eval_suite.subprocess, "run", lambda *a, **k: pytest.fail("a worker was started"))
    monkeypatch.setattr(provenance, "create_isolated_run_dir", create_and_swap)
    with pytest.raises(OutputContainmentError):
        eval_suite._run_in_subprocess(spec, contained / "sub", None)

    monkeypatch.setattr(eval_suite, "pin_demand_net", lambda runs: pytest.fail("the run was started"))
    run_dir = contained / "sub" / spec.run_id
    assert run_dir.is_symlink()
    (contained / "file").mkdir()
    (contained / "file/provenance.json").symlink_to(outside / "provenance.json")
    for directory in (run_dir, outside, contained / "file"):
        with pytest.raises(OutputContainmentError):
            eval_suite.execute_run(spec, directory)

    # The directory is swapped during the simulation, before result.json.
    def finished(*args):
        (contained / "done").rename(tmp_path / "moved_too")
        (contained / "done").symlink_to(outside)
        return {}

    (contained / "done").mkdir()
    monkeypatch.setattr(eval_suite, "execute_run", finished)
    with pytest.raises(OutputContainmentError):
        eval_suite.main(["--worker", json.dumps(spec.to_dict()), str(contained / "done")])
    assert not list(outside.iterdir())


@pytest.mark.parametrize("name", ("routes.rou.alt.xml", "trips.trips.xml", "routes.rou.xml"))
@pytest.mark.parametrize("appears", ("before the worker", "before the demand"))
def test_h1_no_demand_file_is_written_through_a_link(contained, tmp_path, monkeypatch, name, appears):
    """randomTrips and duarouter write these files themselves, so the check must come before them."""
    from core import provenance, target_vehicles_generation_protocols as protocols
    victim, run_dir = tmp_path / "outside" / name, contained / "run"
    victim.parent.mkdir()
    victim.write_text("precious")
    run_dir.mkdir()

    def link():
        (run_dir / name).symlink_to(victim)

    monkeypatch.setattr(protocols.target_vehicles_generator, "generate_vehicles",
                        lambda *a, **k: pytest.fail("the demand was generated"))
    if appears == "before the worker":
        link()
        monkeypatch.setattr(eval_suite, "pin_demand_net", lambda runs: pytest.fail("the run was started"))
    else:  # Only the second check, right before the demand, can see it.
        real = provenance.trip_ledger_sha256
        monkeypatch.setattr(provenance, "resolve_traci_backend", lambda *a, **k: None)
        monkeypatch.setattr(provenance, "trip_ledger_sha256", lambda: (link(), real())[1])
    with pytest.raises(OutputContainmentError, match=name):
        eval_suite.execute_run(run(30200), run_dir)
    assert victim.read_text() == "precious" and tree(run_dir) == [name]


def test_h1_a_real_worker_process_gets_the_root(root, tmp_path, monkeypatch):
    """Everything is real. The link appears when the worker starts, so only the worker can notice."""
    pytest.importorskip("libsumo")
    outside, real_run = tmp_path / "outside", eval_suite.subprocess.run
    outside.mkdir()

    def swap_and_run(command, **options):
        if "--worker" in command:
            run_dir = Path(command[command.index("--worker") + 2])
            assert options["env"]["PART_B_OUTPUT_ROOT"] == os.path.realpath(root)
            run_dir.rename(tmp_path / "moved")
            run_dir.symlink_to(outside)
        return real_run(command, **options)

    monkeypatch.setattr(eval_suite.subprocess, "run", swap_and_run)
    log = tmp_path / "moved/worker.log"
    with pytest.raises((OSError, pe.PreflightError)):  # The parent cannot find the log.
        pe.execute(campaign_for(root), root / "new", 1)
    assert "OutputContainmentError" in log.read_text() and not list(outside.iterdir())
    assert "PART_B_OUTPUT_ROOT" not in os.environ


def test_h1_files_are_never_written_through_a_link(root, tmp_path):
    (tmp_path / "victim").write_text("precious")
    (root / "file").symlink_to(tmp_path / "victim")
    (root / "kept").write_text("old")
    for new in (True, False):
        with pytest.raises(pe.PreflightError):
            pe.write_text(root / "file", "x", new)
    with pytest.raises(FileExistsError):
        pe.write_text(root / "kept", "x")
    assert ((tmp_path / "victim").read_text(), (root / "kept").read_text()) == ("precious", "old")


def test_h3_only_fixed_nyc_is_simulated(root, monkeypatch):
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    assert sha256_file(REPO / FIXED_NET) == pe.FIXED_NYC_NET_SHA256
    with pytest.raises(pe.PreflightError, match="must be Fixed NYC"):
        campaign_for(root, "--net", ORIGINAL_NET)
    original = campaign_for(root, "--net", ORIGINAL_NET, allow_other_net=True)
    with pytest.raises(pe.PreflightError, match="must be Fixed NYC"):
        pe.execute(original, root / "new", 1)
    disguised = pe.Campaign(dict(original.plan, net=campaign_for(root).plan["net"]), original.runs)
    with pytest.raises(pe.PreflightError, match="do not use the net of the plan"):
        pe.execute(disguised, root / "new", 1)
    assert not list(root.iterdir())
    assert "allow" not in pe.build_parser().format_help() + pb.build_parser().format_help().replace("allowed", "")


def test_h3_a_run_on_another_net_is_a_problem(root, monkeypatch):
    def fake_run_many(runs, output_dir, *args):
        for spec in runs:
            (output_dir / spec.run_id).mkdir(parents=True)
            (output_dir / spec.run_id / "provenance.json").write_text(json.dumps({"file_hashes": {"net": "other"}}))
        return [dict(spec.identity(), problems=[]) for spec in runs]

    monkeypatch.setattr(eval_suite, "run_many", fake_run_many)
    rows, report = pe.execute(campaign_for(root), root / "new", 1)
    assert rows[0]["net_sha256"] == "other" and "another net" in report["problems"][0]


@pytest.mark.parametrize("workers", (-1, 0, 13, 99))
def test_the_number_of_workers_is_limited(root, workers, monkeypatch):
    monkeypatch.setattr(eval_suite, "run_many", lambda *a, **k: pytest.fail("a simulation was started"))
    with pytest.raises(pe.PreflightError, match="between 1 and 12"):
        campaign_for(root, "--workers", workers)
    with pytest.raises(pe.PreflightError, match="between 1 and 12"):
        pe.execute(campaign_for(root), root / "new", workers)
    assert not list(root.iterdir())
    assert campaign_for(root, "--workers", 12).plan["workers"] == 12


def test_the_outputs_are_ignored_by_git():
    assert "runs_part_b/" in (REPO / ".gitignore").read_text().splitlines()


def test_the_net_has_no_default(root):
    argv = command(root / "new", arms=("A0t",))
    index = argv.index("--net")
    with pytest.raises(SystemExit):
        pe.build_parser().parse_args(argv[:index] + argv[index + 2:])


def test_pattern_2_keeps_the_sumo_repeats_of_eval_suite(root):
    def replicates(*options):
        argv = command(root / "new", "--pattern", "2", *options, arms=("A0t",), seeds=(30200, 30207))
        return pe.build_campaign(pe.build_parser().parse_args(argv)).plan["replicates"]

    assert replicates() == {"30200": 1, "30207": 3}  # Strata M and L_2f.
    assert replicates("--sumo-seeds", "1") == {"30200": 1, "30207": 1}


# ==========================================================================
# T3-4: error rates
# ==========================================================================
SCENARIOS, SIMULATIONS, DRAWS = 40, 400, 400
# Standard deviations: seed of candidate and reference, paired scenario effect, seed x scenario, rest.
EFFECTS = {
    "seeds dominate": (20, 20, 5, 0, 5), "scenarios dominate": (2, 2, 60, 0, 5),
    "unequal variances": (40, 4, 10, 0, 5), "crossed effects": (5, 5, 30, 20, 10),
    "equal shares": (17.7, 17.7, 50, 0, 5)}


def records(table):
    return [PairedDifference(float(value), "MULTI", "scenario:{}".format(j), j, k)
            for k, row in enumerate(np.atleast_2d(table)) for j, value in enumerate(row)]


def simulate(design, seeds, effects, rng, shift=0.0, scale=1.0):
    """Values [training seed, scenario] of both arms, whose expected difference is ``shift``."""
    seed_c, seed_r, paired, crossed, rest = (scale * e for e in effects)
    level = rng.normal(500, 100, SCENARIOS)  # Shared, so it must cancel.
    candidate = (level + shift + rng.normal(0, paired, SCENARIOS) + rng.normal(0, seed_c, (seeds, 1))
                 + rng.normal(0, 1, (seeds, SCENARIOS)) * np.hypot(crossed, rest))
    if design == pb.VS_FIXED:
        return candidate, level[None, :]
    return candidate, level + rng.normal(0, seed_r, (seeds, 1)) + rng.normal(0, rest, (seeds, SCENARIOS))


def joint(design, candidate, reference, seed=0):
    return pb.estimate_metric(design, records(candidate), records(reference), {"MULTI": 1.0}, DRAWS, seed)


@pytest.mark.parametrize("design", pb.DESIGNS)
@pytest.mark.parametrize("seeds", (3, 5))
def test_t3_4_better_is_rarely_wrong_without_a_difference(design, seeds):
    """Nominal is 2.5%. The largest true rate is about 4%, for equal shares with 5 seeds."""
    rng = np.random.default_rng(seeds)
    bootstrap_only = {}
    for name, effects in EFFECTS.items():
        found = [joint(design, *simulate(design, seeds, effects, rng), seed=i) for i in range(SIMULATIONS // 2)]
        # Under the null the problem is symmetric, so both tails count: twice the evidence.
        rate = sum((e.upper < 0) + (e.lower > 0) for e in found) / SIMULATIONS
        bootstrap_only[name] = sum(
            (e.bootstrap.upper < 0) + (e.bootstrap.lower > 0) for e in found) / SIMULATIONS
        assert rate <= (0.065 if name == "equal shares" else 0.05), (name, rate)
        assert rate <= bootstrap_only[name]
    if seeds == 3:
        assert bootstrap_only["seeds dominate"] > 0.06, "the bootstrap alone is not enough"


@pytest.mark.parametrize("design", pb.DESIGNS)
def test_t3_4_a_real_difference_is_found(design):
    rng = np.random.default_rng(1)
    found = [joint(design, *simulate(design, 5, EFFECTS["crossed effects"], rng, shift=-40), seed=i)
             for i in range(60)]
    assert np.mean([e.upper < 0 for e in found]) > 0.9
    assert np.mean([e.estimate for e in found]) == pytest.approx(-40, abs=3)


@pytest.mark.parametrize("design", pb.DESIGNS)
def test_t3_4_guardrails_at_their_margin_rarely_pass(design):
    """The true value of one guardrail is exactly its margin; the others are safe. Nominal is 5%."""
    rng = np.random.default_rng(2)
    rules = pb.guardrail_rules(1800)
    assert rules["teleports"] == (1.0, 4.0) and rules["stalled_veh_s"] == (1.05, 0.0)
    safe = {name: joint(design, np.full((5, SCENARIOS), -1.0) + rng.normal(0, 1e-3, (5, SCENARIOS)),
                        np.zeros((1 if design == pb.VS_FIXED else 5, SCENARIOS))) for name in pb.GUARDRAILS}
    limits = {name: limit for name, (_, limit) in rules.items()}
    for metric, effects in (("stalled_veh_s", (12, 12, 40, 0, 5)), ("teleports", (0.5, 0.5, 2, 1, 0.5))):
        passed, count = 0, 200
        for i in range(count):
            factor, limit = rules[metric]
            candidate, reference = simulate(design, 5, effects, rng, shift=limit)
            if metric == "stalled_veh_s":  # C = 1.05 R plus noise: the factor applies to the reference.
                candidate = candidate + 0.05 * (reference if design != pb.INDEPENDENT else reference.mean(axis=0))
            verdicts = pb.judge_guardrails(
                dict(safe, **{metric: joint(design, candidate, factor * reference, seed=i)}), limits)
            assert all(v["status"] == PASSED for name, v in verdicts.items() if name != metric)
            passed += verdicts[metric]["status"] == PASSED
        assert passed / count <= 0.10, (metric, passed / count)  # Nominal 5% plus 3 standard errors.


@pytest.mark.parametrize("design", pb.DESIGNS)
def test_t3_4_a_rare_catastrophic_seed_is_the_known_limit(design):
    """10% of the training runs fail by +200 s, and the mean difference is exactly zero.

    If a failed seed is among the 5, the rule must not say BETTER. If there is none, which has
    probability 0.9^5 = 59%, no method can know, and the rule is wrong. The report says so.
    """
    rng, rate, catastrophe = np.random.default_rng(4), 0.1, 200.0
    wrong, unseen, count = 0, 0, 200
    for i in range(count):
        failed = rng.random(5) < rate
        effect = np.where(failed, catastrophe, -catastrophe * rate / (1 - rate))
        candidate, reference = simulate(design, 5, (1, 1, 5, 0, 5), rng)
        estimate = joint(design, candidate + effect[:, None], reference, seed=i)
        better = estimate.upper < 0
        if failed.any():
            assert not better, "a visible catastrophe must block the claim"
        unseen += not failed.any()
        wrong += better
    assert wrong == unseen and wrong / count == pytest.approx(0.9 ** 5, abs=0.11)
    assert "(1-p)^K" in pb.INFERENCE_NOTE

    # A guardrail whose bootstrap passes in spite of one bad seed is stopped by the seed interval.
    candidate = np.full((5, SCENARIOS), -1.0) + rng.normal(0, 0.05, (5, SCENARIOS))
    candidate[0] += 2.9
    reference = np.zeros((1 if design == pb.VS_FIXED else 5, SCENARIOS))
    safe = joint(design, candidate * 0 - 1 + rng.normal(0, 1e-3, candidate.shape), reference)
    limits = {name: limit for name, (_, limit) in pb.guardrail_rules(450).items()}
    verdict = pb.judge_guardrails(dict(dict.fromkeys(pb.GUARDRAILS, safe),
                                       teleports=joint(design, candidate, reference)), limits)["teleports"]
    assert verdict["bootstrap_passed"] and not verdict["seed_t_passed"] and verdict["status"] == NOT_ESTABLISHED


def test_the_three_designs_agree_with_their_formulas():
    rng = np.random.default_rng(5)
    a, b = rng.normal(100, 10, (4, 25)), rng.normal(100, 10, (4, 25))
    paired, independent = joint(pb.PAIRED, a, b), joint(pb.INDEPENDENT, a, b)
    assert paired.estimate == pytest.approx((a - b).mean()) and independent.estimate == pytest.approx((a - b).mean())
    from scipy import stats
    expected = stats.ttest_rel(a.mean(1), b.mean(1))
    assert paired.seed.p_value == pytest.approx(expected.pvalue)
    assert paired.seed[:2] == pytest.approx(tuple(expected.confidence_interval()))
    expected = stats.ttest_ind(a.mean(1), b[:3].mean(1), equal_var=False)
    welch = joint(pb.INDEPENDENT, a, b[:3]).seed
    assert welch.p_value == pytest.approx(expected.pvalue)
    assert welch[:2] == pytest.approx(tuple(expected.confidence_interval()))
    # The scenario level is shared by the draws of both arms, so it cancels.
    level = rng.normal(0, 1000, 25)
    shifted = joint(pb.INDEPENDENT, a + level, b + level)
    assert shifted.upper - shifted.lower == pytest.approx(independent.upper - independent.lower, rel=0.05)
    with pytest.raises(ValueError, match="same training seeds"):
        joint(pb.PAIRED, a, b[:3])
    with pytest.raises(ValueError, match="several training seeds"):
        joint(pb.VS_FIXED, a, b)


# ==========================================================================
# The gate report on made-up results
# ==========================================================================
def result_rows(arm, train_seeds, cost, scenarios, pattern=3, stalled=1000.0):
    rows = []
    for train_seed, scenario in itertools.product(train_seeds or (0,), range(scenarios)):
        noise = 3.0 * np.sin(17.0 * scenario + train_seed)
        value = cost + 5.0 * scenario + noise
        stratum = "MULTI" if pattern == 3 else ("M", "L_2f", "L_1f")[scenario % 3]
        rows.append({
            "arm": arm, "run_id": "{}-{}-{}".format(arm, train_seed, scenario), "scenario_seed": 33000 + scenario,
            "sumo_replicate": 0, "policy_seed": 0, "train_seed": train_seed, "stratum": stratum,
            "destination": "scenario:{}".format(33000 + scenario) if pattern == 3 else "d{}".format(scenario % 12),
            "run": {"checkpoint": "x.pt" if train_seeds else None}, "problems": [],
            "mean_cost": value, "mean_cost_ts1": value, "mean_cost_ts2": value, "p90": 2 * value, "bg_delay": 50.0,
            "stalled_veh_s": stalled + noise, "teleports": 1.0, "unfinished": 0.0})
    return rows


@pytest.mark.parametrize("pattern", (2, 3))
@pytest.mark.parametrize("design, seeds", [
    (pb.VS_FIXED, None), (pb.PAIRED, (1, 2, 3)), (pb.INDEPENDENT, (7, 8, 9, 10))])
def test_compare_covers_all_endpoints_in_every_design(design, seeds, pattern):
    candidate = result_rows("L*", (1, 2, 3), 400, 36, pattern)
    good = pb.compare(candidate, result_rows("R", seeds, 440, 36, pattern), design, pattern, 450, draws=1000)
    assert (good["category"], good["gate_passed"], good["all_guardrails_passed"]) == ("BETTER", True, True)
    assert good["primary"]["estimate"] == pytest.approx(-40, abs=3)
    assert set(good["guardrails"]) == set(sp.GUARDRAIL_MARGINS)
    assert good["guardrails"]["stalled_veh_s"]["estimate"] == pytest.approx(-50, abs=4), "C - 1.05 R"
    json.dumps(good, allow_nan=False)
    # 20% more stalled time is a failure, however good the cost is.
    bad = pb.compare(result_rows("L*", (1, 2, 3), 400, 36, pattern, stalled=1200),
                     result_rows("R", seeds, 440, 36, pattern), design, pattern, 450, draws=1000)
    assert bad["better"] and bad["guardrails"]["stalled_veh_s"]["status"] == FAILED and not bad["gate_passed"]


def test_small_or_descriptive_evaluations_give_no_verdict():
    def compared(scenarios, seeds=(1, 2, 3), **options):
        return pb.compare(result_rows("L*", seeds, 400, scenarios), result_rows("R", None, 440, scenarios),
                          pb.VS_FIXED, 3, 450, draws=1000, **options)

    assert compared(20)["category"] == "BETTER"
    for found, reason in ((compared(19), "at least 20 scenarios"), (compared(20, descriptive=True), "descriptive"),
                          (compared(20, seeds=(1,)), "two training seeds")):
        assert found["category"] is None and not found["gate_passed"] and reason in found["not_inferential"][0]
        assert {entry["status"] for entry in found["guardrails"].values()} == {None}
        assert found["primary"]["estimate"] == pytest.approx(-40, abs=3), "the numbers are still shown"
        json.dumps(found, allow_nan=False)
        with pytest.raises(ValueError):
            pb.regime_summary(found)


def test_the_report_of_a_pilot_and_of_two_policies():
    def evaluation(purpose, *arms):
        rows = [row for arm in arms for row in arm]
        plan = {"purpose": purpose, "regime": "H1", "pattern": 3, "controlled": 450, "background": 150,
                "spawn_interval": 0.5, "horizon": 4000, "time_to_teleport": 300, "backend": "libsumo",
                "trip_ledger_sha256": "x", "replicates": {}, "net": {"sha256": pe.FIXED_NYC_NET_SHA256},
                "arms": list(dict.fromkeys(row["arm"] for row in rows))}
        return pb.Evaluation(Path(purpose), plan, tuple(rows))

    pilot = pb.gate_report(evaluation(
        "pilot", result_rows("L*", (1, 2, 3), 400, 10), result_rows("A3", None, 450, 10),
        result_rows("A4-G2", None, 420, 10), result_rows("A0t", None, 300, 10)), draws=1000)
    assert pilot["best_live_replanner"] == "A4-G2", "A0t does not replan"
    assert pilot["benchmark_size"]["n"] == 40 and pilot["benchmark_size"]["training_seeds"] == 3
    assert all(c["category"] is None for c in pilot["comparisons"])
    assert "Benchmark size N = 40" in pb.format_report(pilot)

    new = evaluation("dev_screen", result_rows("L*", (1, 2, 3), 400, 30))
    for seeds, design in (((1, 2, 3), pb.PAIRED), ((4, 5, 6), pb.INDEPENDENT)):
        old = evaluation("repeat", result_rows("L*", seeds, 440, 30))
        entry, = pb.gate_report(new, reference_evaluation=old, draws=1000)["comparisons"]
        assert (entry["design"], entry["category"]) == (design, "BETTER")
    old.plan["net"]["sha256"] = "another"
    with pytest.raises(pb.ValidationError, match="different nets"):
        pb.gate_report(new, reference_evaluation=old, draws=1000)
    with pytest.raises(pe.PreflightError, match="must be Fixed NYC"):
        pb.gate_report(old, draws=1000)


def test_c4_wrong_clusters_cannot_give_a_false_positive():
    """The failure that the review reproduced: one cluster for 20 scenarios hides their noise."""
    rng = np.random.default_rng(3)
    effect = rng.normal(0, 40, 20)
    effect += -5 - effect.mean()
    candidate, reference = result_rows("L*", (1, 2, 3), 400, 20), result_rows("R", None, 400, 20)
    for row in candidate:
        for metric in (pb.PRIMARY, pb.TS1, pb.TS2):
            row[metric] = 400 + effect[row["scenario_seed"] - 33000] + 0.01 * row["train_seed"]
    for row in reference:
        row.update(mean_cost=400.0, mean_cost_ts1=400.0, mean_cost_ts2=400.0)
    honest = pb.compare(candidate, reference, pb.VS_FIXED, 3, 450, draws=1000)
    assert not honest["better"] and honest["primary"]["clusters"] == {"MULTI": 20}
    for values in ({"destination": "scenario:33000"}, {"stratum": "M"}, {"destination": None}):
        broken = [[dict(row, **values) for row in rows] for rows in (candidate, reference)]
        with pytest.raises(pb.ValidationError, match="stratum and destination of scenario"):
            pb.compare(*broken, pb.VS_FIXED, 3, 450, draws=1000)

    rows = result_rows("L*", (1, 2, 3), 400, 36, pattern=2)
    assert not pb.cluster_problems(rows, 2)
    rows[36]["destination"] = "elsewhere"  # The second training seed of the first scenario.
    with pytest.raises(pb.ValidationError, match="scenario 33000"):
        pb.compare(rows, result_rows("R", None, 440, 36, 2), pb.VS_FIXED, 2, 450, draws=1000)
    classify = lambda seed: sp.ScenarioInfo("d0", "M")
    assert len(pb.cluster_problems(rows[:3], 2, classify)) == 2
    with pytest.raises(ValueError, match="pattern 1"):
        pb.cluster_problems(rows, 1)


def test_h5_training_seeds_are_the_same_or_disjoint():
    def compared(seeds, design=None):
        candidate, reference = result_rows("L*", (1, 2, 3), 400, 20), result_rows("R", seeds, 440, 20)
        return pb.compare(candidate, reference, design or pb.choose_design(candidate, reference), 3, 450, draws=1000)

    assert compared((1, 2, 3))["design"] == pb.PAIRED and compared((4, 5, 6))["design"] == pb.INDEPENDENT
    for seeds in ((3, 4, 5), (1, 2), (1, 2, 3, 4)):
        for design in (None, pb.PAIRED, pb.INDEPENDENT):
            with pytest.raises(ValueError, match="overlap only in part"):
                compared(seeds, design)
    for seeds, design in (((1, 2, 3), pb.INDEPENDENT), ((4, 5, 6), pb.PAIRED)):
        with pytest.raises(ValueError, match="does not fit the training seeds"):
            compared(seeds, design)


# ==========================================================================
# T3-5: TEST seeds
# ==========================================================================
@pytest.fixture
def locks(tmp_path, monkeypatch):
    """Copies of the known lock files, so that no test can change the real ones."""
    old, new = tmp_path / "locks/old.json", tmp_path / "locks/part_b.json"
    old.parent.mkdir()
    shutil.copy(REAL_LOCK, old)
    monkeypatch.setattr(sp, "PART_B_TEST_LOCK", new)
    monkeypatch.setattr(sp, "KNOWN_TEST_LOCKS", (old, new))
    monkeypatch.setattr(eval_suite, "_run_in_subprocess", lambda run, *a: dict(run.identity(), problems=[]))
    real = sha256_file(REAL_LOCK)
    yield old, new
    assert sha256_file(REAL_LOCK) == real
    assert not (REPO / "configurations/TEST_BLOCK_OPENED_PART_B.json").exists()


REAL_SUBPROCESS_RUNNER = eval_suite._run_in_subprocess  # The fixture above replaces it.


def run(seed):
    return eval_suite.RunSpec("A0", seed)


@pytest.mark.parametrize("seed", (40000, 42500, 44999))
def test_t3_5_spent_seeds_are_refused_everywhere(seed, locks, root, tmp_path):
    old, new = locks
    blocks = (sp.SEED_BLOCKS["TEST"], sp.SeedBlock("x", seed, seed), sp.SeedBlock("x", 39000, 60000))
    for lock in (tmp_path / "empty.json", old, new):
        for block in blocks:
            for campaign in (None, {"campaign_id": "x", "batches": eval_suite.campaign_batches([run(seed)])}):
                with pytest.raises(sp.SeedProtocolError, match="spent"):
                    sp.record_test_opening(lock, block, {}, campaign)
    assert not new.exists() and not (tmp_path / "empty.json").exists()
    old.unlink()  # The refusal does not depend on any file.
    for refused in (
            lambda: sp.refuse_test_seeds([30200, seed], "here"),
            lambda: eval_suite.run_many([run(seed)], tmp_path / "out"),
            lambda: eval_suite.run_many([run(seed)], tmp_path / "out", test_block_opened=True),
            lambda: eval_suite.execute_run(run(seed), tmp_path / "out")):
        with pytest.raises(sp.SeedProtocolError, match="spent"):
            refused()
    with pytest.raises(SystemExit, match="spent"):
        pe.main(command(root / "new", seeds=(seed,), arms=("A0t",)))
    assert not (tmp_path / "out").exists() and not list(root.iterdir())


def test_t3_5_reserved_seeds_need_the_authorized_campaign(locks, root, tmp_path):
    old, new = locks
    for refused in (
            lambda: sp.refuse_test_seeds([50000], "here"), lambda: sp.refuse_test_seeds([59999], "here"),
            lambda: sp.validate_new_test_block(50000, 54999), lambda: sp.validate_new_test_block(49000, 50000),
            lambda: sp.record_test_opening(new, sp.SeedBlock("x", 55000, 59999), {}),
            lambda: eval_suite.run_many([run(50000)], tmp_path / "out"),
            lambda: eval_suite.run_many([run(50000)], tmp_path / "out", test_block_opened=True),
            lambda: eval_suite.execute_run(run(50000), tmp_path / "out")):
        with pytest.raises(sp.SeedProtocolError, match="(?i)reserved"):
            refused()
    with pytest.raises(SystemExit, match="reserved"):
        pe.main(command(root / "new", seeds=("49999-50001",), arms=("A0t",)))

    # An opened block alone authorizes nothing, and neither does a flag.
    for campaign in (True, {}, {"campaign_id": "x", "batches": []}, {"campaign_id": "", "batches": [{}]}):
        with pytest.raises(sp.SeedProtocolError):
            sp.validate_new_test_block(50000, 54999, campaign)
        with pytest.raises(sp.SeedProtocolError):
            sp.record_test_opening(new, sp.SeedBlock("x", 50000, 54999), {}, campaign)
    assert not new.exists()


@pytest.fixture
def campaign(locks, tmp_path):
    """An opened campaign: two arms, two scenarios, one checkpoint."""
    weights = tmp_path / "policy.pt"
    weights.write_text("weights")
    learned = eval_suite.RunSpec("L*", 50000, finalist="F1F2", checkpoint=str(weights), train_seed=301)
    runs = [replace(spec, scenario_seed=seed) for spec in (learned, run(50000)) for seed in (50000, 50001)]
    record = {"campaign_id": "confirmation", "batches": eval_suite.campaign_batches(runs)}
    block = sp.validate_new_test_block(50000, 54999, record)
    with pytest.raises(sp.SeedProtocolError, match="must be recorded in"):
        sp.record_test_opening(tmp_path / "elsewhere.json", block, {}, record)
    entry = sp.record_test_opening(locks[1], block, {}, record)
    return runs, sp.authorization_of(entry), weights


def started(runs, tmp_path, authorization=None, opened=True):
    return eval_suite.run_many(runs, tmp_path / "out", test_block_opened=opened, campaign_authorization=authorization)


def recorded(lock):
    """digest -> (closed, claimed scenarios) of the consumed batches."""
    entry, = sp.opened_test_blocks(lock)
    return {b["digest"]: (b["closed_at"] is not None, [r["scenario_seed"] for r in b["runs"] if r["claimed_at"]])
            for b in entry["consumed_batches"]}


def test_c1_only_the_recorded_campaign_may_use_reserved_seeds(campaign, locks, tmp_path):
    runs, authorization, weights = campaign
    learned, fixed = runs[:2], runs[2:]

    def refused(which, token=authorization, opened=True):
        before = locks[1].read_bytes()
        with pytest.raises(sp.SeedProtocolError, match="(?i)reserved"):
            started(which, tmp_path, token, opened)
        assert locks[1].read_bytes() == before, "a refused call consumes nothing"

    refused(runs, None)  # The recorded range is not an authorization. This was finding C1.
    refused(runs, True)
    refused(runs, tuple(authorization))
    refused(runs, authorization, opened=False)
    refused(runs, authorization._replace(campaign_id="another"))
    refused(runs, authorization._replace(digest="0" * 64))
    refused(fixed[:1])  # Not the exact list of scenarios.
    refused(fixed + [run(50002)])
    refused([replace(r, arm="A0t") for r in fixed])
    refused([replace(r, pattern=3) for r in fixed])
    refused([replace(r, controlled=900) for r in fixed])
    refused([replace(r, net=FIXED_NET) for r in fixed])
    refused([replace(r, finalist="F1F2F3") for r in learned])
    refused([replace(r, train_seed=302) for r in learned])
    other = tmp_path / "other.pt"
    other.write_text("other weights")
    refused([replace(r, checkpoint=str(other)) for r in learned])
    weights.write_text("changed since the opening")
    refused(learned)
    weights.write_text("weights")
    assert len(started(learned, tmp_path, authorization)) == 2, "a complete batch of the campaign"

    # A lock file that was changed by hand does not authorize what it says now.
    edit(locks[1], lambda p: p["openings"][0]["campaign"]["batches"][0]["scenarios"].append(50002))
    refused(fixed)


def test_c1_a_batch_runs_only_once(campaign, locks, tmp_path):
    runs, authorization, _ = campaign
    learned, fixed = runs[:2], runs[2:]
    (tmp_path / "out" / fixed[0].run_id).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        started(fixed, tmp_path, authorization)
    assert recorded(locks[1]) == {}, "a directory in the way must not cost the batch"
    (tmp_path / "out" / fixed[0].run_id).rmdir()

    assert len(started(fixed, tmp_path, authorization)) == 2
    assert list(recorded(locks[1]).values()) == [(True, [])]
    before = locks[1].read_bytes()
    for again in (fixed, runs):  # The second one also has a batch that is still unused.
        with pytest.raises(sp.SeedProtocolError, match="already consumed"):
            started(again, tmp_path, authorization)
    with pytest.raises(sp.SeedProtocolError, match="already consumed"):
        sp.consume_authorized_batch(locks[1], authorization)  # By default all batches.
    assert locks[1].read_bytes() == before, "all batches of a call or none"
    assert len(started(learned, tmp_path, authorization)) == 2
    assert len(recorded(locks[1])) == 2


def test_c1_a_failed_dispatch_still_ends_its_token(campaign, locks, tmp_path, monkeypatch):
    runs, authorization, _ = campaign

    class Crash(BaseException):  # Like KeyboardInterrupt, which would end pytest if this test fails.
        pass

    def crash(*args):
        raise Crash

    monkeypatch.setattr(eval_suite, "_run_in_subprocess", crash)
    with pytest.raises(Crash):
        started(runs, tmp_path, authorization)
    assert [closed for closed, _ in recorded(locks[1]).values()] == [True, True]
    with pytest.raises(sp.SeedProtocolError, match="already consumed"):
        started(runs, tmp_path, authorization)


def test_c1_the_lock_file_does_not_authorize_anyone(campaign, locks, tmp_path):
    runs, authorization, _ = campaign
    entry, = sp.opened_test_blocks(locks[1])
    assert authorization.secret not in locks[1].read_text() + repr(authorization)
    with pytest.raises(sp.SeedProtocolError, match="only by what record_test_opening returned"):
        sp.authorization_of(entry)
    by_hand = sp.CampaignAuthorization(entry["campaign"]["campaign_id"], entry["campaign_digest"])
    for token in (by_hand, by_hand._replace(secret=entry["authorization_sha256"])):
        for refused in (lambda: started(runs, tmp_path, token), lambda: sp.consume_authorized_batch(locks[1], token)):
            with pytest.raises(sp.SeedProtocolError, match="not made by the opening"):
                refused()
    with pytest.raises(sp.SeedProtocolError, match="must be recorded in"):
        sp.consume_authorized_batch(tmp_path / "copy.json", authorization)
    assert recorded(locks[1]) == {}
    tokens = sp.consume_authorized_batch(locks[1], authorization)
    assert set(tokens) == {r.run_id for r in runs} and len(set(tokens.values())) == len(runs)
    assert not any(token in locks[1].read_text() for token in tokens.values())


def test_c1_only_one_thread_consumes_a_batch(campaign, locks):
    _, authorization, _ = campaign
    barrier, outcomes = threading.Barrier(8), []

    def work():
        barrier.wait()
        try:
            outcomes.append(sp.consume_authorized_batch(locks[1], authorization))
        except sp.SeedProtocolError as error:
            outcomes.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(isinstance(outcome, dict) for outcome in outcomes) == 1 and len(outcomes) == 8


def test_c1_there_is_only_one_reserved_campaign(campaign, locks):
    runs, _, _ = campaign
    before = locks[1].read_bytes()
    for first, last, name in ((55000, 59999, "second"), (50000, 54999, "confirmation"), (59999, 60500, "third")):
        seed = max(first, 50000)
        second = {"campaign_id": name, "batches": eval_suite.campaign_batches([run(seed)])}
        for refused in (lambda: sp.validate_new_test_block(first, last, second),
                        lambda: sp.record_test_opening(locks[1], sp.SeedBlock("x", first, last), {}, second)):
            with pytest.raises(sp.SeedProtocolError, match="only one confirmation campaign"):
                refused()
    assert locks[1].read_bytes() == before
    sp.record_test_opening(locks[1], sp.SeedBlock("TEST-new", 60000, 60999), {})  # Not reserved.


def test_c1_a_worker_needs_an_active_token(campaign, locks, tmp_path, monkeypatch):
    runs, authorization, _ = campaign
    learned, fixed = runs[:2], runs[2:]

    class Passed(Exception):
        pass

    def stop(runs):
        raise Passed

    def refused(spec, authorization, token, reason="reserved"):
        with pytest.raises(sp.SeedProtocolError, match="(?i)" + reason):
            eval_suite.execute_run(spec, tmp_path, authorization, token)

    monkeypatch.setattr(eval_suite, "pin_demand_net", stop)  # The first step after the guard.
    refused(fixed[0], authorization, None, "no active token")  # Even with the secret.
    token, second = map(sp.consume_authorized_batch(
        locks[1], authorization, eval_suite.campaign_batches(fixed)).get, (r.run_id for r in fixed))
    public = authorization._replace(secret="")
    for spec, auth, value in (
            (fixed[0], None, token), (fixed[0], public._replace(digest="0"), token), (run(50002), public, token),
            (replace(fixed[0], arm="A0t"), public, token), (fixed[0], public, None), (fixed[0], public, "0" * 32),
            (learned[0], public, token)):
        refused(spec, auth, value)
    with pytest.raises(Passed):
        eval_suite.execute_run(fixed[0], tmp_path, public, token)
    refused(fixed[0], public, token, "already started")

    # The same through the real command line of a worker.
    started_workers = []

    class Done:
        returncode = 1

    monkeypatch.setattr(eval_suite.subprocess, "run",
                        lambda argv, env, **k: started_workers.append((argv, env)) or Done())
    REAL_SUBPROCESS_RUNNER(fixed[1], tmp_path / "with", None, authorization, second)
    REAL_SUBPROCESS_RUNNER(fixed[1], tmp_path / "without", None)
    (argv, env), (plain, plain_env) = started_workers
    assert [len(argv), len(plain)] == [6, 5] and env[eval_suite.RUN_TOKEN_VARIABLE] == second
    assert token not in env.values(), "a worker gets only its own token"
    assert not any(authorization.secret in item or second in item for item in argv)
    assert authorization.secret not in env.values()
    assert eval_suite.RUN_TOKEN_VARIABLE not in plain_env and eval_suite.RUN_TOKEN_VARIABLE not in os.environ
    with pytest.raises(sp.SeedProtocolError, match="no active token"):
        eval_suite.main(argv[2:])
    monkeypatch.setenv(eval_suite.RUN_TOKEN_VARIABLE, second)
    with pytest.raises(sp.SeedProtocolError, match="reserved"):
        eval_suite.main(plain[2:])
    monkeypatch.setenv(eval_suite.RUN_TOKEN_VARIABLE, second)
    with pytest.raises(Passed):
        eval_suite.main(argv[2:])
    assert eval_suite.RUN_TOKEN_VARIABLE not in os.environ, "SUMO and other children do not get it"

    tokens = sp.consume_authorized_batch(locks[1], authorization, eval_suite.campaign_batches(learned))
    first = tokens[learned[0].run_id]
    sp.close_consumed_batches(locks[1], public, [first])  # A worker cannot end the runs of the others.
    assert [closed for closed, _ in recorded(locks[1]).values()] == [False, False]
    sp.close_consumed_batches(locks[1], authorization, tokens.values())
    refused(learned[0], public, first, "no active token")


def test_c1_a_token_is_for_one_run_only(campaign, locks, tmp_path, monkeypatch):
    """Two runs of the same batch, and two batches that differ in the arm."""
    runs, authorization, _ = campaign
    learned, (a, b) = runs[:2], runs[2:]

    class Passed(Exception):
        pass

    def stop(runs):
        raise Passed

    monkeypatch.setattr(eval_suite, "pin_demand_net", stop)  # The first step after the guard.
    tokens, public = sp.consume_authorized_batch(locks[1], authorization), authorization._replace(secret="")

    def refused(spec, token, reason):
        before = locks[1].read_bytes()
        with pytest.raises(sp.SeedProtocolError, match=reason):
            eval_suite.execute_run(spec, tmp_path, public, token)
        assert locks[1].read_bytes() == before, "a refused claim uses up nothing"

    def claimed():
        return sorted(seed for _, seeds in recorded(locks[1]).values() for seed in seeds)

    refused(b, tokens[a.run_id], "no active token")
    refused(learned[0], tokens[a.run_id], "no active token")  # The same scenario in another batch.
    with pytest.raises(Passed):
        eval_suite.execute_run(a, tmp_path, public, tokens[a.run_id])
    assert claimed() == [a.scenario_seed]
    refused(b, tokens[a.run_id], "no active token")  # Also when it is used up.
    refused(a, tokens[a.run_id], "already started")
    refused(a, tokens[b.run_id], "no active token")
    with pytest.raises(sp.SeedProtocolError, match="exactly one run"):
        sp.claim_authorized_run(locks[1], public, tokens[b.run_id], eval_suite.campaign_batches([a, b]))
    with pytest.raises(sp.SeedProtocolError, match="scenarios or run IDs"):
        batch, = eval_suite.campaign_batches([b])
        sp.claim_authorized_run(locks[1], public, tokens[b.run_id], [dict(batch, run_ids=[a.run_id])])
    with pytest.raises(Passed):
        eval_suite.execute_run(b, tmp_path, public, tokens[b.run_id])
    assert claimed() == [a.scenario_seed, b.scenario_seed]


def test_c1_run_many_gives_each_worker_its_own_token(campaign, locks, tmp_path, monkeypatch):
    runs, authorization, _ = campaign
    given = {}

    def worker(run, output_dir, timeout, authorization, token):
        given[run.run_id] = token
        sp.claim_authorized_run(locks[1], authorization._replace(secret=""), token, eval_suite.campaign_batches([run]))
        return dict(run.identity(), problems=[])

    monkeypatch.setattr(eval_suite, "_run_in_subprocess", worker)
    eval_suite.run_many(runs, tmp_path / "out", 4, test_block_opened=True, campaign_authorization=authorization)
    assert set(given) == {r.run_id for r in runs} and len(set(given.values())) == len(runs)
    assert list(recorded(locks[1]).values()) == [(True, [50000, 50001])] * 2
    entry, = sp.opened_test_blocks(locks[1])
    hashes = {r["run_id"]: r["token_sha256"] for batch in entry["consumed_batches"] for r in batch["runs"]}
    assert hashes == {run_id: sp._sha256(token) for run_id, token in given.items()}


def test_c1_two_bundles_with_the_same_run_ids_are_consumed_separately(locks):
    """As part_b_eval runs them: every bundle of A4* in a call and a directory of its own."""
    f2, f3 = (eval_suite.RunSpec("A4*", 50000, finalist=bundle) for bundle in ("F1F2", "F1F2F3"))
    assert f2.run_id == f3.run_id
    record = {"campaign_id": "x", "batches": eval_suite.campaign_batches([f2, f3])}
    authorization = sp.authorization_of(
        sp.record_test_opening(locks[1], sp.SeedBlock("x", 50000, 54999), {}, record))
    with pytest.raises(sp.SeedProtocolError, match="separate calls"):
        sp.consume_authorized_batch(locks[1], authorization)
    assert recorded(locks[1]) == {}
    first, second = (sp.consume_authorized_batch(locks[1], authorization, eval_suite.campaign_batches([spec]))
                     for spec in (f2, f3))
    with pytest.raises(sp.SeedProtocolError, match="no active token"):
        sp.claim_authorized_run(locks[1], authorization, first[f2.run_id], eval_suite.campaign_batches([f3]))
    sp.claim_authorized_run(locks[1], authorization, second[f3.run_id], eval_suite.campaign_batches([f3]))


def test_c2_negative_scenario_seeds_are_refused_everywhere(locks, root, tmp_path, monkeypatch):
    import random
    assert random.Random(-50000).random() == random.Random(50000).random(), "why they are refused"
    options = eval_suite.build_parser().parse_args(["--mode", "attribution", "--arms", "A0", "--seeds", "-40000"])
    good = campaign_for(root)
    negative = pe.Campaign(good.plan, tuple(
        r._replace(spec=replace(r.spec, scenario_seed=-34000)) for r in good.runs))
    for seed in (-1, -30200, -40000, -50000):
        for refused in (
                lambda: sp.refuse_test_seeds([30200, seed], "here"),
                lambda: sp.refuse_closed_test_seeds([seed], "here"), lambda: sp.block_of_seed(seed),
                lambda: sp.validate_new_test_block(seed, seed), lambda: sp.validate_new_test_block(seed, 60000),
                lambda: sp.record_test_opening(tmp_path / "lock.json", sp.SeedBlock("x", seed, seed), {}),
                lambda: eval_suite.run_many([run(seed)], tmp_path / "out"),
                lambda: eval_suite.run_many([run(seed)], tmp_path / "out", test_block_opened=True),
                lambda: eval_suite.execute_run(run(seed), tmp_path / "out"),
                lambda: eval_suite.plan_runs(options), lambda: pe.execute(negative, root / "new", 1)):
            with pytest.raises(sp.SeedProtocolError, match="negative"):
                refused()
        with pytest.raises(SystemExit, match="(?i)negative"):
            pe.main(command(root / "new", seeds=(seed,), arms=("A0t",)))
    assert not (tmp_path / "out").exists() and not (tmp_path / "lock.json").exists() and not list(root.iterdir())


def test_c3_the_frozen_lock_is_never_written(tmp_path, monkeypatch):
    # Even a broken guard must not change the real file in this test.
    for module, name in ((os, "replace"), (tempfile, "NamedTemporaryFile"), (sp, "_exclusive_lock")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("a write was started"))
    before, names = REAL_LOCK.read_bytes(), sorted(os.listdir(REAL_LOCK.parent))
    link, inner = tmp_path / "link.json", tmp_path / "configurations"
    link.symlink_to(REAL_LOCK)
    inner.symlink_to(REAL_LOCK.parent)
    assert sp.FROZEN_TEST_LOCK == REAL_LOCK
    monkeypatch.chdir(REPO)
    for path in (REAL_LOCK, "configurations/TEST_BLOCK_OPENED.json", "test/../configurations/TEST_BLOCK_OPENED.json",
                 link, inner / REAL_LOCK.name, eval_suite.TEST_LOCK):
        with pytest.raises(sp.SeedProtocolError, match="frozen and read-only"):
            sp.record_test_opening(path, sp.SeedBlock("TEST-new", 60000, 60999), {})
    with pytest.raises(SystemExit, match="frozen and read-only"):  # The default lock of the command line.
        eval_suite.main(["--mode", "attribution", "--arms", "A0", "--open-test-block", "--new-test-block", "60000",
                         "60999", "--seeds", "60000", "--output-dir", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()
    assert REAL_LOCK.read_bytes() == before and sorted(os.listdir(REAL_LOCK.parent)) == names


def test_c3_a_hard_link_to_the_frozen_lock_is_refused(tmp_path, monkeypatch):
    frozen, link = tmp_path / "frozen.json", tmp_path / "link.json"
    frozen.write_text('{"openings": []}')
    os.link(frozen, link)
    monkeypatch.setattr(sp, "FROZEN_TEST_LOCK", frozen)
    with pytest.raises(sp.SeedProtocolError, match="frozen"):
        sp.record_test_opening(link, sp.SeedBlock("x", 60000, 60999), {})


def open_in_threads(lock, blocks):
    """Outcome of record_test_opening for each block, started at the same time."""
    barrier, outcomes = threading.Barrier(len(blocks)), [None] * len(blocks)

    def work(index):
        barrier.wait()
        try:
            outcomes[index] = sp.record_test_opening(lock, blocks[index], {})
        except sp.SeedProtocolError as error:
            outcomes[index] = error

    threads = [threading.Thread(target=work, args=(index,)) for index in range(len(blocks))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes


def test_c3_openings_are_serialized(locks, tmp_path, monkeypatch):
    real = sp.opened_test_blocks

    def slow(path):  # Without a lock around check and write, this loses entries.
        found = real(path)
        threading.Event().wait(0.005)
        return found

    monkeypatch.setattr(sp, "opened_test_blocks", slow)
    same = open_in_threads(tmp_path / "same.json", [sp.SeedBlock("x", 60000, 60999)] * 8)
    assert sum(isinstance(outcome, dict) for outcome in same) == 1 and len(real(tmp_path / "same.json")) == 1
    different = [sp.SeedBlock("x", first, first + 99) for first in range(60000, 60800, 100)]
    assert all(isinstance(outcome, dict) for outcome in open_in_threads(tmp_path / "all.json", different))
    assert sorted(entry["first"] for entry in real(tmp_path / "all.json")) == [b.first for b in different]


def test_c3_a_failed_write_leaves_the_old_lock(locks, tmp_path, monkeypatch):
    lock = tmp_path / "somewhere/lock.json"
    sp.record_test_opening(lock, sp.SeedBlock("x", 60000, 60999), {})
    before = lock.read_bytes()
    (lock.parent / "lock.json.new").write_text("not ours")  # The old, predictable name.

    def fail(source, target):
        assert Path(source).parent == lock.parent and json.loads(Path(source).read_text())["openings"][1]
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            sp.record_test_opening(lock, sp.SeedBlock("x", 61000, 61999), {})
    assert lock.read_bytes() == before
    assert tree(lock.parent) == ["lock.json", "lock.json.lock", "lock.json.new"], "no temporary file stays"
    sp.record_test_opening(lock, sp.SeedBlock("x", 61000, 61999), {})
    assert len(sp.opened_test_blocks(lock)) == 2 and (lock.parent / "lock.json.new").read_text() == "not ours"


def test_t3_5_an_opening_in_any_known_lock_counts(locks, tmp_path):
    old, new = locks
    sp.record_test_opening(new, sp.SeedBlock("TEST-new", 60000, 60999), {})
    for path in (tmp_path / "other.json", old, new):
        with pytest.raises(sp.SeedProtocolError, match="already opened"):
            sp.record_test_opening(path, sp.SeedBlock("again", 60500, 61500), {})
    with pytest.raises(sp.SeedProtocolError, match="already opened"):
        sp.validate_new_test_block(60999, 62000)
    sp.record_test_opening(tmp_path / "other.json", sp.SeedBlock("TEST-free", 61000, 61999), {})
    with pytest.raises(sp.SeedProtocolError, match="already opened"):
        sp.validate_new_test_block(61000, 61999, lock_path=tmp_path / "other.json")


def test_the_real_locks_are_known():
    assert [p.name for p in sp.KNOWN_TEST_LOCKS] == ["TEST_BLOCK_OPENED.json", "TEST_BLOCK_OPENED_PART_B.json"]
    assert sp.KNOWN_TEST_LOCKS[0] == REAL_LOCK and sp.KNOWN_TEST_LOCKS[1] == sp.PART_B_TEST_LOCK
    assert sp.opened_test_blocks(REAL_LOCK)[0]["first"] == sp.SPENT_TEST_RANGES[0][0]


# ==========================================================================
# T3-6: the decision and the pilot
# ==========================================================================
def regime(lower, upper, status):
    return {"lower": lower, "upper": upper, "guardrails": dict(dict.fromkeys(pb.GUARDRAILS, PASSED), teleports=status)}


def test_t3_6_every_combination_has_exactly_one_case():
    values = (-30.0, -15.0, -1.0, 0.0, 1e-9, 5.0, 14.999, 15.0, 15.001, 40.0)
    regimes = [(low, up, status) for low, up in itertools.product(values, values) if low <= up
               for status in (PASSED, FAILED, NOT_ESTABLISHED)]

    def cases(found):
        """The three conditions of the plan, written independently of each other."""
        deficit = any((low > 0 and up >= 15) or status == FAILED for low, up, status in found)
        generalizes = all(up < 15 and status == PASSED for low, up, status in found)
        return {"B": deficit, "A": generalizes, "C": not deficit and not generalizes}

    seen = set()
    pairs = itertools.product(regimes, regimes[::7])
    for combination in itertools.chain([(r,) for r in regimes], pairs):
        expected = [case for case, holds in cases(combination).items() if holds]
        assert len(expected) == 1, "the cases of the plan overlap or leave a gap"
        found = pb.classify_track3_decision({str(i): regime(*r) for i, r in enumerate(combination)})
        assert [found] == expected, combination
        seen.add(found)
    assert seen == {"A", "B", "C"}
    # Worse by less than the margin still generalizes. One bad regime is enough for B.
    assert pb.classify_track3_decision({"H0": regime(2, 14, PASSED)}) == "A"
    assert pb.classify_track3_decision({"H0": regime(-20, -5, PASSED), "H2": regime(1, 15, PASSED)}) == "B"
    assert pb.classify_track3_decision({"H0": regime(-20, -5, PASSED), "H2": regime(-1, 15, PASSED)}) == "C"


def test_t3_6_incomplete_input_is_refused():
    incomplete = copy.deepcopy(regime(-5, 5, PASSED))
    del incomplete["guardrails"]["p90"]
    for bad in ({}, {"H0": regime(5, -5, PASSED)}, {"H0": regime(float("nan"), 5, PASSED)}, {"H0": incomplete},
                {"H0": regime(-5, 5, None)}):
        with pytest.raises(ValueError):
            pb.classify_track3_decision(bad)


LOADS = {"H0": (450, 150, 0.5), "H1": (900, 300, 0.5), "H2": (1800, 600, 0.25)}
L2_COSTS = {"A3": 400.0, "A4-G2": 410.0, "A4*-F1F2": 420.0, "A4*-F1F2F3": 430.0, "A0t": 450.0}


@pytest.fixture
def benchmark(root, monkeypatch):
    """Makes evaluations of Track 3 from {regime: {arm: (difference to L*, noise)}}. They skip the validator."""
    evaluations, real = {}, pb.load_evaluation

    def load(directory, allow_other_net=False):
        found = evaluations.get(str(directory))
        return real(directory, allow_other_net) if found is None else found

    def plan_of(name, purpose, arms, changes):
        controlled, background, spawn_interval = LOADS[name]
        return dict({"purpose": purpose, "regime": name, "pattern": 3, "controlled": controlled,
                     "background": background, "spawn_interval": spawn_interval, "arms": list(arms), "seeds": [1],
                     "checkpoints": [{"sha256": "a"}], "net": {"sha256": pe.FIXED_NYC_NET_SHA256}}, **changes)

    def make(regimes, **changes):
        for name, arms in regimes.items():
            rows = [dict(row, mean_cost=400.0 + 0.01 * row["train_seed"])
                    for row in result_rows("L*", (1, 2, 3), 0, 40)]
            for arm, (difference, noise) in arms.items():
                pattern = np.where(np.arange(40) % 2, 1.0, -1.0)
                rows += [dict(row, mean_cost=400.02 - difference + noise * pattern[row["scenario_seed"] - 33000])
                         for row in result_rows(arm, None, 0, 40)]
            plan = plan_of(name, "zeroshot", ("L*", *arms), changes.get(name, {}))
            evaluations[name] = pb.Evaluation(Path(name), plan, tuple(rows))
        return {name: name for name in regimes}

    def ladder(costs, **changes):
        """The same for stage L2, from {regime: {arm: cost}}. Every call has directories of its own."""
        dirs = {name: str(root / "ladder_{}_{}".format(len(evaluations), name)) for name in costs}
        for name, arms in costs.items():
            rows = [row for arm, cost in arms.items() for row in result_rows(arm, None, cost, 5)]
            evaluations[dirs[name]] = pb.Evaluation(
                Path(name), plan_of(name, "ladder_l2", arms, changes.get(name, {})), tuple(rows))
        return dirs

    def freeze(**references):
        """A selection in which each regime has the given cheapest replanner."""
        path = root / "l2_{}.json".format(len(list(root.iterdir())))
        dirs = ladder({name: dict(L2_COSTS, **{arm: 300.0}) for name, arm in references.items()})
        pb.freeze_l2_selection(dirs, path)
        return path

    monkeypatch.setattr(pb, "load_evaluation", load)
    monkeypatch.setattr(pb, "evaluation_sha256", lambda evaluation: "made up")
    make.ladder, make.freeze, make.evaluations = ladder, freeze, evaluations
    return make


def test_h6_holm_over_the_regimes_changes_the_decision(benchmark):
    """L* is worse by 16 s with p of about 0.03. Among three regimes this is not enough for a deficit."""
    fine, worse = {"A3": (0.0, 5.0)}, {"A3": (16.0, 46.0)}
    alone = pb.evaluate_track3_regimes(benchmark({"H0": worse}), benchmark.freeze(H0="A3"), draws=20000)
    p = alone["regimes"]["H0"]["primary"]["p_value"]
    assert 0.05 / 3 < p < 0.05 and alone["decision"] == "B"
    assert alone["regimes"]["H0"]["holm"]["interval"] == pytest.approx(alone["regimes"]["H0"]["primary"]["joint"])

    selection = benchmark.freeze(H0="A3", H1="A3", H2="A3")
    three = pb.evaluate_track3_regimes(benchmark({"H0": fine, "H1": fine, "H2": worse}), selection, draws=20000)
    found = three["regimes"]["H2"]
    assert found["primary"]["joint"][0] > 0, "without the correction this is a deficit"
    assert found["holm"]["p_adjusted"] == pytest.approx(3 * p) and not found["holm"]["reject"]
    assert found["holm"]["interval"][0] <= 0 and found["holm"]["confidence"] == pytest.approx(1 - 0.05 / 3)
    assert found["holm"]["interval"][1] > found["primary"]["joint"][1] + 1, "the interval of a higher confidence"
    assert three["decision"] == "C"
    json.dumps(three, allow_nan=False)
    assert "case C" in pb.format_track3(three)
    # A clear deficit stays one.
    clear = benchmark({"H0": fine, "H1": fine, "H2": {"A3": (40.0, 20.0)}})
    assert pb.evaluate_track3_regimes(clear, selection, draws=2000)["decision"] == "B"
    good = benchmark({"H0": fine, "H1": fine})
    assert pb.evaluate_track3_regimes(good, benchmark.freeze(H0="A3", H1="A3"), draws=2000)["decision"] == "A"


def test_h6_an_interval_agrees_with_the_test(benchmark, monkeypatch):
    """Bootstrap intervals and p-values can differ a little at the border. The test decides."""
    monkeypatch.setattr(pb, "holm_confidence", lambda p_values, alpha: {
        name: {"p": 0.05, "p_adjusted": 0.0501, "reject": False, "confidence": 0.95} for name in p_values})
    dirs = benchmark({"H0": {"A3": (40.0, 20.0)}})
    report = pb.evaluate_track3_regimes(dirs, benchmark.freeze(H0="A3"), draws=1000)
    assert report["regimes"]["H0"]["primary"]["joint"][0] > 0
    assert report["regimes"]["H0"]["holm"]["interval"][0] == 0 and report["decision"] == "C"


def test_h6_the_steps_of_holm():
    found = pb.holm_confidence({"a": 0.001, "b": 0.03, "c": 0.04})
    assert {name: (entry["reject"], round(1 - entry["confidence"], 6)) for name, entry in found.items()} == {
        "a": (True, round(0.05 / 3, 6)), "b": (False, 0.025), "c": (False, 0.025)}
    assert {entry["reject"] for entry in pb.holm_confidence({"a": 0.01, "b": 0.02, "c": 0.04}).values()} == {True}


def test_h6_the_selection_names_the_cheapest_live_replanner(benchmark, root):
    dirs = benchmark.ladder({"H0": dict(L2_COSTS, **{"A4-G1": 100.0}),  # A replanner, but not a candidate.
                             "H2": dict(L2_COSTS, **{"A4*-F1F2F3": 300.0, "A0t": 200.0})})
    selection = pb.freeze_l2_selection(dirs, root / "l2.json")
    assert json.loads((root / "l2.json").read_text()) == selection == pb.load_l2_selection(root / "l2.json")
    first, second = selection["regimes"]["H0"], selection["regimes"]["H2"]
    assert (first["reference"], second["reference"]) == ("A3", "A4*-F1F2F3")
    assert set(first["live_replanner_costs"]) == set(pb.LIVE_REPLANNERS)
    assert (first["opportunity_delta_s"], second["opportunity_delta_s"]) == pytest.approx((50, -100))
    assert [second[field] for field in pb.LOAD_FIELDS] == [1800, 600, 0.25, pe.FIXED_NYC_NET_SHA256]
    assert "H2: A4*-F1F2F3" in pb.format_l2_selection(selection)

    before = tree(root.parent)
    with pytest.raises(FileExistsError):
        pb.freeze_l2_selection(dirs, root / "l2.json")
    with pytest.raises(pe.PreflightError, match="must be inside"):
        pb.freeze_l2_selection(dirs, root.parent / "l2.json")
    benchmark({"H0": {"A3": (0.0, 5.0)}})
    benchmark.evaluations[str(root / "zeroshot")] = benchmark.evaluations["H0"]
    without = {arm: cost for arm, cost in L2_COSTS.items() if arm != "A4*-F1F2"}
    for wrong, reason in (
            (lambda: {"H2": dirs["H2"]}, "H0 must be among"), (lambda: {}, "H0 must be among"),
            (lambda: {"H0": dirs["H2"]}, "is regime 'H2'"),
            (lambda: benchmark.ladder({"H0": without}), "needs runs of"),
            (lambda: {"H0": root / "zeroshot"}, "purpose ladder_l2"), (lambda: {"H0": root.parent}, "must be inside"),
            (lambda: benchmark.ladder({"H0": L2_COSTS}, H0={"purpose": "ladder_l1"}), "purpose ladder_l2"),
            (lambda: benchmark.ladder({"H0": L2_COSTS}, H0={"pattern": 2}), "needs pattern 3")):
        with pytest.raises(ValueError, match=reason):
            pb.freeze_l2_selection(wrong(), root / "new.json")
    assert tree(root.parent) == before


def resealed(change):
    """A forged file with the right digest."""
    def forge(payload):
        change(payload)
        payload.pop("selection_sha256")
        payload["selection_sha256"] = pb._content_sha256(payload)
    return forge


def cheaper(arm, cost):
    """Another b*, with every field that follows from it."""
    def change(payload):
        entry = payload["regimes"]["H0"]
        entry["live_replanner_costs"][arm] = cost
        entry.update(reference=arm, opportunity_delta_s=entry["a0t_cost"] - cost)
    return change


def in_h0(**values):
    return lambda payload: payload["regimes"]["H0"].update(values)


def test_h6_a_consistent_forgery_does_not_agree_with_its_source(benchmark, root):
    dirs, path = benchmark({"H0": {"A3": (0.0, 5.0), "A4-G2": (0.0, 5.0)}}), benchmark.freeze(H0="A3")
    assert pb.evaluate_track3_regimes(dirs, path, draws=1000)["decision"] == "A"
    good = path.read_text()
    source = json.loads(good)["regimes"]["H0"]["l2_dir"]
    assert source in benchmark.evaluations and set(json.loads(good)["regimes"]["H0"]) == {
        *pb.LOAD_FIELDS, "reference", "live_replanner_costs", "a0t_cost", "opportunity_delta_s", "l2_dir", "seeds",
        "validation_sha256"}
    for change, field in (
            (cheaper("A4-G2", 1.0), "reference"), (cheaper("A4-G2", 1.0), "live_replanner_costs"),
            (cheaper("A3", 299.0), "live_replanner_costs"), (in_h0(a0t_cost=1.0), "a0t_cost"),
            (in_h0(opportunity_delta_s=1.0), "opportunity_delta_s"), (in_h0(controlled=451), "controlled"),
            (in_h0(background=0), "background"), (in_h0(spawn_interval=1.0), "spawn_interval"),
            (in_h0(net_sha256="x"), "net_sha256"), (in_h0(seeds=[2]), "seeds"),
            (in_h0(seeds=[True]), "seeds"), (in_h0(validation_sha256="x"), "validation_sha256"),
            (in_h0(note="x"), "note"), (lambda p: p["regimes"]["H0"].pop("a0t_cost"), "a0t_cost")):
        path.write_text(good)
        edit(path, resealed(change))
        pb.load_l2_selection(path)  # The file alone does not show it.
        for refused in (lambda: pb.verify_l2_selection(path),
                        lambda: pb.evaluate_track3_regimes(dirs, path, draws=1000)):
            with pytest.raises(pb.ValidationError, match="H0: {} of the L2 selection is".format(field)):
                refused()

    # A source that is no evaluation of stage L2, not there, or outside.
    benchmark.evaluations[str(root / "zeroshot")] = benchmark.evaluations["H0"]
    for l2_dir, reason in ((root / "zeroshot", "purpose ladder_l2"), (root / "nowhere", "cannot be read"),
                           (root.parent, "must be inside")):
        path.write_text(good)
        edit(path, resealed(in_h0(l2_dir=str(l2_dir))))
        with pytest.raises(pb.ValidationError, match=reason):
            pb.evaluate_track3_regimes(dirs, path, draws=1000)


def test_h6_the_source_is_validated_again(ladder, root):
    """With real files, so the digest of the evaluation is real too."""
    shutil.copytree(ladder, root / "l2")
    path = root / "l2.json"
    frozen = pb.freeze_l2_selection({"H0": root / "l2"}, path)
    assert pb.verify_l2_selection(path) == frozen and frozen["regimes"]["H0"]["l2_dir"] == str(root / "l2")
    good = path.read_text()

    def refused(reason):
        with pytest.raises(pb.ValidationError, match=reason):
            pb.evaluate_track3_regimes({"H0": "never read"}, path)

    other = next(arm for arm in pb.LIVE_REPLANNERS if arm != frozen["regimes"]["H0"]["reference"])
    edit(path, resealed(cheaper(other, 1.0)))
    refused("reference of the L2 selection is")
    path.write_text(good)
    results = root / "l2/results.json"
    before = results.read_text()
    results.write_text(before + "\n")  # Still valid, but not the file that was frozen.
    refused("validation_sha256 of the L2 selection is")
    results.write_text(before)
    pb.verify_l2_selection(path)
    in_row("A3", mean_cost=1.0)(root / "l2")
    refused("L2 evaluation is invalid: .*mean_cost is 1.0")


def test_h6_only_a_valid_selection_is_used(benchmark, root):
    dirs, path = benchmark({"H0": {"A3": (0.0, 5.0)}}), benchmark.freeze(H0="A3")
    assert pb.evaluate_track3_regimes(dirs, path, draws=1000)["decision"] == "A"
    good = path.read_text()

    for change, reason in (
            (lambda p: p["regimes"]["H0"].update(reference="A4-G2"), "changed after"),
            (lambda p: p["regimes"]["H0"].update(controlled=1), "changed after"),
            (lambda p: p.pop("selection_sha256"), "KeyError"),
            (lambda p: p.update(purpose="other"), "not an L2 selection"),
            (resealed(lambda p: p["regimes"]["H0"].update(reference="A4-G2")), "not the cheapest"),
            (resealed(lambda p: p["regimes"]["H0"].update(reference="A0t")), "not the cheapest"),
            (resealed(lambda p: p["regimes"].update(H2=p["regimes"].pop("H0"))), "regimes are incomplete"),
            (resealed(lambda p: p["regimes"]["H0"]["live_replanner_costs"].pop("A4-G2")), "no costs")):
        path.write_text(good)
        edit(path, change)
        with pytest.raises(ValueError, match="not a valid L2 selection.*" + reason):
            pb.evaluate_track3_regimes(dirs, path, draws=1000)
    path.write_text("[]")
    for wrong in (path, root / "nowhere.json"):
        with pytest.raises(ValueError, match="not a valid L2 selection"):
            pb.evaluate_track3_regimes(dirs, wrong, draws=1000)
    (root.parent / "outside.json").write_text(good)
    with pytest.raises(pe.PreflightError, match="must be inside"):
        pb.evaluate_track3_regimes(dirs, root.parent / "outside.json", draws=1000)
    with pytest.raises(TypeError):
        pb.evaluate_track3_regimes(dirs)


def test_h6_the_reference_is_the_frozen_one(benchmark):
    arms = {"A3": (0.0, 5.0), "A4-G2": (60.0, 5.0), "A0t": (-90.0, 5.0)}
    dirs, selection = benchmark({"H0": arms}), benchmark.freeze(H0="A3")
    report = pb.evaluate_track3_regimes(dirs, selection, draws=1000)
    entry = report["regimes"]["H0"]
    assert next(iter(entry["live_replanner_costs"])) == "A4-G2", "cheaper in this benchmark, but not chosen"
    assert (entry["reference"], report["decision"]) == ("A3", "A") and "A4-G2 is cheaper" in pb.format_track3(report)
    assert report["frozen_references"] == {"H0": "A3"}
    assert pb.evaluate_track3_regimes(dirs, benchmark.freeze(H0="A4-G2"), draws=1000)["decision"] == "B"
    pb.evaluate_track3_regimes(dirs, selection, {"H0": "A3"}, draws=1000)  # Only repeats the file.
    for references in ({"H0": "A4-G2"}, {"H0": None}, {"H0": "A0t"}, {"H1": "A3"}, {"H0": "A3", "H1": "A3"}):
        with pytest.raises(ValueError, match="not that of the L2 selection"):
            pb.evaluate_track3_regimes(dirs, selection, references, draws=1000)
    with pytest.raises(ValueError, match="needs runs of"):
        pb.evaluate_track3_regimes(dirs, benchmark.freeze(H0="A4*-F1F2"), draws=1000)


def test_h6_the_regimes_are_those_of_the_selection(benchmark):
    arms = {"A3": (0.0, 5.0)}
    two, selection = {"H0": arms, "H1": arms}, benchmark.freeze(H0="A3", H1="A3")
    assert pb.evaluate_track3_regimes(benchmark(two), selection, draws=1000)["decision"] == "A"
    for given in ({"H1": arms}, {"H0": arms}, dict(two, H2=arms), {}):
        with pytest.raises(ValueError, match="Every retained regime"):
            pb.evaluate_track3_regimes(benchmark(given), selection, draws=1000)
    for changes, reason in (
            ({"regime": "H2"}, "is regime 'H2'"), ({"pattern": 2}, "needs pattern 3"),
            ({"purpose": "pilot"}, "purpose zeroshot"), ({"purpose": "ladder_l2"}, "purpose zeroshot"),
            ({"controlled": 450}, "controlled is 450, not 900"), ({"background": 0}, "background is 0"),
            ({"spawn_interval": 1.0}, "spawn_interval is 1.0"), ({"net": {"sha256": "x"}}, "net_sha256 is 'x'"),
            ({"checkpoints": [{"sha256": "b"}]}, "different checkpoints")):
        with pytest.raises(ValueError, match=reason):
            pb.evaluate_track3_regimes(benchmark(two, H1=changes), selection, draws=1000)


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    """One real small evaluation of stage L2, with the load of ``evaluated``."""
    pytest.importorskip("libsumo")
    base = tmp_path_factory.mktemp("ladder") / "runs_part_b"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPO)
        patch.delenv("TMPDIR", raising=False)
        patch.setattr(pe, "PART_B_ROOT", base)
        assert pe.main(command(base / "l2", "--purpose", "ladder_l2", arms=pe.DEFAULT_ARMS["ladder_l2"])) == 0
    return base / "l2"


def test_h6_the_command_line_from_l2_to_the_decision(evaluated, ladder, root, capsys):
    shutil.copytree(evaluated, root / "small")
    shutil.copytree(ladder, root / "l2")
    selection = root / "selection.json"
    freeze = ["--freeze-l2", "H0", str(root / "l2"), "--output", str(selection)]
    with pytest.raises(SystemExit, match="REFUSED.*purpose ladder_l2"):
        pb.main(["--freeze-l2", "H0", str(root / "small"), "--output", str(selection)])
    with pytest.raises(SystemExit, match="REFUSED.*--output"):
        pb.main(freeze[:-2])
    assert not selection.exists()
    assert pb.main(freeze) == 0 and "Frozen references" in capsys.readouterr().out
    frozen = json.loads(selection.read_text())["regimes"]["H0"]
    costs = {row["arm"]: row["mean_cost"] for row in json.loads((root / "l2/results.json").read_text())["results"]}
    assert frozen["reference"] == min(pb.LIVE_REPLANNERS, key=lambda arm: (costs[arm], arm))
    assert frozen["opportunity_delta_s"] == pytest.approx(costs["A0t"] - costs[frozen["reference"]])
    assert (frozen["controlled"], frozen["background"], len(frozen["validation_sha256"])) == (20, 10, 64)
    with pytest.raises(SystemExit, match="exists already"):
        pb.main(freeze)

    decision = ["--l2-selection", str(selection), "--draws", "1000", "--output", str(root / "decision.json")]
    argv = ["--track3", "H0", str(root / "small"), *decision]
    with pytest.raises(SystemExit, match="REFUSED.*purpose zeroshot"):
        pb.main(["--track3", "H0", str(root / "l2"), *decision])
    # ``evaluated`` has no A3. With any other reference, one training seed is not enough.
    reason = "No decision.*two training seeds" if frozen["reference"] in ARMS else "H0: needs runs of"
    with pytest.raises(SystemExit, match="REFUSED: " + reason):
        pb.main(argv)
    in_row("A0t", mean_cost=1.0)(root / "small")
    assert pb.main(argv) == 1 and "INVALID" in capsys.readouterr().out
    for wrong in (argv[:-2], argv + ["--reference", "A3"], argv + argv[:3], [str(root / "small"), *argv],
                  argv[:3] + argv[5:], argv + freeze[:3], freeze + ["--l2-selection", str(selection)]):
        with pytest.raises(SystemExit, match="REFUSED"):
            pb.main(wrong)
    in_row("A3", mean_cost=1.0)(root / "l2")
    assert pb.main([*freeze[:-1], str(root / "other.json")]) == 1, "an invalid ladder freezes nothing"
    assert not (root / "decision.json").exists() and not (root / "other.json").exists()


def test_t3_6_the_pilot_chooses_the_smallest_sufficient_size():
    def pilot(seed_sd, scenario_sd, rest=1.0):
        rng = np.random.default_rng(6)
        standard = lambda n: (lambda x: (x - x.mean()) / x.std(ddof=1))(rng.normal(size=n))
        return (seed_sd * standard(5)[:, None] + scenario_sd * standard(10)[None, :] + rng.normal(0, rest, (5, 10)))

    found = {sd: pb.select_benchmark_n(pilot(0.0, sd)) for sd in (20, 55, 70, 200)}
    assert {sd: (f["n"], f["target_met"]) for sd, f in found.items()} == {
        20: (40, True), 55: (60, True), 70: (100, True), 200: (100, False)}
    projected = found[55]["projected_halfwidth"]
    assert projected[40] > 15 >= projected[60] > projected[100]
    assert projected[60] == pytest.approx(1.96 * 55 / 60 ** 0.5, rel=0.02)
    # More scenarios cannot remove the noise of the training seeds.
    seeds = pb.select_benchmark_n(pilot(30.0, 1.0))
    assert (seeds["n"], seeds["target_met"]) == (100, False)
    assert seeds["projected_halfwidth"][100] == pytest.approx(2.776 * 30 / 5 ** 0.5, rel=0.03)
    assert pb.select_benchmark_n(pilot(0.0, 55), candidates=(200, 80), target_halfwidth=13.0)["n"] == 80
    parts = pb.variance_components(pilot(10.0, 30.0, 0.0))
    assert (parts["s2_seed"], parts["s2_scen"], parts["s2_residual"]) == pytest.approx((100, 900, 0), abs=1e-6)
    for bad in ([[1.0, 2.0]], [[1.0], [2.0]], [[1.0, float("nan")], [1.0, 2.0]]):
        with pytest.raises(ValueError):
            pb.select_benchmark_n(bad)
