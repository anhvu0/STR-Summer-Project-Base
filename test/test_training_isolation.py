"""No training run overwrites another one or the shared configuration (Plan v3 R2-H7).

Everything that writes uses a copy of the configuration in a temporary directory.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)
os.environ["SUMO_HOME"] = str(Path(os.environ["SUMO_HOME"]).resolve())

import train_rl
from core.clean_training import CleanTrainingLoop
from core.mappo import describe_checkpoint
from core.provenance import sha256_file
from core.rl_training_pipeline import RLTrainingPipeline
from core.run_claim import (
    SUMO_OUTPUT_FILE_TAGS, OutputClaimError, _apply_sumo_output_affixes, claim_outputs, claim_paths, default_best_path, junction_records, matched_records,
    planned_outputs, purge_outputs,
)
from core.run_config import ETA_ESTIMATOR_VERSION

ORIGINAL = "configurations/myconfig.sumocfg"
FIXED = "configurations/fixed/myconfig_fixed.sumocfg"
ORIGINAL_NET = "configurations/maps/simple_nyc.net.xml"
FIXED_NET = "configurations/maps/simple_nyc_fixed.net.xml"
needs_fixed_map = pytest.mark.skipif(
    not ((REPO / FIXED).exists() and (REPO / FIXED_NET).exists()), reason="the Fixed map is not published")


def snapshot(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(directory).rglob("*") if path.is_file()}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A working directory with its own configurations/, including old results that must survive."""
    for name in (ORIGINAL, ORIGINAL_NET, FIXED, FIXED_NET):
        if (REPO / name).exists():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, tmp_path / name)
    for name in ("rou/str_sumo_nyc.rou.xml", "fixed/rou/str_sumo_nyc_fixed.rou.xml", "rl_episode_metrics.csv",
                 "rl_frozen_eval_metrics.csv", "trips.trips.xml", "test_dump.xml", "myconfig.fast.sumocfg",
                 "fixed/rl_episode_metrics.csv", "model/mappo_policy_nyc.pt"):
        path = tmp_path / "configurations" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old " + name)
    (tmp_path / "trips.trips.xml").write_text("old demand")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def resolve(*argv, executor="matched"):
    return train_rl.resolve_outputs(train_rl.build_parser().parse_args(list(argv)), executor)


def refused(capsys, *argv):
    with pytest.raises(SystemExit) as caught:
        train_rl.main(list(argv))
    assert caught.value.code == 2
    return capsys.readouterr().err


def matched_pipeline(model, sumocfg=ORIGINAL, **options):
    """Trains for no episode: run() only claims, writes the CSV header and saves the policy."""
    options = dict(dict(episodes=0, reward_mode="clean", target_pattern=2, run_seed=101), **options)
    return RLTrainingPipeline(sumocfg, str(model), **options)


def junction_pipeline(model, **options):
    options = dict(dict(episodes=0, eval_every=0, target_pattern=2, num_target_vehicles=8, num_random_vehicles=4),
                   **options)
    return RLTrainingPipeline(ORIGINAL, str(model), **options)


def matched_plan(model):
    """Claims and outputs of a matched run."""
    arguments = str(model), default_best_path(str(model)), matched_records(str(model))
    return claim_paths(*arguments), planned_outputs(*arguments)


def write(path, text="old"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


# ==========================================================================
# Command line
# ==========================================================================
@pytest.mark.parametrize("arm", [
    ["--reward-mode", "clean"], ["--reward-mode", "legacy", "--route-executor", "matched"]])
def test_matched_training_needs_a_destination(arm, workspace, capsys):
    before = snapshot(workspace)
    message = refused(capsys, *arm)
    assert "--run-name" in message and "--model-output" in message
    assert snapshot(workspace) == before


def test_layout_separates_maps_arms_and_seeds(workspace):
    original = sha256_file(ORIGINAL_NET)[:8]
    expected = os.path.join("runs/train", original, "R1", "seed101")
    model, best, isolated = resolve("--run-name", "R1", "--seed", "101")
    assert (model, best) == (os.path.join(expected, "policy.pt"), os.path.join(expected, "policy.best.pt"))
    assert isolated is None and not os.path.exists("runs"), "resolving writes nothing"

    others = {resolve("--run-name", name, *seed)[0]
              for name in ("R1", "R2") for seed in ([], ["--seed", "101"], ["--seed", "102"])}
    assert len(others) == 6 and model in others
    assert os.path.join("runs/train", original, "R1", "seed0", "policy.pt") in others
    assert resolve("--run-name", "R1", "--runs-root", "elsewhere")[0].startswith("elsewhere" + os.sep)
    assert resolve("--run-name", "R1", "--best-model-output", "b.pt")[1] == "b.pt"
    assert resolve("--model-output", "mine/a.pt") == ("mine/a.pt", "mine/a.best.pt", None)
    assert resolve("--run-name", "R1", "--seed", "101", executor="junction") == (model, best, expected)


@needs_fixed_map
def test_layout_of_the_fixed_map(workspace):
    model = resolve("--run-name", "R1", "--seed", "101", "--sumocfg", FIXED)[0]
    assert model == os.path.join("runs/train", sha256_file(FIXED_NET)[:8], "R1", "seed101", "policy.pt")
    assert model != resolve("--run-name", "R1", "--seed", "101")[0]


@pytest.mark.parametrize("name", ["", "..", "a/b", "../R1", "/tmp/x", ".hidden", "R1\n"])
def test_a_run_name_cannot_leave_its_directory(name, workspace):
    with pytest.raises(ValueError, match="run name"):
        resolve("--run-name", name)


def test_best_checkpoint_cannot_replace_the_final_one(workspace, capsys):
    os.symlink(".", "link")
    for best in ("a.pt", "./a.pt", os.path.abspath("a.pt"), "link/a.pt"):
        assert "same file" in refused(
            capsys, "--reward-mode", "clean", "--model-output", "a.pt", "--best-model-output", best)
    assert "collide" in refused(
        capsys, "--reward-mode", "clean", "--model-output", "a.pt", "--best-model-output", "a.clean_episodes.csv")
    with pytest.raises(ValueError, match="same file"):
        matched_pipeline("a.pt", best_model_output_path="a.pt")


@pytest.mark.parametrize("existing", [
    "policy.pt", "policy.best.pt", "policy.best.pt.meta.json", "policy.clean_episodes.csv",
    "policy.clean_frozen_eval.csv", "policy.clean_provenance.jsonl", "policy.pt.run_claim",
    "policy.best.pt.run_claim", "policy.clean_frozen_eval.csv.run_claim"])
def test_any_existing_output_stops_the_command_line(existing, workspace, capsys):
    arguments = ["--reward-mode", "clean", "--run-name", "R1", "--seed", "101"]
    path = Path(resolve(*arguments)[0]).with_name(existing)
    path.parent.mkdir(parents=True)
    path.write_text("old")
    assert existing in refused(capsys, *arguments)
    assert path.read_text() == "old" and os.listdir(path.parent) == [existing]
    assert resolve(*arguments, "--overwrite")[0] == str(path.with_name("policy.pt"))


def test_junction_training_without_a_run_name_protects_the_shared_files(workspace, capsys):
    before = snapshot(workspace)
    assert "mappo_policy_nyc.pt" in refused(capsys)
    assert "rl_episode_metrics.csv" in refused(capsys, "--model-output", "new.pt")
    assert snapshot(workspace) == before


# ==========================================================================
# Claim
# ==========================================================================
def test_second_run_is_refused_and_changes_nothing(workspace):
    matched_pipeline("out/policy.pt").run()
    for name in ("policy.clean_episodes.csv", "policy.clean_provenance.jsonl", "policy.pt"):  # A rewritten header would look the same.
        with open("out/" + name, "ab") as handle:
            handle.write(b"results of the first run")
    before = snapshot(workspace)
    with pytest.raises(OutputClaimError, match="policy.pt.run_claim"):
        matched_pipeline("out/policy.pt", run_seed=102).run()
    assert snapshot(workspace) == before

    # Another run cannot use these checkpoints as its best one either, and leaves no claim.
    for best in ("out/policy.pt", "out/policy.best.pt"):
        with pytest.raises(OutputClaimError):
            matched_pipeline("out/other.pt", best_model_output_path=best).run()
    assert snapshot(workspace) == before

    matched_pipeline("out/policy.pt", run_seed=102, overwrite=True).run()
    with open("out/policy.clean_episodes.csv", newline="") as handle:
        assert list(csv.DictReader(handle)) == []
    assert Path("out/policy.clean_provenance.jsonl").read_text() == "", "no entries of the replaced run"


def test_a_run_in_progress_is_protected_by_its_claim_alone(workspace):
    os.makedirs("out")
    Path("out/policy.pt.run_claim").write_text("{}")
    with pytest.raises(OutputClaimError):
        matched_pipeline("out/policy.pt").run()
    assert os.listdir("out") == ["policy.pt.run_claim"]


def test_unclaimed_outputs_are_refused_too(workspace):
    os.makedirs("out")
    Path("out/policy.pt").write_text("from before there were claims")
    with pytest.raises(OutputClaimError, match="policy.pt"):
        CleanTrainingLoop(matched_pipeline("out/policy.pt")).run()
    assert os.listdir("out") == ["policy.pt"]
    CleanTrainingLoop(matched_pipeline("out/policy.pt"), overwrite=True).run()
    assert describe_checkpoint("out/policy.pt")["training"]["train_seed"] == 101


def test_only_one_of_many_simultaneous_runs_gets_the_outputs(tmp_path):
    claims = [str(tmp_path / "policy.pt.run_claim"), str(tmp_path / "policy.best.pt.run_claim")]

    def claim(number):
        try:
            claim_outputs(claims, [str(tmp_path / "policy.pt")], {"run": number})
            return number
        except OutputClaimError:
            return None

    with ThreadPoolExecutor(16) as pool:
        winners = [number for number in pool.map(claim, range(64)) if number is not None]
    assert len(winners) == 1
    assert all(json.loads(Path(path).read_text()) == {"run": winners[0]} for path in claims)


def test_runs_that_share_any_output_exclude_each_other(workspace):
    matched_pipeline("out/a.pt").run()
    before = snapshot(workspace)
    for model in ("out/a.clean_frozen_eval.csv", "out/a.best.pt.meta.json"):
        with pytest.raises(OutputClaimError):  # The first run is over and did not write all of these.
            matched_pipeline(model).run()
    assert snapshot(workspace) == before

    with claim_outputs(*matched_plan("live/a.pt"), {}):
        for model in ("live/a.clean_frozen_eval.csv", "live/a.best.pt.meta.json"):
            for overwrite in (False, True):
                with pytest.raises(OutputClaimError):
                    claim_outputs(*matched_plan(model), {}, overwrite=overwrite)
        assert not [name for name in os.listdir("live") if name.startswith("a.clean_frozen_eval.best")]


@pytest.mark.parametrize("overwrite", [False, True])
def test_overlapping_runs_that_start_together(overwrite, tmp_path):
    models = [tmp_path / "a.pt", tmp_path / "a.clean_frozen_eval.csv"]
    both = threading.Barrier(2)
    finished = threading.Barrier(2)

    def start(model):
        both.wait()
        try:
            claim = claim_outputs(*matched_plan(model), {"model": str(model)}, overwrite=overwrite)
        except OutputClaimError:
            claim = None
        finished.wait()  # The winner keeps its locks until the other one has tried.
        if claim:
            claim.release()
        return claim is not None

    with ThreadPoolExecutor(2) as pool:
        for _ in range(100):
            assert sum(pool.map(start, models)) == 1
            for path in tmp_path.iterdir():
                path.unlink()


def test_a_claim_is_not_a_checkpoint(workspace, capsys):
    os.symlink("other.pt.run_claim", "link.pt")
    for model in ("other.pt.run_claim", "link.pt"):
        assert "not usable" in refused(capsys, "--reward-mode", "clean", "--model-output", model, "--overwrite")
        with pytest.raises(ValueError, match="not usable"):
            matched_pipeline("a.pt", best_model_output_path=model)


HOLDER = """
import sys
from core.run_claim import claim_outputs, claim_paths, default_best_path, matched_records, planned_outputs
arguments = sys.argv[1], default_best_path(sys.argv[1]), matched_records(sys.argv[1])
claim = claim_outputs(claim_paths(*arguments), planned_outputs(*arguments), {"run": "live"})
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("other_process", [False, True])
def test_overwrite_never_replaces_a_live_run(other_process, workspace):
    if other_process:
        process = subprocess.Popen(
            [sys.executable, "-c", HOLDER, "out/policy.pt"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env=dict(os.environ, PYTHONPATH=str(REPO)))
        assert process.stdout.readline() == "ready\n"

        def release():
            process.communicate(timeout=30)
    else:
        release = claim_outputs(*matched_plan("out/policy.pt"), {"run": "live"}).release
    try:
        write("out/policy.pt", "live checkpoint")
        write("out/policy.clean_episodes.csv", "live results")
        before = snapshot(workspace)
        rival = matched_pipeline("out/policy.pt", overwrite=True)
        with pytest.raises(OutputClaimError, match="active run"):
            rival.run()
        with ThreadPoolExecutor(1) as pool, pytest.raises(OutputClaimError, match="active run"):
            pool.submit(rival.run).result()
        assert snapshot(workspace) == before
        assert json.loads(Path("out/policy.pt.run_claim").read_text()) == {"run": "live"}
    finally:
        release()
    with pytest.raises(OutputClaimError):  # The markers stay.
        matched_pipeline("out/policy.pt").run()
    rival.run()
    assert describe_checkpoint("out/policy.pt")["training"]["train_seed"] == 101


def test_a_failed_claim_leaves_nothing_behind(tmp_path):
    claims, outputs = matched_plan(tmp_path / "new" / "policy.pt")
    held = claim_outputs([str(tmp_path / "z.run_claim")], [], {})
    for overwrite in (False, True):
        with pytest.raises(OutputClaimError):
            claim_outputs([*claims, str(tmp_path / "z.run_claim")], outputs, {}, overwrite=overwrite)
        assert os.listdir(tmp_path) == ["z.run_claim"]
    held.release()
    held.release()  # Harmless.
    claim_outputs(claims, outputs, {}).release()


def test_overwriting_a_link_does_not_lose_the_claim(tmp_path):
    write(tmp_path / "store/real.pt")
    os.symlink("store/real.pt", tmp_path / "policy.pt")
    claims, outputs = matched_plan(tmp_path / "policy.pt")
    with claim_outputs(claims, outputs, {}, overwrite=True) as claim:
        purge_outputs(outputs, keep=claim.paths)
        assert (tmp_path / "store/real.pt").read_text() == "old" and not os.path.lexists(tmp_path / "policy.pt")
        for model in ("policy.pt", "store/real.pt"):
            with pytest.raises(OutputClaimError, match="active run"):
                claim_outputs(*matched_plan(tmp_path / model), {}, overwrite=True)


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_pipeline_that_ran_has_to_claim_again(overwrite, workspace):
    pipeline = matched_pipeline("out/policy.pt", overwrite=overwrite)
    loop = CleanTrainingLoop(pipeline)
    loop.run()
    for name in ("policy.clean_episodes.csv", "policy.clean_provenance.jsonl"):
        with open("out/" + name, "ab") as handle:
            handle.write(b"results of the first run")
    before = snapshot(workspace)
    pipeline._best_frozen_eval_key, loop._eval_started = (0,), True  # As after an evaluation.
    for run in (pipeline.run, CleanTrainingLoop(pipeline).run, loop.run):
        if overwrite:
            run()
            assert Path("out/policy.clean_provenance.jsonl").read_text() == ""
        else:
            with pytest.raises(OutputClaimError):
                run()
            assert snapshot(workspace) == before
    if overwrite:
        assert pipeline._best_frozen_eval_key is None and not loop._eval_started


def test_overwrite_removes_what_the_new_run_does_not_write(workspace):
    matched_pipeline("out/policy.pt").run()
    stale = ["policy.best.pt", "policy.best.pt.meta.json", "policy.clean_frozen_eval.csv", "policy.clean_runs/x/log"]
    for name in stale:
        write("out/" + name)
    write("out/unrelated.pt")
    matched_pipeline("out/policy.pt", overwrite=True, eval_every=0).run()
    assert {name for name in os.listdir("out") if not name.endswith(".run_claim")} == {
        "policy.pt", "policy.clean_episodes.csv", "policy.clean_provenance.jsonl", "unrelated.pt"}


@pytest.mark.parametrize("executor", ["matched", "junction"])
def test_a_pipeline_runs_once_at_a_time(executor, workspace, monkeypatch):
    """A second run() of the same instance must not release the claim of the first one."""
    def build():
        if executor == "matched":
            return matched_pipeline("out/policy.pt", overwrite=True)
        return junction_pipeline("out/policy.pt", isolated_output_dir="out", overwrite=True)

    pipeline = build()
    training, finish = threading.Event(), threading.Event()
    save = pipeline.trainer.save_checkpoint

    def blocked_save(path):
        assert finish.is_set() or not training.is_set(), "a second run got as far as the first one"
        training.set()
        assert finish.wait(60)
        save(path)

    monkeypatch.setattr(pipeline.trainer, "save_checkpoint", blocked_save)
    others = [pipeline.run, pipeline.claim_output_paths, pipeline.release_output_claims]
    if executor == "matched":
        loop = CleanTrainingLoop(pipeline)
        others += [loop.run, loop.claim_output_paths]
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(pipeline.run)
        try:
            assert training.wait(60)
            if executor == "matched":
                write("out/policy.clean_provenance.jsonl", "entries of the live run")
            before, claim = snapshot(workspace), pipeline._active_claim
            for other in others:
                with pytest.raises(OutputClaimError, match="already running"):
                    other()
                assert pipeline._outputs_claimed is True and pipeline._active_claim is claim
                with pytest.raises(OutputClaimError, match="active run"):
                    build().run()
            assert snapshot(workspace) == before
        finally:
            finish.set()
        first.result(60)
    assert not pipeline._outputs_claimed and pipeline._active_claim is None
    pipeline.run()  # The instance is usable again.
    build().run()


# ==========================================================================
# Directories
# ==========================================================================
@pytest.mark.parametrize("option", ["--model-output", "--best-model-output"])
@pytest.mark.parametrize("arm", [["--reward-mode", "clean"], []])
@pytest.mark.parametrize("linked", [False, True])
def test_command_line_never_replaces_a_directory_with_a_file(option, arm, linked, workspace, capsys):
    write("existing_dir/keep.txt")
    if linked:
        os.symlink("existing_dir", "link")
    before = snapshot(workspace)
    arguments = {"--model-output": "a.pt", option: "link" if linked else "existing_dir"}
    message = refused(capsys, *arm, "--overwrite", *(word for pair in arguments.items() for word in pair))
    assert "is a directory" in message
    assert snapshot(workspace) == before


@pytest.mark.parametrize("target", ["a.pt", "a.best.pt", "a.best.pt.meta.json", "a.clean_episodes.csv"])
def test_a_run_never_replaces_a_directory_with_a_file(target, workspace):
    pipeline = matched_pipeline("a.pt", overwrite=True)
    write("a.clean_provenance.jsonl")
    write(target + "/keep.txt")  # Newer than the plan of the pipeline.
    before = snapshot(workspace)
    with pytest.raises((ValueError, OutputClaimError), match="is a directory"):
        pipeline.run()
    with pytest.raises(ValueError, match="is a directory"):
        matched_pipeline("a.pt", overwrite=True)
    assert snapshot(workspace) == before


def test_a_directory_that_appears_after_the_plan_is_refused(workspace):
    claims, outputs = matched_plan("out/a.pt")
    write("out/a.pt/keep.txt")
    write("out/a.best.pt")
    before = snapshot(workspace)
    with pytest.raises(OutputClaimError, match="is a directory"):
        claim_outputs(claims, outputs, {}, overwrite=True)
    with pytest.raises(OutputClaimError, match="is a directory"):
        purge_outputs(["out/a.best.pt", "out/a.pt"])
    with pytest.raises(OutputClaimError, match="is a directory"):  # Allowing one does not allow what contains it.
        purge_outputs(["out"], dir_paths=["out/a.pt"])
    assert snapshot(workspace) == before, "not even the file is deleted"
    purge_outputs(["out/a.best.pt", "out/a.pt"], dir_paths=["out/a.pt"])
    assert os.listdir("out") == []


# ==========================================================================
# Provenance
# ==========================================================================
@pytest.mark.parametrize("sumocfg, net", [
    (ORIGINAL, ORIGINAL_NET), pytest.param(FIXED, FIXED_NET, marks=needs_fixed_map)])
def test_provenance_identifies_the_run(sumocfg, net, workspace):
    matched_pipeline("out/policy.pt", sumocfg, run_name="R1", episodes=1, num_target_vehicles=8,
                     num_random_vehicles=4).run()
    expected = {"net_sha256": sha256_file(net), "train_seed": 101, "reward_mode": "clean",
                "eta_estimator_version": ETA_ESTIMATOR_VERSION, "run_name": "R1", "route_executor": "matched"}
    with open("out/policy.clean_provenance.jsonl") as handle:
        first = json.loads(handle.readline())
    assert (first["purpose"], first["episode"], first["status"]) == ("train", 0, "ok")
    for record in (first, describe_checkpoint("out/policy.pt")["training"],
                   json.loads(Path("out/policy.pt.run_claim").read_text())):
        assert {name: record[name] for name in expected} == expected


# ==========================================================================
# Junction executor
# ==========================================================================
@pytest.mark.parametrize("sumocfg", [ORIGINAL, pytest.param(FIXED, marks=needs_fixed_map)])
@pytest.mark.parametrize("fast", [True, False])
def test_isolated_junction_run_leaves_the_configuration_alone(sumocfg, fast, workspace):
    before = snapshot(workspace)

    def build(seed):
        return RLTrainingPipeline(
            sumocfg, "run/{}/policy.pt".format(seed), episodes=0, eval_every=1, run_seed=seed, target_pattern=2,
            num_target_vehicles=8, num_random_vehicles=4, fast_training_profile=fast,
            isolated_output_dir="run/{}".format(seed))

    pipelines = [build(seed) for seed in (1, 2)]
    assert snapshot(workspace) == before, "nothing is written before the claim"
    demand = [set(pipeline.generate_episode_vehicles(7)) for pipeline in pipelines]
    assert demand[0] == demand[1] and len(demand[0]) == 8
    for seed, pipeline in zip((1, 2), pipelines):
        pipeline.run()
        runtime = workspace / "run" / str(seed) / "runtime"
        assert {"trips.trips.xml", "routes.rou.xml", "run.sumocfg", "rl_episode_metrics.csv",
                "rl_frozen_eval_metrics.csv"} <= set(os.listdir(runtime))
        config = ET.parse(pipeline.runtime_sumocfg_path).getroot()
        assert os.path.samefile(config.find(".//route-files").get("value"), runtime / "routes.rou.xml")
        assert os.path.samefile(config.find(".//net-file").get("value"),
                                os.path.join(pipeline.sumocfg_dir, pipeline.net_file))
        assert all(os.path.dirname(node.get("value")) == "" for node in config.iterfind("output/*"))
    after = snapshot(workspace)
    assert {name: digest for name, digest in after.items() if not name.startswith("run/")} == before
    with pytest.raises(OutputClaimError):
        build(1).run()
    assert snapshot(workspace) == after


def test_isolation_does_not_change_the_demand(workspace):
    shared, isolated = (RLTrainingPipeline(
        ORIGINAL, name + "/policy.pt", target_pattern=2, num_target_vehicles=8, num_random_vehicles=4,
        isolated_output_dir=directory, overwrite=directory is None) for name, directory in (("a", None), ("b", "b")))
    for pipeline in (shared, isolated):
        pipeline.generate_episode_vehicles(7)

    def vehicles(path):
        return [(v.get("id"), v.get("depart"), v.find("route").get("edges")) for v in ET.parse(path).iter("vehicle")]

    assert vehicles("configurations/rou/str_sumo_nyc.rou.xml") == vehicles("b/runtime/routes.rou.xml")


def test_a_runtime_directory_has_one_owner(workspace):
    os.makedirs("shared")
    Path("shared/runtime.run_claim").write_text("{}")  # Another run started, but has no directory yet.
    pipeline = RLTrainingPipeline(ORIGINAL, "mine/policy.pt", episodes=0, isolated_output_dir="shared")
    with pytest.raises(OutputClaimError, match="runtime.run_claim"):
        pipeline.run()
    assert not os.path.exists("mine") and os.listdir("shared") == ["runtime.run_claim"]


def test_a_runtime_directory_and_what_is_in_it_have_one_owner(workspace):
    """Neither run may write inside, or delete, the directory of the other one, even with overwrite."""
    owner = junction_pipeline("run/policy.pt", isolated_output_dir="run", overwrite=True)
    owner.claim_output_paths()
    before = snapshot(workspace)
    for name in ("routes.rou.xml", "rl_episode_metrics.csv"):
        with pytest.raises(OutputClaimError):
            matched_pipeline("run/runtime/" + name, overwrite=True).run()
    assert snapshot(workspace) == before
    owner.release_output_claims()

    with claim_outputs(*matched_plan("other/runtime/policy.pt"), {}):
        with pytest.raises(OutputClaimError, match="another run"):
            junction_pipeline("other/j.pt", isolated_output_dir="other", overwrite=True).run()
        assert Path("other/runtime/policy.pt.run_claim").exists() and not Path("other/j.pt").exists()


def test_overwrite_empties_the_runtime_directory_but_keeps_its_claims(workspace):
    def build(**options):
        return junction_pipeline("run/policy.pt", isolated_output_dir="run", **options)

    build().run()
    stale = ["policy.best.pt", "policy.best.pt.meta.json", "policy.frozen_eval_current.pt",
             "runtime/rl_frozen_eval_metrics.csv", "runtime/tripinfo.xml", "runtime/deeper/file"]
    for name in stale:
        write("run/" + name)
    second = build(overwrite=True)
    second.claim_output_paths()
    markers = {path for path in snapshot(workspace) if path.endswith(".run_claim")}
    assert markers == {os.path.relpath(path, workspace) for path in second._claims}
    with pytest.raises(OutputClaimError, match="active run"):
        build(overwrite=True).run()
    second.run()
    assert not [name for name in [*stale, "runtime/deeper"] if os.path.lexists("run/" + name)]
    assert Path("run/policy.pt").exists() and Path("run/runtime/run.sumocfg").exists()


@pytest.mark.parametrize("fast", [True, False])
def test_unnamed_junction_runs_exclude_each_other(fast, workspace):
    before = snapshot(workspace)
    first, second = (junction_pipeline(name, fast_training_profile=fast, overwrite=True) for name in ("a.pt", "b.pt"))
    careful = junction_pipeline("c.pt", fast_training_profile=fast)
    assert snapshot(workspace) == before, "building a pipeline writes nothing"
    for start in (careful.run, lambda: careful.generate_episode_vehicles(7)):
        with pytest.raises(OutputClaimError, match="str_sumo_nyc.rou.xml"):
            start()
    assert snapshot(workspace) == before

    first.generate_episode_vehicles(7)
    during = snapshot(workspace)
    for start in (second.run, lambda: second.generate_episode_vehicles(8)):
        with pytest.raises(OutputClaimError, match="active run"):
            start()
    assert snapshot(workspace) == during
    first.release_output_claims()
    second.run()
    assert Path("b.pt").exists()
    config = "configurations/myconfig.fast.sumocfg" if fast else ORIGINAL
    assert second.runtime_sumocfg_path == os.path.abspath(config)
    assert ET.parse(config).getroot().find(".//net-file") is not None


@pytest.mark.parametrize("fast", [True, False])
def test_overwriting_an_unnamed_junction_run_keeps_the_inputs(fast, workspace):
    for name in ("a.best.pt", "a.best.pt.meta.json", "a.frozen_eval_current.pt"):
        write(name)
    before = snapshot(workspace)
    junction_pipeline("a.pt", fast_training_profile=fast, overwrite=True).run()
    after = snapshot(workspace)
    gone = {"a.best.pt", "a.best.pt.meta.json", "a.frozen_eval_current.pt", "configurations/rl_frozen_eval_metrics.csv"}
    if not fast:
        gone |= {"configurations/trips.trips.xml", "configurations/test_dump.xml"}
    assert before.keys() - after.keys() == gone
    changed = {name for name in before.keys() & after.keys() if before[name] != after[name]}
    assert changed == {"configurations/rl_episode_metrics.csv"} | (
        {"configurations/myconfig.fast.sumocfg"} if fast else set())


def test_claims_follow_the_working_directory(workspace):
    """The demand generator writes trips.trips.xml to the working directory of the moment."""
    pipeline = RLTrainingPipeline(
        str(workspace / ORIGINAL), str(workspace / "a.pt"), episodes=0, target_pattern=2, num_target_vehicles=8,
        num_random_vehicles=4, overwrite=True)
    os.makedirs("elsewhere")
    os.chdir("elsewhere")
    pipeline.generate_episode_vehicles(7)
    pipeline.release_output_claims()
    assert set(os.listdir()) == {"trips.trips.xml", "trips.trips.xml.run_claim"}
    assert (workspace / "trips.trips.xml").read_text() == "old demand"
    assert not (workspace / "trips.trips.xml.run_claim").exists()


def test_shared_records_of_the_junction_executor(workspace):
    shared = {"frozen_eval_model", "episodes", "eval", "route_file", "trips_file"}
    assert set(junction_records("a.pt", ORIGINAL, None, fast_mode=True)) == shared | {"runtime_sumocfg"}
    records = junction_records("a.pt", ORIGINAL, None, fast_mode=False)
    assert set(records) == shared | {"tripinfo", "sumo_output_0"}
    assert os.path.samefile(records["sumo_output_0"], "configurations/test_dump.xml")
    assert os.path.samefile(records["route_file"], "configurations/rou/str_sumo_nyc.rou.xml")
    os.chdir("configurations")  # Then the demand and SUMO's output are the same file, as they always were.
    records = junction_records("a.pt", "myconfig.sumocfg", None, fast_mode=False)
    planned_outputs("a.pt", "b.pt", records)


AFFIXES = '<output-prefix value="px_"/><output-suffix value="_sx"/>'


def configure_outputs(xml):
    """Replace the outputs of the SUMO config of the workspace."""
    config = Path(ORIGINAL)
    text = config.read_text()
    assert text.count('<netstate-dump value="test_dump.xml" />') == 1
    config.write_text(text.replace('<netstate-dump value="test_dump.xml" />', xml))


def test_every_output_of_the_sumo_config_is_claimed_once(workspace):
    configure_outputs(
        AFFIXES + '<netstate-dump value="sub/test_dump.xml"/><netstate-dump.precision value="3"/>'
        '<fcd-output.filter-edges.input-file value="edges.txt"/><summary-output value=""/>'
        '<tripinfo-output value="trips.trips.xml"/><fcd-output value="./sub/test_dump.xml"/>'
        '<queue-output value="q.xml"/><stop-output value="stdout"/><link-output value="/dev/null"/>'
        '<write-license value="true"/><save-state.times value="1,2"/><save-state.files value="s1.xml.gz, sub/s2.xml"/>')
    records = junction_records("a.pt", ORIGINAL, None, fast_mode=False, decision_debug_csv="dbg.csv")
    planned_outputs("a.pt", "b.pt", records)
    extra = {os.path.normpath(path) for name, path in records.items()
             if name.startswith("sumo_output_") or name in ("tripinfo", "decision_debug_csv")}
    assert extra == {"configurations/" + name for name in (
        "sub/px_test_dump_sx.xml", "px_trips.trips_sx.xml", "px_q_sx.xml", "px_s1_sx.xml.gz", "sub/px_s2_sx.xml",
        "dbg.csv")}
    claimed = {os.path.basename(path) for path in records.values()}
    assert not claimed & {"3", "edges.txt", "true", "test_dump.xml", "stdout", "null"}

    fast = junction_records("a.pt", ORIGINAL, None, fast_mode=True, decision_debug_csv="dbg.csv")
    assert not [name for name in fast if name.startswith("sumo_output_") or name == "decision_debug_csv"]
    for name, expected in (("dbg.csv", "run/runtime/dbg.csv"), ("/tmp/dbg.csv", "/tmp/dbg.csv")):
        records = junction_records("run/a.pt", ORIGINAL, "run", fast_mode=False, decision_debug_csv=name)
        assert records["decision_debug_csv"] == expected
        assert not [name for name in records if name.startswith("sumo_output_")]


def test_output_file_tags_are_those_of_sumo():
    """Every FILE option of the output section with its synonyms, except the files that SUMO reads."""
    sumo = Path(os.environ["SUMO_HOME"]) / "bin" / "sumo"
    template = subprocess.run([str(sumo), "--save-template", "stdout"], capture_output=True, text=True, check=True)
    section = template.stdout[template.stdout.index("<output>"):template.stdout.index("</output>") + 9]
    tags = set()
    for node in ET.fromstring(section):
        if node.get("type") == "FILE" and not node.tag.endswith(".input-file"):
            tags |= {node.tag, *node.get("synonymes", "").split()}
    assert SUMO_OUTPUT_FILE_TAGS == tags


@pytest.mark.parametrize("name", [
    "sub/d.xml", "trips.trips.xml", "d.xml.gz", "a.b.xml", "a.bbbb.xml", "a.bbbbb.xml", "a.json", "a.parquet",
    "a_1.00.xml.gz", "noext", "x.y/noext", ".hid"])
def test_affixes_are_applied_like_sumo_does(name, tmp_path):
    """Compared with the file that SUMO writes, for an output of the config and one of the command line."""
    expected = {"sub/d.xml": "sub/px_d_sx.xml", "trips.trips.xml": "px_trips.trips_sx.xml",
                "d.xml.gz": "px_d_sx.xml.gz", "a.b.xml": "px_a_sx.b.xml", "x.y/noext": "x.y/px_noext_sx"}
    path = _apply_sumo_output_affixes(name, "px_", "_sx")
    assert path == expected.get(name, path)
    assert _apply_sumo_output_affixes(name, "", "") == name
    sumo = Path(os.environ["SUMO_HOME"]) / "bin" / "sumo"
    for directory, option in (("config", '<summary-output value="{}"/>'.format(name)), ("cli", "")):
        root = tmp_path / directory
        (root / name).parent.mkdir(parents=True)
        (root / "c.sumocfg").write_text(
            '<configuration><input><net-file value="{}"/></input><output>{}</output><time><end value="1"/></time>'
            "</configuration>".format(REPO / ORIGINAL_NET, AFFIXES + option))
        arguments = [] if option else ["--tripinfo-output", str(root / name)]
        subprocess.run([str(sumo), "-c", str(root / "c.sumocfg"), "--no-step-log", "--no-warnings", *arguments],
                       capture_output=True, check=True)
        assert snapshot(root).keys() == {"c.sumocfg", path}


def test_overwrite_deletes_the_files_sumo_writes_and_no_others(workspace):
    configure_outputs(
        AFFIXES + '<netstate-dump value="sub/test_dump.xml"/><netstate-dump.precision value="3"/>'
        '<fcd-output.filter-edges.input-file value="edges.txt"/>')
    written = ["sub/px_test_dump_sx.xml", "px_trips.trips_sx.xml"]
    others = ["3", "edges.txt", "sub/test_dump.xml", "test_dump.xml", "trips.trips.xml"]
    for name in written + others:
        write("configurations/" + name, "old " + name)
    pipeline = junction_pipeline("a.pt", fast_training_profile=False, overwrite=True)
    pipeline.run()
    for name in written:
        assert not Path("configurations/" + name).exists()
        assert Path("configurations/" + name + ".run_claim").exists()
    for name in others:
        assert Path("configurations/" + name).read_text() == "old " + name
        assert not Path("configurations/" + name + ".run_claim").exists()


@pytest.mark.parametrize("xml", [
    '<output-prefix value="TIME_"/>', '<output-suffix value="_TIME"/>', '<output-prefix value="px_${PID}_"/>',
    '<output-suffix value="_${PID}"/>', '<fcd-output value="out_${PID}.xml"/>', '<fcd-output value="${UTC}.xml"/>',
    '<save-state.files value="a.xml,b_${PID}.xml"/>', '<fcd-output value="${SOME_DIR}/a.xml"/>',
    '<fcd-output value="a%5Fb/c.xml"/>', '<fcd-output value="~/a.xml"/>', '<output.compression value="gzip"/>', '<save-state.prefix value="state"/>',
    '<save-state.times value="5"/>', '<save-state.period value="5"/>',
    '<save-state.period value="2"/><save-state.times value="1"/><save-state.files value="a.xml"/>', '<vtk-output value="v"/>'])
def test_unpredictable_sumo_outputs_need_a_run_name(xml, workspace, capsys):
    configure_outputs('<netstate-dump value="sub/test_dump.xml"/>' + xml)
    before = snapshot(workspace)
    with pytest.raises(ValueError, match="--run-name"):
        junction_records("a.pt", ORIGINAL, None, fast_mode=False)
    with pytest.raises(ValueError, match="--run-name"):
        junction_pipeline("a.pt", fast_training_profile=False, overwrite=True).run()
    assert "--run-name" in refused(capsys, "--no-fast-mode", "--overwrite")
    assert snapshot(workspace) == before
    junction_records("a.pt", ORIGINAL, None, fast_mode=True)  # Has no outputs of SUMO.

    junction_records("run/a.pt", ORIGINAL, "run", fast_mode=False)
    assert resolve("--run-name", "J", "--no-fast-mode", executor="junction")[2]
    junction_pipeline("run/a.pt", isolated_output_dir="run", fast_training_profile=False).run()
    assert Path("run/a.pt").exists()
    after = snapshot(workspace)
    assert {name: digest for name, digest in after.items() if not name.startswith("run/")} == before


@pytest.mark.parametrize("xml", [
    '<output-prefix value="other/"/>', '<output-prefix value="../"/>', '<output-suffix value="/other"/>',
    '<output-prefix value="a\\b"/>', '<output-prefix value=".."/>', '<output-suffix value="a\\b"/>',
    '<output-suffix value=".."/>', '<output-prefix value="..%2F"/>', '<output-suffix value="%2Fother"/>',
    '<output-prefix value="~"/>', '<output-prefix value="a~b"/>', '<output-suffix value="~"/>',
    '<output-suffix value="a~b"/>', '<netstate-dump value="a~b.xml"/>', '<netstate-dump value="out_${PID}.xml"/>'])
def test_unnamed_runs_refuse_affixes_with_a_path_and_variables(xml, workspace):
    configure_outputs(xml)
    before = snapshot(workspace)
    with pytest.raises(ValueError, match="--run-name"):
        junction_pipeline("a.pt", fast_training_profile=False, overwrite=True).run()
    assert snapshot(workspace) == before


@pytest.mark.parametrize("tag, bad, safe", [
    ("fcd-output", "%2Fbad.xml", "ok.xml"), ("fcd-output", "a~b.xml", "ok.xml"),
    ("fcd-output", "${PID}.xml", "ok.xml"), ("save-state.files", "a.xml,%2Fb.xml", "ok.xml"),
    ("output-prefix", "TIME_", "px_"), ("output-prefix", "%2F", "px_"), ("output-prefix", "../", "px_"),
    ("output-suffix", "_TIME", "_sx"), ("output-suffix", "a~b", "_sx"), ("output-suffix", "/x", "_sx"),
    ("output.compression", "gzip", ""), ("save-state.prefix", "state", ""), ("save-state.period", "5", "-1"),
    ("save-state.times", "5", ""), ("vtk-output", "v", "")])
def test_unnamed_runs_check_every_duplicate_of_a_sumo_output_option(tag, bad, safe, workspace, capsys):
    """A safe option must not hide an unsafe one with the same tag, whichever comes first."""
    good = Path(ORIGINAL).read_text()
    for values in ((bad, safe), (safe, bad)):
        Path(ORIGINAL).write_text(good)
        configure_outputs("".join('<{} value="{}"/>'.format(tag, value) for value in values))
        before = snapshot(workspace)
        with pytest.raises(ValueError, match="--run-name"):
            junction_records("a.pt", ORIGINAL, None, fast_mode=False)
        with pytest.raises(ValueError, match="--run-name"):
            junction_pipeline("a.pt", fast_training_profile=False, overwrite=True).run()
        assert "--run-name" in refused(capsys, "--no-fast-mode", "--overwrite")
        assert snapshot(workspace) == before


@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_duplicates_of_affixes_do_not_count(empty_first, workspace):
    """SUMO ignores them."""
    empty = '<output-prefix value=""/><output-suffix value=""/>'
    configure_outputs((empty + AFFIXES if empty_first else AFFIXES + empty) + '<fcd-output value="ok.xml"/>')
    records = junction_records("a.pt", ORIGINAL, None, fast_mode=False)
    assert {os.path.basename(path) for name, path in records.items()
            if name.startswith("sumo_output_") or name == "tripinfo"} == {"px_ok_sx.xml", "px_trips.trips_sx.xml"}


NETSTATE = '<netstate-dump value="sub/test_dump.xml"/>'


@pytest.mark.parametrize("xml", [
    NETSTATE + '<output-prefix value="../"/>', NETSTATE + '<output-suffix value="/../x"/>',
    NETSTATE + '<output-prefix value="other/"/>', NETSTATE + '<output-suffix value="/other"/>',
    NETSTATE + '<output-prefix value="a\\b"/>', NETSTATE + '<output-suffix value=".."/>',
    NETSTATE + '<output-prefix value="${ESCAPE}"/>', NETSTATE + '<output-suffix value="${ESCAPE}"/>',
    NETSTATE + '<output-prefix value="~"/>', NETSTATE + '<output-suffix value="~"/>',
    NETSTATE + '<output-prefix value="a~b"/>', NETSTATE + '<output-suffix value="a~b"/>',
    NETSTATE + '<output-prefix value="..%2F"/>', NETSTATE + '<output-suffix value="%2Fother"/>',
    '<netstate-dump value="sub/"/>', '<netstate-dump value="."/>', '<netstate-dump value="sub/.."/>',
    '<save-state.files value="a.xml,sub/.."/>', '<save-state.prefix value="../"/>',
    '<netstate-dump value="${ESCAPE}a.xml"/>', '<netstate-dump value="~a.xml"/>', '<netstate-dump value="a~b.xml"/>',
    '<netstate-dump value="..%2Fa.xml"/>', '<netstate-dump value="%24{ESCAPE}a.xml"/>'])
def test_isolated_runs_refuse_outputs_that_leave_their_directory(xml, workspace, capsys, monkeypatch):
    monkeypatch.setenv("ESCAPE", "../")
    configure_outputs(xml)
    before = snapshot(workspace)
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="Isolated run cannot use"):
            junction_pipeline("run/a.pt", isolated_output_dir="run", fast_training_profile=False,
                              overwrite=overwrite).run()
    assert "Isolated run cannot use" in refused(capsys, "--run-name", "J", "--no-fast-mode")
    assert snapshot(workspace) == before and not os.path.exists("run") and not os.path.exists("runs")
    junction_pipeline("run/a.pt", isolated_output_dir="run", fast_training_profile=True).run()  # Fast mode has no outputs of SUMO.

    # The config may change after the pipeline was built. An earlier run's files survive the refusal.
    good = Path(ORIGINAL).read_text()
    Path(ORIGINAL).write_text(good.replace(xml, NETSTATE))
    late = junction_pipeline("late/a.pt", isolated_output_dir="late", fast_training_profile=False, overwrite=True)
    late.run()
    Path(ORIGINAL).write_text(good)
    before = snapshot(workspace)
    with pytest.raises(ValueError, match="Isolated run cannot use"):
        late.run()
    with pytest.raises(ValueError, match="Isolated run cannot use"):
        late._write_runtime_sumocfg()
    assert snapshot(workspace) == before


def test_sumo_writes_the_outputs_of_an_isolated_run_into_its_directory(workspace):
    """SUMO itself, with everything that the isolation allows and moves."""
    configure_outputs(
        '<output-prefix value="px_${PID}_"/><output-suffix value="_${PID}"/><save-state.times value="0,1"/>'
        '<netstate-dump value="../sub/out_${PID}.xml"/><summary-output value="/abs/${UTC}.xml"/>'
        '<save-state.files value="../s1.xml, ${SOME_DIR}/s2.xml"/>')
    pipeline = junction_pipeline("run/a.pt", isolated_output_dir="run", fast_training_profile=False)
    pipeline.claim_output_paths()
    pipeline.generate_episode_vehicles(7)
    before = snapshot(workspace)
    sumo = Path(os.environ["SUMO_HOME"]) / "bin" / "sumo"
    process = subprocess.Popen(
        [str(sumo), "-c", pipeline.runtime_sumocfg_path, "--end", "2", "--no-step-log", "--no-warnings"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    errors = process.communicate(timeout=60)[1]
    assert process.returncode == 0, errors
    new = snapshot(workspace).keys() - before.keys()
    assert len(new) == 4 and {os.path.dirname(name) for name in new} == {"run/runtime"}
    pid = process.pid
    assert {"run/runtime/px_{0}_{1}_{0}.xml".format(pid, name) for name in (
        "out_{}".format(pid), "s1", "s2")} < new
    pipeline.release_output_claims()


def test_isolated_runs_only_move_the_files_that_sumo_writes(workspace):
    settings = {"output-prefix": "TIME_", "output-suffix": "_${PID}", "netstate-dump.precision": "3",
                "fcd-output.filter-edges.input-file": "sub/edges.txt", "stop-output": "/dev/null",
                "link-output": "stdout", "summary-output": ""}
    moved = {"netstate-dump": ("sub/test_dump.xml", "test_dump.xml"), "queue-output": ("/abs/q.xml", "q.xml"),
             "save-state.files": ("sub/s1.xml, other/s2.xml", "s1.xml,s2.xml")}
    configure_outputs("".join('<{} value="{}"/>'.format(tag, value) for tag, value in [
        *settings.items(), *((tag, old) for tag, (old, _) in moved.items())]))
    pipeline = junction_pipeline("run/a.pt", isolated_output_dir="run", fast_training_profile=False)
    pipeline.run()
    written = {node.tag: node.get("value") for node in ET.parse(pipeline.runtime_sumocfg_path).iterfind("output/*")}
    assert written == {**settings, **{tag: new for tag, (_, new) in moved.items()}}


@pytest.mark.parametrize("name", ["test_dump.xml", "dbg.csv"])
def test_unnamed_junction_runs_claim_their_debug_outputs(name, workspace):
    """Only the file in question is in the way, so that no other shared file can cause the refusal."""
    for path in ("rou/str_sumo_nyc.rou.xml", "rl_episode_metrics.csv", "rl_frozen_eval_metrics.csv",
                 "trips.trips.xml", "test_dump.xml"):
        os.unlink("configurations/" + path)
    os.unlink("trips.trips.xml")
    path = "configurations/" + name

    def build(model, **options):
        return junction_pipeline(model, fast_training_profile=False, decision_debug_csv_path="dbg.csv", **options)

    write(path)
    with pytest.raises(OutputClaimError, match=name):
        build("a.pt").run()
    assert Path(path).read_text() == "old" and not Path("a.pt").exists()

    with claim_outputs([path + ".run_claim"], [path], {}, overwrite=True):
        with pytest.raises(OutputClaimError, match="active run.*" + name):
            build("a.pt", overwrite=True).run()
        assert Path(path).read_text() == "old"
    pipeline = build("a.pt", overwrite=True)
    for _ in range(2):  # The second time, the path must not get the directory twice.
        pipeline.run()
        assert Path("configurations/dbg.csv").read_text().startswith("episode,")
        assert not Path("configurations/configurations").exists()
    assert not Path("configurations/test_dump.xml").exists()


def test_isolated_runs_can_share_an_absolute_debug_file(workspace):
    debug = str(workspace / "shared" / "dbg.csv")
    first, second = (junction_pipeline(
        name + "/policy.pt", isolated_output_dir=name, fast_training_profile=False, decision_debug_csv_path=debug,
        overwrite=True) for name in ("a", "b"))
    first.claim_output_paths()
    with pytest.raises(OutputClaimError, match="active run.*dbg.csv"):
        second.run()
    assert not os.path.exists("b")
    first.release_output_claims()
    second.run()
    with pytest.raises(OutputClaimError, match="dbg.csv"):
        junction_pipeline("c/policy.pt", isolated_output_dir="c", fast_training_profile=False,
                          decision_debug_csv_path=debug).run()


def test_isolated_output_dir_is_only_for_the_junction_executor(workspace):
    with pytest.raises(ValueError, match="junction"):
        matched_pipeline("out/policy.pt", isolated_output_dir="out")


def test_command_line_trains_in_isolation(workspace):
    """One real episode and evaluation of the junction executor, with SUMO's debug outputs on."""
    before = snapshot(workspace)
    process = subprocess.run(
        [sys.executable, str(REPO / "train_rl.py"), "--run-name", "J", "--seed", "3", "--episodes", "1",
         "--num-target-vehicles", "8", "--num-random-vehicles", "4", "--eval-every", "1", "--eval-seeds", "6000",
         "--eval-stochastic-samples", "0", "--no-fast-mode"],
        cwd=workspace, capture_output=True, text=True, timeout=300)
    assert process.returncode == 0, process.stdout[-2000:] + process.stderr[-3000:]
    run_dir = workspace / "runs/train" / sha256_file(ORIGINAL_NET)[:8] / "J" / "seed3"
    assert {"policy.pt", "policy.best.pt", "policy.best.pt.meta.json", "policy.pt.run_claim"} <= set(os.listdir(run_dir))
    for name in ("rl_episode_metrics.csv", "rl_frozen_eval_metrics.csv"):
        with open(run_dir / "runtime" / name, newline="") as handle:
            assert len(list(csv.DictReader(handle))) == 1
    assert {"tripinfo.xml", "test_dump.xml"} <= set(os.listdir(run_dir / "runtime"))
    after = snapshot(workspace)
    assert {name: digest for name, digest in after.items() if not name.startswith("runs/")} == before
