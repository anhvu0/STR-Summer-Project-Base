"""--sumocfg and the network check of main.py, and tools/generate_results_report.py."""

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import eval_suite
from core.provenance import sha256_file
from tools import generate_results_report as report
from tools.stats_protocol import (
    DEFAULT_QUOTAS, GUARDRAIL_MARGINS, SEED_BLOCKS, FrozenSeeds, ScenarioInfo, freeze_seeds, pattern2_classifier)

REPO = Path(__file__).resolve().parent.parent
ORIGINAL_CFG = REPO / "configurations/myconfig.sumocfg"
FIXED_CFG = REPO / "configurations/fixed/myconfig_fixed.sumocfg"
ORIGINAL_NET = REPO / "configurations/maps/simple_nyc.net.xml"
FIXED_NET = REPO / "configurations/maps/simple_nyc_fixed.net.xml"
FIXED_CHECKPOINT = REPO / "configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt"


@pytest.fixture
def main(monkeypatch):
    monkeypatch.chdir(REPO)  # controller/MAPPOController.py reads the default config when imported.
    import main as module
    return module


# --------------------------------------------------------------------------
# --sumocfg
# --------------------------------------------------------------------------
def write_sumocfg(path, net, routes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<configuration><input><net-file value="{}"/><route-files value="{}"/></input>'
                    '</configuration>'.format(net, routes))
    return path


def test_sumocfg_paths_of_both_maps(main):
    assert main.resolve_sumocfg_paths(str(ORIGINAL_CFG)) == (
        str(ORIGINAL_NET), str(REPO / "configurations/rou/str_sumo_nyc.rou.xml"))
    assert main.resolve_sumocfg_paths(str(FIXED_CFG)) == (
        str(FIXED_NET), str(REPO / "configurations/fixed/rou/str_sumo_nyc_fixed.rou.xml"))
    assert main.resolve_sumocfg_paths(main.DEFAULT_SUMOCFG) == main.resolve_sumocfg_paths(ORIGINAL_CFG)


def test_sumocfg_paths_are_relative_to_the_config(main, tmp_path, monkeypatch):
    config = write_sumocfg(tmp_path / "a/b/run.sumocfg", "../maps/x.net.xml", "./rou/x.rou.xml")
    expected = str(tmp_path / "a/maps/x.net.xml"), str(tmp_path / "a/b/rou/x.rou.xml")
    assert main.resolve_sumocfg_paths(config) == expected
    monkeypatch.chdir(tmp_path / "a")
    assert main.resolve_sumocfg_paths("b/run.sumocfg") == expected

    absolute = write_sumocfg(tmp_path / "abs.sumocfg", tmp_path / "n.net.xml", "r.rou.xml")
    assert main.resolve_sumocfg_paths(absolute)[0] == str(tmp_path / "n.net.xml")
    with pytest.raises(ValueError, match="route-files"):
        main.resolve_sumocfg_paths(write_sumocfg(tmp_path / "two.sumocfg", "n.net.xml", "a.xml,b.xml"))


def test_parser_options(main):
    args = main.build_parser().parse_args([])
    assert (args.sumocfg, args.allow_net_mismatch) == ("./configurations/myconfig.sumocfg", False)
    args = main.build_parser().parse_args(["--sumocfg", "x.sumocfg", "--allow-net-mismatch"])
    assert (args.sumocfg, args.allow_net_mismatch) == ("x.sumocfg", True)


def assert_no_cli_globals(main):
    """The names that only exist when main.py runs as a script."""
    assert not hasattr(main, "init_connection_info") and not hasattr(main, "sumo_binary")


def test_no_function_reads_a_cli_global(main):
    functions = [value for value in vars(main).values()
                 if inspect.isfunction(value) and value.__module__ == main.__name__]
    assert {main.evaluate_legacy, main.test_mappo, main.test_dijkstra_policy, main.run_simulation} <= set(functions)
    for function in functions:
        used = set(function.__code__.co_names)
        assert not used & {"init_connection_info", "sumo_binary", "globals"}, function.__name__


def test_the_simulation_and_the_policy_use_the_selected_config(main, monkeypatch):
    """The legacy path must not fall back to the Original map anywhere."""
    assert_no_cli_globals(main)
    seen = {}

    class Stop(Exception):
        pass

    def runtime_config(path, fast_mode):
        seen["sumocfg"] = path
        raise Stop

    monkeypatch.setattr(main, "ConnectionInfo", lambda net: SimpleNamespace(net_filename=net))
    monkeypatch.setattr(main, "StrSumo", lambda *args: None)
    monkeypatch.setattr(main, "DijkstraPolicy", lambda info: None)
    monkeypatch.setattr(main, "MAPPOPolicy", lambda *args, **options: seen.update(net=options["net_xml_file"]))
    monkeypatch.setattr(main, "build_runtime_sumocfg", runtime_config)
    for call in (lambda **kw: main.test_dijkstra_policy({}, **kw), lambda **kw: main.test_mappo({}, "x.pt", **kw),
                 lambda **kw: main.run_simulation(None, {}, **kw)):
        with pytest.raises(Stop):
            call()
        assert seen["sumocfg"] == main.DEFAULT_SUMOCFG
        with pytest.raises(Stop):
            call(sumocfg_path=None)
        assert seen["sumocfg"] == main.DEFAULT_SUMOCFG
        with pytest.raises(Stop):
            call(sumocfg_path=str(FIXED_CFG))
        assert seen["sumocfg"] == str(FIXED_CFG)
    assert seen["net"] == str(FIXED_NET)
    with pytest.raises(Stop):
        main.test_mappo({}, "x.pt")
    assert seen["net"] == str(ORIGINAL_NET)


@pytest.mark.parametrize("config, net", [(ORIGINAL_CFG, ORIGINAL_NET), (FIXED_CFG, FIXED_NET)])
@pytest.mark.parametrize("fast_mode", [True, False])
def test_the_legacy_run_only_writes_to_a_temporary_directory(main, monkeypatch, config, net, fast_mode):
    """Real demand and a real runtime config; only SUMO and the controllers are replaced."""
    protected = [REPO / name for name in (
        "configurations/rou/str_sumo_nyc.rou.xml", "configurations/rou/str_sumo_nyc.rou.alt.xml",
        "configurations/fixed/rou/str_sumo_nyc_fixed.rou.xml", "configurations/myconfig.sumocfg",
        "configurations/myconfig.fast.sumocfg", "configurations/fixed/myconfig_fixed.sumocfg", "trips.trips.xml")]
    listing = [REPO, REPO / "configurations", REPO / "configurations/rou", REPO / "configurations/fixed",
               REPO / "configurations/fixed/rou"]

    def state():
        return ({p: (sha256_file(p), p.stat().st_mtime_ns) for p in protected if p.exists()},
                [sorted(os.listdir(directory)) for directory in listing])

    runs = []

    def start(command, **options):
        runtime = Path(command[command.index("-c") + 1])
        used_net, routes = main.resolve_sumocfg_paths(runtime)
        assert runtime.parent.name.startswith("str_main_legacy_") and Path(routes).parent == runtime.parent
        assert used_net == str(net)
        runs.append((runtime.parent, Path(routes).read_bytes()))

    assert_no_cli_globals(main)
    monkeypatch.setattr(main, "traci", SimpleNamespace(start=start, isLoaded=lambda: False))
    monkeypatch.setattr(main, "backend_name", lambda module: "traci")
    monkeypatch.setattr(main, "DijkstraPolicy", lambda *args: None)
    monkeypatch.setattr(main, "MAPPOPolicy", lambda *args, **options: None)
    monkeypatch.setattr(main, "StrSumo", lambda *args: SimpleNamespace(run=lambda **options: (10.0, 1, 0, {})))
    args = main.build_parser().parse_args([
        "--sumocfg", str(config), "--controlled-vehicles", "4", "--uncontrolled-vehicles", "3",
        "--fast-mode" if fast_mode else "--no-fast-mode"])
    before = state()
    main.evaluate_legacy(args, "x.pt", [4010, 4011])
    assert state() == before

    directories, routes = zip(*runs)
    assert directories[0] == directories[1] != directories[2] == directories[3], "one directory per seed"
    assert routes[0] == routes[1] != routes[2] == routes[3], "both controllers get the same demand"
    assert not any(directory.exists() for directory in directories)


def test_evaluate_legacy_after_a_plain_import(main, monkeypatch):
    """Only TraCI, StrSumo, the controllers and the demand are replaced."""
    assert_no_cli_globals(main)
    read_nets, infos, commands = [], [], []

    def read(net):
        read_nets.append(net)
        return SimpleNamespace(net_filename=net)

    def controller(vehicles_or_info, *args, **options):
        infos.append(args[0] if args else vehicles_or_info)

    def simulation(scheduler, info, vehicles):
        infos.append(info)
        return SimpleNamespace(run=lambda **options: (10.0, 1, 0, {"completion_rate": 1.0}))

    def generate_vehicles(self, controlled, uncontrolled, pattern, route_file, net_file, **options):
        assert net_file == read_nets[-1]
        Path(route_file).write_text("<routes/>")
        return [SimpleNamespace(vehicle_id=0, destination="d", start_time=0, deadline=1)]

    monkeypatch.setattr(main, "ConnectionInfo", read)
    monkeypatch.setattr(main, "checkBinary", lambda name: "/found/" + name)
    monkeypatch.setattr(main, "traci", SimpleNamespace(
        start=lambda command, **options: commands.append(command), isLoaded=lambda: False))
    monkeypatch.setattr(main, "backend_name", lambda module: "traci")
    monkeypatch.setattr(main, "DijkstraPolicy", controller)
    monkeypatch.setattr(main, "MAPPOPolicy", controller)
    monkeypatch.setattr(main, "StrSumo", simulation)
    monkeypatch.setattr(main.target_vehicles_generator, "__init__", lambda self, net: None)
    monkeypatch.setattr(main.target_vehicles_generator, "generate_vehicles", generate_vehicles)

    args = main.build_parser().parse_args(["--sumocfg", str(FIXED_CFG)])
    results = main.evaluate_legacy(args, "x.pt", [4010, 4011])
    assert {name: len(rows) for name, rows in results.items()} == {"Dijkstra": 2, "MAPPO": 2}
    assert read_nets == [str(FIXED_NET)], "the network is read once"
    assert len(infos) == 8 and all(info is infos[0] for info in infos)
    assert [command[0] for command in commands] == ["/found/sumo"] * 4

    main.evaluate_legacy(args, "x.pt", [4010], sumocfg_path=str(ORIGINAL_CFG))
    assert read_nets[1:] == [str(ORIGINAL_NET)]
    del args.sumocfg
    main.evaluate_legacy(args, "x.pt", [4010])
    assert read_nets[2:] == [str(ORIGINAL_NET)], "arguments without a config mean the default one"

    # Given values are used as they are.
    infos.clear()
    commands.clear()
    given = SimpleNamespace(net_filename=read_nets[-1])
    main.evaluate_legacy(args, "x.pt", [4010], connection_info=given, sumo_binary="/given/sumo")
    assert len(read_nets) == 3 and all(info is given for info in infos)
    assert [command[0] for command in commands] == ["/given/sumo"] * 2
    assert_no_cli_globals(main)


# --------------------------------------------------------------------------
# Network of the checkpoint
# --------------------------------------------------------------------------
def test_checkpoint_net_compatibility(main, tmp_path, capsys):
    net, other = tmp_path / "a.net.xml", tmp_path / "b.net.xml"
    net.write_text("<net/>")
    other.write_text("<net version='2'/>")
    info = {"path": "x.pt", "training": {"net_sha256": sha256_file(net)}}

    main.check_checkpoint_net_compatibility(info, net)
    with pytest.raises(ValueError) as error:
        main.check_checkpoint_net_compatibility(info, other)
    for part in (sha256_file(net), sha256_file(other), "--sumocfg configurations/fixed/myconfig_fixed.sumocfg",
                 "--allow-net-mismatch"):
        assert part in str(error.value)
    assert capsys.readouterr().out == ""
    main.check_checkpoint_net_compatibility(info, other, allow_mismatch=True)
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("info", [{}, {"training": None}, {"training": {}}, {"training": {"net_sha256": ""}}])
def test_legacy_checkpoints_without_a_net_hash_pass(main, info):
    main.check_checkpoint_net_compatibility(info, ORIGINAL_NET)


@pytest.mark.skipif(not FIXED_CHECKPOINT.exists(), reason="the Fixed NYC checkpoint is not in this checkout")
def test_fixed_checkpoint_only_runs_on_the_fixed_map(main):
    info = main.describe_checkpoint(str(FIXED_CHECKPOINT))
    main.check_checkpoint_net_compatibility(info, FIXED_NET)
    with pytest.raises(ValueError, match="allow-net-mismatch"):
        main.check_checkpoint_net_compatibility(info, ORIGINAL_NET)

    def prepare(*net, options=()):
        args = main.build_parser().parse_args(["--checkpoint", str(FIXED_CHECKPOINT), *options])
        return main.prepare_evaluation(args, args.model_path, *net)

    assert prepare(str(FIXED_NET))
    assert prepare(str(ORIGINAL_NET), options=["--allow-net-mismatch"])
    with pytest.raises(ValueError, match="allow-net-mismatch"):
        prepare(str(ORIGINAL_NET))
    # Without a network, that of --sumocfg counts.
    assert prepare(options=["--sumocfg", str(FIXED_CFG)])
    with pytest.raises(ValueError, match="allow-net-mismatch"):
        prepare()


def test_prepare_evaluation_checks_the_network_of_the_config(main, monkeypatch):
    info = {"path": "x.pt", "has_run_config": True, "executor": "junction",
            "training": {"net_sha256": sha256_file(FIXED_NET)}}
    monkeypatch.setattr(main, "announce_checkpoint", lambda *args, **options: info)

    def prepare(**options):
        args = SimpleNamespace(seed=4010, seeds="", model_path="x.pt", use_ledger=None, **options)
        return main.prepare_evaluation(args, "x.pt")

    assert prepare(sumocfg=str(FIXED_CFG)) == [4010]
    assert prepare(sumocfg=str(ORIGINAL_CFG), allow_net_mismatch=True) == [4010]
    with pytest.raises(ValueError, match="allow-net-mismatch"):
        prepare(sumocfg=str(ORIGINAL_CFG))
    assert prepare() == [4010], "callers without a config are not checked"


def test_evaluate_with_ledger_uses_the_config_of_the_arguments(main, monkeypatch):
    class Stop(Exception):
        pass

    def read(net):
        read_nets.append(net)
        return SimpleNamespace(net_filename=net)

    def scenario(sumocfg, net, *args):
        seen.append((sumocfg, net))
        raise Stop

    read_nets, seen = [], []
    monkeypatch.setattr(main, "ConnectionInfo", read)
    monkeypatch.setattr(main, "Scenario", scenario)
    monkeypatch.setattr(main, "load_mappo_checkpoint", lambda path: (None, None, {}))
    monkeypatch.setattr(main.sumolib.net, "readNet", lambda *args, **options: None)
    assert_no_cli_globals(main)
    args = main.build_parser().parse_args(["--sumocfg", str(FIXED_CFG)])

    def evaluate(**options):
        with pytest.raises(Stop):
            main.evaluate_with_ledger(args, "x.pt", [4010], **options)
        return seen[-1]

    assert evaluate() == (str(FIXED_CFG), str(FIXED_NET)) and read_nets == [str(FIXED_NET)]
    assert evaluate(sumocfg_path=str(ORIGINAL_CFG)) == (str(ORIGINAL_CFG), str(ORIGINAL_NET))
    read_nets.clear()
    given = SimpleNamespace(net_filename=str(FIXED_NET))
    assert evaluate(connection_info=given) == (str(FIXED_CFG), str(FIXED_NET)) and read_nets == []


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
STRATUM_OF_SEED = {1: "M", 2: "M", 3: "L_2f", 4: "L_2f", 5: "L_1f", 6: "L_1f", 7: "X"}  # Offsets in the block.
TEST_DIR = "test_finalist_p2_F1F2"
DIRECTORY = {name: directory for name, _, directory, _ in report.PHASE1 + report.PHASE2}
ROOT = "<tmp_path>"  # Replaced by the temporary directory of each test.
NET = ROOT + "/fixed.net.xml"
SCREENING_SEEDS = (101, 102, 103)
CLAIM_DRAWS = 200


def checkpoint_path(name, train_seed):
    """Those of TEST exist, see the fixture payloads(). Those of VAL-compare need not."""
    return "{}/{}/seed{}/policy.best.pt".format(
        ROOT if name == "TEST" else "runs/train/none", report.IDENTITIES[name].run_name, train_seed)


def interface_hash(identity):
    return "-".join(map(str, (identity.finalist, identity.schema, identity.live_eta)))


def result_rows(arm, cost, name, train_seeds=(0,)):
    """Rows of one arm in the input ``name``: "TEST" or a VAL-compare arm."""
    identity, rows = report.IDENTITIES[name], []
    first = 40000 if name == "TEST" else 32000
    for train_seed in train_seeds:
        for seed, stratum in STRATUM_OF_SEED.items():
            for replicate in range(3 if stratum.startswith("L_") else 1):  # As in eval_suite.plan_runs().
                value = 9999.0 if stratum == "X" else cost + 10.0 * seed + 40.0 * replicate + train_seed % 100
                rows.append({
                    "arm": arm, "scenario_seed": first + seed, "sumo_replicate": replicate, "train_seed": train_seed,
                    "stratum": stratum, "destination": "d{}".format(seed), "problems": [],
                    "manifest_sha256": "manifest{}".format(first + seed),
                    "interface_hash": interface_hash(identity) if arm == "L*" else "reference",
                    "run": {"finalist": identity.finalist, "net": NET,
                            "checkpoint": checkpoint_path(name, train_seed) if arm == "L*" else None},
                    "rules": {"switch_gain_s": 15.0 if "F3" in identity.finalist else 0.0,
                              "first_meaningful_branch": "F2" in identity.finalist},
                    "eta_settings": {},
                    "mean_cost": value, "mean_cost_ts1": value, "mean_cost_ts2": value, "p90": 2 * value,
                    "teleports": cost / 100, "bg_delay": cost / 4, "stalled_veh_s": 100 * cost,
                    "unfinished": cost / 1e6, "clean_arrivals": 0.99})
    return rows


@pytest.fixture(scope="module")
def pristine():
    """The nine payloads by run directory, as JSON."""
    results = result_rows("L*", 400, "TEST", train_seeds=(1, 2, 3, 4, 5))
    for index, arm in enumerate(list(report.ARM_LABELS)[1:]):
        results += result_rows(arm, 500 + 20 * index, "TEST")
    claim = eval_suite.evaluate_claim(results, screening_seeds=SCREENING_SEEDS, draws=CLAIM_DRAWS)
    assert claim["claim_allowed"]
    payloads = {TEST_DIR: {"report": {"problems": [], "claim": claim}, "results": results}}
    for index, (name, directory) in enumerate(DIRECTORY.items()):
        payloads[directory] = {"report": {"problems": []}, "results":
                               result_rows("L*", 450 + index, name, SCREENING_SEEDS) + result_rows("A4*", 500, name)}
    return json.dumps(payloads)


def describe(path):
    """What describe_checkpoint() says about a checkpoint RUN/seedN/policy.best.pt, for files without weights."""
    run_name, seed = Path(path).parts[-3:-1]
    identity, = {identity for identity in report.IDENTITIES.values() if identity.run_name == run_name}
    return {"sha256": sha256_file(path), "schema": identity.schema, "live_eta": identity.live_eta,
            "first_meaningful_branch": "F2" in identity.finalist, "f3_cadence": "F3" in identity.finalist,
            "interface_hash": interface_hash(identity), "training": {
                "run_name": run_name, "train_seed": int(seed[len("seed"):]), "reward_mode": identity.reward_mode,
                "net_sha256": sha256_file(Path(path).parents[2] / "fixed.net.xml")}}


@pytest.fixture
def payloads(pristine, tmp_path, monkeypatch):
    """The payloads, with their network, TEST checkpoints and record of the TEST opening on disk."""
    loaded = json.loads(pristine.replace(ROOT, str(tmp_path)))
    (tmp_path / "fixed.net.xml").write_text("<net/>")
    results = loaded[TEST_DIR]["results"]
    checkpoints = sorted({r["run"]["checkpoint"] for r in results if r["arm"] == "L*"})
    for path in map(Path, checkpoints):
        path.parent.mkdir(parents=True)
        path.write_text("weights of " + path.parent.name)
    # Written by hand: the block is spent, so record_test_opening() refuses it.
    block = SEED_BLOCKS["TEST"]
    (tmp_path / "test_lock.json").write_text(json.dumps({"openings": [{
        "block": block.name, "first": block.first, "last": block.last, "opened_at": "2026-12-25T00:00:00+00:00",
        "details": {"mode": "finalist", "arms": sorted({r["arm"] for r in results}), "runs": len(results),
                    "checkpoints": {path: sha256_file(path) for path in checkpoints}}}]}))
    monkeypatch.setattr(report, "describe_checkpoint", describe)
    return loaded


@pytest.fixture
def generate(tmp_path):
    """Write the payloads and run the report. Returns its output directory.

    The dummy network has no frozen scenarios, see strict_design() for the tests of that check.
    """
    def run(payloads, *options):
        for directory, payload in payloads.items():
            (tmp_path / "runs" / directory).mkdir(parents=True)
            (tmp_path / "runs" / directory / "results.json").write_text(json.dumps(payload))
        assert report.main(["--runs-dir", str(tmp_path / "runs"), "--output-dir", str(tmp_path / "figures"),
                            "--test-lock", str(tmp_path / "test_lock.json"), "--claim-draws", str(CLAIM_DRAWS),
                            "--bootstrap-draws", "100", "--allow-custom-seeds", *options]) == 0
        return tmp_path / "figures"
    return run


def validate(payloads, tmp_path, allow_custom_seeds=True):
    report.validate_inputs(
        payloads[TEST_DIR], {name: payloads[directory] for name, directory in DIRECTORY.items()},
        tmp_path / "test_lock.json", SCREENING_SEEDS, CLAIM_DRAWS, allow_custom_seeds=allow_custom_seeds)


def test_report_writes_all_figures_and_tables(payloads, generate):
    output = generate(payloads)
    figures = sorted(output.glob("*.png"))
    assert [p.name for p in figures] == [
        "fig1_locked_test_arms.png", "fig2_locked_test_strata_and_seeds.png",
        "fig3_locked_test_guardrails.png", "fig4_ablation_progression.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10000 for p in figures)

    tables = json.loads((output / "summary_tables.json").read_text())
    assert (tables["claim_bootstrap_draws"], tables["per_seed_bootstrap_draws"]) == (200, 100)
    assert "bootstrap_draws" not in tables
    test = tables["locked_test"]
    assert (test["scenarios"], test["weighted_scenarios"]) == (7, 6)
    learned, matched = test["arms"]["L*"], test["arms"]["A4*"]
    # Scenario means plus the mean training seed, 3. The three replicates of L_2f add 40 on average.
    assert learned["stratum_mean_cost"]["M"] == pytest.approx(418)
    assert learned["stratum_mean_cost"]["L_2f"] == pytest.approx(478)
    assert learned["mean_cost"] - matched["mean_cost"] == pytest.approx(test["claim"]["estimate"], abs=1e-2)
    assert test["claim"]["estimate"] == pytest.approx(-117)
    assert test["claim"]["claim_allowed"] is True
    assert test["per_seed"]["L* - A4*"]["1"]["estimate"] == pytest.approx(-119)
    assert set(tables["val_compare"]["arms"]) == set(DIRECTORY)
    assert tables["val_compare"]["scenarios"] == 6


def rows_of(payloads, directory, arm="L*"):
    return [r for r in payloads[directory]["results"] if r["arm"] == arm]


def substitute(target, source):
    def change(payloads):
        payloads[DIRECTORY[target]] = payloads[DIRECTORY[source]]
    return change


def substitute_with_renamed_checkpoints(payloads):
    substitute("P2_F2F3", "P2_F1F2F3")(payloads)
    payloads[DIRECTORY["P2_F2F3"]] = json.loads(
        json.dumps(payloads[DIRECTORY["P2_F2F3"]]).replace("/P2_F1F2F3/", "/P2_F2F3/"))


def drop(directory, **selection):
    def change(payloads):
        results = payloads[directory]["results"]
        payloads[directory]["results"] = [r for r in results if any(r[k] != v for k, v in selection.items())]
        assert len(payloads[directory]["results"]) < len(results)
    return change


def set_rows(directory, arm="L*", run=None, **values):
    def change(payloads):
        for r in rows_of(payloads, directory, arm):
            r.update(values)
            r["run"].update(run or {})
    return change


def set_one_row(directory, **values):
    return lambda payloads: rows_of(payloads, directory)[0].update(values)


def set_scenario(directory, seed, **values):
    def change(payloads):
        for r in payloads[directory]["results"]:
            if r["scenario_seed"] == seed:
                r.update(values)
    return change


def replace_replicate(directory, seed, old, new):
    """For every arm and training seed, so that the pairs stay complete."""
    def change(payloads):
        rows = [r for r in payloads[directory]["results"]
                if (r["scenario_seed"], r["sumo_replicate"]) == (seed, old)]
        assert rows
        for r in rows:
            r["sumo_replicate"] = new
    return change


def in_all_screens(change, *args, **options):
    def change_all(payloads):
        for directory in DIRECTORY.values():
            change(directory, *args, **options)(payloads)
    return change_all


def use_missing_network(payloads):
    for payload in payloads.values():
        for r in payload["results"]:
            r["run"]["net"] = "configurations/maps/missing.net.xml"


def reverse_ts1(payloads):
    for r in rows_of(payloads, TEST_DIR):
        r["mean_cost_ts1"] += 1000.0


def use_last_checkpoint(payloads):
    """policy.pt instead of the recorded policy.best.pt, for one training seed."""
    for r in rows_of(payloads, TEST_DIR):
        if r["train_seed"] == 1:
            r["run"]["checkpoint"] = r["run"]["checkpoint"].replace("policy.best.pt", "policy.pt")


def set_claim(*path, value):
    def change(payloads):
        entry = payloads[TEST_DIR]["report"]["claim"]
        for key in path[:-1]:
            entry = entry[key]
        assert entry[path[-1]] != value
        entry[path[-1]] = value
    return change


def shift_seeds(directory, offset):
    def change(payloads):
        for r in payloads[directory]["results"]:
            r["scenario_seed"] += offset
    return change


def duplicate_a_run(payloads):
    payloads[TEST_DIR]["results"].append(rows_of(payloads, TEST_DIR, "A3")[0])


VAL_DIR = DIRECTORY["P2_F1F3"]


@pytest.mark.parametrize("change, message", [
    # Networks and scenarios.
    (set_rows(VAL_DIR, run={"net": "configurations/maps/simple_nyc.net.xml"}), "different networks"),
    (use_missing_network, "network .*missing.net.xml, which does not exist"),
    (set_rows(VAL_DIR, run={"net": "configurations/maps/missing.net.xml"}), "missing.net.xml, which does not exist"),
    (set_one_row(VAL_DIR, problems=["S1"]), "run with problems"),
    (set_one_row(VAL_DIR, manifest_sha256="other"), "different demand manifest"),
    (set_one_row(TEST_DIR, p90=None), "without .*p90"),
    # One stratum and destination per scenario.
    (set_one_row(TEST_DIR, stratum="X"), r"TEST has a run of scenario 40001 with .*'M'.*, but another has .*'X'"),
    (set_one_row(VAL_DIR, stratum="X"), r"P2_F1F3 has a run of scenario 32001 with .*'X'.*, but another has .*'M'"),
    (set_one_row(VAL_DIR, destination="d9"), r"P2_F1F3 has a run of scenario 32001 with .*'d9'"),
    (set_one_row(TEST_DIR, stratum=None), "scenario 40001 without a stratum or destination"),
    (set_scenario(VAL_DIR, 32002, destination="d9"), r"has a run of scenario 32002 with .*, but another has"),
    # SUMO replicates.
    (replace_replicate(TEST_DIR, 40003, 2, 3),
     r"TEST: scenario 40003 of stratum L_2f .*\[0, 1, 2\], found \[0, 1, 3\]"),
    (in_all_screens(replace_replicate, 32005, 2, 3), r"scenario 32005 of stratum L_1f .*found \[0, 1, 3\]"),
    (in_all_screens(drop, scenario_seed=32005, sumo_replicate=2), r"scenario 32005 of stratum L_1f .*found \[0, 1\]"),
    (replace_replicate(TEST_DIR, 40001, 0, 1), r"scenario 40001 of stratum M .*\[0\], found \[1\]"),
    (replace_replicate(TEST_DIR, 40007, 0, 1), r"scenario 40007 of stratum X .*\[0\], found \[1\]"),
    (shift_seeds(TEST_DIR, -8000), "TEST has scenario seed 32001 of block VAL-compare"),
    (shift_seeds(VAL_DIR, 8000), "P2_F1F3 has scenario seed 40001 of block TEST"),
    (shift_seeds(VAL_DIR, -32000), "of block None"),
    (shift_seeds(VAL_DIR, 100), "covers other scenarios"),
    # Coverage.
    (drop(TEST_DIR, arm="A3", scenario_seed=40002), r"A3 .*incomplete coverage"),
    (drop(TEST_DIR, arm="A3", scenario_seed=40003, sumo_replicate=1), r"A3 .*incomplete coverage"),
    (drop(TEST_DIR, arm="A2m", scenario_seed=40007), r"A2m .*incomplete coverage"),
    (drop(TEST_DIR, arm="A0-leg"), "lacks the arms .*A0-leg"),
    (drop(TEST_DIR, train_seed=3, scenario_seed=40002), r"L\* \(training seed 3\) has incomplete"),
    (drop(VAL_DIR, arm="A4*", scenario_seed=32002), r"A4\* .*incomplete coverage"),
    (drop(VAL_DIR, train_seed=102, scenario_seed=32002), r"L\* \(training seed 102\) has incomplete"),
    (drop(VAL_DIR, train_seed=102, scenario_seed=32007), r"L\* \(training seed 102\) has incomplete"),
    (drop(VAL_DIR, scenario_seed=32007), "covers other scenarios"),
    (drop(VAL_DIR, train_seed=102), r"P2_F1F3 should have the screening seeds \[101, 102, 103\], found \[101, 103\]"),
    (in_all_screens(drop, train_seed=103), r"should have the screening seeds .*, found \[101, 102\]"),
    (duplicate_a_run, "duplicate runs"),
    # Record of the TEST opening.
    (drop(TEST_DIR, scenario_seed=40007), r"TEST has 154 runs, but .*test_lock.json records 165"),
    (drop(TEST_DIR, scenario_seed=40002), r"TEST has 154 runs, but .*test_lock.json records 165"),
    (use_last_checkpoint, r"TEST has the L\* checkpoints .*/policy.pt.* records"),
    # Identity.
    (substitute("P1_L0", "P1_R1"), "P1_L0 needs checkpoints of the run P1_L0, found .*P1_R1"),
    (substitute("P2_F2F3", "P2_F1F2F3"), "P2_F2F3 needs checkpoints of the run P2_F2F3, found .*P2_F1F2F3"),
    (substitute_with_renamed_checkpoints, "should have a different interface hash"),
    (substitute("P2_F1F2", "P2_F1F3"), "P2_F1F2 should have the rules F1F2"),
    (set_one_row(VAL_DIR, interface_hash="other"), "one interface hash"),
    (set_rows(VAL_DIR, rules={"first_meaningful_branch": False, "switch_gain_s": 0.0}), "switch_gain_s"),
    (set_rows(VAL_DIR, run={"checkpoint": None}), "without a checkpoint"),
    (set_rows(VAL_DIR, run={"checkpoint": "runs/P2_F1F3/x.pt"}), "use the same checkpoint"),
    # Claim.
    (set_claim("primary", "estimate", value=-117.001), r"\W1 difference.* primary\.estimate: stored -117.001"),
    (set_claim("primary", "lower", value=-500.0), r"\W1 difference.* primary\.lower"),
    (set_claim("primary", "upper", value=1.0), r"\W1 difference.* primary\.upper"),
    (set_claim("primary", "p_value", value=0.5), r"\W1 difference.* primary\.p_value"),
    (set_claim("primary", "stratum_means", "M", value=0.0), r"\W1 difference.* primary\.stratum_means\.M"),
    (set_claim("primary", "stratum_scenarios", "M", value=9), r"\W1 difference.* primary\.stratum_scenarios\.M"),
    (set_claim("primary", "train_seed_means", "3", value=0.0), r"\W1 difference.* primary\.train_seed_means\.3"),
    (set_claim("seed_t_upper", value=-1.0), r"\W1 difference.* seed_t_upper"),
    (set_claim("category", value="EQUIVALENT"), r"\W1 difference.* category"),
    (set_claim("train_seeds", value=[1, 2, 3, 4]), r"\W1 difference.* train_seeds"),
    (set_claim("claim_allowed", value=False), r"\W1 difference.* claim_allowed"),
    (set_claim("claim_blockers", value=["x"]), r"\W1 difference.* claim_blockers"),
    (set_claim("s11_passed", value=False), r"\W1 difference.* s11_passed"),
    (set_claim("all_guardrails_passed", value=False), r"\W1 difference.* all_guardrails_passed"),
    (set_claim("any_guardrail_failed", value=True), r"\W1 difference.* any_guardrail_failed"),
    (set_claim("sign_survives", "TS1", value=False), r"\W1 difference.* sign_survives\.TS1"),
    (set_claim("sign_survives", "TS2", value=False), r"\W1 difference.* sign_survives\.TS2"),
    (set_claim("guardrails", "p90", "status", value="FAILED"), r"\W1 difference.* guardrails\.p90\.status"),
    (set_claim("guardrails", "p90", "p_adjusted", value=0.9),
     r"\W1 difference.* guardrails\.p90\.p_adjusted: stored 0.9, recomputed 0.0"),
    (set_rows(TEST_DIR, teleports=4.5), r"guardrails\.teleports\.estimate"),
    (set_rows(TEST_DIR, unfinished=5e-4), r"guardrails\.unfinished\.estimate"),
    (reverse_ts1, r"sign_survives\.TS1: stored True, recomputed False.*TS1 estimate below zero"),
    (set_rows(TEST_DIR, arm="A4*", rules={"first_meaningful_branch": False, "switch_gain_s": 0.0}),
     r"claim_allowed: stored True, recomputed False.*matched reference verified"),
])
def test_report_refuses_unsuitable_inputs(payloads, generate, tmp_path, change, message):
    change(payloads)
    with pytest.raises(ValueError, match=message):
        generate(payloads)
    assert not (tmp_path / "figures").exists(), "nothing is written before the inputs are accepted"


def test_the_claim_needs_its_own_draws_and_screening_seeds(payloads, generate, tmp_path):
    test = payloads[TEST_DIR]
    report.check_claim(test, SCREENING_SEEDS, CLAIM_DRAWS)
    with pytest.raises(ValueError, match="with 300 draws"):
        report.check_claim(test, SCREENING_SEEDS, 300)
    with pytest.raises(ValueError, match="fresh confirmation seeds verified"):
        report.check_claim(test, (1, 2, 3), CLAIM_DRAWS)
    with pytest.raises(ValueError, match="should have the screening seeds"):
        generate(payloads, "--screening-seeds", "101", "102")
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("metric", list(GUARDRAIL_MARGINS))
@pytest.mark.parametrize("key", ["estimate", "lower", "upper", "margin", "p_adjusted"])
def test_every_guardrail_number_is_recomputed(payloads, metric, key):
    entry = payloads[TEST_DIR]["report"]["claim"]["guardrails"][metric]
    stored = entry[key]
    entry[key] = stored + 1e-7
    report.check_claim(payloads[TEST_DIR], SCREENING_SEEDS, CLAIM_DRAWS)
    for value in (stored - 1e-5, float("nan"), None):
        entry[key] = value
        with pytest.raises(ValueError, match=r"\W1 difference.* guardrails\.{}\.{}: ".format(metric, key)):
            report.check_claim(payloads[TEST_DIR], SCREENING_SEEDS, CLAIM_DRAWS)
    del entry[key]
    with pytest.raises(ValueError, match=r"guardrails\.{}\.{}: only in the recomputed".format(metric, key)):
        report.check_claim(payloads[TEST_DIR], SCREENING_SEEDS, CLAIM_DRAWS)


def test_the_test_checkpoints_must_be_the_recorded_files(payloads, tmp_path):
    validate(payloads, tmp_path)
    checkpoint = tmp_path / "P2_F1F2_confirm/seed3/policy.best.pt"
    checkpoint.write_text("weights of policy.pt")
    with pytest.raises(ValueError, match="seed3/policy.best.pt has SHA-256 " + sha256_file(checkpoint)):
        validate(payloads, tmp_path)
    checkpoint.unlink()
    with pytest.raises(ValueError, match="seed3/policy.best.pt does not exist"):
        validate(payloads, tmp_path)


def test_the_record_of_the_test_opening_is_required(payloads, tmp_path):
    path = tmp_path / "test_lock.json"
    lock = json.loads(path.read_text())
    opening, = lock["openings"]

    def refused(message, *openings):
        path.write_text(json.dumps({"openings": openings}))
        with pytest.raises(ValueError, match=message):
            validate(payloads, tmp_path)

    refused("one opening of the TEST block, found 0")
    refused("one opening of the TEST block, found 0", dict(opening, block="TEST-50000-50999"))
    refused("one opening of the TEST block, found 2", opening, opening)
    refused("does not record the .*runs", dict(opening, details={"arms": [], "checkpoints": {}}))
    refused("TEST has the arms", dict(opening, details=dict(opening["details"], arms=["L*", "A4*"])))
    for mode in ("attribution", None):
        refused("records the mode {} for the TEST run, expected finalist".format(mode),
                dict(opening, details=dict(opening["details"], mode=mode)))
    refused(r"TEST has 1 scenario seeds outside the opened block 40002-44999 .*\[40001\]", dict(opening, first=40002))
    refused(r"TEST has 2 scenario seeds outside the opened block 40000-40005 .*\[40006, 40007\]",
            dict(opening, last=40005))
    # Even with the right number of runs, TEST needs the stress scenarios.
    drop(TEST_DIR, scenario_seed=40007)(payloads)
    refused("TEST should have the strata .*'X'.*, found",
            dict(opening, details=dict(opening["details"], runs=len(payloads[TEST_DIR]["results"]))))
    path.unlink()
    with pytest.raises(FileNotFoundError, match="--test-lock"):
        validate(payloads, tmp_path)


@pytest.fixture
def strict_design(payloads, tmp_path, monkeypatch):
    """The scenarios of the payloads as the frozen design of the dummy network, whose path is checked."""
    def classifier(net):
        assert net == str(tmp_path / "fixed.net.xml")
        return lambda seed: ScenarioInfo("d{}".format(seed % 1000), STRATUM_OF_SEED[seed % 1000])

    def freeze(classify, quotas):
        assert quotas == {block: DEFAULT_QUOTAS[block] for block in ("TEST", "VAL-compare")}
        return FrozenSeeds({block: tuple((SEED_BLOCKS[block].first + offset, *classify(offset))
                                         for offset in STRATUM_OF_SEED) for block in quotas})

    monkeypatch.setattr(report, "pattern2_classifier", classifier)
    monkeypatch.setattr(report, "freeze_seeds", freeze)


@pytest.mark.parametrize("change, message", [
    (replace_replicate(TEST_DIR, 40003, 2, 3), r"found \[0, 1, 3\]"),
    (in_all_screens(replace_replicate, 32003, 2, 3), r"found \[0, 1, 3\]"),
    (in_all_screens(drop, scenario_seed=32001),
     r"P1_L0 should have the 7 frozen scenarios of VAL-compare, found 6: 1 missing, such as \[32001\]"),
    (set_one_row(TEST_DIR, stratum="X"), "another has"),
    (set_one_row(VAL_DIR, stratum="X"), "another has"),
    # Consistent changes, which only the frozen design reveals.
    (in_all_screens(set_scenario, 32001, stratum="X"),
     r"P1_L0: scenario 32001 has .*'X', 'd1'.*, but its seed draws .*'M', 'd1'"),
    (set_scenario(TEST_DIR, 40001, stratum="X"), r"TEST: scenario 40001 has .*'X'.*, but its seed draws .*'M'"),
    (set_scenario(TEST_DIR, 40001, destination="d2"), r"TEST: scenario 40001 has .*'d2'.*, but its seed draws .*'d1'"),
    (in_all_screens(shift_seeds, 100), r"7 missing, such as .* and 7 not in the design, such as \[32101"),
])
def test_the_frozen_design_is_enforced_by_default(payloads, strict_design, tmp_path, change, message):
    validate(payloads, tmp_path, allow_custom_seeds=False)
    change(payloads)
    with pytest.raises(ValueError, match=message):
        validate(payloads, tmp_path, allow_custom_seeds=False)


@pytest.mark.parametrize("wrong, message", [
    ({"mode": "attribution"}, "records the mode attribution"),
    ({"first": 40002}, "outside the opened block 40002-44999"),
    ({"last": 40006}, "outside the opened block 40000-40006"),
])
def test_the_test_lock_is_enforced_by_default(payloads, strict_design, tmp_path, wrong, message):
    path = tmp_path / "test_lock.json"
    lock = json.loads(path.read_text())
    opening, = lock["openings"]
    for key, value in wrong.items():
        (opening["details"] if key == "mode" else opening)[key] = value
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match=message):
        validate(payloads, tmp_path, allow_custom_seeds=False)


def test_the_command_line_enforces_the_frozen_design(payloads, strict_design, generate, tmp_path):
    in_all_screens(drop, scenario_seed=32001)(payloads)
    generate(payloads)  # Passes --allow-custom-seeds and writes the inputs.
    with pytest.raises(ValueError, match="should have the 7 frozen scenarios of VAL-compare, found 6"):
        report.main(["--runs-dir", str(tmp_path / "runs"), "--output-dir", str(tmp_path / "strict"),
                     "--test-lock", str(tmp_path / "test_lock.json"), "--claim-draws", str(CLAIM_DRAWS)])
    assert not (tmp_path / "strict").exists()


def test_custom_seeds_must_be_allowed_explicitly():
    assert report.build_parser().parse_args([]).allow_custom_seeds is False
    assert inspect.signature(report.validate_inputs).parameters["allow_custom_seeds"].default is False
    assert inspect.signature(report.check_frozen_design).parameters["skip_frozen_design"].default is False


def test_the_frozen_design_of_the_fixed_map():
    """The real network and quotas, without simulation results."""
    classify = pattern2_classifier(str(FIXED_NET))
    frozen = freeze_seeds(classify, {block: DEFAULT_QUOTAS[block] for block in ("TEST", "VAL-compare")})

    def rows(block):
        return [{"scenario_seed": seed, "stratum": stratum, "destination": destination}
                for seed, destination, stratum in frozen.blocks[block]]

    def check(test=None, change=lambda screen: screen):
        report.check_frozen_design(test or rows("TEST"), {name: change(rows("VAL-compare")) for name in DIRECTORY},
                                   FIXED_NET)

    assert (len(rows("TEST")), len(rows("VAL-compare"))) == (410, 100)
    check()
    with pytest.raises(ValueError, match="P1_L0 should have the 100 frozen scenarios of VAL-compare, found 99"):
        check(change=lambda screen: screen[1:])
    with pytest.raises(ValueError, match="TEST should have the 410 frozen scenarios of TEST, found 409"):
        check(test=rows("TEST")[:-1])
    changed = rows("TEST")
    next(r for r in changed if r["stratum"] == "M")["stratum"] = "X"
    with pytest.raises(ValueError, match=r"has \(stratum, destination\) \('X', .*but its seed draws \('M', "):
        check(test=changed)
    report.check_frozen_design(changed, {}, FIXED_NET, skip_frozen_design=True)


@pytest.mark.parametrize("wrong", [
    {}, {"reward_mode": "clean"}, {"run_name": "P1_R1"}, {"train_seed": 9}, {"net_sha256": "other"},
    {"schema": "v2"}, {"live_eta": True}, {"first_meaningful_branch": True}, {"f3_cadence": True},
    {"interface_hash": "other"}])
def test_checkpoints_on_disk_must_match_their_arm(payloads, tmp_path, monkeypatch, wrong):
    """A path can be renamed, so the content of the checkpoint counts too."""
    checkpoint = tmp_path / "P1_L0/seed101/policy.best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("weights")
    for r in rows_of(payloads, DIRECTORY["P1_L0"]):
        if r["train_seed"] == 101:
            r["run"]["checkpoint"] = str(checkpoint)

    def describe_wrongly(path):
        info = describe(path)
        if Path(path) == checkpoint:
            for key, value in wrong.items():
                (info if key in info else info["training"])[key] = value
        return info

    monkeypatch.setattr(report, "describe_checkpoint", describe_wrongly)
    if not wrong:
        return validate(payloads, tmp_path)
    with pytest.raises(ValueError, match="not the expected checkpoint.*" + next(iter(wrong))):
        validate(payloads, tmp_path)


def test_summarize_test_refuses_a_foreign_claim(payloads):
    def summarize():
        return report.summarize_test(payloads[TEST_DIR], 100, SCREENING_SEEDS, CLAIM_DRAWS)

    assert summarize()["claim"]["claim_allowed"] is True
    payloads[TEST_DIR]["report"]["claim"]["primary"]["estimate"] -= 5
    with pytest.raises(ValueError, match="does not follow .*primary.estimate"):
        summarize()
    del payloads[TEST_DIR]["report"]["claim"]
    with pytest.raises(ValueError, match="no claim"):
        summarize()


def test_load_run_refuses_faulty_or_missing_files(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"report": {"problems": ["S1"]}, "results": []}))
    with pytest.raises(ValueError, match="unresolved problems"):
        report.load_run(path)
    with pytest.raises(FileNotFoundError, match="--runs-dir"):
        report.load_run(tmp_path / "missing.json")
