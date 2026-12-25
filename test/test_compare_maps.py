"""Cross-map comparison of finished runs, on small written run directories.

    PYTHONPATH=. .venv/bin/pytest test/test_compare_maps.py -q
"""

import copy
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

from core.demand_manifest import BACKGROUND, CONTROLLED, DEMAND_HASHES, DemandManifest, TripRecord
from core.provenance import sha256_file
from tools import compare_maps, eta_golden
from tools.compare_maps import COMMON_REQUESTS, ComparisonError
from tools.stats_protocol import NYC_WEIGHTS, PairedDifference, stratified_estimate

ORIG_NET, FIXED_NET = eta_golden.ORIGINAL_NET_SHA256, "b" * 64
TLS = "GS_42443676"
STRATA = {1: "L_2f", 2: "L_2f", 3: "L_1f", 4: "L_1f", 5: "M", 6: "M"}
RULES = {"epoch_edges": 5, "switch_gain_s": 0.0}


class Side:
    """Runs of one map, changed by a test before they are written."""

    def __init__(self, directory, net, demand_net=None, version="lane-group-3", cost=400.0):
        self.directory, self.net, self.demand_net, self.version, self.cost = directory, net, demand_net, version, cost
        self.runs, self.report = [], {"problems": []}

    def add(self, seed, arm="A3", replicate=0, cost=None, hash_seed=0, policy_seed=0, train_seed=0, teleports=2,
            checkpoint=None, live_eta=True):
        cost = self.cost + 10 * seed + replicate if cost is None else cost
        manifest = DemandManifest((
            TripRecord("0", BACKGROUND, "a", "b", 0.0, "M", seed),
            TripRecord("1", CONTROLLED, "a", "d%d" % seed, 0.5, STRATA.get(seed, "X"), seed)),
            seed, self.demand_net or self.net)
        run_id = "{}_s{}_r{}_p{}_h{}_t{}".format(arm, seed, replicate, policy_seed, hash_seed, train_seed)
        run = {"controlled": 1, "background": 1, "spawn_interval": 0.5, "pattern": 2, "horizon": 4000,
               "time_to_teleport": 300, "backend": "libsumo", "include_signal_delay": False, "calibrate": False}
        result = {
            "run": run, "run_id": run_id, "arm": arm, "scenario_seed": seed, "sumo_replicate": replicate,
            "policy_seed": policy_seed, "train_seed": train_seed, "hash_seed": hash_seed,
            "stratum": STRATA.get(seed, "X"), "destination": "d%d" % seed, "problems": [],
            "manifest_sha256": manifest.manifest_hash(), "trajectory_hash": "t%s%d%d" % (self.net[0], seed, replicate),
            "event_hash": "e", "rules": dict(RULES), "interface_hash": "interface under " + self.version,
            "interface_hash_by_eta_version": {v: "interface under " + v for v in ("lane-group-2", "lane-group-3")},
            "edge_embeddings_sha256": "embeddings", "trip_ledger_sha256": "ledger",
            "tls_green_s": {TLS: 700.0}, "main_green_s": {TLS: 300.0 if self.demand_net else 200.0},
            "tls_observed_s": {TLS: 1000.0},
            "eta_settings": {"include_signal_delay": False, "version": self.version},
            "background_routes_sha256": "bg", "controlled_init_routes_sha256": "init-" + arm,
            "controlled_deadlines_sha256": "deadlines", "route_file_order_sha256": "order-" + arm,
            "depart_defaults_sha256": "defaults",
            "mean_cost": cost, "mean_cost_ts1": cost - 5, "mean_cost_ts2": cost - 1, "p90": 2 * cost,
            "teleports": teleports, "stalled_veh_s": 100.0, "bg_delay": 20.0, "clean_arrivals": 0.9, "unfinished": 0.1}
        files = {"net": self.net, "checkpoint": checkpoint}
        if self.demand_net:
            files["demand_net"] = self.demand_net
            result.update(net_sha256=self.net, demand_net_sha256=self.demand_net)
        provenance = {
            "trajectory_hash": result["trajectory_hash"], "trip_ledger_sha256": "ledger", "file_hashes": files,
            "backend": "libsumo", "sumo_version": "1.27", "seeds": {"scenario": seed, "sumo": 100 * seed + replicate},
            "effective_options": {"step-length": "1", "default.departlane": "best_prob"},
            "extra": {"arm": {"name": arm}, "run_config": {
                "interface": {"live_eta": live_eta, "eta_estimator_version": self.version},
                "protocol": {"horizon": 4000, "net_sha256": self.net}}}}
        ledger = {"summary": {"problems": [], "manifest_sha256": result["manifest_sha256"],
                              CONTROLLED: {"teleport_reasons": {"jam": teleports} if teleports else {}}}}
        self.runs.append({"result": result, "provenance": provenance, "ledger": ledger, "manifest": manifest,
                          "routes": [["0", 0.0, "a b", ""], ["1", 0.5, "a d%d" % seed, ""]]})
        return self.runs[-1]

    def write(self, summary=True):
        self.directory.mkdir()
        for run in self.runs:
            folder = self.directory / run["result"]["run_id"]
            folder.mkdir()
            if run["routes"]:
                (folder / "routes.rou.xml").write_text("<routes>{}</routes>".format("".join(
                    '<vehicle id="{0}" depart="{1}" {3}><route edges="{2}"/></vehicle>'.format(*r)
                    for r in run["routes"])))
                run["provenance"]["file_hashes"].setdefault("routes", sha256_file(folder / "routes.rou.xml"))
            for name in compare_maps.RECORDED_TWICE:
                if name in run["result"]:
                    run["provenance"]["extra"].setdefault(name, run["result"][name])
            for name, key in (("result", "result"), ("provenance", "provenance"), ("trip_ledger", "ledger")):
                (folder / (name + ".json")).write_text(json.dumps(run[key]))
            run["manifest"].save(folder / "demand_manifest.json")
        if summary:
            (self.directory / "results.json").write_text(json.dumps(
                {"report": self.report, "results": [run["result"] for run in self.runs]}))
        return self.directory


@pytest.fixture
def sides(tmp_path):
    """Original, and Fixed with the demand of Original and 30 s less cost."""
    orig = Side(tmp_path / "orig", ORIG_NET)
    fixed = Side(tmp_path / "fixed", FIXED_NET, ORIG_NET, cost=370.0)
    for seed in STRATA:
        orig.add(seed)
        fixed.add(seed, teleports=0)
    return orig, fixed


def compare(sides, **options):
    orig, fixed = sides
    return compare_maps.compare(orig.write(), fixed.write(), draws=200, **options)


def refused(sides, match, **options):
    with pytest.raises(ComparisonError, match=match):
        compare(sides, **options)


# ==========================================================================
# Estimates
# ==========================================================================
class TestEstimates:
    def test_difference_levels_and_reasons(self, sides):
        report = compare(sides)
        entry = report["arms"]["A3"]
        cost = entry["metrics"]["mean_cost"]
        assert cost["estimate"] == pytest.approx(-30.0) and cost["fixed"] - cost["original"] == pytest.approx(-30.0)
        level = sum(NYC_WEIGHTS[h] * (400 + 10 * mean) for h, mean in (("L_2f", 1.5), ("L_1f", 3.5), ("M", 5.5)))
        assert cost["original"] == pytest.approx(level)
        assert cost["scenarios"] == 6 and report["pairs"] == 6
        assert set(entry["metrics"]) == set(compare_maps.METRICS)
        assert entry["metrics"]["teleports"]["estimate"] == entry["teleport_reasons"]["jam"]["estimate"] == -2
        assert report["route_evidence"] == {"hashes": 6} and report["warnings"] == []
        assert report["legacy_provenance"] is None

    def test_repeats_are_averaged_and_the_estimator_is_that_of_the_protocol(self, sides):
        orig, fixed = sides
        for replicate, change in ((1, -60), (2, 0)):
            orig.add(1, replicate=replicate, cost=500)
            fixed.add(1, replicate=replicate, cost=500 + change)
        cost = compare(sides)["arms"]["A3"]["metrics"]["mean_cost"]
        expected = stratified_estimate(
            [PairedDifference(-30.0, STRATA[s], "d%d" % s, s) for s in STRATA], draws=200)
        assert (cost["estimate"], cost["lower"], cost["upper"]) == pytest.approx(
            (expected.estimate, expected.lower, expected.upper))
        assert cost["scenarios"] == 6

    def test_stratum_x_and_missing_strata(self, sides):
        orig, fixed = sides
        orig.add(9, cost=0.0)
        fixed.add(9, cost=4000.0)
        orig.add(5, arm="A9")
        fixed.add(5, arm="A9")
        report = compare(sides)
        assert report["arms"]["A3"]["metrics"]["mean_cost"]["estimate"] == pytest.approx(-30.0)
        assert report["arms"]["A3"]["metrics"]["mean_cost"]["stress_mean"] == 4000.0
        assert any("strata without data" in w for w in report["arms"]["A9"]["metrics"]["mean_cost"]["warnings"])

    def test_missing_values_are_left_out_on_both_sides(self, sides):
        sides[1].runs[0]["result"]["bg_delay"] = None
        delay = compare(sides)["arms"]["A3"]["metrics"]["bg_delay"]
        assert delay["pairs_without_value"] == 1 and delay["scenarios"] == 5

    def test_training_seeds_stay_separate(self, tmp_path):
        orig = Side(tmp_path / "orig", ORIG_NET)
        fixed = Side(tmp_path / "fixed", FIXED_NET, ORIG_NET)
        for seed in STRATA:
            for k, change in ((11, -10), (12, -30)):
                if (seed, k) != (6, 12):
                    orig.add(seed, arm="L*", train_seed=k, cost=400, checkpoint="c%d" % k)
                    fixed.add(seed, arm="L*", train_seed=k, cost=400 + change, checkpoint="c%d" % k)
        cost = compare((orig, fixed))["arms"]["L*"]["metrics"]["mean_cost"]
        assert cost["train_seed_means"] == {"11": pytest.approx(-10), "12": pytest.approx(-30)}
        assert cost["scenarios_without_all_train_seeds"] == [6] and cost["scenarios"] == 5

    def test_command_line(self, sides, tmp_path, capsys):
        orig, fixed = sides
        argv = ["--orig-dir", str(orig.write()), "--fixed-dir", str(fixed.write()), "--draws", "100"]
        assert compare_maps.main(argv + ["--json", str(tmp_path / "out.json")]) == 0
        text = capsys.readouterr().out
        assert "mean_cost" in text and "-30.0" in text and "teleports: jam" in text and "Original" in text
        assert json.loads((tmp_path / "out.json").read_text())["pairs"] == 6
        with pytest.raises(SystemExit, match="REFUSED"):
            compare_maps.main(argv + ["--mode", "common-requests"])


# ==========================================================================
# Pairing
# ==========================================================================
class TestPairing:
    def test_hash_seed_is_part_of_the_key(self, sides):
        for side in sides:
            side.add(1, hash_seed=11)
        assert compare(sides)["pairs"] == 7

    def test_unpaired_runs_are_listed(self, sides):
        orig, fixed = sides
        orig.add(1, hash_seed=11)
        orig.add(2, replicate=1)
        fixed.add(3, policy_seed=2)
        report = compare(sides)
        assert report["pairs"] == 6 and len(report["unpaired_original"]) == 2
        assert "hash_seed=11" in report["unpaired_original"][0]
        assert "policy_seed=2" in report["unpaired_fixed"][0]
        assert "policy_seed=2" in compare_maps.format_report(report)

    def test_duplicate_keys(self, sides):
        copied = copy.deepcopy(sides[0].runs[0])
        copied["result"]["run_id"] += "_again"
        sides[0].runs.append(copied)
        refused(sides, "duplicate pair key")

    def test_one_destination_gives_no_interval(self, tmp_path):
        orig, fixed = Side(tmp_path / "o", ORIG_NET), Side(tmp_path / "f", FIXED_NET, ORIG_NET)
        orig.add(1)
        fixed.add(1)
        assert "too few destinations" in compare_maps.format_report(compare((orig, fixed)))

    def test_nothing_in_common(self, tmp_path):
        orig, fixed = Side(tmp_path / "o", ORIG_NET), Side(tmp_path / "f", FIXED_NET, ORIG_NET)
        orig.add(1)
        fixed.add(2)
        refused((orig, fixed), "no run in common")


# ==========================================================================
# Refusals
# ==========================================================================
class TestRefusals:
    def test_two_maps_on_one_side(self, sides):
        sides[0].net = "c" * 64
        sides[0].add(1, replicate=1)
        refused(sides, "2 different simulation nets")

    def test_the_same_map_on_both_sides(self, tmp_path):
        orig, fixed = Side(tmp_path / "o", ORIG_NET), Side(tmp_path / "f", ORIG_NET)
        orig.add(1)
        fixed.add(1)
        refused((orig, fixed), "same simulation net")

    @pytest.mark.parametrize("side", [0, 1])
    def test_failed_runs(self, sides, side):
        sides[side].runs[2]["result"]["problems"] = ["ledger: 3 trips unresolved"]
        refused(sides, "S1 or S2 failed")

    def test_problems_in_the_report_or_ledger(self, sides, tmp_path):
        sides[0].report["problems"] = ["not deterministic: A3"]
        refused(sides, "not deterministic")
        sides[0].report["problems"] = []
        sides[1].runs[0]["ledger"]["summary"]["problems"] = ["bad"]
        sides[0].directory, sides[1].directory = tmp_path / "o2", tmp_path / "f2"
        refused(sides, "does not reconcile")

    def test_nondeterministic_runs(self, sides):
        run = sides[0].add(1, hash_seed=11)
        run["result"]["trajectory_hash"] = run["provenance"]["trajectory_hash"] = "other"
        refused(sides, "not deterministic")

    def test_without_summary_every_folder_needs_a_result(self, sides):
        orig, fixed = sides
        orig.write(summary=False), fixed.write(summary=False)
        assert compare_maps.compare(orig.directory, fixed.directory, draws=50)["pairs"] == 6
        (fixed.directory / "crashed").mkdir()
        with pytest.raises(ComparisonError, match="without a result"):
            compare_maps.compare(orig.directory, fixed.directory, draws=50)

    def test_files_of_another_run(self, sides):
        sides[0].runs[0]["provenance"]["trajectory_hash"] = "other"
        refused(sides, "different runs")

    @pytest.mark.parametrize("name", ["controlled", "background", "spawn_interval", "horizon", "time_to_teleport",
                                      "backend", "include_signal_delay"])
    def test_run_settings(self, sides, name):
        sides[1].runs[0]["result"]["run"][name] = "other"
        refused(sides, "run." + name)

    @pytest.mark.parametrize("path, expected", [
        (("result", "rules", "switch_gain_s"), "rules.switch_gain_s"),
        (("result", "interface_hash"), "model interfaces"),
        (("provenance", "file_hashes", "checkpoint"), "checkpoint_sha256"),
        (("provenance", "seeds", "sumo"), "seed.sumo"),
        (("provenance", "extra", "run_config", "protocol", "horizon"), "protocol.horizon"),
        (("provenance", "extra", "run_config", "interface", "live_eta"), "interface.live_eta"),
        (("provenance", "effective_options", "default.departlane"), "option.default.departlane")])
    def test_other_settings(self, sides, path, expected):
        target = sides[1].runs[0]
        for name in path[:-1]:
            target = target[name]
        target[path[-1]] = "other"
        refused(sides, expected)


# ==========================================================================
# Demand
# ==========================================================================
class TestDemand:
    @pytest.mark.parametrize("name", DEMAND_HASHES)
    def test_demand_hashes_must_match(self, sides, name):
        sides[1].runs[0]["result"][name] = "other"
        refused(sides, name + " differs")

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("side", [0, 1])
    @pytest.mark.parametrize("name", DEMAND_HASHES)
    def test_one_missing_hash_is_refused(self, sides, name, side, legacy):
        """Also with the legacy flag: it is for runs without any of the hashes."""
        del sides[side].runs[0]["result"][name]
        refused(sides, name + " is not recorded", allow_legacy_orig_routes=legacy)

    @pytest.mark.parametrize("name", DEMAND_HASHES + ("edge_embeddings_sha256",))
    def test_result_and_provenance_must_agree(self, sides, name):
        sides[0].runs[0]["provenance"]["extra"][name] = "other"
        refused(sides, "two values of " + name)

    def test_manifest_must_match(self, sides):
        other = DemandManifest(sides[1].runs[0]["manifest"].trips[:1], 1, ORIG_NET)
        sides[1].runs[0]["manifest"] = other
        for part in (sides[1].runs[0]["result"], sides[1].runs[0]["ledger"]["summary"]):
            part["manifest_sha256"] = other.manifest_hash()
        refused(sides, "different demand manifests")

    def test_missing_hashes_are_refused_by_default(self, sides):
        make_legacy(sides[0], ledger=False)
        refused(sides, "background_routes_sha256 is not recorded")

    def requests(self, tmp_path):
        orig, fixed = Side(tmp_path / "orig", ORIG_NET), Side(tmp_path / "fixed", FIXED_NET)
        for side in (orig, fixed):
            for seed in STRATA:
                side.add(seed)
        return orig, fixed

    def test_common_requests(self, tmp_path):
        sides = self.requests(tmp_path)
        for run in sides[1].runs:
            run["result"]["background_routes_sha256"] = "rerouted"
        assert compare(sides, mode=COMMON_REQUESTS)["pairs"] == 6

    def test_common_requests_need_equal_trips(self, tmp_path):
        sides = self.requests(tmp_path)
        run = sides[1].runs[0]
        first, second = run["manifest"].trips
        run["manifest"] = DemandManifest((TripRecord(
            "0", BACKGROUND, "a", "b", 0.0, "M", 1, False, "dropped_by_duarouter"), second), 1, FIXED_NET)
        for part in (run["result"], run["ledger"]["summary"]):
            part["manifest_sha256"] = run["manifest"].manifest_hash()
        refused(sides, "trips differ", mode=COMMON_REQUESTS)

    def test_the_mode_must_match_the_runs(self, sides, tmp_path):
        refused(sides, "common-routes", mode=COMMON_REQUESTS)
        (tmp_path / "second").mkdir()
        refused(self.requests(tmp_path / "second"), "--demand-net")


def make_legacy(side, ledger=True):
    """Runs from before the demand hashes, green times and (with ``ledger``) the ledger hash."""
    names = DEMAND_HASHES + ("interface_hash_by_eta_version", "edge_embeddings_sha256") + compare_maps.SIGNAL_METRICS
    for run in side.runs:
        for name in names + (("trip_ledger_sha256",) if ledger else ()):
            del run["result"][name]
        if ledger:
            del run["provenance"]["trip_ledger_sha256"]
        run["provenance"]["effective_options"].pop("default.departlane")


# ==========================================================================
# Legacy Original runs
# ==========================================================================
class TestLegacyOriginal:
    def test_accepted_with_a_structured_note(self, sides):
        make_legacy(sides[0])
        report = compare(sides, allow_legacy_orig_routes=True)
        assert report["pairs"] == 6 and report["route_evidence"] == {compare_maps.EVIDENCE_FILES: 6}
        legacy = report["legacy_provenance"]
        assert legacy["original_runs"] == legacy["original_runs_without_trip_ledger_sha256"] == 6
        assert legacy["unrecorded_on_original"] == [
            "controlled_deadlines_sha256", "depart_defaults_sha256", "trip_ledger_sha256"]
        assert legacy["verified_from_route_files"] == [
            "background_routes", "controlled_init_routes", "route_file_order"]
        text = compare_maps.format_report(report)
        assert "LEGACY ORIGINAL" in text and "NOT verified" in text
        assert "unrecorded on legacy Original (6 of 6 pairs)" in text

    def test_flag_on_the_command_line(self, sides, capsys):
        make_legacy(sides[0])
        argv = ["--orig-dir", str(sides[0].write()), "--fixed-dir", str(sides[1].write()), "--draws", "50"]
        with pytest.raises(SystemExit, match="REFUSED"):
            compare_maps.main(argv)
        assert compare_maps.main(argv + ["--allow-legacy-orig-routes"]) == 0
        assert "LEGACY ORIGINAL" in capsys.readouterr().out

    def test_the_flag_changes_nothing_for_complete_runs(self, sides):
        report = compare(sides, allow_legacy_orig_routes=True)
        assert report["route_evidence"] == {"hashes": 6} and report["legacy_provenance"] is None

    def test_fixed_runs_are_never_legacy(self, sides):
        make_legacy(sides[0])
        make_legacy(sides[1])
        refused(sides, "Fixed run .* is not recorded", allow_legacy_orig_routes=True)

    @pytest.mark.parametrize("vehicle, column, value, expected", [
        (0, 2, "a c b", "background routes"), (1, 2, "a c", "controlled routes"),
        (0, 1, 0.25, "background routes"), (1, 1, 0.25, "controlled routes"),
        (0, 3, 'type="bus"', "background routes"), (1, 3, 'departLane="0"', "controlled routes"),
        (1, 3, 'departSpeed="max"', "controlled routes"), (1, 3, 'departPos="5"', "controlled routes")])
    def test_different_route_files(self, sides, vehicle, column, value, expected):
        make_legacy(sides[0])
        sides[0].runs[0]["routes"][vehicle][column] = value
        refused(sides, expected + " differ", allow_legacy_orig_routes=True)

    def test_different_order_across_classes(self, sides):
        make_legacy(sides[0])
        sides[0].runs[0]["routes"].reverse()
        refused(sides, "order of all vehicles", allow_legacy_orig_routes=True)

    @pytest.mark.parametrize("side", [0, 1])
    def test_route_file_missing_or_not_the_simulated_one(self, sides, side, tmp_path):
        make_legacy(sides[0])
        sides[side].runs[0]["provenance"]["file_hashes"]["routes"] = "other"
        refused(sides, "not the file that was simulated", allow_legacy_orig_routes=True)
        sides[side].runs[0]["routes"] = None
        sides[0].directory, sides[1].directory = tmp_path / "o2", tmp_path / "f2"
        refused(sides, "routes.rou.xml is missing", allow_legacy_orig_routes=True)

    def test_common_requests_only_miss_the_ledger_hash(self, tmp_path):
        sides = Side(tmp_path / "o", ORIG_NET), Side(tmp_path / "f", FIXED_NET)
        for side in sides:
            side.add(1)
        make_legacy(sides[0])
        report = compare(sides, mode=COMMON_REQUESTS, allow_legacy_orig_routes=True)
        assert report["legacy_provenance"]["unrecorded_on_original"] == ["trip_ledger_sha256"]


# ==========================================================================
# Ledger code and signals
# ==========================================================================
class TestLedgerCode:
    @staticmethod
    def set(run, value):
        for part in (run["result"], run["provenance"]):
            part["trip_ledger_sha256"] = value

    def test_must_match(self, sides):
        self.set(sides[1].runs[0], "other")
        refused(sides, "trip_ledger_sha256 differs")

    @pytest.mark.parametrize("side", [0, 1])
    def test_must_be_recorded(self, sides, side):
        """Even with the legacy flag, because the run has demand hashes and so is not legacy."""
        self.set(sides[side].runs[0], None)
        refused(sides, "trip_ledger_sha256 is not recorded", allow_legacy_orig_routes=True)

    def test_result_and_provenance_must_agree(self, sides):
        sides[0].runs[0]["result"]["trip_ledger_sha256"] = "other"
        refused(sides, "two values of trip_ledger_sha256")


class TestSignals:
    def test_green_times_are_compared(self, sides):
        report = compare(sides)
        entry = report["arms"]["A3"]["tls_green_s"]
        assert entry["notes"] == [] and list(entry["signals"]) == [TLS]
        assert entry["signals"][TLS]["main_green_s"]["estimate"] == pytest.approx(100.0)
        assert entry["signals"][TLS]["tls_green_s"]["original"] == pytest.approx(700.0)
        assert "main_green_s " + TLS in compare_maps.format_report(report)

    def test_runs_without_them_are_named(self, sides):
        for name in compare_maps.SIGNAL_METRICS:
            del sides[1].runs[0]["result"][name]
        entry = compare(sides)["arms"]["A3"]["tls_green_s"]
        assert entry["notes"] == ["unrecorded on Fixed (1 of 6 pairs)"]
        assert entry["signals"][TLS]["tls_green_s"]["scenarios"] == 5


# ==========================================================================
# ETA versions
# ==========================================================================
@pytest.fixture(scope="module")
def real_golden():
    return eta_golden.build_golden(eta_golden.ORIGINAL_NET)


def save_golden(path, payload):
    """With a valid hash of its own, which anyone can compute."""
    path.write_text(json.dumps(dict(payload, payload_sha256=eta_golden._digest(payload))))
    return path


class TestEtaVersions:
    def sides(self, tmp_path, old="lane-group-2", new="lane-group-3", **options):
        orig = Side(tmp_path / "orig", ORIG_NET, version=old)
        fixed = Side(tmp_path / "fixed", FIXED_NET, ORIG_NET, version=new)
        for side in (orig, fixed):
            for seed in STRATA:
                side.add(seed, **options)
        return orig, fixed

    def test_needs_the_golden_artifact(self, tmp_path):
        refused(self.sides(tmp_path), "lane-group-2 against lane-group-3 without")

    def test_accepted_with_the_artifact(self, tmp_path, real_golden):
        report = compare(self.sides(tmp_path), golden=save_golden(tmp_path / "g.json", real_golden))
        assert report["pairs"] == 6 and report["eta_versions"] == [("lane-group-2", "lane-group-3")]

    def test_the_published_artifact_is_accepted(self, tmp_path):
        published = REPO / "configurations/maps/eta_v2_v3_golden.json"
        assert compare(self.sides(tmp_path), golden=published)["pairs"] == 6

    def test_fabricated_artifact(self, tmp_path, real_golden):
        """One equal row per table and no configuration, with a correct hash of its own."""
        rows = {name: {"g": [(0.55).hex()] * 2} for name in eta_golden.TABLES}
        fabricated = {"schema_version": eta_golden.SCHEMA_VERSION, "orig_net_sha256": ORIG_NET,
                      "old_version": "lane-group-2", "new_version": "lane-group-3", "config": {}, "tables": rows}
        sides = self.sides(tmp_path)
        refused(sides, "LiveETAConfig", golden=save_golden(tmp_path / "g.json", fabricated))
        for change, expected in (
                ({"config": real_golden["config"]}, "another core/live_eta.py"),
                ({"config": real_golden["config"], "live_eta_sha256": real_golden["live_eta_sha256"]}, "incomplete")):
            with pytest.raises(ComparisonError, match=expected):
                compare_maps.compare(sides[0].directory, sides[1].directory,
                                     golden=save_golden(tmp_path / "g.json", {**fabricated, **change}))

    @pytest.mark.parametrize("change, expected", [
        (lambda p: p.update(orig_net_sha256="c" * 64), "another net"),
        (lambda p: p["config"].pop("saturation_flow"), "LiveETAConfig"),
        (lambda p: p["config"].update(saturation_flow=0.7), "LiveETAConfig"),
        (lambda p: p.pop("live_eta_sha256"), "another core/live_eta.py"),
        (lambda p: p["tables"].pop("mu0"), "exactly the tables"),
        (lambda p: p["tables"]["capacity"].popitem(), "incomplete: capacity needs the 203"),
        (lambda p: p["tables"]["discharge_rate"].popitem(), "incomplete: discharge_rate needs the 2072"),
        (lambda p: p["tables"]["mu0"].update(g=p["tables"]["mu0"].popitem()[1]), "incomplete: mu0 needs the 148"),
        (lambda p: next(iter(p["tables"]["mu0"].values())).__setitem__(1, (9.0).hex()), "mu0 differs for 1 entries"),
        (lambda p: next(iter(p["tables"]["mu0"].values())).__setitem__(slice(None), [(9.0).hex()] * 2),
         "mu0 has 1 values that the estimator does not give")])
    def test_invalid_artifact(self, real_golden, change, expected):
        payload = copy.deepcopy(real_golden)
        change(payload)
        payload["payload_sha256"] = eta_golden._digest(payload)
        with pytest.raises(eta_golden.GoldenError, match=expected):
            eta_golden.validate_golden(payload, ORIG_NET)

    def test_only_the_frozen_original_net(self, real_golden):
        payload = dict(real_golden, orig_net_sha256="c" * 64)
        payload["payload_sha256"] = eta_golden._digest(payload)
        with pytest.raises(eta_golden.GoldenError, match="frozen Original"):
            eta_golden.validate_golden(payload, "c" * 64)

    def test_the_interface_must_match_across_versions(self, tmp_path, real_golden):
        """interface_hash contains the version, so it cannot show other differences by itself."""
        golden = save_golden(tmp_path / "g.json", real_golden)
        sides = self.sides(tmp_path)
        make_legacy(sides[0])
        report = compare(sides, golden=golden, allow_legacy_orig_routes=True)
        assert report["pairs"] == 6
        for name, change in (
                ("other", lambda r: r["interface_hash_by_eta_version"].update({"lane-group-2": "other embeddings"})),
                ("missing", lambda r: r.pop("interface_hash_by_eta_version"))):
            (tmp_path / name).mkdir()
            sides = self.sides(tmp_path / name)
            change(sides[1].runs[0]["result"])
            refused(sides, "interfaces differ" if name == "other" else "is not recorded", golden=golden)

    def test_embeddings_must_match_across_versions(self, tmp_path, real_golden):
        sides = self.sides(tmp_path)
        sides[1].runs[0]["result"]["edge_embeddings_sha256"] = "other"
        refused(sides, "edge embeddings differ", golden=save_golden(tmp_path / "g.json", real_golden))

    def test_missing_or_broken_artifact(self, tmp_path):
        sides = self.sides(tmp_path)
        refused(sides, "Cannot read", golden=tmp_path / "none.json")
        (tmp_path / "bad.json").write_text("{}")
        with pytest.raises(ComparisonError, match="Not a golden"):
            compare_maps.compare(sides[0].directory, sides[1].directory, golden=tmp_path / "bad.json")

    @pytest.mark.parametrize("old, new", [("lane-group-3", "lane-group-2"), ("lane-group-1", "lane-group-3")])
    def test_no_other_mismatch(self, tmp_path, real_golden, old, new):
        refused(self.sides(tmp_path, old, new), "ETA version",
                golden=save_golden(tmp_path / "g.json", real_golden))

    def test_checkpoints_that_read_the_live_eta(self, tmp_path, real_golden):
        golden = save_golden(tmp_path / "g.json", real_golden)
        refused(self.sides(tmp_path, checkpoint="c"), "checkpoint that reads the live ETA", golden=golden)
        (tmp_path / "blind").mkdir()
        assert compare(self.sides(tmp_path / "blind", checkpoint="c", live_eta=False), golden=golden)["pairs"] == 6
