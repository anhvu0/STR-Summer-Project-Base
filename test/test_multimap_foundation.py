"""Stage MM-0 of the multi-map study: seeds, provenance, runner and the zero-shot round trip on a toy net.

The simulations run once, in worker processes, below a temporary stand-in for ``runs_multimap/``.
Tests that tamper with a run work on a copy of it.
"""

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

from core.demand_manifest import CONTROLLED, DemandManifest, TripRecord
from core.provenance import sha256_file
from core.run_config import deterministic_edge_embedding
from core.trip_ledger import Outcome, TripLedger
from tools import multimap_protocol as mm
from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import stats_protocol as sp

TOY_NET = REPO / mr.TOY_NET
NET_WITH_X = REPO / "configurations/maps/test.net.xml"
P2, T3 = REPO / mr.P2_CHECKPOINT, REPO / mr.T3_CHECKPOINT
SAVED_INTERFACE = "a37228654d997d4d62f7649085ebdf1267b45ea5fadaaaf0d269bd5753c831fb"
PILOT = "runs_part_b/train/93ed94a7/S4_PILOT_H1_E78/seed111/policy.pt"  # Not for deployment.
SEED = 101200
needs_archives = pytest.mark.skipif(
    not (P2.exists() and T3.exists()), reason="the run archives with the checkpoints are not in the repository")


def spec_of(arm, **changes):
    return mr.MultimapRunSpec(**{**dict(arm=arm, scenario_seed=SEED, net=mr.TOY_NET, pattern=2, controlled=60,
                                        background=20, spawn_interval=1.0), **changes})


def edit_json(path, change):
    payload = json.loads(Path(path).read_text())
    change(payload)
    Path(path).write_text(json.dumps(payload))


# --------------------------------------------------------------------------
# 1. Seeds
# --------------------------------------------------------------------------
class TestSeeds:
    def test_registry_is_disjoint_and_complete(self):
        registry = mm.validate_multimap_seed_registry()
        assert registry == mm.seed_registry()
        by_name = {r.name: r for r in registry}
        assert "TEST" not in by_name, "the TEST block is listed once, as spent"
        assert [(r.first, r.last) for r in registry if r.status == mm.SPENT] == [(40000, 44999)]
        assert [(r.first, r.last) for r in registry if r.status == mm.RESERVED] == [(50000, 59999)]
        assert set(sp.S4_SEED_SETS) <= set(by_name)
        assert by_name["S4-SCREEN-P3"].inside == "VAL-compare"
        assert by_name["S4-PILOT-GATE-H1"].inside == "P3-PILOT-GATE-H1"
        covered = Counter(s for r in mm.multimap_seed_ranges() for s in range(r.first, r.last + 1))
        assert set(covered) == set(range(60000, 101300)) and set(covered.values()) == {1}

    @pytest.mark.parametrize("extra", [(43000, 43010), (59990, 60000), (33210, 33211), (7100, 7100), (61000, 61001)])
    def test_an_overlapping_block_is_found(self, extra):
        blocks = (*mm.multimap_seed_ranges(), mm.SeedRange("extra", *extra, mm.MULTIMAP, "multimap"))
        with pytest.raises(mm.SeedGuardError, match="extra .*overlaps|overlaps extra"):
            mm.validate_multimap_seed_registry(multimap=blocks)

    def test_a_new_block_of_another_study_is_found(self, monkeypatch):
        monkeypatch.setitem(sp.SEED_BLOCKS, "NEW", sp.SeedBlock("NEW", 84000, 84010))
        with pytest.raises(mm.SeedGuardError, match="main_p2 .*overlaps NEW"):
            mm.validate_multimap_seed_registry()

    def test_overlapping_s4_sets_are_found(self):
        existing = mm.existing_seed_ranges()
        chosen = next(r for r in existing if r.source == "S4_SEED_SETS")
        with pytest.raises(mm.SeedGuardError, match="overlaps"):
            mm.validate_multimap_seed_registry(existing=(*existing, chosen._replace(name="S4-AGAIN")))

    @pytest.mark.parametrize("field", ["first", "last"])
    @pytest.mark.parametrize("convert", [float, str, lambda bound: True, lambda bound: None])
    def test_bounds_are_integers(self, field, convert):
        """The bounds keep their value as a float, so only their type is wrong."""
        for name in ("existing", "multimap"):
            ranges = list({"existing": mm.existing_seed_ranges, "multimap": mm.multimap_seed_ranges}[name]())
            ranges[0] = ranges[0]._replace(**{field: convert(getattr(ranges[0], field))})
            with pytest.raises(mm.SeedGuardError, match="needs integer bounds"):
                mm.validate_multimap_seed_registry(**{name: ranges})

    @pytest.mark.parametrize("purpose, key, first, last", [
        ("gate_d0_d3", "map_a_v1", 60000, 60199), ("gate_d4_d6", "map_a_v1", 60200, 60499),
        ("l1_p2", "map_a_v2", 70500, 70999), ("l1_p3", "map_a_v2", 71000, 71199),
        ("l2_p2", "map_b_v1", 81200, 82199), ("l2_p3", "map_b_v1", 82200, 82399),
        ("diag", "map_b_v2", 92400, 92999), ("l2_retry", "map_b_v2", 93500, 93999),
        ("main_p2", "map_a_v1", 64000, 66499), ("main_p3", "map_b_v2", 96500, 97099),
        ("nyc_gate_ref", None, 100000, 100999), ("prototypes", None, 101000, 101199),
        ("toy_roundtrip", None, 101200, 101299)])
    def test_exact_blocks(self, purpose, key, first, last):
        assert mm.guard_seeds([first, last], purpose, key) == (first, last)
        for outside in (first - 1, last + 1):
            with pytest.raises(mm.SeedGuardError):
                mm.guard_seeds([outside], purpose, key)

    @pytest.mark.parametrize("seeds, purpose, key, message", [
        ([-60000], "gate_d0_d3", "map_a_v1", "negative"),
        ([60000, 60001, 60000], "gate_d0_d3", "map_a_v1", "duplicate"),
        ([40000], "main_p2", "map_a_v1", "spent"), ([44999], "toy_roundtrip", None, "spent"),
        ([50000], "main_p2", "map_a_v1", "reserved"), ([59999], "toy_roundtrip", None, "reserved"),
        ([63000], "diag", "map_a_v1", "not for any use"), ([67100], "main_p3", "map_a_v1", "not for any use"),
        ([99999], "main_p3", "map_b_v2", "not for any use"),
        ([64000], "l2_p2", "map_a_v1", "outside of the block"), ([74000], "main_p2", "map_a_v1", "outside of the block"),
        ([30200], "toy_roundtrip", None, "outside of the block"),
        ([60000], "blocked", "map_a_v1", "Unknown purpose"), ([60000], "gate_d0_d3", "map_c", "Unknown map key"),
        ([60000], "gate_d0_d3", None, "Unknown map key"), ([101200], "toy_roundtrip", "map_a_v1", "no map key"),
        ([], "toy_roundtrip", None, "No scenario seeds"), ([101200.0], "toy_roundtrip", None, "integers"),
        ([True], "toy_roundtrip", None, "integers")])
    def test_refusals(self, seeds, purpose, key, message):
        with pytest.raises(mm.SeedGuardError, match=message):
            mm.guard_seeds(seeds, purpose, key)


# --------------------------------------------------------------------------
# 2. Strata
# --------------------------------------------------------------------------
class TestStrata:
    def test_weights_are_those_of_the_map(self):
        weights = mm.map_stratum_weights(TOY_NET)
        assert weights == {"M": 0.0, "L_2f": 24 / 30, "L_1f": 6 / 30}
        assert all(weights[h] != sp.NYC_WEIGHTS[h] for h in weights)

    def test_stratum_x_is_refused(self):
        with pytest.raises(ValueError, match="8 destinations in stratum X"):
            mm.map_stratum_weights(NET_WITH_X)
        assert mm.map_stratum_weights(NET_WITH_X, require_no_x=False) == {
            "M": 39 / 136, "L_2f": 87 / 136, "L_1f": 10 / 136}

    def test_quotas_are_filled_in_ascending_order(self):
        pool = range(60500, 60600)
        quotas = {"L_2f": 6, "L_1f": 3}
        seeds = mm.select_stratified_p2_seeds(TOY_NET, reversed(pool), quotas)
        classify = sp.pattern2_classifier(str(TOY_NET))
        assert Counter(classify(s).stratum for s in seeds) == quotas
        first = {h: [s for s in pool if classify(s).stratum == h][:n] for h, n in quotas.items()}
        assert seeds == tuple(sorted(first["L_2f"] + first["L_1f"]))

    @pytest.mark.parametrize("pool, quotas, message", [
        (range(60500, 60600), {"L_2f": 1, "M": 1}, "exhausted, still missing {'M': 1}"),  # The grid has no M.
        (range(60500, 60505), {"L_2f": 20}, "exhausted"), (range(60500, 60505), {"X": 1}, "Quotas"),
        (range(60500, 60505), {}, "Quotas"), ([60500, 60500], {"L_2f": 1}, "duplicates"),
        ([40000], {"L_2f": 1}, "spent"), ([60500, 59999], {"L_2f": 1}, "reserved|RESERVED"),
        ([60500, -60501], {"L_2f": 1}, "[Nn]egative"), ([60500, 63000], {"L_2f": 1}, "not for any use"),
        ([60500.9], {"L_2f": 1}, "integers"), ([60500.0], {"L_2f": 1}, "integers"), ([True], {"L_2f": 1}, "integers"),
        (["60500"], {"L_2f": 1}, "integers")])
    def test_nothing_is_renormalized(self, pool, quotas, message):
        with pytest.raises(ValueError, match=message):
            mm.select_stratified_p2_seeds(TOY_NET, pool, quotas)


# --------------------------------------------------------------------------
# 3. Run identity
# --------------------------------------------------------------------------
KEY = dict(map_version="map_a_v1", net_sha256="a" * 64, stage="main", load_cell="R2", arm="A4*", bundle="F1F2",
           include_signal_delay=False, teleport_mode="on300", audit_mode=mm.AUDIT_MODE, variant_id="primary",
           replay_source=None, checkpoint_sha256=None, scenario_seed=64000, sumo_replicate=0,
           sim_settings_sha256="d" * 64)


class TestRunKey:
    def test_every_field_makes_another_run(self):
        changes = dict(map_version="map_a_v2", net_sha256="b" * 64, stage="l2", load_cell="R3", arm="A3",
                       bundle="F1F2F3", include_signal_delay=True, teleport_mode="off", audit_mode="other",
                       variant_id="diag-e1", replay_source="x:departure", checkpoint_sha256="c" * 64,
                       scenario_seed=64001, sumo_replicate=1, sim_settings_sha256="e" * 64)
        assert set(changes) == set(KEY)
        keys = [mm.MultimapRunKey(**KEY)] + [mm.MultimapRunKey(**{**KEY, k: v}) for k, v in changes.items()]
        ids = [key.run_id() for key in keys]
        assert len(set(ids)) == len(ids)
        assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=+-]*", i) and len(i) < 200 for i in ids)
        assert mm.MultimapRunKey(**KEY).run_id() == ids[0], "deterministic"
        assert mm.MultimapRunKey.from_dict(json.loads(json.dumps(keys[0].to_dict()))) == keys[0]

    def test_names_that_look_alike_do_not_collide(self):
        ids = {mm.MultimapRunKey(**{**KEY, "variant_id": v}).run_id() for v in ("a/b", "a b", "a-b", "x" * 30, "x" * 31)}
        assert len(ids) == 5

    def test_keys_of_specs(self):
        specs = [spec_of("A4*-F1F2"), spec_of("A4*-F1F2F3"), spec_of("A3"), spec_of("A3", include_signal_delay=True),
                 spec_of("A3", time_to_teleport=-1), spec_of("A3", variant_id="diag")]
        assert (specs[0].arm, specs[0].finalist, specs[1].finalist) == ("A4*", "F1F2", "F1F2F3")
        assert len({s.run_key().run_id() for s in specs}) == len(specs)
        assert specs[2].run_key().bundle is None and specs[4].run_key().teleport_mode == "off"

    SIM_SETTINGS = dict(pattern=1, controlled=61, background=21, spawn_interval=0.5, horizon=3999, policy_seed=1,
                        backend="traci")

    def test_every_setting_of_a_spec_makes_another_run(self, tmp_path):
        """Every field but ``allow_net_mismatch``, which only refuses runs."""
        for name in ("one", "two"):
            (tmp_path / name).write_text(name)
        one, two = str(tmp_path / "one"), str(tmp_path / "two")
        replay = spec_of("FR-replay", replay_source="r:departure", replay_routes_path=one)
        pairs = {name: (spec_of("A3"), {name: value}) for name, value in dict(
            self.SIM_SETTINGS, arm="A0t", scenario_seed=SEED + 1, net=one, sumo_replicate=1, include_signal_delay=True,
            time_to_teleport=20, purpose="prototypes", map_key="map_a_v1", stage="l1", load_cell="R1",
            variant_id="diag").items()}
        pairs.update(finalist=(spec_of("A4*"), {"finalist": "F1F2F3"}), checkpoint=(
            spec_of("L*", checkpoint=one), {"checkpoint": two}), replay_source=(
                replay, {"replay_source": "q:departure"}), replay_routes_path=(replay, {"replay_routes_path": two}))
        assert set(pairs) | {"allow_net_mismatch"} == {f.name for f in fields(mr.MultimapRunSpec)}
        for name, (spec, change) in pairs.items():
            a, b = spec.run_key(), replace(spec, **change).run_key()
            assert a.sha256() != b.sha256() and a.run_id() != b.run_id(), name
        keys = [replace(spec_of("A3"), **{k: v}).run_key() for k, v in self.SIM_SETTINGS.items()]
        assert len({k.sha256() for k in keys}) == len({k.run_id() for k in keys}) == len(keys)

    def test_equal_settings_have_the_same_key(self):
        spec = spec_of("A3")
        assert replace(spec, spawn_interval=1).run_key() == spec.run_key()
        assert mr.MultimapRunSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).run_key() == spec.run_key()
        assert mm.sim_settings_sha256(spec.expected()) != mm.sim_settings_sha256(
            dict(spec.expected(), replay_sha256="a" * 64))

    @pytest.mark.parametrize("arm, changes", [
        ("A8", {}), ("A4*-F2F1", {}), ("L*", {}), ("A3", {"checkpoint": "x.pt"}), ("FR-replay", {}),
        ("A0t", {"include_signal_delay": True}), ("A3", {"time_to_teleport": 0}), ("A3", {"pattern": 4})])
    def test_settings_without_a_meaning_are_refused(self, arm, changes):
        with pytest.raises(ValueError):
            spec_of(arm, **changes)

    @pytest.mark.parametrize("name", ["scenario_seed", "sumo_replicate", "pattern", "controlled", "background",
                                      "horizon", "time_to_teleport", "policy_seed"])
    @pytest.mark.parametrize("value", [True, False, 60.5, 60.0, "60", None])
    def test_integers_are_not_converted(self, name, value):
        with pytest.raises(ValueError, match=name + " must be an integer"):
            spec_of("A3", **{name: value})
        with pytest.raises(ValueError, match=name + " must be an integer"):
            mm.run_key_of(dict(spec_of("A3").expected(), **{name: value}))

    @pytest.mark.parametrize("name", ["scenario_seed", "sumo_replicate"])
    def test_a_key_has_integers(self, name):
        with pytest.raises(ValueError, match=name + " must be an integer"):
            mm.MultimapRunKey.from_dict(dict(KEY, **{name: True}))

    def test_a_boolean_is_no_interval(self):
        with pytest.raises(ValueError, match="spawn_interval"):
            spec_of("A3", spawn_interval=True)
        with pytest.raises(ValueError, match="spawn_interval"):
            mm.run_key_of(dict(spec_of("A3").expected(), spawn_interval=True))


# --------------------------------------------------------------------------
# 4. Protected files
# --------------------------------------------------------------------------
class TestInventory:
    @pytest.fixture
    def tree(self, tmp_path):
        for name in ("core/a.py", "core/sub/b.py", "conf/lock.json", "conf/rl_1.csv"):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        return tmp_path

    PATHS = ["core", "conf/lock.json", "conf/absent.json", "conf/rl_*.csv"]

    def changes(self, tree, action, full=False):
        baseline = mp.capture_protected_inventory(self.PATHS, full, tree)
        action()
        found = mp.verify_protected_inventory(baseline, full_sha256=full)
        return {(v["path"], v["change"]) for v in found}

    def test_unchanged_and_bytecode_is_ignored(self, tree):
        def compile_something():
            (tree / "core/__pycache__").mkdir()
            (tree / "core/__pycache__/a.pyc").write_text("x")
            (tree / "core/b.pyc").write_text("x")
        assert self.changes(tree, compile_something, True) == set()

    def test_absence_is_recorded(self, tree):
        entry = mp.capture_protected_inventory(self.PATHS, repo_root=tree)["entries"]["conf/absent.json"]
        assert entry.exists is False and entry.sha256 is None
        assert self.changes(tree, lambda: (tree / "conf/absent.json").write_text("{}")) == {
            ("conf/absent.json", "added")}

    @pytest.mark.parametrize("action, expected", [
        (lambda t: (t / "core/new.py").write_text(""), ("core/new.py", "added")),
        (lambda t: (t / "conf/rl_2.csv").write_text(""), ("conf/rl_2.csv", "added")),
        (lambda t: (t / "core/sub/b.py").unlink(), ("core/sub/b.py", "deleted")),
        (lambda t: (t / "core/a.py").write_text("longer than before"), ("core/a.py", "metadata")),
        (lambda t: ((t / "core/a.py").rename(t / "moved"), (t / "core/a.py").symlink_to(t / "moved")),
         ("core/a.py", "type")),
        (lambda t: ((t / "conf").rename(t / "real"), (t / "conf").symlink_to(t / "real")), ("conf/lock.json", "type")),
    ])
    def test_tampering_is_found(self, tree, action, expected):
        assert expected in self.changes(tree, lambda: action(tree))

    def test_a_retargeted_symlink_is_found(self, tree):
        link = tree / "core/link"
        link.symlink_to("a.py")

        def retarget():
            link.unlink()
            link.symlink_to("sub/b.py")
        assert ("core/link", "symlink") in self.changes(tree, retarget)

    def test_content_is_compared_even_with_equal_metadata(self, tree):
        path = tree / "core/a.py"
        baseline = mp.capture_protected_inventory(self.PATHS, True, tree)
        path.write_text("CORE/a.py")
        current = mp.capture_protected_inventory(self.PATHS, True, tree)
        old, new = baseline["entries"]["core/a.py"], current["entries"]["core/a.py"]
        current["entries"]["core/a.py"] = old._replace(sha256=new.sha256)
        found = mp.verify_protected_inventory(baseline, current, True)
        assert [(v["path"], v["change"]) for v in found] == [("core/a.py", "sha256")]
        with pytest.raises(ValueError, match="no SHA-256"):
            mp.verify_protected_inventory(mp.capture_protected_inventory(self.PATHS, False, tree), full_sha256=True)

    def test_save_and_load(self, tree):
        baseline = mp.capture_protected_inventory(self.PATHS, True, tree)
        mp.save_protected_inventory(baseline, tree / "baseline.json.gz", tree)
        assert mp.load_protected_inventory(tree / "baseline.json.gz") == baseline
        with pytest.raises(FileExistsError):
            mp.save_protected_inventory(baseline, tree / "baseline.json.gz", tree)

    def test_default_paths(self):
        """Everything but the two run archives, which --verify-inventory covers."""
        paths = [p for p in mp.DEFAULT_PROTECTED_PATHS if p not in mp.RUN_ARCHIVES]
        entries = mp.capture_protected_inventory(paths)["entries"]
        assert entries["configurations/TEST_BLOCK_OPENED_PART_B.json"].exists is False
        absent = [name for name, entry in entries.items() if not entry.exists]
        assert absent == ["configurations/TEST_BLOCK_OPENED_PART_B.json"]
        assert {"core/trip_ledger.py", "controller/MAPPOController.py", "configurations/rl_episode_metrics.csv"} <= set(entries)
        assert not [name for name in entries if name.endswith(".pyc")]

    @pytest.mark.skipif(not (REPO / "runs_part_b/archive_manifest.json").exists(), reason="no run archive")
    def test_archive_manifest(self):
        assert mp.verify_archive_manifest() == {"ok": True, "verified": 76, "total": 76, "failures": []}

    def test_a_broken_archive_is_found(self, tree):
        def seal(name):
            return {"size": (tree / name).stat().st_size, "sha256": sha256_file(tree / name)}
        manifest = tree / "manifest.json"
        manifest.write_text(json.dumps({"archive": {n: seal(n) for n in ("core/a.py", "core/sub/b.py")},
                                        "frozen": {"conf/lock.json": seal("conf/lock.json")}}))
        assert mp.verify_archive_manifest(manifest, tree, 3)["ok"]
        assert not mp.verify_archive_manifest(manifest, tree)["ok"], "76 entries are expected by default"
        (tree / "core/a.py").write_text("CORE/a.py")
        (tree / "conf/lock.json").unlink()
        report = mp.verify_archive_manifest(manifest, tree, 3)
        assert (report["ok"], report["verified"]) == (False, 1)
        assert {f["path"] for f in report["failures"]} == {"core/a.py", "conf/lock.json"}


# Policy, what its description says instead, and why it is refused.
UNPROVEN = [("t3", {"completion_sha256": None}, "not proven complete"),
            ("t3", {"completion_sha256": ""}, "not proven complete"),
            ("t3", {"promotable": None}, "not proven complete"), ("t3", {"promotable": False}, "is not promotable"),
            ("t3", {"promotable": 1}, "is not promotable"), ("p2", {"promotable": False}, "is not promotable"),
            ("t3", {"train_seed": None}, "train_seed is None"), ("t3", {"train_seed": True}, "train_seed is True"),
            ("t3", {"train_seed": 101.0}, "train_seed is 101.0"), ("p2", {"train_seed": True}, "train_seed is True")]


# --------------------------------------------------------------------------
# 5. Checkpoints
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def policies():
    if not (P2.exists() and T3.exists()):
        pytest.skip("the run archives with the checkpoints are not in the repository")
    return {"p2": mp.describe_multimap_checkpoint(P2, TOY_NET), "t3": mp.describe_multimap_checkpoint(T3, TOY_NET, require_completion=True)}


class TestCheckpoints:
    def test_description(self, policies):
        for policy, path in ((policies["p2"], P2), (policies["t3"], T3)):
            assert policy["checkpoint_sha256"] == sha256_file(path)
            assert policy["training_net_sha256"] == mm.FIXED_NYC_NET_SHA256
            assert policy["eval_net_sha256"] == sha256_file(TOY_NET)
            assert policy["saved_interface_hash"] == SAVED_INTERFACE != policy["expected_runtime_interface_hash"]
            assert (len(policy["saved_edge_embeddings"]), len(policy["eval_passenger_edges"])) == (132, 32)
        assert policies["p2"]["recipe_hash"] is None and policies["p2"]["completion_sha256"] is None
        completion = json.loads((T3.parent / "completion.json").read_text())
        assert policies["t3"]["recipe_hash"] == completion["recipe_hash"]

    def test_embedding_table(self, policies):
        saved, edges = policies["p2"]["saved_edge_embeddings"], policies["p2"]["eval_passenger_edges"]
        table = mp.expected_embedding_table(saved, edges)
        assert set(table) == set(saved) | set(edges)
        assert all(table[e] == tuple(v) for e, v in saved.items())
        assert all(table[e] == deterministic_edge_embedding(e, 8) for e in edges)
        assert mp.edge_embeddings_sha256(table) == policies["p2"]["expected_edge_embeddings_sha256"]

    @needs_archives
    def test_completion_is_enforced(self, tmp_path):
        with pytest.raises(mp.MultimapValidationError, match="has no completion.json"):
            mp.describe_multimap_checkpoint(P2, TOY_NET, require_completion=True)
        copy = tmp_path / T3.name
        shutil.copy(T3, copy)
        with pytest.raises(mp.MultimapValidationError, match="has no completion.json"):
            mp.describe_multimap_checkpoint(copy, TOY_NET, require_completion=True)
        assert mp.describe_multimap_checkpoint(copy, TOY_NET)["recipe_hash"], "the checkpoint still names its recipe"
        shutil.copy(T3.parent / "completion.json", tmp_path)
        edit_json(tmp_path / "completion.json", lambda c: c.update(recipe_hash="0" * 64))
        with pytest.raises(mp.MultimapValidationError, match="completion.json: .*recipe_hash"):
            mp.describe_multimap_checkpoint(copy, TOY_NET)

    @needs_archives
    @pytest.mark.parametrize("change", [{"promotable": 1}, {"smoke": 0}, {"promotable": 1, "smoke": 0}])
    def test_a_completion_needs_real_booleans(self, tmp_path, monkeypatch, change):
        """In the record itself, wherever it is read: 1 and 0 are not true and false."""
        from core import training_mixture as tm
        load = tm.load_completion
        monkeypatch.setattr(tm, "load_completion", lambda *args: dict(load(*args), **change))
        with pytest.raises(mp.MultimapValidationError, match="not promotable according to its completion.json"):
            mp.describe_multimap_checkpoint(T3, TOY_NET, require_completion=True)
        policy = mp.describe_multimap_checkpoint(T3, TOY_NET)
        assert policy["promotable"] is False
        with pytest.raises(mp.MultimapValidationError, match="is not promotable"):
            mp.validate_checkpoint_group([policy])
        with pytest.raises(mp.MultimapValidationError, match="is not promotable"):
            mr._describe_policy(spec_of("L*", checkpoint=mr.T3_CHECKPOINT), str(TOY_NET))

    @needs_archives
    def test_a_numeric_promotable_in_the_file(self, tmp_path):
        shutil.copy(T3, tmp_path)
        shutil.copy(T3.parent / "completion.json", tmp_path)
        edit_json(tmp_path / "completion.json", lambda c: c.update(promotable=1))
        with pytest.raises(mp.MultimapValidationError, match="not promotable according to its completion.json"):
            mp.describe_multimap_checkpoint(tmp_path / T3.name, TOY_NET, require_completion=True)

    @needs_archives
    @pytest.mark.parametrize("convert", [float, lambda seed: True, lambda seed: None, str])
    def test_a_completion_needs_an_integer_seed(self, tmp_path, convert):
        """101.0 equals the seed in the checkpoint, so ``load_completion`` accepts it."""
        shutil.copy(T3, tmp_path)
        shutil.copy(T3.parent / "completion.json", tmp_path)
        edit_json(tmp_path / "completion.json", lambda c: c.update(train_seed=convert(c["train_seed"])))
        for required in (False, True):
            with pytest.raises(mp.MultimapValidationError, match="completion.json: .*train_seed"):
                mp.describe_multimap_checkpoint(tmp_path / T3.name, TOY_NET, require_completion=required)

    def test_an_old_training_may_have_no_seed(self, policies):
        assert mp.promotion_problems(dict(policies["p2"], train_seed=None)) == []

    @needs_archives
    def test_another_training_net_is_refused(self):
        with pytest.raises(mp.MultimapValidationError, match="training net_sha256"):
            mp.describe_multimap_checkpoint(P2, TOY_NET, expected_train_net_sha256="0" * 64)

    def test_groups(self, policies):
        others = [mp.describe_multimap_checkpoint(str(P2).replace("seed201", "seed202"), TOY_NET)]
        mp.validate_checkpoint_group([policies["p2"], *others])
        with pytest.raises(mp.MultimapValidationError, match="mixed recipe hashes: trainings with and without"):
            mp.validate_checkpoint_group([policies["p2"], policies["t3"]])
        with pytest.raises(mp.MultimapValidationError, match="mixed recipe hashes"):
            mp.validate_checkpoint_group([policies["t3"], dict(
                policies["t3"], recipe_hash="1" * 64, recipe_identity="1" * 64, checkpoint_sha256="2", train_seed=102)])
        with pytest.raises(mp.MultimapValidationError, match="mixed recipe hashes"):  # Another old training.
            mp.validate_checkpoint_group([policies["p2"], dict(others[0], recipe_identity="legacy:other")])
        with pytest.raises(mp.MultimapValidationError, match="training seed is used more than once"):
            mp.validate_checkpoint_group([policies["p2"], policies["p2"]])

    def test_only_promotable_policies_form_a_group(self, policies):
        assert policies["t3"]["mixture"] and not policies["p2"]["mixture"]
        assert mp.promotion_problems(policies["p2"]) == mp.promotion_problems(policies["t3"]) == []
        for name, change, message in UNPROVEN:
            with pytest.raises(mp.MultimapValidationError, match=message):
                mp.validate_checkpoint_group([dict(policies[name], **change)])


# --------------------------------------------------------------------------
# 6. Round trip
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(tmp_path_factory, policies):
    """All toy arms on one seed, then the runs that need one of them, side by side."""
    root = tmp_path_factory.mktemp("multimap") / "runs_multimap"
    root.mkdir()
    before = mp.capture_protected_inventory([os.path.relpath(p.parent, REPO) for p in (P2, T3)], True)
    report = mr.toy_roundtrip(root / "toy", root, workers=7, seeds=(SEED,), archive=False)
    runs = {(row["group"], row["arm"]): root / "toy" / row["run_dir"] for row in report["runs"]}

    extra = {
        "teleports": spec_of("A3", controlled=200, spawn_interval=0.25, time_to_teleport=20),
        "cut_off": spec_of("A3", horizon=150),
        "a4_g2": spec_of("A4-G2", include_signal_delay=True),
    }
    for mode in mr.REPLAY_MODES:
        path = root / "replay_{}.json".format(mode)
        replay = mr.save_replay(runs["base", "A3"], path, mode, root)
        extra[mode] = spec_of("FR-replay", replay_source=replay["replay_source"], replay_routes_path=str(path))
    unsafe = root / "all_green.net.xml"  # Every signal of every phase is a protected green.
    unsafe.write_text(re.sub(r'state="([GgrRyY]+)"', lambda m: 'state="{}"'.format("G" * len(m[1])), TOY_NET.read_text()))
    extra["all_green"] = spec_of("FR-len", net=str(unsafe))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda item: mr.run_in_subprocess(item[1], root / "extra" / item[0], root), extra.items()))
    return SimpleNamespace(root=root, report=report, runs=runs, extra=extra, policies=policies, before=before)


# Runs a spec with the bare controller: no wrapper, no step listener and no extra TraCI calls.
UNMONITORED = """
import json, sys
from tools import multimap_runner as mr
def bare(controller, traci, pairs):
    controller.install = lambda: controller
    controller.to_dict = lambda: {"step_hard_braking_events": [], "live_conflicting_greens": {"count": 0},
                                  "route_change_log": [], "identical_reinstalls": 0}
    return controller
mr.MonitoredController = bare
mr.execute_multimap_run(mr.MultimapRunSpec.from_dict(json.loads(sys.argv[1])), sys.argv[2], sys.argv[3])
"""


def result_of(directory):
    return json.loads((directory / "result.json").read_text())


class TestRoundTrip:
    def test_all_arms_ran_on_the_same_demand(self, world):
        assert set(world.runs) == {("fr-ctrl", "FR-len"), ("fr-ctrl", "FR-time"), ("base", "A0t"), ("base", "A3"),
                                   ("a4-f1f2", "A4*"), ("p2", "L*"), ("t3", "L*")}
        assert len({row["manifest_sha256"] for row in world.report["runs"]}) == 1
        assert len({row["trajectory_hash"] for row in world.report["runs"]}) == 7, "the arms act differently"
        assert all(row["demand"]["strict_duarouter"] for row in world.report["runs"])

    def test_nothing_was_written_next_to_the_checkpoints(self, world):
        assert mp.verify_protected_inventory(world.before, full_sha256=True) == []

    def test_provenance(self, world):
        provenance = json.loads((world.runs["p2", "L*"] / "provenance.json").read_text())
        command, extra, policy = provenance["sumo_command"], provenance["extra"], world.policies["p2"]
        assert command[command.index("--collision.check-junctions") + 1] == "true"
        assert "--no-warnings" not in command and provenance["effective_options"]["no-warnings"] == "false"
        assert extra["saved_interface_hash"] == SAVED_INTERFACE
        assert extra["interface_hash"] == policy["expected_runtime_interface_hash"]
        assert provenance["device"] == "cpu"
        assert {"collision_count", "hard_braking_count", "live_conflicting_greens", "route_change_log_summary",
                "multimap_run_key"} <= set(extra)

    def test_fixed_routes(self, world):
        summary = {arm: result_of(world.runs["fr-ctrl", arm])["route_change_log_summary"] for arm in ("FR-len", "FR-time")}
        assert summary["FR-len"] == {"changes": 0, "accepted": 0, "vehicles": 0, "identical_reinstalls": 0}
        assert summary["FR-time"]["changes"] + summary["FR-time"]["identical_reinstalls"] == 60, "once per vehicle"

    @pytest.mark.parametrize("name", ["teleports", "cut_off", "a4_g2", "recorded_steps", "departure", "all_green"])
    def test_other_runs_are_valid(self, world, name):
        spec, run_dir = world.extra[name], world.root / "extra" / name
        result = mp.validate_multimap_run(run_dir, spec.expected())
        mp.reconcile_two_chain_demand(run_dir, mr.repo_path(spec.net), spec.controlled, spec.background, root=world.root)
        if name == "teleports":
            outcomes = result["controlled_outcomes"]
            assert outcomes["ARRIVED_AFTER_TELEPORT"] and outcomes["TELEPORTED_PAST_DESTINATION"]
            assert result["mean_cost_ts1"] < result["mean_cost_ts2"] < result["mean_cost"]
        if name == "cut_off":
            assert result["final_time"] == 150 and result["controlled_outcomes"]["UNFINISHED"]

    def test_replaying_a_run_reproduces_it(self, world):
        source = result_of(world.runs["base", "A3"])
        replay = result_of(world.root / "extra/recorded_steps")
        assert replay["trajectory_hash"] == source["trajectory_hash"]
        assert replay["route_change_log_summary"] == source["route_change_log_summary"]
        assert "replay_misses" not in replay["controller_metrics"]

    @pytest.mark.parametrize("name", ["A3", "L*", "teleports"])
    def test_monitoring_does_not_change_the_simulation(self, world, name):
        spec, run_dir = {
            "A3": (spec_of("A3"), world.runs["base", "A3"]),
            "L*": (spec_of("L*", checkpoint=mr.P2_CHECKPOINT), world.runs["p2", "L*"]),
            "teleports": (world.extra["teleports"], world.root / "extra/teleports")}[name]
        bare_dir = world.root / "unmonitored" / name.strip("*")
        done = subprocess.run([sys.executable, "-B", "-c", UNMONITORED, json.dumps(spec.to_dict()), str(bare_dir),
                               str(world.root)], cwd=REPO, env=mp.multimap_worker_env(world.root),
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        monitored, bare = result_of(run_dir), result_of(bare_dir)
        assert monitored["route_change_log_summary"]["accepted"] > 0 == bare["route_change_log_summary"]["accepted"]
        for field in ("trajectory_hash", "event_hash", "final_time", "mean_cost", "controlled_outcomes"):
            assert monitored[field] == bare[field], field

    def test_unsafe_signals_are_noticed(self, world):
        result = result_of(world.root / "extra/all_green")
        assert result["live_conflicting_greens"] > 0 and result["hard_braking_count"] > 0
        assert result["collision_count"] > 0
        assert all(row["live_conflicting_greens"] == 0 for row in world.report["runs"])


def in_provenance(change):
    return lambda run_dir: edit_json(run_dir / "provenance.json", change)


def drop_option(payload, name, width=2):
    index = payload["sumo_command"].index(name)
    del payload["sumo_command"][index:index + width]


def in_result(**changes):
    return lambda run_dir: edit_json(run_dir / "result.json", lambda r: r.update(changes))


def in_options(**changes):
    return in_provenance(lambda p: p["effective_options"].update({k.replace("_", "-"): v for k, v in changes.items()}))


def set_option(payload, name, value):
    payload["sumo_command"][payload["sumo_command"].index(name) + 1] = value


def repeat_element(run_dir, path, tag, vehicle_id):
    text = (run_dir / path).read_text()
    end = r'[^>]*/>' if tag == "trip" else r'.*?</vehicle>'
    element = re.search(r'<{} [^>]*?\bid="{}"{}'.format(tag, vehicle_id, end), text, re.S)[0]
    (run_dir / path).write_text(text.replace(element, element + element, 1))


def drop_events(run_dir):
    lines = (run_dir / "events.jsonl").read_text().splitlines(True)
    (run_dir / "events.jsonl").write_text("".join(line for line in lines if '"arrived"' not in line))


class TestTampering:
    @pytest.fixture
    def copy(self, world, tmp_path):
        def make(group, arm):
            return Path(shutil.copytree(world.runs[group, arm], tmp_path / "run"))
        return make

    def refuse(self, run_dir, expected, policy, message):
        with pytest.raises(mp.MultimapValidationError, match=message):
            mp.validate_multimap_run(run_dir, expected, policy)

    def expected(self, checkpoint=mr.P2_CHECKPOINT):
        return spec_of("L*", checkpoint=checkpoint).expected()

    def test_the_copy_is_valid(self, world, copy):
        mp.validate_multimap_run(copy("p2", "L*"), self.expected(), world.policies["p2"])

    def test_swapped_net_with_the_same_edges(self, world, copy, tmp_path):
        """(a) Another speed limit, but the same edge IDs and so the same interface hash."""
        other = tmp_path / "swapped.net.xml"
        other.write_text(TOY_NET.read_text().replace('speed="13.89"', 'speed="11.11"'))
        policy = mp.describe_multimap_checkpoint(P2, other)
        assert policy["expected_runtime_interface_hash"] == world.policies["p2"]["expected_runtime_interface_hash"]
        self.refuse(copy("p2", "L*"), dict(self.expected(), net_sha256=sha256_file(other)), policy,
                    "net_sha256 of the file_hashes .*net_sha256 of the demand manifest")

    def test_wrong_checkpoint(self, world, copy):
        """(c)"""
        run_dir = copy("p2", "L*")
        self.refuse(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"], "provenance: checkpoint_sha256 is")
        self.refuse(run_dir, self.expected(), world.policies["t3"], "expected checkpoint: checkpoint_sha256")
        self.refuse(run_dir, self.expected(), None, "needs the expected checkpoint")

    def test_wrong_signal_delay(self, world, copy):
        """(d)"""
        self.refuse(copy("p2", "L*"), dict(self.expected(), include_signal_delay=True), world.policies["p2"],
                    "include_signal_delay of the interface is False, expected True")
        self.refuse(world.runs["base", "A3"], spec_of("A3", include_signal_delay=True).expected(), None,
                    "include_signal_delay of the interface is False, expected True")

    def test_wrong_finalist(self, world):
        self.refuse(world.runs["a4-f1f2", "A4*"], spec_of("A4*-F1F2F3").expected(), None, "rules are not those of A4")

    @pytest.mark.parametrize("tamper, message", [
        # (b)
        (in_provenance(lambda p: p["extra"].update(edge_embeddings_sha256="0" * 64)),
         "provenance: edge_embeddings_sha256"),
        (in_provenance(lambda p: p["extra"].update(interface_hash=SAVED_INTERFACE)), "expected runtime interface"),
        (in_provenance(lambda p: p["file_hashes"].update(checkpoint="0" * 64)), "file_hashes: checkpoint is '0000"),
        (in_provenance(lambda p: p["extra"]["run_config"]["interface"].update(route_k=5)), "recorded interface"),
        # (e)
        (in_provenance(lambda p: drop_option(p, "--collision.check-junctions")),
         "needs --collision.check-junctions true"),
        (in_provenance(lambda p: p["sumo_command"].__setitem__(
            p["sumo_command"].index("--collision.check-junctions") + 1, "false")), "needs --collision.check-junctions"),
        (in_provenance(lambda p: drop_option(p, "--collision-output")), "needs --collision-output"),
        (in_provenance(lambda p: p["sumo_command"].append("--no-warnings")), "has --no-warnings"),
        (in_provenance(lambda p: p["sumo_command"].append("--no-warnings=true")), "has --no-warnings"),
        (in_provenance(lambda p: p["effective_options"].update({"no-warnings": "true"})), "ran with no-warnings"),
        (in_provenance(lambda p: p.update(trajectory_hash="0" * 64)), "trajectory_hash differs"),
        (in_provenance(lambda p: p["extra"].pop("rules")), "rules are not those"),
        (in_provenance(lambda p: p["extra"]["spec"].update(controlled=61)), "controlled is 61"),
        (in_provenance(lambda p: p["extra"]["multimap_run_key"].update(stage="x")), "multimap_run_key"),
        (lambda d: edit_json(d / "result.json", lambda r: r.update(mean_cost=1.0)), "mean_cost is 1.0"),
        (lambda d: edit_json(d / "result.json", lambda r: r.update(event_hash="0" * 64)), "event_hash of result"),
        (lambda d: edit_json(d / "result.json", lambda r: r.update(problems=["x"])), "TripLedger integrity"),
        (lambda d: edit_json(d / "trip_ledger.json", lambda p: p["trips"][3].update(cost=1.0)), r"TripLedger.cost\(\)"),
        (lambda d: edit_json(d / "demand_manifest.json", lambda p: p["trips"].pop()), "does not match its stored hash"),
        (drop_events, "cannot be read|integrity"),
        (lambda d: (d / "collisions.xml").unlink(), "missing files: collisions.xml"),
        (lambda d: (d / "collisions.xml").write_text("<collisions><collision/></collisions>"), "collision_count"),
        (lambda d: (d / "routes.rou.xml").write_text((d / "routes.rou.xml").read_text() + "\n"),
         "routes.rou.xml is not the file"),
        (lambda d: (d / "provenance.json").write_text("{"), "cannot be read"),
    ])
    def test_edited_files(self, world, copy, tamper, message):
        run_dir = copy("p2", "L*")
        tamper(run_dir)
        self.refuse(run_dir, self.expected(), world.policies["p2"], message)

    # Findings of the review: what a run claims to be, and what SUMO was given.
    @pytest.mark.parametrize("tamper, message", [
        (in_result(arm="FR-len"), "result: arm is 'FR-len'"),
        (in_result(scenario_seed=40000), "result: scenario_seed is 40000"),
        (in_result(sumo_replicate=999), "result: sumo_replicate is 999"),
        (in_result(train_seed=777), "result: train_seed is 777"), (in_result(stratum="M"), "result: stratum is 'M'"),
        (in_result(net_sha256="0" * 64), "result: net_sha256"),
        (in_result(checkpoint_sha256="0" * 64), "result: checkpoint_sha256"),
        (in_result(completion_sha256="0" * 64), "result: completion_sha256"),
        (lambda d: edit_json(d / "result.json", lambda r: r.pop("train_seed")), "result: no train_seed"),
        (in_result(final_time=0), "final_time is 0"), (in_result(final_time=4000.5), "final_time is 4000.5"),
        (in_result(final_time=float("nan")), "final_time is nan"), (in_result(final_time=None), "final_time is None"),
        (in_result(final_time=float("inf")), "final_time is inf"), (in_result(route_failures=1), "route_failures is 1"),
        (lambda d: edit_json(d / "result.json", lambda r: r.pop("route_failures")), "route_failures is None"),
        (in_provenance(lambda p: p["extra"].pop("completion_sha256")), "provenance: completion_sha256 is None"),
        (in_provenance(lambda p: p["extra"].update(train_seed=777)), "provenance: train_seed is 777"),
        (in_provenance(lambda p: p["extra"].update(checkpoint_sha256="0" * 64)), "provenance: checkpoint_sha256"),
        (in_provenance(lambda p: p["file_hashes"].update(checkpoint="0" * 64)), "provenance file_hashes: checkpoint"),
        (in_provenance(lambda p: p["file_hashes"].update(replay="0" * 64)), "replay file has SHA-256 0000"),
        (in_provenance(lambda p: drop_option(p, "--net-file")), "needs --net-file exactly once, got \\[\\]"),
        (in_provenance(lambda p: p["sumo_command"].extend(["--net-file", str(TOY_NET)])), "needs --net-file exactly"),
        (in_provenance(lambda p: p["sumo_command"].extend(["-n", str(TOY_NET)])), "needs --net-file exactly once"),
        (in_provenance(lambda p: set_option(p, "--net-file", str(NET_WITH_X))),
         "--net-file of the SUMO command is .*--net-file of the SUMO command has SHA-256"),
        (in_provenance(lambda p: set_option(p, "--net-file", "/moved/other.net.xml")), "--net-file of the SUMO command is"),
        (in_provenance(lambda p: set_option(p, "-c", "/x/other.sumocfg")), "needs -c with run.sumocfg"),
        (lambda d: (d / "run.sumocfg").unlink(), "missing files: run.sumocfg"),
        (lambda d: (d / "run.sumocfg").write_text("<configuration/>"), "run.sumocfg is not the file"),
        (in_provenance(lambda p: p["file_hashes"].pop("sumocfg")), "run.sumocfg is not the file"),
        (in_options(seed="1"), "ran with seed='1'"), (in_options(time_to_teleport="20"), "ran with time-to-teleport='20'"),
        (in_options(time_to_teleport="<unavailable: X>"), "ran with time-to-teleport='<unavailable"),
        (in_options(step_length="0.5"), "ran with step-length='0.5'"),
        (in_options(**{"emergencydecel.warning_threshold": "1"}), "ran with emergencydecel.warning-threshold='1'"),
        (in_provenance(lambda p: p["effective_options"].pop("step-length")), "ran with step-length=None"),
    ])
    def test_edited_identity(self, world, copy, tamper, message):
        run_dir = copy("t3", "L*")
        tamper(run_dir)
        self.refuse(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"], message)

    def test_a_moved_net_and_other_number_formats_are_accepted(self, world, copy):
        run_dir = copy("t3", "L*")
        in_provenance(lambda p: set_option(p, "--net-file", "/moved/" + TOY_NET.name))(run_dir)
        in_provenance(lambda p: set_option(p, "-c", "/moved/run.sumocfg"))(run_dir)
        in_options(time_to_teleport="300.00", step_length="1.00")(run_dir)
        mp.validate_multimap_run(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"])

    def test_the_configuration_of_another_run(self, world, copy):
        """An existing file with the right name, while the one in the run directory is untouched."""
        run_dir, other = copy("t3", "L*"), world.runs["base", "A3"] / "run.sumocfg"
        assert sha256_file(other) != sha256_file(run_dir / "run.sumocfg")
        for value in (str(other), os.path.relpath(other, REPO), str(other.parent)):
            in_provenance(lambda p: set_option(p, "-c", value))(run_dir)
            self.refuse(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"], "-c")
        in_provenance(lambda p: set_option(p, "-c", str(other)))(run_dir)
        self.refuse(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"], "-c of the SUMO command has SHA-256")

    def test_a_mixture_without_a_seed_in_any_record(self, world, copy):
        run_dir = copy("t3", "L*")
        in_result(train_seed=None)(run_dir)
        in_provenance(lambda p: p["extra"].update(train_seed=None))(run_dir)
        with pytest.raises(mp.MultimapValidationError, match="train_seed is None") as error:
            mp.validate_multimap_run(
                run_dir, self.expected(mr.T3_CHECKPOINT), dict(world.policies["t3"], train_seed=None))
        assert len(error.value.problems) == 1

    @pytest.mark.parametrize("tamper, message", [
        (in_result(sumo_replicate=False), "result: sumo_replicate is False"),
        (in_result(route_failures=False), "route_failures is False"),
        (in_result(live_conflicting_greens=False), "result: live_conflicting_greens is False"),
        (in_provenance(lambda p: p["extra"]["spec"].update(policy_seed=False)), "policy_seed is False"),
        (in_provenance(lambda p: p["extra"]["multimap_run_key"].update(sumo_replicate=False)), "multimap_run_key of prov")])
    def test_booleans_are_not_counts(self, world, copy, tamper, message):
        run_dir = copy("base", "A3")
        tamper(run_dir)
        self.refuse(run_dir, spec_of("A3").expected(), None, message)

    @pytest.mark.parametrize("tamper, message", [
        (in_result(train_seed=101.0), "result: train_seed is 101.0, expected 101"),
        (in_result(scenario_seed=float(SEED)), "result: scenario_seed is 101200.0"),
        (in_result(collision_count=0.0), "result: collision_count is 0.0"),
        (in_result(route_failures=0.0), "route_failures is 0.0"),
        (lambda d: edit_json(d / "result.json", lambda r: r["spec"].update(horizon=4000.0)),
         "spec of result: horizon is 4000.0"),
        (lambda d: edit_json(d / "result.json", lambda r: r["multimap_run_key"].update(sumo_replicate=0.0)),
         "multimap_run_key of result"),
        (lambda d: edit_json(d / "result.json", lambda r: r["route_change_log_summary"].update(
            changes=float(r["route_change_log_summary"]["changes"]))), "result: route_change_log_summary"),
        (in_provenance(lambda p: p["extra"].update(train_seed=101.0)), "provenance: train_seed is 101.0"),
        (in_provenance(lambda p: p["extra"]["run_config"]["protocol"].update(horizon=4000.0)), "protocol: horizon is 4000.0"),
        (lambda d: edit_json(d / "trip_ledger.json", lambda p: p["trips"][3].update(
            teleport_starts=float(p["trips"][3]["teleport_starts"]))), "teleport_starts")])
    def test_floats_are_not_integers(self, world, copy, tamper, message):
        """Every value stays equal to the right one."""
        run_dir = copy("t3", "L*")
        tamper(run_dir)
        self.refuse(run_dir, self.expected(mr.T3_CHECKPOINT), world.policies["t3"], message)

    @pytest.mark.parametrize("number", [False, 0.0])
    def test_event_numbers_are_integers(self, copy, number):
        run_dir = copy("base", "A3")
        first, rest = (run_dir / "events.jsonl").read_text().split("\n", 1)
        (run_dir / "events.jsonl").write_text(json.dumps(dict(json.loads(first), sequence=number)) + "\n" + rest)
        self.refuse(run_dir, spec_of("A3").expected(), None, "event 0 has the number {}".format(number))

    def test_a_demand_with_a_float_seed(self, copy):
        """With its own hash in every record, because the hash of the manifest covers the type of the seed."""
        run_dir = copy("base", "A3")
        path = run_dir / "demand_manifest.json"
        manifest = DemandManifest.load(path)
        path.unlink()
        changed = DemandManifest(manifest.trips, float(manifest.scenario_seed), manifest.net_sha256)
        changed.save(path)
        digest = changed.manifest_hash()
        in_result(manifest_sha256=digest)(run_dir)
        in_provenance(lambda p: p["extra"].update(manifest_sha256=digest))(run_dir)
        edit_json(run_dir / "trip_ledger.json", lambda p: p["summary"].update(manifest_sha256=digest))
        self.refuse(run_dir, spec_of("A3").expected(), None, "the demand has scenario seed 101200.0")

    def test_an_interval_may_be_a_float_or_an_integer(self, world, copy):
        """``spawn_interval`` is a measurement: 1 and 1.0 are the same run."""
        expected = spec_of("A3").expected()
        assert isinstance(expected["spawn_interval"], float)
        mp.validate_multimap_run(world.runs["base", "A3"], dict(expected, spawn_interval=1))
        run_dir = copy("base", "A3")
        edit_json(run_dir / "result.json", lambda r: r["spec"].update(spawn_interval=1))
        mp.validate_multimap_run(run_dir, expected)
        edit_json(run_dir / "result.json", lambda r: r["spec"].update(spawn_interval=True))
        self.refuse(run_dir, expected, None, "spawn_interval is True")

    @pytest.mark.parametrize("value", [False, 0.0, -1, None])
    @pytest.mark.parametrize("name", ["count", "yielding_count", "identical_reinstalls"])
    def test_a_malformed_monitor_with_matching_records(self, copy, name, value):
        run_dir = copy("fr-ctrl", "FR-len")  # Its three counters are 0, so False and 0.0 equal them.

        def in_monitor(monitor):
            counters = monitor if name == "identical_reinstalls" else monitor["live_conflicting_greens"]
            assert name in counters
            counters[name] = value

        def in_record(record):
            if name == "count":
                record["live_conflicting_greens"] = value
            if name == "identical_reinstalls":
                record["route_change_log_summary"][name] = value
        edit_json(run_dir / "monitor.json", in_monitor)
        edit_json(run_dir / "result.json", in_record)
        in_provenance(lambda p: in_record(p["extra"]))(run_dir)
        self.refuse(run_dir, spec_of("FR-len").expected(), None, "monitor.json: .*{} is {}".format(name, value))

    @pytest.mark.parametrize("value", [1, 1.0, "yes", None])
    def test_whether_a_route_was_accepted_is_a_boolean(self, copy, value):
        run_dir = copy("base", "A3")
        edit_json(run_dir / "monitor.json", lambda m: next(
            entry for entry in m["route_change_log"] if entry["accepted"]).update(accepted=value))
        self.refuse(run_dir, spec_of("A3").expected(), None, "monitor.json: .*accepted")

    @pytest.mark.parametrize("name, value", [("sumo_replicate", False), ("controlled", 60.5), ("horizon", 4000.0)])
    def test_an_expected_spec_with_other_types(self, world, name, value):
        self.refuse(world.runs["base", "A3"], dict(spec_of("A3").expected(), **{name: value}), None,
                    "expected spec: {} must be an integer".format(name))

    def test_a_seed_that_was_never_allowed(self, world):
        for seed, message in ((40000, "scenario seed: .*spent"), (60000, "scenario seed: .*outside of the block")):
            self.refuse(world.runs["base", "A3"], dict(spec_of("A3").expected(), scenario_seed=seed), None, message)

    def test_a_journal_with_a_route_failure(self, world, copy):
        run_dir = copy("base", "A3")
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        events.append(dict(events[-1], kind="route_failed", sequence=len(events), data={"requested": [], "error": "x"}))
        (run_dir / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        self.refuse(run_dir, spec_of("A3").expected(), None, "route_failures is 0, the events have 1")
        in_result(route_failures=1)(run_dir)
        mp.validate_multimap_run(run_dir, spec_of("A3").expected())

    @pytest.mark.parametrize("name, change, message", UNPROVEN)
    def test_a_policy_that_is_not_promotable(self, world, name, change, message):
        checkpoint = {"p2": mr.P2_CHECKPOINT, "t3": mr.T3_CHECKPOINT}[name]
        self.refuse(world.runs[name, "L*"], self.expected(checkpoint), dict(world.policies[name], **change), message)

    def test_the_replay_file_belongs_to_the_run(self, world):
        run_dir, expected = world.root / "extra/departure", world.extra["departure"].expected()
        assert json.loads((run_dir / "provenance.json").read_text())["file_hashes"]["replay"] == expected["replay_sha256"]
        self.refuse(run_dir, dict(expected, replay_sha256="0" * 64), None,
                    "replay file has SHA-256 .*multimap_run_key of provenance")
        self.refuse(run_dir, dict(expected, replay_sha256=None), None, "expected spec: replay_sha256 is None")
        with pytest.raises(mp.MultimapValidationError, match="expected spec has no replay_sha256"):
            mp.validate_multimap_run(run_dir, {k: v for k, v in expected.items() if k != "replay_sha256"})

    @staticmethod
    def with_replay(world, run_dir, path):
        """The expected spec for this replay file, after every record of the run was changed to fit it."""
        digest = sha256_file(path)
        expected = dict(world.extra["departure"].expected(), replay_routes_path=str(path), replay_sha256=digest)
        key = mm.run_key_of(expected)
        identity = {"multimap_run_key": key.to_dict(), "run_id": key.run_id()}
        in_result(replay_sha256=digest, **identity)(run_dir)
        in_provenance(lambda p: (p["file_hashes"].update(replay=digest), p["extra"].update(identity),
                                 p["extra"]["spec"].update(replay_routes_path=str(path))))(run_dir)
        return expected

    @pytest.mark.parametrize("change, message", [
        (None, "version is None"),  # monitor.json instead of a replay.
        ({"commands": []}, "not the hash of the commands"), ({"mode": "recorded_steps"}, "not that of replay_source"),
        ({"manifest_sha256": "0" * 64}, "manifest_sha256 is '0000"), ({"scenario_seed": SEED + 1}, "scenario_seed is"),
        ({"net_sha256": "0" * 64}, "net_sha256 is '0000"), ({"sumo_replicate": False}, "sumo_replicate is False"),
        ({"version": True}, "version is True"), ({"version": 1.0}, "version is 1.0"),
        ({"scenario_seed": float(SEED)}, "scenario_seed is 101200.0"), ({"sumo_replicate": 0.0}, "sumo_replicate is 0.0"),
        ({"commands": [{"time": 1.0}]}, "must be a list")])
    def test_a_malformed_replay_with_matching_records(self, world, tmp_path, change, message):
        run_dir = Path(shutil.copytree(world.root / "extra/departure", tmp_path / "run"))
        path = run_dir / "monitor.json"
        if change is not None:
            path = tmp_path / "replay.json"
            shutil.copy(world.extra["departure"].replay_routes_path, path)
            mp.validate_multimap_run(run_dir, self.with_replay(world, run_dir, path))
            edit_json(path, lambda p: p.update(change))
        with pytest.raises(mp.MultimapValidationError, match=message) as error:
            mp.validate_multimap_run(run_dir, self.with_replay(world, run_dir, path))
        assert all("replay file" in problem for problem in error.value.problems), "nothing else is wrong"

    def test_the_replay_file_must_still_exist(self, world, tmp_path):
        run_dir = Path(shutil.copytree(world.root / "extra/departure", tmp_path / "run"))
        path = tmp_path / "replay.json"
        shutil.copy(world.extra["departure"].replay_routes_path, path)
        expected = self.with_replay(world, run_dir, path)
        recorded = {k: v for k, v in expected.items() if k != "replay_routes_path"}
        mp.validate_multimap_run(run_dir, recorded)  # Found by the path in the provenance.
        path.write_bytes(path.read_bytes() + b"\n")
        self.refuse(run_dir, recorded, None, "replay file .* SHA-256")
        path.unlink()
        self.refuse(run_dir, expected, None, "replay file .* cannot be read")
        in_provenance(lambda p: p["extra"]["spec"].pop("replay_routes_path"))(run_dir)
        self.refuse(run_dir, recorded, None, "replay file .*no path")

    @pytest.mark.parametrize("path, tag, vehicle_id, message", [
        ("routes.rou.xml", "vehicle", "7", "duplicate IDs in the route file for 1 trips, e.g. \\['7'\\]"),
        ("routes.rou.xml", "vehicle", "30", "duplicate IDs in the route file"),  # A controlled one.
        ("trips.trips.xml", "trip", "7", "duplicate IDs in the trip file")])
    def test_duplicate_vehicles(self, world, copy, path, tag, vehicle_id, message):
        run_dir = copy("base", "A0t")
        repeat_element(run_dir, path, tag, vehicle_id)
        for strict in (False, True):
            with pytest.raises(mp.MultimapValidationError, match=message):
                mp.reconcile_two_chain_demand(run_dir, TOY_NET, 60, 20, strict, root=world.root)

    def test_duplicate_vehicles_of_the_strict_pass(self, world, monkeypatch):
        from core import demand_manifest as dm
        read = dm.read_routes
        monkeypatch.setattr(dm, "read_routes", lambda path: read(path) + (
            read(path)[:1] if str(path).endswith("strict.rou.xml") else []))
        with pytest.raises(mp.MultimapValidationError, match="strict duarouter wrote duplicate IDs"):
            mp.reconcile_two_chain_demand(world.runs["base", "A0t"], TOY_NET, 60, 20, root=world.root)

    # (f)
    @staticmethod
    def _without_background_trip(run_dir, path):
        text = (run_dir / path).read_text()
        pattern = {"trips.trips.xml": r'<trip id="7"[^>]*/>',
                   "routes.rou.xml": r'<vehicle id="7" .*?</vehicle>'}[path]
        shorter = re.sub(pattern, "", text, flags=re.S)
        assert shorter != text
        (run_dir / path).write_text(shorter)

    def _drop_from_manifest(self, run_dir):
        path = run_dir / "demand_manifest.json"
        manifest = DemandManifest.load(path)
        path.unlink()
        DemandManifest(tuple(t for t in manifest.trips if t.vehicle_id != "7"), manifest.scenario_seed,
                       manifest.net_sha256).save(path)

    @pytest.mark.parametrize("where, message", [
        ("trips.trips.xml", "19 trips in the trip file, expected 20"),
        ("routes.rou.xml", "background chain: no full route"),
        ("ledger", "background chain: the ledger has another"), ("manifest", "19 trips in the manifest"),
        ("origin", "background chain: the manifest does not have the requested trip")])
    def test_dropped_background_trip(self, world, copy, where, message):
        run_dir = copy("base", "A0t")
        if where == "ledger":
            edit_json(run_dir / "trip_ledger.json", lambda p: p.update(
                trips=[t for t in p["trips"] if t["vehicle_id"] != "7"]))
        elif where == "manifest":
            self._drop_from_manifest(run_dir)
        elif where == "origin":
            text = (run_dir / "trips.trips.xml").read_text()
            (run_dir / "trips.trips.xml").write_text(re.sub(r'(<trip id="7" depart=")', r"\g<1>1", text))
        else:
            self._without_background_trip(run_dir, where)
        with pytest.raises(mp.MultimapValidationError, match=message):
            mp.reconcile_two_chain_demand(run_dir, TOY_NET, 60, 20, root=world.root)

    def test_wrong_net_and_counts_in_the_demand(self, world):
        run_dir = world.runs["base", "A0t"]
        with pytest.raises(mp.MultimapValidationError, match="controlled chain: 60 trips in the manifest, expected 61"):
            mp.reconcile_two_chain_demand(run_dir, TOY_NET, 61, 20, False, root=world.root)
        with pytest.raises(mp.MultimapValidationError, match="demand was made on another net"):
            mp.reconcile_two_chain_demand(run_dir, world.extra["all_green"].net, 60, 20, False, root=world.root)

    @pytest.mark.parametrize("controlled, background, message", [
        (60.0, 20, "expected_controlled must be .*60.0"), (True, 20, "expected_controlled must be .*True"),
        (0, 20, "expected_controlled must be"), ("60", 20, "expected_controlled must be"),
        (60, 20.0, "expected_background must be .*20.0"), (60, False, "expected_background must be .*False"),
        (60, -1, "expected_background must be"), (60, None, "expected_background must be")])
    def test_expected_counts_are_integers(self, world, controlled, background, message):
        with pytest.raises(mp.MultimapValidationError, match=message):
            mp.reconcile_two_chain_demand(
                world.runs["base", "A0t"], TOY_NET, controlled, background, False, root=world.root)

    @pytest.mark.parametrize("origin, routable", [("gneE10", True), (None, False)])
    def test_strict_duarouter_does_not_ignore_errors(self, world, tmp_path, origin, routable):
        from core.demand_manifest import load_net, passenger_connections, passenger_edges
        if origin is None:  # An edge that leads into a dead end.
            origin = next(e.getID() for e in passenger_edges(load_net(TOY_NET)) if not passenger_connections(e))
        trips = tmp_path / "trips.xml"
        trips.write_text('<routes><trip id="0" depart="0" from="{}" to="gneE11"/></routes>'.format(origin))
        routes, failures, _ = mp._strict_duarouter(TOY_NET, trips, world.root)
        assert (set(routes), bool(failures)) == ({"0"} if routable else set(), not routable)
        assert routable or "failed with code" in failures[0]


def test_reverse_edge_audit():
    from core.demand_manifest import load_net
    net = load_net(TOY_NET)
    lengths = {e: net.getEdge(e).getLength() for e in ("gneE10", "-gneE10", "gneE11")}
    audit = mp.reverse_edge_audit(net, [
        ("gneE10", "-gneE10", ["gneE10", "gneE11", "-gneE10"]), ("gneE10", "gneE11", ["gneE10", "gneE11"]),
        ("gneE10", "gneE10", ["gneE10"])])
    assert (audit["trips"], audit["count"]) == (3, 1)
    assert audit["mean_detour_ratio"] == pytest.approx(
        sum(lengths.values()) / (lengths["gneE10"] + lengths["-gneE10"]))


# --------------------------------------------------------------------------
# Runner without a simulation
# --------------------------------------------------------------------------
COMMAND = {"time": 3.0, "vehicle_id": "a", "route": ["e", "f"]}


class TestRunner:
    def test_importing_does_not_choose_a_backend(self):
        code = ("import sys; from tools import multimap_runner, multimap_provenance; "
                "sys.exit(any(m in sys.modules for m in ('traci', 'libsumo', 'torch')))")
        assert subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO,
                              env=dict(os.environ, PYTHONPATH=str(REPO))).returncode == 0

    @pytest.mark.parametrize("changes, error", [
        (dict(scenario_seed=50000), "reserved"), (dict(scenario_seed=40000), "spent"),
        (dict(scenario_seed=60000), "outside of the block"),
        (dict(scenario_seed=100000, purpose="nyc_gate_ref"), "does not fit the net"),
        (dict(scenario_seed=60000, purpose="gate_d0_d3", map_key="map_a_v1",
              net="configurations/maps/simple_nyc_fixed.net.xml"), "does not fit the net")])
    def test_refused_before_anything_is_written(self, tmp_path, changes, error):
        with pytest.raises(ValueError, match=error):
            mr.execute_multimap_run(spec_of("FR-len", **changes), tmp_path / "root/run", tmp_path / "root")
        assert not (tmp_path / "root").exists()

    @pytest.mark.skipif(not (REPO / PILOT).exists(), reason="no run archive")
    def test_a_pilot_policy_is_refused(self):
        with pytest.raises(mp.MultimapValidationError, match="is not promotable"):
            mr._describe_policy(spec_of("L*", checkpoint=PILOT), str(TOY_NET))

    def test_results_are_never_overwritten(self, tmp_path):
        (tmp_path / "run").mkdir()
        for run in (mr.execute_multimap_run, mr.run_in_subprocess):
            with pytest.raises(FileExistsError):
                run(spec_of("FR-len"), tmp_path / "run", tmp_path)

    @pytest.mark.parametrize("workers", [True, False, 1.0, 2.5, "2", None, 0, -1, mm.MAX_WORKERS + 1])
    def test_the_number_of_workers_is_an_integer(self, tmp_path, monkeypatch, workers):
        def started(*args, **kwargs):
            raise AssertionError("a run was started")
        monkeypatch.setattr(mr, "run_in_subprocess", started)
        monkeypatch.setattr(mp, "describe_multimap_checkpoint", started)
        with pytest.raises(ValueError, match="number of workers must be"):
            mr.run_group([spec_of("FR-len")], tmp_path / "root/group", tmp_path / "root", workers)
        with pytest.raises(ValueError, match="number of workers must be"):
            mr.toy_roundtrip(tmp_path / "root/toy", tmp_path / "root", workers)
        assert not (tmp_path / "root").exists()

    def test_monitor_only_watches(self):
        """The decisions pass through as the same object, and each kind of event is logged once."""
        vehicles = {"a": 10.0, "b": 10.0, "c": 10.0}
        state = SimpleNamespace(time=0.0, light="GrG", moved=[])
        traci = SimpleNamespace(
            simulation=SimpleNamespace(getTime=lambda: state.time, getStartingTeleportIDList=lambda: state.moved,
                                       getEndingTeleportIDList=lambda: []),
            vehicle=SimpleNamespace(
                getIDList=lambda: list(vehicles), getSpeed=vehicles.get, getLaneID=lambda v: "e_0",
                getLanePosition=lambda v: 1.0, getRoute=lambda v: ("x", "e", "f"), getRouteIndex=lambda v: 1),
            trafficlight=SimpleNamespace(getRedYellowGreenState=lambda tls: state.light))
        decisions, reports = {"a": ["e", "f"], "b": ["e", "g"]}, []
        controller = SimpleNamespace(make_decisions=lambda v, c: decisions, requires_full_routes=True,
                                     on_route_apply_result=lambda *args: reports.append(args))
        monitor = mr.MonitoredController(controller, traci, {"T": ((0, 1), (0, 2))})
        assert monitor.make_decisions([], None) is decisions and monitor.requires_full_routes is True
        assert not hasattr(monitor, "should_control_vehicle"), "a missing hook stays missing"
        for vehicle, route in decisions.items():
            monitor.on_route_apply_result(vehicle, route, True, route)
        assert len(reports) == 2 and monitor.identical_reinstalls == 1
        assert monitor.route_change_log == [
            {"time": 0.0, "vehicle_id": "b", "old_route": ["e", "f"], "new_route": ["e", "g"], "accepted": True}]

        monitor.observe_step()
        vehicles.update(a=5.4, b=5.3, c=0.0)  # a: exactly the limit. c was moved by a teleport.
        state.time, state.light, state.moved = 1.0, "Ggr", ["c"]
        monitor.observe_step()
        assert [(e["vehicle_id"], e["time"]) for e in monitor.step_hard_braking_events] == [("b", 1.0)]
        greens = monitor.conflicting_greens()
        assert (greens["count"], greens["yielding_count"]) == (1, 1)
        assert greens["states"] == [{"tls": "T", "state": "GrG", "steps": 1, "pairs": [(0, 2)]}]

    COMMANDS = [COMMAND]

    def replay(self, tmp_path, **changes):
        path = tmp_path / "replay.json"
        spec = spec_of("FR-replay", replay_source="r:departure", replay_routes_path=str(path))
        payload = {"version": 1, "mode": "departure", "replay_source": "r:departure", "net_sha256": "n",
                   "scenario_seed": SEED, "sumo_replicate": 0, "commands_sha256": mm.canonical_sha256(self.COMMANDS),
                   "commands": self.COMMANDS, **changes}
        path.write_text(json.dumps(payload))
        return spec, payload

    def test_replay_must_fit_the_run(self, tmp_path):
        spec, good = self.replay(tmp_path)
        assert mr.load_replay(spec, "n") == (good, sha256_file(tmp_path / "replay.json"))
        assert spec.expected()["replay_sha256"] == sha256_file(tmp_path / "replay.json")
        with pytest.raises(ValueError, match="net_sha256"):
            mr.load_replay(spec, "other")
        with pytest.raises(ValueError, match="scenario_seed"):
            mr.load_replay(replace(spec, scenario_seed=SEED + 1), "n")

    @pytest.mark.parametrize("changes, message", [
        ({"mode": "recorded_steps"}, "mode 'recorded_steps' is not that of replay_source"),
        ({"version": 1.0}, "version is 1.0"), ({"scenario_seed": float(SEED)}, "scenario_seed is 101200.0"),
        ({"sumo_replicate": 0.0}, "sumo_replicate is 0.0"),
        ({"mode": "steps"}, "unknown mode"), ({"commands": []}, "not the hash of the commands"),
        ({"commands": [dict(COMMAND, time=4.0)]}, "not the hash of the commands"),
        ({"commands_sha256": None}, "not the hash of the commands"), ({"commands": None}, "must be a list"),
        *(({"commands": [dict(COMMAND, **wrong)]}, "must be a list") for wrong in (
            {"time": "3"}, {"time": True}, {"time": float("nan")}, {"vehicle_id": 7}, {"vehicle_id": ""}, {"route": []},
            {"route": "e f"}, {"route": ["e", 1]})), ({"commands": ["a"]}, "must be a list")])
    def test_a_changed_replay_is_refused(self, tmp_path, changes, message):
        spec, _ = self.replay(tmp_path, **changes)
        with pytest.raises(ValueError, match=message):
            mr.load_replay(spec, "n")

    def test_a_recorded_replay_with_another_mode_and_no_commands(self, world):
        """The change that the review made to a real replay."""
        path = world.root / "replay_tampered.json"
        payload = json.loads((world.root / "replay_recorded_steps.json").read_text())
        assert payload["commands"]
        path.write_text(json.dumps(dict(payload, mode="departure", commands=[])))
        with pytest.raises(ValueError, match="is not that of replay_source .*not the hash of the commands"):
            mr.load_replay(replace(world.extra["recorded_steps"], replay_routes_path=str(path)), payload["net_sha256"])


# --------------------------------------------------------------------------
# 7. Option A, TS1 and TS2
# --------------------------------------------------------------------------
H = 4000.0


class TestCosts:
    RELEASES = (0.0, 100.0, 224.8125, 449.71875)

    def cost(self, tmp_path, release, events=(), vaporized="", exit_time=1000, log="", arrives=True):
        """One vehicle that leaves the network at ``exit_time``. ``events``: (time, kind)."""
        ledger = TripLedger([TripRecord("v", CONTROLLED, "A", "D", release)], H)
        inserted = int(release) + 1
        steps = {inserted: {"departed": ["v"]}}
        for time, kind in events:
            steps.setdefault(time, {})[kind] = ["v"]
        if arrives:
            steps.setdefault(exit_time, {})["arrived"] = ["v"]
        for time in sorted(steps):
            ledger.record_step(time, **steps[time])
        ledger.finalize_horizon(H, alive=[] if arrives else ["v"])
        arrival = exit_time - 1 if arrives else -1
        (tmp_path / "tripinfo.xml").write_text(
            '<tripinfos><tripinfo id="v" depart="{}" departDelay="0" arrival="{}" arrivalLane="{}" timeLoss="0" '
            'waitingTime="0" vaporized="{}"/></tripinfos>'.format(
                inserted - 1, arrival, "D_0" if arrives else "", vaporized))
        (tmp_path / "error.log").write_text(log)
        ledger.reconcile(tmp_path / "tripinfo.xml", [tmp_path / "error.log"])
        ledger.require_integrity()
        endpoints = ledger.endpoints()
        assert (endpoints["mean_cost"], endpoints["mean_cost_ts1"], endpoints["mean_cost_ts2"]) == ledger.cost("v")
        return ledger.outcome("v"), tuple(ledger.cost("v"))

    @pytest.mark.parametrize("release", RELEASES)
    def test_all_outcomes(self, tmp_path, release):
        cap = H - release
        assert self.cost(tmp_path, release) == (Outcome.ARRIVED_CLEAN, (1000 - release,) * 3)
        assert self.cost(tmp_path, release, arrives=False) == (Outcome.UNFINISHED, (cap,) * 3)
        moved = [(500, "teleport_started"), (505, "teleport_ended")]
        assert self.cost(tmp_path, release, moved) == (
            Outcome.ARRIVED_AFTER_TELEPORT, (cap, 1000 - release, 1300 - release))
        assert self.cost(tmp_path, release, moved, exit_time=3900) == (
            Outcome.ARRIVED_AFTER_TELEPORT, (cap, 3900 - release, cap)), "TS2 is capped at H"

    @pytest.mark.parametrize("release", RELEASES)
    def test_teleported_past_the_destination(self, tmp_path, release):
        cap, past = H - release, Outcome.TELEPORTED_PAST_DESTINATION
        started = [(1000, "teleport_started")]
        assert self.cost(tmp_path, release, started, "teleport") == (past, (cap, 1000 - release, 1300 - release))
        # Only SUMO's log says that the vehicle passed its last edge.
        log = "Warning: Vehicle 'v' teleports beyond arrival edge 'D', time=999.00.\n"
        assert self.cost(tmp_path, release, (), "teleport", log=log) == (past, (cap, 1000 - release, 1000 - release))
        # Like --time-to-teleport.remove: no evidence that the vehicle ever got there.
        assert self.cost(tmp_path, release, (), "teleport") == (past, (cap,) * 3)


# --------------------------------------------------------------------------
# 8. Event archive
# --------------------------------------------------------------------------
class TestEventsArchive:
    CONTENT = b'{"sequence": 0}\n' * 5000

    @pytest.fixture
    def run_dir(self, tmp_path):
        run_dir = tmp_path / "root/run"
        run_dir.mkdir(parents=True)
        (run_dir / "events.jsonl").write_bytes(self.CONTENT)
        return run_dir

    def test_round_trip(self, run_dir):
        raw_sha256 = sha256_file(run_dir / "events.jsonl")
        manifest = mp.archive_events_jsonl(run_dir, run_dir.parent)
        assert sorted(p.name for p in run_dir.iterdir()) == ["events.jsonl.gz", "events_archive_manifest.json"]
        assert manifest["raw_sha256"] == raw_sha256 and manifest["raw_bytes"] == len(self.CONTENT)
        assert gzip.decompress((run_dir / "events.jsonl.gz").read_bytes()) == self.CONTENT
        assert mp.verify_events_archive(run_dir) == mp.archive_events_jsonl(run_dir, run_dir.parent) == manifest

    @pytest.mark.parametrize("damage", [
        lambda data: data[:-20], lambda data: data[:50] + bytes([data[50] ^ 1]) + data[51:],
        lambda data: gzip.compress(b"other")])
    def test_corruption(self, run_dir, damage):
        mp.archive_events_jsonl(run_dir, run_dir.parent)
        archive = run_dir / "events.jsonl.gz"
        archive.write_bytes(damage(archive.read_bytes()))
        with pytest.raises(mp.EventsArchiveError, match="does not match its manifest"):
            mp.verify_events_archive(run_dir)
        # Even if the manifest was adapted to the damaged file.
        edit_json(run_dir / "events_archive_manifest.json", lambda m: m.update(
            gz_sha256=sha256_file(archive), gz_bytes=archive.stat().st_size))
        with pytest.raises(mp.EventsArchiveError, match="decompress"):
            mp.verify_events_archive(run_dir)

    def test_a_missing_archive_or_manifest(self, run_dir):
        with pytest.raises(mp.EventsArchiveError):
            mp.verify_events_archive(run_dir)

    def test_the_raw_file_survives_a_failed_check(self, run_dir, monkeypatch):
        monkeypatch.setattr(mp, "_sha256_of_gzip", lambda path: ("0" * 64, 0))
        with pytest.raises(mp.EventsArchiveError, match="does not reproduce"):
            mp.archive_events_jsonl(run_dir, run_dir.parent)
        assert (run_dir / "events.jsonl").read_bytes() == self.CONTENT
        assert [p.name for p in run_dir.iterdir()] == ["events.jsonl"], "no unfinished file is left"

    def test_an_interrupted_call_can_be_repeated(self, run_dir):
        mp.archive_events_jsonl(run_dir, run_dir.parent)
        (run_dir / "events.jsonl").write_bytes(self.CONTENT + b"more")  # Not the file of this archive.
        with pytest.raises(mp.EventsArchiveError, match="is not the archive of"):
            mp.archive_events_jsonl(run_dir, run_dir.parent)
        assert (run_dir / "events.jsonl").exists()
        (run_dir / "events.jsonl").write_bytes(self.CONTENT)  # As if stopped before the deletion.
        mp.archive_events_jsonl(run_dir, run_dir.parent)
        assert not (run_dir / "events.jsonl").exists()

    def test_nothing_is_written_through_a_symlink(self, run_dir, tmp_path):
        """Prepared links at the target, or at the names that were used for the unfinished files before."""
        sentinel = tmp_path / "sentinel"
        sentinel.write_bytes(b"untouched")
        for name in ("events.jsonl.gz", "events_archive_manifest.json"):
            (run_dir / name).symlink_to(sentinel)
            with pytest.raises(mp.MultimapContainmentError, match="outside of"):
                mp.archive_events_jsonl(run_dir, run_dir.parent)
            assert (run_dir / "events.jsonl").read_bytes() == self.CONTENT
            (run_dir / name).unlink()
        for name in ("events.jsonl.gz.tmp", "events_archive_manifest.json.tmp"):
            (run_dir / name).symlink_to(sentinel)
        mp.archive_events_jsonl(run_dir, run_dir.parent)
        assert sentinel.read_bytes() == b"untouched"
        assert gzip.decompress((run_dir / "events.jsonl.gz").read_bytes()) == self.CONTENT

    def test_only_inside_the_root(self, run_dir):
        with pytest.raises(mp.MultimapContainmentError):
            mp.archive_events_jsonl(run_dir)
        assert (run_dir / "events.jsonl").exists()

    def test_an_archived_run_is_still_valid(self, world):
        run_dir = Path(shutil.copytree(world.runs["base", "A3"], world.root / "archived"))
        mp.archive_events_jsonl(run_dir, world.root)
        mp.validate_multimap_run(run_dir, spec_of("A3").expected())
        archive = run_dir / "events.jsonl.gz"
        archive.write_bytes(archive.read_bytes()[:-9])
        with pytest.raises(mp.MultimapValidationError, match="does not match its manifest"):
            mp.validate_multimap_run(run_dir, spec_of("A3").expected())


# --------------------------------------------------------------------------
# 9. Containment
# --------------------------------------------------------------------------
class TestContainment:
    def test_inside(self, tmp_path):
        root = tmp_path / "root"
        assert mp.require_inside_multimap_root(root / "a/b", root) == root / "a/b"
        assert mp.require_inside_multimap_root(REPO / "runs_multimap/x") == REPO / "runs_multimap/x"

    @pytest.mark.parametrize("path", [
        "runs_multimap", "runs_multimap/../runs_part_b/x", "runs_part_b/x", "runs_multimap_2/x", "core/x.py", "/tmp/x"])
    def test_outside(self, path):
        with pytest.raises(mp.MultimapContainmentError, match="outside of"):
            mp.require_inside_multimap_root(REPO / path)

    def test_symlinks(self, tmp_path):
        root, other = tmp_path / "root", tmp_path / "other"
        (root / "real").mkdir(parents=True)
        other.mkdir()
        (root / "out").symlink_to(other)
        (root / "within").symlink_to(root / "real")
        (tmp_path / "root_link").symlink_to(root)
        with pytest.raises(mp.MultimapContainmentError, match="outside of"):
            mp.require_inside_multimap_root(root / "out/x", root)
        with pytest.raises(mp.MultimapContainmentError, match="through a symlink"):
            mp.require_inside_multimap_root(root / "within/x", root)
        with pytest.raises(mp.MultimapContainmentError, match="is a symlink"):
            mp.require_inside_multimap_root(tmp_path / "root_link/x", tmp_path / "root_link")

    def test_atomic_writes(self, tmp_path, monkeypatch):
        root, sentinel = tmp_path / "root", tmp_path / "sentinel"
        (root / "a").mkdir(parents=True)
        sentinel.write_bytes(b"untouched")
        for target in (root / "x.json", root / "a/x.json"):
            Path(str(target) + ".tmp").symlink_to(sentinel)  # The name that was used before.
            for data in (b"1", b"2"):
                mp.write_atomic(target, data, root)
                assert target.read_bytes() == data and target.stat().st_mode & 0o777 == 0o644
        (root / "a/link.json").symlink_to(sentinel)
        (root / "inner.json").symlink_to(root / "x.json")
        (root / "out").symlink_to(tmp_path)
        for target in (root / "a/link.json", root / "inner.json", root / "out/sentinel", sentinel, root):
            with pytest.raises(mp.MultimapContainmentError):
                mp.write_atomic(target, b"bad", root)
        with pytest.raises(mp.MultimapContainmentError):
            mp.write_atomic(root / "a/y.json", b"bad")  # Not inside of the default root.
        assert sentinel.read_bytes() == b"untouched" and (root / "x.json").read_bytes() == b"2"

        def fail(*args):
            raise OSError("disk")
        monkeypatch.setattr(mp.os, "replace", fail)
        with pytest.raises(OSError, match="disk"):
            mp.write_atomic(root / "a/x.json", b"3", root)
        assert (root / "a/x.json").read_bytes() == b"2"
        assert sorted(p.name for p in (root / "a").iterdir()) == ["link.json", "x.json", "x.json.tmp"]

    @pytest.mark.parametrize("root", ["", "runs_part_b", "core", ".."])
    def test_no_other_root_in_the_repository(self, root):
        with pytest.raises(mp.MultimapContainmentError, match="output root"):
            mp.require_inside_multimap_root(REPO / root / "x", REPO / root)

    def test_worker_environment(self, tmp_path):
        before = dict(os.environ)
        env = mp.multimap_worker_env(tmp_path / "root")
        assert dict(os.environ) == before
        assert env["PART_B_OUTPUT_ROOT"] == str(tmp_path / "root")
        assert env["TMPDIR"] == str(tmp_path / "root/tmp") and Path(env["TMPDIR"]).is_dir()
        assert (env["CUDA_VISIBLE_DEVICES"], env["PYTHONHASHSEED"], env["PYTHONDONTWRITEBYTECODE"]) == ("", "0", "1")
