"""Tests for Stage A (G0 + Phase 0A): run config, provenance, demand manifest,
trip ledger, demand generator options, map audit and the StrSumo hooks.

    PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo \
        .venv/bin/pytest test/test_stage_a_foundation.py -v

Unit tests use fakes and hand-written SUMO output. The ``RealSumo`` tests run the
installed libsumo in a subprocess, because a process can only use one backend.
"""

import copy
import importlib
import json
import os
import pickle
import random
import subprocess
import sys
import textwrap
import types
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)
os.environ["SUMO_HOME"] = str(Path(os.environ["SUMO_HOME"]).resolve())

from core import provenance
from core.demand_manifest import (
    BACKGROUND, CONTROLLED, DemandManifest, TripRecord, build_demand_manifest, build_stratum_map,
    classify_destinations, stratum_counts,
)
from core.provenance import (
    BackendError, RunProvenance, TrajectoryHasher, create_isolated_run_dir, resolve_traci_backend,
    run_artifact_paths, seed_all_rngs, sha256_directory, sha256_file,
)
from core.run_config import (
    CheckpointCompatibilityError, EvalProtocolConfig, ModelInterfaceConfig, RunConfig,
    deterministic_edge_embedding,
)
from core.target_vehicles_generation_protocols import target_vehicles_generator
from core.trip_ledger import (
    LedgerIntegrityError, Outcome, TripLedger, VehicleObservation, parse_teleport_log, sumo_output_args,
)
from tools import audit_map

NYC = str(REPO / "configurations/maps/simple_nyc.net.xml")
OSM = str(REPO / "configurations/maps/original_map/osm.net.xml.gz")
H = 4000.0


# ==========================================================================
# RunConfig
# ==========================================================================
class TestRunConfig:
    TABLE = {"a": [0.1] * 8, "b": [0.2] * 8}

    def config(self, protocol=None, **interface):
        interface.setdefault("edge_embeddings", self.TABLE)
        return RunConfig(ModelInterfaceConfig(**interface), protocol or EvalProtocolConfig())

    def test_defaults_match_the_plan(self):
        interface, protocol = ModelInterfaceConfig(), EvalProtocolConfig()
        assert (interface.observation_schema_version, interface.max_simulation_steps, interface.route_k,
                interface.edge_embedding_dim, interface.loop_window) == ("v1", 4000, 4, 8, 12)
        assert (protocol.horizon, protocol.density_refresh_every, protocol.detour_throttle,
                protocol.route_reservations, protocol.teleport_policy, protocol.time_to_teleport,
                protocol.backend) == (4000, 1, False, False, "cap", 300, "libsumo")

    def test_hashes_are_separate_and_order_independent(self):
        base = self.config()
        longer = self.config(EvalProtocolConfig(horizon=6000))
        assert base.interface_hash() == longer.interface_hash()
        assert base.protocol_hash() != longer.protocol_hash()
        wider = self.config(route_k=5)
        assert base.interface_hash() != wider.interface_hash()
        assert base.protocol_hash() == wider.protocol_hash()
        reordered = self.config(edge_embeddings=dict(reversed(list(self.TABLE.items()))))
        assert base.interface_hash() == reordered.interface_hash()
        assert len(base.interface_hash()) == 64

    def test_hash_is_stable_across_processes(self):
        code = "from core.run_config import *; print(RunConfig().interface_hash(), RunConfig().protocol_hash())"
        outputs = {
            subprocess.run([sys.executable, "-c", code], cwd=REPO, text=True, capture_output=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(REPO))).stdout
            for seed in ("0", "7")}
        assert outputs == {"{} {}\n".format(RunConfig().interface_hash(), RunConfig().protocol_hash())}

    def test_config_is_immutable_but_copies_and_pickles(self):
        config = self.config()
        with pytest.raises(Exception):
            config.interface.route_k = 9
        with pytest.raises(TypeError):
            config.interface.edge_embeddings["c"] = (0.0,) * 8
        with pytest.raises(TypeError):
            config.interface.edge_embeddings.update({})
        assert copy.deepcopy(config) == config
        assert pickle.loads(pickle.dumps(config)).interface_hash() == config.interface_hash()

    def test_float32_embeddings_survive_json(self):
        vector = np.random.default_rng(1).normal(size=8).astype(np.float32)
        config = self.config(edge_embeddings={"a": vector})
        restored = RunConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        assert restored == config
        assert np.array_equal(np.array(restored.interface.edge_embeddings["a"], dtype=np.float32), vector)

    @pytest.mark.parametrize("change", [
        {"observation_schema_version": "v2"}, {"max_simulation_steps": 2000}, {"route_k": 5},
        {"loop_window": 10}, {"edge_embeddings": {"a": [0.1] * 8, "b": [0.3] * 8}}, {"edge_embeddings": {}},
        {"edge_embedding_dim": 2, "edge_embeddings": {"a": [0, 0]}},
    ])
    def test_interface_mismatch_is_an_error(self, change):
        meta = self.config().checkpoint_metadata()
        with pytest.raises(CheckpointCompatibilityError):
            self.config(**change).validate_checkpoint_compatibility(meta)

    def test_protocol_override_is_allowed_and_reported(self):
        meta = self.config().checkpoint_metadata()
        runtime = self.config(EvalProtocolConfig(horizon=6000, net_sha256="fixed-map"))
        report = runtime.validate_checkpoint_compatibility(meta)
        assert report.protocol_overrides == {"horizon": (4000, 6000), "net_sha256": (None, "fixed-map")}
        json.dumps(report.to_dict())
        with pytest.raises(CheckpointCompatibilityError):
            runtime.validate_checkpoint_compatibility(meta, allow_protocol_overrides=False)

    def test_map_change_keeps_old_embeddings_and_derives_new_ones(self):
        saved = self.config()
        runtime = RunConfig(saved.interface.with_edges(["b", "new"]), saved.protocol)
        report = runtime.validate_checkpoint_compatibility(saved.checkpoint_metadata())
        assert report.added_edges == ("new",)
        assert runtime.interface.edge_embeddings["b"] == saved.interface.edge_embeddings["b"]
        assert runtime.interface.edge_embeddings["new"] == deterministic_edge_embedding("new")
        invented = self.config(edge_embeddings=dict(self.TABLE, new=[9.0] * 8))
        with pytest.raises(CheckpointCompatibilityError, match="not ID-derived"):
            invented.validate_checkpoint_compatibility(saved.checkpoint_metadata())

    def test_legacy_or_tampered_metadata_is_rejected(self):
        with pytest.raises(CheckpointCompatibilityError, match="no run_config"):
            self.config().validate_checkpoint_compatibility({"format": "str-mappo-v1", "config": {}})
        meta = json.loads(json.dumps(self.config().checkpoint_metadata()))
        meta["run_config"]["interface"]["route_k"] = 5
        with pytest.raises(CheckpointCompatibilityError, match="hash"):
            self.config(route_k=5).validate_checkpoint_compatibility(meta)

    @pytest.mark.parametrize("cls,kwargs", [
        (ModelInterfaceConfig, {"observation_schema_version": "v3"}), (ModelInterfaceConfig, {"route_k": 0}),
        (ModelInterfaceConfig, {"edge_embeddings": {"a": [1.0]}}), (EvalProtocolConfig, {"backend": "auto"}),
        (EvalProtocolConfig, {"teleport_policy": "actual"}), (EvalProtocolConfig, {"horizon": 0}),
    ])
    def test_invalid_values(self, cls, kwargs):
        with pytest.raises(ValueError):
            cls(**kwargs)


# ==========================================================================
# Provenance
# ==========================================================================
class TestProvenance:
    @staticmethod
    def fake_import(available):
        def load(name):
            if name not in available:
                raise ImportError(name)
            return available[name]
        return load

    def test_backend_never_falls_back_silently(self):
        traci = types.ModuleType("traci")
        with mock.patch.object(provenance.importlib, "import_module", self.fake_import({"traci": traci})):
            with pytest.raises(BackendError):
                resolve_traci_backend("libsumo")
            with pytest.warns(RuntimeWarning):
                assert resolve_traci_backend("libsumo", allow_fallback=True) is traci
        with mock.patch.object(provenance.importlib, "import_module", self.fake_import({})):
            with pytest.raises(BackendError):
                resolve_traci_backend("traci", allow_fallback=True)
        with pytest.raises(ValueError):
            resolve_traci_backend("auto")

    def test_backend_alias_is_detected(self):
        libsumo = types.ModuleType("libsumo")
        with mock.patch.object(provenance.importlib, "import_module", self.fake_import({"traci": libsumo})):
            with pytest.raises(BackendError):
                resolve_traci_backend("traci")
        with pytest.raises(BackendError):
            provenance.assert_backend(libsumo, "traci")

    def test_install_must_come_before_traci_is_used(self):
        libsumo = types.ModuleType("libsumo")
        libsumo.constants = types.ModuleType("libsumo.constants")
        with mock.patch.object(provenance.importlib, "import_module", self.fake_import({"libsumo": libsumo})):
            with mock.patch.dict(sys.modules, {"traci": types.ModuleType("traci")}):
                with pytest.raises(BackendError, match="already imported"):
                    resolve_traci_backend("libsumo", install=True)
            with mock.patch.dict(sys.modules):
                sys.modules.pop("traci", None)
                resolve_traci_backend("libsumo", install=True)
                assert sys.modules["traci"] is libsumo
                assert sys.modules["traci.constants"] is libsumo.constants

    def test_seeding_covers_all_generators(self):
        import torch

        def draw():
            return random.random(), float(np.random.rand()), float(torch.rand(1))
        used = seed_all_rngs(5, torch_seed=9)
        first = draw()
        assert used == {"python": 5, "numpy": 5, "torch": 9}
        seed_all_rngs(5, torch_seed=9)
        assert draw() == first
        seed_all_rngs(5, torch_seed=10)
        changed = draw()
        assert changed[:2] == first[:2] and changed[2] != first[2]
        assert provenance.derive_stream_seed(1, "sumo") != provenance.derive_stream_seed(1, "minibatch")

    def test_isolated_run_dirs(self, tmp_path):
        a, b = create_isolated_run_dir(tmp_path / "runs", "a"), create_isolated_run_dir(tmp_path / "runs", "b")
        assert not set(run_artifact_paths(a).values()) & set(run_artifact_paths(b).values())
        with pytest.raises(FileExistsError):
            create_isolated_run_dir(tmp_path / "runs", "a")
        for bad in ("../x", "a/b", "", ".."):
            with pytest.raises(ValueError):
                create_isolated_run_dir(tmp_path / "runs", bad)

    def test_directory_hash_sees_names_and_content(self, tmp_path):
        (tmp_path / "x").write_text("1")
        first = sha256_directory(tmp_path)
        (tmp_path / "x").rename(tmp_path / "y")
        renamed = sha256_directory(tmp_path)
        (tmp_path / "y").write_text("2")
        assert len({first, renamed, sha256_directory(tmp_path)}) == 3

    def test_trajectory_hasher(self):
        rows = [("v1", "e", "e_0", 1.5, 3.0), ("v2", "e", "e_1", 0.0, 0.0)]

        def run(second_speed=3.0, order=1, events=("v1", "v2")):
            hasher = TrajectoryHasher()
            hasher.update_step(1, rows[::order])
            hasher.update_events(1, {"departed": events[::order]})
            hasher.update_step(2, [("v1", "e", "e_0", 4.5, second_speed)])
            return hasher
        base, shuffled, changed = run(), run(order=-1), run(second_speed=3.0000001)
        assert base.trajectory_hash() == shuffled.trajectory_hash()
        assert base.event_hash() == shuffled.event_hash()
        assert base.first_divergence(shuffled) is None
        assert base.trajectory_hash() != changed.trajectory_hash()
        assert base.event_hash() == changed.event_hash()
        assert base.first_divergence(changed) == 2.0
        assert run(events=("v1",)).event_hash() != base.event_hash()
        longer = run()
        longer.update_step(3, [])
        assert base.first_divergence(longer) == longer.first_divergence(base) == 3.0

    def test_manifest_round_trip(self, tmp_path):
        demand = tmp_path / "d.xml"
        demand.write_text("<routes/>")
        record = RunProvenance.build(
            types.ModuleType("libsumo"), "SUMO 1.27.0", ["sumo", "-n", "x"], {"time-to-teleport": "300"},
            {"demand": demand, "checkpoint": None}, RunConfig(), {"python": 1}, trajectory_hasher=TrajectoryHasher())
        assert record.backend == "libsumo"
        assert record.file_hashes == {"demand": sha256_file(demand), "checkpoint": None}
        assert record.config_hashes["interface"] == RunConfig().interface_hash()
        assert record.python_hash_seed == os.environ.get("PYTHONHASHSEED")
        assert record.numpy_version and record.torch_version and record.trajectory_hash
        record.save(tmp_path / "p.json")
        loaded = RunProvenance.load(tmp_path / "p.json")
        assert loaded == record and loaded.provenance_hash() == record.provenance_hash()


# ==========================================================================
# Demand manifest
# ==========================================================================
def trip(vid="v", cls=CONTROLLED, depart=10.0, dest="D", **kwargs):
    return TripRecord(vid, cls, "A", dest, depart, **kwargs)


class TestDemandManifest:
    def test_nyc_strata(self):
        info = classify_destinations(NYC)
        assert len(info) == 125
        assert stratum_counts(info) == {"L_2f": 28, "L_1f": 14, "M": 81, "X": 2}
        assert {k for k, v in info.items() if v.stratum == "X"} == {"36806659", "1041018377#0"}
        # The four destinations behind the historical gridlock seeds.
        for edge in ("963575585#0", "846127260#0", "194923795#0", "963567033#0"):
            assert info[edge].stratum == "L_2f" and len(info[edge].feeder_edges) == 2

    def files(self, tmp_path, routed, controlled=()):
        trips, routes = tmp_path / "t.xml", tmp_path / "r.xml"
        trips.write_text("<routes>" + "".join(
            '<trip id="{}" depart="{}.00" from="A" to="D"/>'.format(i, i) for i in range(4)) + "</routes>")
        routes.write_text("<routes>" + "".join(
            '<vehicle id="{}" depart="0"><route edges="A D"/></vehicle>'.format(i)
            for i in list(routed) + list(controlled)) + "</routes>")
        return trips, routes

    def test_silent_drops_are_exposed(self, tmp_path):
        trips, routes = self.files(tmp_path, [0, 2, 3], [4])
        manifest = build_demand_manifest(trips, routes, [("4", "A", "D", 1.5)], 7, {"D": "L_2f"})
        assert len(manifest) == 5
        assert [(t.vehicle_id, t.drop_reason) for t in manifest.dropped] == [("1", "dropped_by_duarouter")]
        assert manifest.scenario_stratum == "L_2f" and manifest.controlled[0].scenario_seed == 7

    def test_dropped_id_reused_by_a_controlled_vehicle(self, tmp_path):
        # Trips 2 and 3 are dropped, so the generator numbers controlled vehicles from 2.
        trips, routes = self.files(tmp_path, [0, 1], [2])
        manifest = build_demand_manifest(trips, routes, [("2", "A", "D", 0.0)])
        assert [t.vehicle_id for t in manifest.controlled] == ["2"] and manifest.controlled[0].routed
        assert {t.vehicle_id for t in manifest.dropped} == {"dropped-background:2", "3"}

    def test_controlled_vehicle_missing_from_route_file(self, tmp_path):
        trips, routes = self.files(tmp_path, [0, 1, 2, 3])
        manifest = build_demand_manifest(trips, routes, [("9", "A", "D", 0.0)])
        assert not manifest.controlled[0].routed

    def test_unrequested_vehicle_is_an_error(self, tmp_path):
        trips, routes = self.files(tmp_path, [0, 1, 2, 3, 77])
        with pytest.raises(ValueError, match="never requested"):
            build_demand_manifest(trips, routes, [])

    def test_save_load_hash(self, tmp_path):
        manifest = DemandManifest((trip("b"), trip("a")), 3)
        assert manifest.manifest_hash() == DemandManifest((trip("a"), trip("b")), 3).manifest_hash()
        assert manifest.manifest_hash() != DemandManifest((trip("a"), trip("b", depart=11)), 3).manifest_hash()
        path = tmp_path / "m.json"
        assert manifest.save(path) == DemandManifest.load(path).manifest_hash()
        with pytest.raises(FileExistsError):
            manifest.save(path)
        path.write_text(path.read_text().replace('"stratum": "UNCLASSIFIED"', '"stratum": "M"', 1))
        with pytest.raises(ValueError, match="stored hash"):
            DemandManifest.load(path)
        with pytest.raises(ValueError, match="Duplicate"):
            DemandManifest((trip("a"), trip("a")))


# ==========================================================================
# Trip ledger
# ==========================================================================
def write_tripinfo(path, rows):
    """rows: {id: dict}. Times are SUMO's, one second before the TraCI time."""
    root = ET.Element("tripinfos")
    for vid, values in rows.items():
        attrs = {"id": vid, "depart": "10.00", "departDelay": "0.00", "arrival": "99.00", "arrivalLane": "D_0",
                 "timeLoss": "5.00", "waitingTime": "2.00", "vaporized": ""}
        attrs.update(values)
        ET.SubElement(root, "tripinfo", attrs)
    ET.ElementTree(root).write(path)
    return path


STILL_DRIVING = {"arrival": "-1.00", "arrivalLane": ""}


class TestTripLedger:
    def run_one(self, tmp_path, steps, row=None, alive=(), teleporting=(), log="", trip_kwargs=None, horizon=H):
        """Run one vehicle "v" released at 10 through (time, events) steps."""
        ledger = TripLedger([trip(**(trip_kwargs or {}))], horizon=horizon)
        for time, events in steps:
            ledger.record_step(time, **{k: ["v"] for k in events.split()})
        ledger.finalize_horizon(horizon, alive=alive, teleporting=teleporting)
        info = write_tripinfo(tmp_path / "ti.xml", {} if row is None else {"v": row})
        logs = []
        if log:
            (tmp_path / "e.log").write_text(log)
            logs = [tmp_path / "e.log"]
        ledger.reconcile(info, logs)
        assert ledger.summary()["controlled"]["trips"] == 1
        return ledger

    CASES = {
        "clean": ([(11, "departed"), (100, "arrived")], {}, {}, Outcome.ARRIVED_CLEAN, (90, 90, 90)),
        "after_teleport": (
            [(11, "departed"), (50, "teleport_started teleporting"), (51, "teleporting"), (52, "teleporting"),
             (53, "teleport_ended"), (100, "arrived")],
            {}, {}, Outcome.ARRIVED_AFTER_TELEPORT, (3990, 90, 390)),
        "teleport_start_and_end_in_one_step": (
            [(11, "departed"), (50, "teleport_started teleport_ended"), (100, "arrived")],
            {}, {}, Outcome.ARRIVED_AFTER_TELEPORT, (3990, 90, 390)),
        "teleport_end_and_arrival_in_one_step": (
            [(11, "departed"), (50, "teleport_started"), (100, "teleport_ended arrived")],
            {}, {}, Outcome.ARRIVED_AFTER_TELEPORT, (3990, 90, 390)),
        # arrivalLane is on the destination: only "vaporized" shows it was not a real arrival.
        "past_destination": (
            [(11, "departed"), (100, "teleport_started arrived")],
            {"vaporized": "teleport"}, {}, Outcome.TELEPORTED_PAST_DESTINATION, (3990, 90, 390)),
        # --time-to-teleport.remove looks alike but the vehicle never got there.
        "removed_by_teleport_option": (
            [(11, "departed")], {"vaporized": "teleport", "arrivalLane": "B_0"}, {},
            Outcome.TELEPORTED_PAST_DESTINATION, (3990, 3990, 3990)),
        "wrong_edge": (
            [(11, "departed"), (100, "arrived")], {"arrivalLane": "B_0"}, {},
            Outcome.ARRIVED_WRONG_EDGE, (3990, 3990, 3990)),
        "removed": (
            [(11, "departed")], {"vaporized": "traci"}, {}, Outcome.REMOVED_OTHER, (3990, 3990, 3990)),
        "arrived_but_vaporized": (
            [(11, "departed"), (100, "arrived")], {"vaporized": "collision"}, {},
            Outcome.REMOVED_OTHER, (3990, 3990, 3990)),
        "unfinished": (
            [(11, "departed")], dict(STILL_DRIVING, vaporized="end"), {"alive": ["v"]},
            Outcome.UNFINISHED, (3990, 3990, 3990)),
        "teleporting_at_horizon": (
            [(11, "departed"), (4000, "teleport_started teleporting")], STILL_DRIVING, {"teleporting": ["v"]},
            Outcome.UNFINISHED, (3990, 3990, 3990)),
        "not_inserted": ([(11, "")], dict(STILL_DRIVING, depart="-1.00"), {},
                         Outcome.NOT_INSERTED, (3990, 3990, 3990)),
        # Due before the end, so SUMO must have written a row: its absence is unexplained.
        "due_but_no_tripinfo_row": ([(11, "")], None, {}, Outcome.UNRESOLVED, (3990, 3990, 3990)),
        "due_after_the_horizon": ([(11, "")], None, {"trip_kwargs": {"depart": 4000.5}},
                                  Outcome.NOT_INSERTED, (0, 0, 0)),
        "not_routed": ([(11, "")], None, {"trip_kwargs": {"routed": False, "drop_reason": "x"}},
                       Outcome.NOT_ROUTED, (3990, 3990, 3990)),
        "departed_but_no_tripinfo_row": ([(11, "departed")], None, {}, Outcome.UNRESOLVED, (3990, 3990, 3990)),
        "arrival_exactly_at_horizon": (
            [(11, "departed"), (4000, "arrived")], {"arrival": "3999.00"}, {},
            Outcome.ARRIVED_CLEAN, (3990, 3990, 3990)),
    }

    @pytest.mark.parametrize("name", CASES)
    def test_outcomes_and_costs(self, tmp_path, name):
        steps, row, kwargs, outcome, costs = self.CASES[name]
        ledger = self.run_one(tmp_path, steps, row, **kwargs)
        assert ledger.outcome("v") is outcome
        assert ledger.cost("v") == costs
        assert (ledger.check() == []) == (outcome is not Outcome.UNRESOLVED)

    def test_every_outcome_is_covered(self):
        assert {case[3] for case in self.CASES.values()} == set(Outcome)

    def test_teleport_spanning_steps_counts_once(self, tmp_path):
        steps, row, kwargs, _, _ = self.CASES["after_teleport"]
        ledger = self.run_one(tmp_path, steps, row, **kwargs)
        assert ledger.summary()["controlled"]["teleport_starts"] == 1
        state = ledger.trips["v"]
        assert (state.teleport_starts, state.teleport_ends) == ([50.0], [53.0])

    def test_ts2_adds_penalty_per_start_and_is_capped(self, tmp_path):
        twice = [(11, "departed"), (50, "teleport_started teleport_ended"),
                 (60, "teleport_started teleport_ended"), (100, "arrived")]
        assert self.run_one(tmp_path, twice, {}).cost("v") == (3990, 90, 690)
        assert self.run_one(tmp_path, twice, {}, horizon=500).cost("v") == (490, 90, 490)

    def test_arrival_needs_tripinfo(self):
        ledger = TripLedger([trip()])
        ledger.record_step(11, departed=["v"])
        ledger.record_step(100, arrived=["v"])
        ledger.finalize_horizon(100)
        assert ledger.outcome("v") is Outcome.UNRESOLVED
        assert ledger.cost("v").primary == 3990
        assert any("tripinfo" in p for p in ledger.check())

    def test_first_sight_is_not_a_departure(self):
        ledger = TripLedger([trip()])
        ledger.record_step(12, observations={"v": VehicleObservation("A", 3.0, 0.0)})
        state = ledger.trips["v"]
        assert state.first_observed == 12 and state.departed_at is None
        assert not ledger.journal.of_kind("departed")

    def test_arrival_past_horizon_is_unfinished(self, tmp_path):
        ledger = TripLedger([trip()], horizon=50)
        ledger.record_step(11, departed=["v"])
        ledger.record_step(51, arrived=["v"])
        ledger.finalize_horizon(51)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {"v": {"arrival": "50.00"}}))
        assert ledger.outcome("v") is Outcome.UNFINISHED and ledger.anomalies

    def test_clock_mismatch_is_fatal(self, tmp_path):
        ledger = self.run_one(tmp_path, [(11, "departed"), (100, "arrived")], {"arrival": "80.00"})
        assert any("tripinfo says" in a for a in ledger.anomalies)
        assert ledger.outcome("v") is Outcome.UNRESOLVED and ledger.cost("v").primary == 3990
        assert any("arrival times differ" in p for p in ledger.check())
        with pytest.raises(LedgerIntegrityError):
            ledger.require_integrity()

    def teleport_removal(self, tmp_path, offset, vaporized="teleport"):
        """Teleports from 50 on and is removed at SUMO time 99; the arrived event is at 99 + offset."""
        left = 99 + offset
        steps = [(11, "departed"), (50, "teleport_started teleporting")]
        steps += [(t, "teleporting") for t in range(51, left)] + [(left, "arrived")]
        log = ("Warning: Teleporting vehicle 'v'; waited too long (yield), lane='x_0', time=49.00.\n"
               "Warning: Vehicle 'v' teleports beyond arrival edge 'D', time=99.00.\n")
        return self.run_one(tmp_path, steps, {"arrival": "99.00", "vaporized": vaporized}, log=log)

    @pytest.mark.parametrize("offset", [1, 2])
    def test_teleport_removal_may_be_reported_one_step_late(self, tmp_path, offset):
        ledger = self.teleport_removal(tmp_path, offset)
        state = ledger.trips["v"]
        assert state.left_at == 99 + offset and state.clock_conflict is None
        assert ledger.check() == [] and ledger.anomalies == []
        assert ledger.outcome("v") is Outcome.TELEPORTED_PAST_DESTINATION
        # The removal step counts, not the late event: 100 - 10, not 101 - 10.
        assert ledger.exit_time("v") == ledger.rows()[0]["exit_time"] == 100
        assert ledger.cost("v") == (H - 10, 90, 390)
        assert ledger.peak_discharge("D") == 0, "a teleport removal is not discharge"

    @pytest.mark.parametrize("offset, vaporized", [
        (0, "teleport"), (3, "teleport"), (2, ""), (2, "collision")])
    def test_other_arrival_offsets_stay_fatal(self, tmp_path, offset, vaporized):
        ledger = self.teleport_removal(tmp_path, offset, vaporized)
        assert ledger.trips["v"].clock_conflict in ledger.anomalies
        assert ledger.outcome("v") is Outcome.UNRESOLVED
        assert ledger.cost("v") == (H - 10,) * 3
        assert any("arrival times differ" in p for p in ledger.check())

    @pytest.mark.parametrize("vaporized", ["", "collision"])
    def test_late_arrival_without_any_teleport_is_fatal(self, tmp_path, vaporized):
        ledger = self.run_one(tmp_path, [(11, "departed"), (101, "arrived")], {"vaporized": vaporized})
        assert ledger.trips["v"].clock_conflict and ledger.outcome("v") is Outcome.UNRESOLVED

    @pytest.mark.parametrize("arrived, valid", [(99.5, True), (100, True), (100.5, False), (101, False)])
    def test_late_teleport_removal_scales_with_the_step_length(self, tmp_path, arrived, valid):
        ledger = TripLedger([trip()], step_length=0.5)
        ledger.record_step(11, departed=["v"])
        ledger.record_step(50, teleport_started=["v"], teleporting=["v"])
        ledger.record_step(arrived, arrived=["v"])
        ledger.finalize_horizon(H)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {"v": {"vaporized": "teleport"}}))
        assert (ledger.check() == []) == valid and ledger.exit_time("v") == 99.5

    def test_severe_congestion_uses_the_removal_step(self, tmp_path):
        ids = ["v{:02d}".format(i) for i in range(50)]
        ledger = TripLedger([trip(v, depart=0.0) for v in ids])
        ledger.record_step(1, departed=ids)
        ledger.record_step(150, teleport_started=ids[:1], teleporting=ids[:1])
        ledger.record_step(200, teleporting=ids[:1])  # Removed in this step, reported in the next.
        ledger.record_step(201, arrived=ids[:1])
        ledger.finalize_horizon(H)
        rows = {v: STILL_DRIVING for v in ids[1:]}
        rows[ids[0]] = {"arrival": "199.00", "vaporized": "teleport"}
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", rows))
        assert ledger.check() == []
        # 50 are unfinished at 150, only 49 at 200.
        assert ledger.severe_congestion_seconds({"D": 0.5}) == 1

    def test_severe_congestion_counts_removals_that_only_tripinfo_reports(self, tmp_path):
        ids = ["v{:02d}".format(i) for i in range(50)]
        ledger = TripLedger([trip(v, depart=0.0) for v in ids])
        ledger.record_step(1, departed=ids)
        for time in (150, 199, 200, 201):
            ledger.record_step(time, observations={ids[1]: VehicleObservation("B", 0.0)})
        ledger.finalize_horizon(H, alive=ids[1:])
        rows = {v: STILL_DRIVING for v in ids[1:]}
        rows[ids[0]] = {"arrival": "199.00", "vaporized": "teleport"}  # --time-to-teleport.remove
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", rows))
        assert ledger.check() == [] and ledger.trips[ids[0]].left_at is None
        # 50 are unfinished at 150 and 199, only 49 from 200 on.
        assert ledger.severe_congestion_seconds({"D": 0.5}) == 2

    def test_severe_congestion_with_a_fractional_step(self, tmp_path):
        assert 120.4 + 0.2 > 120.6, "the rounding error this test is about"
        ids = ["v{:02d}".format(i) for i in range(50)]
        ledger = TripLedger([trip(v, depart=0.0) for v in ids], step_length=0.2)
        ledger.record_step(0.2, departed=ids)
        halted = {ids[1]: VehicleObservation("B", 0.0)}
        ledger.record_step(120.4, observations=halted)
        ledger.record_step(120.6, teleport_started=ids[:1], arrived=ids[:1], observations=halted)
        ledger.finalize_horizon(H, alive=ids[1:])
        rows = {v: STILL_DRIVING for v in ids[1:]}
        rows[ids[0]] = {"arrival": "120.40", "vaporized": "teleport"}
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", rows))
        assert ledger.check() == []
        # 50 are unfinished at 120.4, only 49 at 120.6.
        assert ledger.severe_congestion_seconds({"D": 0.5}) == pytest.approx(0.2)

    # Teleports from 50 on; removed in the last step (140), so SUMO never reports the arrival.
    BOUNDARY = [(11, "departed"), (50, "teleport_started teleporting"), (140, "teleporting")]
    REMOVED_AT_140 = {"arrival": "139.00", "vaporized": "teleport"}

    def test_teleport_removal_in_the_last_step(self, tmp_path):
        ledger = self.run_one(tmp_path, self.BOUNDARY, self.REMOVED_AT_140, teleporting=["v"], horizon=140)
        state = ledger.trips["v"]
        assert state.left_at is None and state.present_at_end
        assert state.teleporting_at_end and not state.alive_at_end
        assert ledger.outcome("v") is Outcome.TELEPORTED_PAST_DESTINATION
        assert ledger.check() == [] and ledger.anomalies == []
        assert ledger.exit_time("v") == 140 and ledger.cost("v") == (130, 130, 130)

    @pytest.mark.parametrize("change", [
        {"alive": ["v"]},                                               # Still on the road as well.
        {"alive": ["v"], "teleporting": []},
        {"row": {"arrival": "138.00", "vaporized": "teleport"}},        # Not the last step.
        {"row": {"arrival": "139.00"}},                                 # A normal arrival.
        {"row": {"arrival": "139.00", "vaporized": "collision"}},
        {"steps": [(11, "departed"), (140, "")]},                       # No teleport start.
        {"steps": BOUNDARY[:2] + [(140, "teleporting arrived")]},       # The arrival was reported.
    ])
    def test_other_vehicles_present_at_the_end_but_gone_stay_unresolved(self, tmp_path, change):
        case = dict({"steps": self.BOUNDARY, "row": self.REMOVED_AT_140, "teleporting": ["v"]}, **change)
        ledger = self.run_one(tmp_path, horizon=140, **case)
        assert ledger.trips["v"].clock_conflict is None
        assert ledger.outcome("v") is Outcome.UNRESOLVED
        assert any("unresolved" in p for p in ledger.check())

    @pytest.mark.parametrize("log_time", ["100.00", "49.00"])
    def test_late_report_needs_a_teleport_that_started_before_the_removal(self, tmp_path, log_time):
        # Removed at 100 according to tripinfo, but TraCI shows the first teleport start at 101.
        log = "Warning: Teleporting vehicle 'v'; waited too long (yield), lane='x_0', time={}.\n".format(log_time)
        ledger = self.run_one(tmp_path, [(11, "departed"), (101, "teleport_started arrived")],
                              {"arrival": "99.00", "vaporized": "teleport"}, log=log)
        assert ledger.trips["v"].clock_conflict in ledger.anomalies
        assert ledger.outcome("v") is Outcome.UNRESOLVED
        assert any("arrival times differ" in p for p in ledger.check())

    # An earlier teleport that is already over says nothing about the removal.
    ENDED_TELEPORT = [(11, "departed"), (50, "teleport_started teleporting"), (51, "teleport_ended")]

    @pytest.mark.parametrize("second_start, valid", [(80, True), (101, False)])
    def test_late_report_needs_a_teleport_active_at_the_removal(self, tmp_path, second_start, valid):
        steps = self.ENDED_TELEPORT + (
            [(80, "teleport_started teleporting"), (100, "teleporting"), (101, "arrived")] if valid
            else [(101, "teleport_started arrived")])
        log = "".join("Warning: Teleporting vehicle 'v'; waited too long (yield), lane='x_0', time={}.00.\n".format(t)
                      for t in (49, second_start - 1))
        ledger = self.run_one(tmp_path, steps, {"arrival": "99.00", "vaporized": "teleport"}, log=log)
        state = ledger.trips["v"]
        assert state.teleport_starts == [50, second_start] and state.teleport_ends == [51]
        if valid:
            assert state.clock_conflict is None and ledger.anomalies == [] and ledger.check() == []
            assert ledger.outcome("v") is Outcome.TELEPORTED_PAST_DESTINATION and ledger.exit_time("v") == 100
        else:
            assert state.clock_conflict and ledger.anomalies == [state.clock_conflict]
            assert ledger.outcome("v") is Outcome.UNRESOLVED
            assert any("arrival times differ" in p for p in ledger.check())

    def test_ended_teleport_does_not_explain_a_removal_in_the_last_step(self, tmp_path):
        ledger = self.run_one(tmp_path, self.ENDED_TELEPORT + [(140, "")], self.REMOVED_AT_140,
                              teleporting=["v"], horizon=140)
        state = ledger.trips["v"]
        # Everything else about the last-step exception holds; only an active teleport is missing.
        assert state.teleporting_at_end and not state.alive_at_end and state.left_at is None
        assert ledger.exit_time("v") == 140 and state.clock_conflict is None
        assert ledger.outcome("v") is Outcome.UNRESOLVED
        assert any("unresolved" in p for p in ledger.check())

    def test_run_that_stopped_early_does_not_excuse_missing_trips(self, tmp_path):
        ledger = TripLedger([trip(depart=300.0)], horizon=400)
        ledger.record_step(50)
        ledger.finalize_horizon(50)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {}))
        assert ledger.outcome("v") is Outcome.UNRESOLVED and ledger.check()

    def test_endpoints_count_only_verified_arrivals(self, tmp_path):
        ids = ["clean", "assisted", "past", "removed"]
        ledger = TripLedger([trip(v) for v in ids] + [trip("b", BACKGROUND)])
        ledger.record_step(11, departed=ids + ["b"])
        ledger.record_step(50, teleport_started=["assisted"], teleport_ended=["assisted"])
        ledger.record_step(100, teleport_started=["past"], arrived=["clean", "assisted", "past", "b"])
        ledger.finalize_horizon(H)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {
            "clean": {}, "assisted": {}, "past": {"vaporized": "teleport"}, "removed": {"vaporized": "traci"},
            "b": {"timeLoss": "7.50"}}))
        row = ledger.endpoints()
        assert row["problems"] == [] and row["bg_delay"] == 7.5 and row["bg_mean_cost"] == 90
        assert (row["clean_arrivals"], row["verified_arrivals"], row["unfinished"]) == (0.25, 0.5, 0.5)

    def test_stalled_seconds(self):
        ledger = TripLedger([trip(depart=0.5)])
        ledger.record_step(1)                                                       # waits 0.5 s
        ledger.record_step(2)                                                       # waits 1 s
        ledger.record_step(3, departed=["v"], observations={"v": VehicleObservation("A", 5.0)})
        ledger.record_step(4, observations={"v": VehicleObservation("A", 0.05)})    # halted
        ledger.record_step(5, observations={"v": VehicleObservation("A", 0.1)})     # 0.1 is moving
        ledger.record_step(6, teleport_started=["v"], teleporting=["v"])            # teleporting
        ledger.record_step(7, teleporting=["v"])
        ledger.record_step(8, teleport_ended=["v"], observations={"v": VehicleObservation("B", 5.0)})
        assert ledger.trips["v"].stalled_seconds == pytest.approx(0.5 + 1 + 1 + 2)
        assert ledger.trips["v"].last_edge == "B"

    def test_severe_congestion(self):
        ledger = TripLedger([trip("v{:02d}".format(i), depart=0.0) for i in range(60)])
        ids = sorted(ledger.trips)
        ledger.record_step(1, departed=ids)
        halted = {v: VehicleObservation("B", 0.0) for v in ids}
        for time in range(2, 201):
            ledger.record_step(time, observations=halted)
        # Steps 120..200 have a full window, no discharge and 60 unfinished vehicles.
        assert ledger.severe_congestion_seconds({"D": 0.5}) == 81 * 60
        assert ledger.summary()["severe_congestion_vehicle_seconds"] is None
        with pytest.raises(KeyError):
            ledger.severe_congestion_seconds({})
        # 20 arrivals exceed 20% of 0.5 veh/s over 120 s (12) and leave only 40 vehicles.
        ledger.record_step(201, arrived=ids[:20], observations={v: halted[v] for v in ids[20:]})
        assert ledger.severe_congestion_seconds({"D": 0.5}) == 81 * 60
        assert ledger.peak_discharge("D") == pytest.approx(20 / 300)

    def test_background_is_separate_and_delay_is_not_quadratic(self, tmp_path):
        ledger = TripLedger([trip("c"), trip("b", BACKGROUND)])
        ledger.record_step(11, departed=["c", "b"])
        for waited in range(1, 101):
            ledger.record_step(11 + waited, observations={"b": VehicleObservation("A", 0.0, float(waited))})
        assert ledger.background_delay()["mean_delay"] == 100  # The old per-step sum gives 5050.
        ledger.record_step(200, teleport_started=["b"], teleport_ended=["b"])
        ledger.record_step(201, arrived=["c", "b"])
        ledger.finalize_horizon(201)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {
            "c": {"arrival": "200.00", "timeLoss": "1.00"}, "b": {"arrival": "200.00", "timeLoss": "120.50"}}))
        summary = ledger.summary()
        assert summary["background_delay"]["mean_delay"] == 120.5
        assert summary["controlled"]["teleport_starts"] == 0
        assert summary["background"]["teleport_starts"] == 1

    def test_percentiles_match_numpy(self, tmp_path):
        arrivals = [100, 130, 190, 400]
        ledger = TripLedger([trip(str(a)) for a in arrivals])
        ledger.record_step(11, departed=map(str, arrivals))
        for a in arrivals:
            ledger.record_step(a, arrived=[str(a)])
        ledger.finalize_horizon(400)
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {str(a): {"arrival": str(a - 1)} for a in arrivals}))
        costs, summary = [a - 10 for a in arrivals], ledger.summary()["controlled"]
        assert summary["mean_cost"] == np.mean(costs)
        assert summary["p50_cost"] == pytest.approx(np.percentile(costs, 50))
        assert summary["p90_cost"] == pytest.approx(np.percentile(costs, 90))

    # Lines copied from SUMO 1.27, plus its message templates for collisions.
    LOG = textwrap.dedent("""\
        Warning: Teleporting vehicle 'a'; waited too long (yield), lane='156994955#0_0', time=91.00.
        Warning: Vehicle 'a' ends teleporting on edge '226041042#0', time=92.00.
        Warning: Teleporting vehicle 'a'; waited too long (jam), lane='x_0', time=300.00.
        Warning: Teleporting vehicle 'b'; waited too long (wrong lane), lane='x_0', time=99.00.
        Warning: Teleporting vehicle 'c'; waited too long (blocked), lane='C0D0_0', time=45.00.
        Warning: Vehicle 'c' teleports beyond arrival edge 'C0D0', time=45.00.
        Warning: Teleporting vehicle 'd'; collision with vehicle 'e', lane='x_0', gap=-1.0, time=7.00.
        Warning: Teleporting vehicle 'e' after earlier collision, lane='x_0', time=8.00.
        Warning: Teleporting vehicle 'f'; beyond end of lane, target lane='x_0', time=9.00.
        """)

    def test_teleport_log_reasons(self, tmp_path):
        (tmp_path / "e.log").write_text(self.LOG)
        starts, past_end = parse_teleport_log(tmp_path / "e.log")
        assert [(s.vehicle_id, s.reason) for s in starts] == [
            ("a", "yield"), ("a", "jam"), ("b", "wrong_lane"), ("c", "blocked"),
            ("d", "collision"), ("e", "collision"), ("f", "beyond_lane_end")]
        assert past_end == {"c"} and starts[0].time == 91.0

    def test_reasons_are_attached_once_and_checked_against_events(self, tmp_path):
        line = "Warning: Teleporting vehicle 'v'; waited too long (jam), lane='x_0', time=49.00.\n"
        steps, row = self.CASES["teleport_start_and_end_in_one_step"][:2]
        ledger = self.run_one(tmp_path, steps, row, log=line + line)
        assert ledger.summary()["controlled"]["teleport_reasons"] == {"jam": 1} and not ledger.anomalies
        missed = self.run_one(tmp_path, [(11, "departed"), (100, "arrived")], {}, log=line)
        assert missed.anomalies and missed.outcome("v") is Outcome.ARRIVED_AFTER_TELEPORT

    def test_unknown_vehicles_fail_the_check(self, tmp_path):
        ledger = TripLedger([trip()])
        ledger.record_step(11, departed=["ghost"])
        assert any("not in the manifest" in p for p in ledger.check())

    def test_misuse_is_rejected(self, tmp_path):
        ledger = TripLedger([trip()])
        ledger.record_step(5)
        with pytest.raises(ValueError):
            ledger.record_step(5)
        (tmp_path / "open.xml").write_text("<tripinfos><tripinfo id='v'")
        with pytest.raises(ValueError, match="close"):
            ledger.reconcile(tmp_path / "open.xml")
        assert not ledger.reconciled
        ledger.finalize_horizon(5)
        with pytest.raises(RuntimeError):
            ledger.record_step(6)

    def test_from_vehicles_and_save(self, tmp_path):
        ledger = TripLedger.from_vehicles({"v": SimpleNamespace(destination="D", start_time=10)})
        ledger.record_step(11, departed=["v"])
        ledger.record_route(11, "v", ["A", "D"], requested=["A", "D"])
        ledger.save(tmp_path / "l.json")
        ledger.journal.save(tmp_path / "j.jsonl")
        assert json.loads((tmp_path / "l.json").read_text())["trips"][0]["vehicle_id"] == "v"
        assert len((tmp_path / "j.jsonl").read_text().splitlines()) == 2
        assert ledger.trips["v"].installed_route == ("A", "D")

    def test_output_args_stay_in_run_dir(self, tmp_path):
        args = sumo_output_args(tmp_path)
        assert {"--tripinfo-output", "--tripinfo-output.write-unfinished",
                "--tripinfo-output.write-undeparted", "--message-log", "--error-log"} <= set(args)
        assert all(a.startswith(("--", str(tmp_path))) or a == "true" for a in args)


# ==========================================================================
# Demand generator
# ==========================================================================
@pytest.fixture(scope="module")
def generator():
    return target_vehicles_generator(NYC)


def route_edges(route_file, ids):
    return {v.get("id"): v.find("route").get("edges").split()
            for v in ET.parse(route_file).getroot().iter("vehicle") if v.get("id") in ids}


class TestGenerator:
    def generate(self, run_dir, pattern=2, seed=6029, controlled=40, background=30, **kwargs):
        kwargs.setdefault("return_manifest", True)
        return target_vehicles_generator(NYC).generate_vehicles(
            controlled, background, pattern, None, NYC, spawn_interval=0.5, seed=seed, run_dir=run_dir, **kwargs)

    @pytest.mark.parametrize("pattern", [1, 2, 3])
    def test_full_routes_and_no_same_edge_trips(self, tmp_path, pattern, generator):
        vehicles, manifest = self.generate(
            tmp_path, pattern, full_initial_route=True, exclude_same_edge=True,
            avoid_double_sampling=True, stratum_map=build_stratum_map(NYC))
        routes = route_edges(tmp_path / "routes.rou.xml", {v.vehicle_id for v in vehicles})
        assert len(manifest.controlled) == len(vehicles) == len(routes) == 40
        for record in manifest.controlled:
            edges = routes[record.vehicle_id]
            assert record.origin_edge != record.destination_edge
            assert (edges[0], edges[-1]) == (record.origin_edge, record.destination_edge)
            for a, b in zip(edges, edges[1:]):
                assert generator.net.getEdge(b) in generator.net.getEdge(a).getOutgoing()
            assert record.stratum in ("L_2f", "L_1f", "M", "X")
        assert {v.vehicle_id: (v.destination, v.start_time) for v in vehicles} == {
            r.vehicle_id: (r.destination_edge, r.scheduled_depart) for r in manifest.controlled}
        assert len(manifest.background) == len(ET.parse(tmp_path / "trips.trips.xml").getroot().findall("trip"))
        assert DemandManifest.load(tmp_path / "demand_manifest.json") == manifest

    def test_default_keeps_one_edge_routes_and_list_result(self, tmp_path):
        vehicles = self.generate(tmp_path, return_manifest=False)
        routes = route_edges(tmp_path / "routes.rou.xml", {v.vehicle_id for v in vehicles})
        assert isinstance(vehicles, list) and all(len(r) == 1 for r in routes.values())
        assert not (tmp_path / "demand_manifest.json").exists()

    def test_known_seed_exposes_four_background_drops(self, tmp_path):
        _, manifest = self.generate(tmp_path, controlled=450, background=150)
        assert len(manifest.background) == 150 and len(manifest.dropped) == 4
        assert {t.destination_edge for t in manifest.dropped} == {"36806659", "1041018377#0"}

    def test_pattern_2_uses_the_draw_directly(self, generator):
        edges = [generator.net.getEdge(e) for e in ("127693200#3", "194923812#0")]
        dest = generator.net.getEdge("963575585#0")
        generator.reset_vehicle_info("x")
        starts = [edges[0], edges[1], edges[1], edges[0]]
        with mock.patch.object(random, "choices", side_effect=AssertionError("resampled")):
            info = generator.generate_target_vehicles(4, "x", (starts, dest), avoid_double_sampling=True)
        assert [v[1][0] for v in info["vehicles info"]] == starts
        with pytest.raises(ValueError):
            generator.generate_with_ranged_starts_one_dest(3, starts, dest, avoid_double_sampling=True)

    def test_pattern_2_excludes_the_destination(self, generator):
        dest = generator.net.getEdge("963575585#0")
        other = generator.net.getEdge("127693200#3")
        generator.reset_vehicle_info("x")
        random.seed(1)
        legacy = generator.generate_with_ranged_starts_one_dest(40, [dest, other], dest)
        assert any(v[1][0] is dest for v in legacy)
        fixed = generator.generate_with_ranged_starts_one_dest(40, [dest, other], dest, exclude_same_edge=True)
        assert all(v[1][0] is other for v in fixed)
        with pytest.raises(ValueError):
            generator.generate_with_ranged_starts_one_dest(1, [dest], dest, exclude_same_edge=True)

    def test_pattern_3_rejects_same_edge_in_draw_and_retry(self, generator):
        a, b = generator.net.getEdge("963575585#0"), generator.net.getEdge("127693200#3")
        generator.reset_vehicle_info("x")
        # First draw a->a, first retry b->b, second retry b->a.
        with mock.patch.object(random, "choices", side_effect=[[a], [a]]), \
                mock.patch.object(random, "choice", side_effect=[b, b, b, a]):
            info = generator.generate_with_ranged_starts_ranged_dests(1, [a, b], [a, b], exclude_same_edge=True)
        assert info[0][1] == (b, a)
        with pytest.raises(ValueError):
            generator.generate_with_ranged_starts_ranged_dests(1, [a], [a], exclude_same_edge=True)

    def test_pattern_3_keeps_drawn_pairs_together(self, generator):
        a, b, c = (generator.net.getEdge(e) for e in ("963575585#0", "127693200#3", "194923812#0"))
        generator.reset_vehicle_info("x")
        info = generator.generate_with_ranged_starts_ranged_dests(2, [b, c], [a, b], avoid_double_sampling=True)
        assert [v[1] for v in info] == [(b, a), (c, b)]

    def test_parallel_workers_share_nothing(self, tmp_path):
        work = tmp_path / "cwd"
        work.mkdir()
        code = textwrap.dedent("""
            import sys
            from core.target_vehicles_generation_protocols import target_vehicles_generator as G
            net, run_dir, seed = sys.argv[1:]
            G(net).generate_vehicles(20, 20, 2, None, net, spawn_interval=0.5, seed=int(seed),
                                     run_dir=run_dir, return_manifest=True)
            """)
        shared = [REPO / "trips.trips.xml", REPO / "configurations/trips.trips.xml"]
        before = [sha256_file(p) for p in shared if p.exists()]

        def worker(index):
            run_dir = create_isolated_run_dir(tmp_path / "runs", "w{}".format(index))
            subprocess.run([sys.executable, "-c", code, NYC, str(run_dir), str(index % 2)], cwd=work, check=True,
                           capture_output=True, env=dict(os.environ, PYTHONPATH=str(REPO)))
            return run_dir
        with ThreadPoolExecutor(4) as pool:
            dirs = list(pool.map(worker, range(4)))
        assert list(work.iterdir()) == []
        assert before == [sha256_file(p) for p in shared if p.exists()]
        for run_dir in dirs:
            assert {p.name for p in run_dir.iterdir()} == {
                "trips.trips.xml", "routes.rou.xml", "routes.rou.alt.xml", "demand_manifest.json"}
        hashes = [DemandManifest.load(d / "demand_manifest.json").manifest_hash() for d in dirs]
        assert hashes[0] == hashes[2] and hashes[1] == hashes[3] and hashes[0] != hashes[1]

    def test_route_file_outside_run_dir_is_rejected(self, tmp_path):
        (tmp_path / "run").mkdir()
        with pytest.raises(ValueError, match="outside"):
            target_vehicles_generator(NYC).generate_vehicles(
                5, 5, 2, str(tmp_path / "x.rou.xml"), NYC, seed=1, run_dir=tmp_path / "run")


# ==========================================================================
# Map audit
# ==========================================================================
class TestAuditMap:
    @pytest.fixture(scope="class")
    def report(self):
        return audit_map.audit_network(NYC, OSM)

    def test_counts(self, report):
        assert report["eligible_destinations"] == 125
        assert report["strata"] == {"L_2f": 28, "L_1f": 14, "M": 81, "X": 2}
        assert len(report["short_edges"]["under_20m"]) == 16
        assert report["short_edges"]["under_20m"]["496978510"] == pytest.approx(1.29)
        assert len(report["lane_drops"]) == 26
        assert report["speed_outliers"]["lanes"] == {"5670297#0_0": pytest.approx(2.24)}

    def test_dead_lanes_and_their_origin(self, report):
        dead = report["dead_lanes"]
        assert (dead["lane_count"], dead["edge_count"]) == (13, 8)
        origin = {k: v["origin"] for k, v in dead["edges"].items()}
        assert {k for k, v in origin.items() if v == "cropping_loss"} == {
            "396444295#0", "496993765#0", "852992108#0", "986615539#0", "986615542#0", "1268207914#0"}
        assert {k for k, v in origin.items() if v == "original_osm"} == {"963575587#0", "1041018376"}
        assert {c["to_edge"] for c in dead["edges"]["396444295#0"]["lost_connections"]} == {"396444295#2"}

    def test_signals(self, report):
        signals = report["signals"]
        assert set(signals["single_approach_all_red"]) == {
            s + "/0" for s in ("42434285", "42435598", "42439826", "42439840", "42444909")}
        assert all(v["seconds"] == 5 for v in signals["single_approach_all_red"].values())
        assert signals["unused_links"]["GS_42443676/0"] == [5]
        assert signals["unserved_green_phases"]["GS_42443676/0"] == [0]
        assert not signals["never_green"] and not signals["missing_links"] and not signals["conflicting_greens"]

    def test_uturns(self, report):
        uturns = report["uturns"]
        assert len(uturns["uturns"]) == 6
        assert uturns["reachable_pairs"] == uturns["reachable_pairs_without_uturns"] > 0
        assert uturns["new_dead_lanes_without_uturns"] == {"939613200#0": [1]}

    def test_conflicting_greens_are_detected(self):
        node = SimpleNamespace(areFoes=lambda a, b: {a, b} == {0, 1})
        links = {i: [SimpleNamespace(getFrom=lambda edge=object(): edge, getJunction=lambda: node,
                                     getJunctionIndex=lambda i=i: i)] for i in range(3)}
        assert audit_map._conflicting_greens(["GrG", "GGr", "Ggr"], links) == [(1, 0, 1)]

    def test_lower_bound(self):
        # Three vehicles ready at 0, one crossing per 10 s, no burst: 10, 20, 30.
        bound = audit_map.cut_crossing_lower_bound
        assert bound([0, 0, 0], [0, 0, 0], 0.1, 0)["mean_lower_bound_s"] == pytest.approx(20)
        assert bound([0, 0, 0], [0, 0, 0], 0.1, 3)["mean_lower_bound_s"] == 0
        partial = bound([0, 0, 0], [5, 0, 7], 1000, 1, [True, False, True])
        assert partial["mean_lower_bound_s"] == pytest.approx(6, abs=0.01)
        assert (partial["eligible_trips"], partial["excluded_trips"], partial["diagnostic_only"]) == (2, 1, True)

    def test_cli(self, tmp_path):
        before = sha256_file(NYC)
        result = subprocess.run(
            [sys.executable, str(REPO / "tools/audit_map.py"), "--net", NYC, "--osm-net", OSM,
             "--json", str(tmp_path / "r.json")], cwd=tmp_path, capture_output=True, text=True, check=True)
        assert "Dead-end lanes: 13 on 8 edges" in result.stdout
        assert json.loads((tmp_path / "r.json").read_text())["strata"]["L_2f"] == 28
        assert sha256_file(NYC) == before


# ==========================================================================
# StrSumo with a scripted TraCI
# ==========================================================================
class FakeTraciError(Exception):
    pass


class FakeTraci:
    """``states[t]`` describes the network after step t. The last state repeats."""

    def __init__(self, states):
        self.states, self.now, self.calls, self.routes = states, 0, [], {}
        state = lambda key, default=(): self.states[min(self.now, len(self.states) - 1)].get(key, default)
        event = lambda key: state(key) if self.now < len(self.states) else ()
        self.simulation = SimpleNamespace(
            getMinExpectedNumber=lambda: state("expected", 1),
            getTime=lambda: float(self.now),
            getArrivedIDList=lambda: event("arrived"),
            getDepartedIDList=lambda: event("departed"),
            getStartingTeleportIDList=lambda: event("tp_start"),
            getEndingTeleportIDList=lambda: event("tp_end"),
        )
        self.vehicle = SimpleNamespace(
            getIDList=lambda: tuple(state("ids")),
            getTeleportingIDList=lambda: tuple(state("teleporting")),
            getRoadID=lambda v: state("roads", {}).get(v, "A"),
            getLaneID=lambda v: state("roads", {}).get(v, "A") + "_0",
            getLanePosition=lambda v: float(self.now),
            getSpeed=lambda v: 5.0,
            getAccumulatedWaitingTime=lambda v: 0.0,
            getRoute=lambda v: self.routes.get(v, ("A",)),
            setColor=lambda v, c: None,
            setRoute=self._set_route,
            setVia=lambda v, e: self.calls.append(("setVia", v)),
            changeTarget=lambda v, e: self.calls.append(("changeTarget", v)),
            subscribe=lambda v, variables: self.calls.append(("subscribe", v)),
            getAllSubscriptionResults=lambda: {},
        )
        self.edge = SimpleNamespace(
            subscribe=lambda e, v: None, getAllSubscriptionResults=lambda: {}, getLastStepVehicleNumber=lambda e: 0)
        self.exceptions = SimpleNamespace(TraCIException=FakeTraciError)
        self.TraCIException = FakeTraciError

    def _set_route(self, vehicle, route):
        if "BAD" in route:
            raise FakeTraciError("no route")
        self.calls.append(("setRoute", vehicle))
        self.routes[vehicle] = tuple(route)

    def simulationStep(self):
        self.now += 1


class Controller:
    def __init__(self, decision=None):
        self.decision, self.batches = decision, []

    def make_decisions(self, vehicles, connection_info):
        self.batches.append([v.vehicle_id for v in vehicles])
        return {} if self.decision is None else {v.vehicle_id: self.decision for v in vehicles}


@pytest.fixture
def str_sumo():
    """Build a StrSumo on a fake TraCI. The real module is restored afterwards."""
    with mock.patch.dict(sys.modules):
        def build(states, controller=None, vehicles=("v",), **kwargs):
            fake = FakeTraci(states)
            module = types.ModuleType("traci")
            module.__dict__.update(vars(fake), simulationStep=fake.simulationStep)
            module.constants = types.ModuleType("traci.constants")
            module.constants.VAR_ROAD_ID, module.constants.VAR_SPEED = 80, 64
            module.constants.LAST_STEP_VEHICLE_NUMBER = 16
            sys.modules.pop("core.STR_SUMO", None)
            sys.modules.update({
                "traci": module, "traci.constants": module.constants,
                "core.Util": types.ModuleType("core.Util"),
                "core.target_vehicles_generation_protocols": types.ModuleType("fake_protocols"),
                "controller.RouteController": types.ModuleType("controller.RouteController")})
            loaded = importlib.import_module("core.STR_SUMO")
            fleet = {v: SimpleNamespace(vehicle_id=v, destination="D", start_time=0.5, deadline=1e9, current_edge="",
                                        current_speed=0.0, local_destination="") for v in vehicles}
            network = SimpleNamespace(edge_list=["A"], edge_vehicle_count={}, edge_index_dict={"A": 0, "D": 1})
            return loaded.StrSumo(controller or Controller(), network, fleet, **kwargs), fake, fleet
        saved = getattr(sys.modules.get("core"), "STR_SUMO", None)
        yield build
        if saved is not None:
            sys.modules["core"].STR_SUMO = saved


class TestStrSumo:
    RUNNING = [{}, {"ids": ["v"], "departed": ["v"]}, {"ids": ["v"]}]

    def run(self, simulation):
        return simulation.run(verbose=False, return_stats=True, print_runtime_summary=False)

    def test_vehicles_are_processed_in_sorted_order(self, str_sumo):
        ids = ["v9", "v10", "v2", "v1"]
        controller = Controller()
        simulation, fake, _ = str_sumo([{"ids": ids}, {"expected": 0}], controller, vehicles=ids)
        self.run(simulation)
        assert controller.batches[0] == sorted(ids)
        assert [v for name, v in fake.calls if name == "subscribe"] == sorted(ids)

    def test_exact_horizon(self, str_sumo):
        for kwargs, steps in (({}, 11), ({"exact_horizon": True}, 10), ({"preserve_scheduled_start_time": True}, 10)):
            simulation, fake, _ = str_sumo(self.RUNNING, max_steps=10, **kwargs)
            stats = self.run(simulation)[3]
            assert fake.now == stats["max_step"] == steps
            assert stats["step_limit_reached"] and stats["alive_at_step_cap"] == 1
        assert importlib.import_module("core.STR_SUMO").MAX_SIMULATION_STEPS == 4000

    def test_scheduled_start_is_preserved_only_on_request(self, str_sumo):
        states = [{}, {}, {"ids": ["v"], "departed": ["v"]}, {"ids": ["v"]}, {"arrived": ["v"], "expected": 0}]
        simulation, _, fleet = str_sumo(states)
        assert self.run(simulation)[0] == 2.0  # Legacy: from first sight at step 2 to step 4.
        assert fleet["v"].start_time == 2.0
        simulation, _, fleet = str_sumo(states, preserve_scheduled_start_time=True)
        assert self.run(simulation)[0] == 3.5  # From the scheduled release at 0.5.
        assert (fleet["v"].start_time, fleet["v"].actual_depart_time) == (0.5, 2.0)

    def test_ledger_and_hasher_receive_everything(self, str_sumo, tmp_path):
        states = [
            {}, {"ids": ["v"], "departed": ["v"]}, {"tp_start": ["v"], "teleporting": ["v"]}, {"teleporting": ["v"]},
            {"ids": ["v"], "tp_end": ["v"], "roads": {"v": "D"}}, {"arrived": ["v"], "expected": 0}]
        ledger = TripLedger([trip(depart=0.5)])
        hasher = TrajectoryHasher()
        simulation, _, _ = str_sumo(states, Controller(["A", "D"]), trip_ledger=ledger, trajectory_hasher=hasher,
                                    preserve_scheduled_start_time=True)
        self.run(simulation)
        assert [(e.kind, e.time) for e in ledger.journal] == [
            ("departed", 1), ("first_observed", 1), ("route_installed", 1), ("teleport_start", 2),
            ("teleport_end", 4), ("arrived", 5)]
        assert ledger.trips["v"].installed_route == ("A", "D") and ledger.finalized_at == 5
        ledger.reconcile(write_tripinfo(tmp_path / "t.xml", {"v": {"depart": "0.00", "arrival": "4.00"}}))
        assert ledger.outcome("v") is Outcome.ARRIVED_AFTER_TELEPORT
        assert ledger.cost("v") == (3999.5, 4.5, 304.5) and ledger.check() == [] and ledger.anomalies == []
        assert len(hasher.step_digests) == 5 and hasher.event_count == 4

    def test_teleporting_at_horizon_reaches_the_ledger(self, str_sumo):
        ledger = TripLedger([trip(depart=0.5)], horizon=3)
        states = [{}, {"ids": ["v"], "departed": ["v"]}, {"tp_start": ["v"], "teleporting": ["v"]},
                  {"teleporting": ["v"]}]
        simulation, _, _ = str_sumo(states, trip_ledger=ledger, max_steps=3, exact_horizon=True)
        self.run(simulation)
        assert ledger.outcome("v") is Outcome.UNFINISHED and ledger.cost("v").primary == 2.5

    def test_failed_route_is_journaled(self, str_sumo):
        ledger = TripLedger([trip(depart=0.5)], horizon=2)
        simulation, _, _ = str_sumo(self.RUNNING, Controller(["A", "BAD"]), trip_ledger=ledger, max_steps=2,
                                    exact_horizon=True)
        self.run(simulation)
        assert len(ledger.journal.of_kind("route_failed")) == 1 and ledger.trips["v"].installed_route is None

    def test_explicit_route_only(self, str_sumo):
        simulation, fake, _ = str_sumo(self.RUNNING, Controller("D"), max_steps=3)
        self.run(simulation)
        assert ("changeTarget", "v") in fake.calls
        simulation, fake, _ = str_sumo(self.RUNNING, Controller("D"), max_steps=3, explicit_route_only=True)
        with pytest.raises(TypeError):
            self.run(simulation)
        simulation, fake, _ = str_sumo(self.RUNNING, Controller(["A"]), max_steps=3, explicit_route_only=True)
        self.run(simulation)
        assert ("setRoute", "v") in fake.calls and ("changeTarget", "v") not in fake.calls

    def test_errors_are_not_scored_as_finished_runs(self, str_sumo):
        class Broken(Controller):
            def make_decisions(self, vehicles, connection_info):
                raise ValueError("bug")
        simulation, _, _ = str_sumo(self.RUNNING, Broken())
        self.run(simulation)  # Legacy callers keep the old behavior.
        simulation, _, _ = str_sumo(self.RUNNING, Broken(), trip_ledger=TripLedger([trip()]))
        with pytest.raises(ValueError):
            self.run(simulation)

    def test_runtime_config(self, str_sumo, tmp_path):
        str_sumo(self.RUNNING)
        build = sys.modules["core.STR_SUMO"].build_runtime_sumocfg
        source = tmp_path / "conf" / "my.sumocfg"
        source.parent.mkdir()
        source.write_text('<configuration><input><net-file value="./n.xml"/><route-files value="a.xml, b.xml"/>'
                          '</input><output><netstate-dump value="d.xml"/></output></configuration>')
        original = source.read_text()
        assert build(str(source)) == str(source)
        assert build(str(source), fast_mode=True) == str(source.parent / "my.fast.sumocfg")
        (source.parent / "my.fast.sumocfg").unlink()

        run_dir = create_isolated_run_dir(tmp_path / "runs", "one")
        path = build(str(source), fast_mode=True, output_path=str(run_dir / "run.sumocfg"))
        root = ET.parse(path).getroot()
        assert root.find("output") is None
        assert root.find("input/net-file").get("value") == str(source.parent / "n.xml")
        assert root.find("input/route-files").get("value") == "{0}/a.xml,{0}/b.xml".format(source.parent)
        path = build(str(source), output_path=str(run_dir / "two.sumocfg"), route_file=str(run_dir / "r.xml"))
        root = ET.parse(path).getroot()
        assert root.find("output") is not None
        assert root.find("input/route-files").get("value") == str(run_dir / "r.xml")
        assert source.read_text() == original and os.listdir(source.parent) == ["my.sumocfg"]
        for kwargs in ({"output_path": str(source)}, {"route_file": "r.xml"}):
            with pytest.raises(ValueError):
                build(str(source), **kwargs)


# ==========================================================================
# Real SUMO
# ==========================================================================
def run_script(code, *args, hash_seed="0"):
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)] + [str(a) for a in args], cwd=REPO,
                            capture_output=True, text=True,
                            env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONHASHSEED=hash_seed))
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


EDGE_CASES = """
    import json, os, subprocess, sys
    from core.provenance import resolve_traci_backend, run_artifact_paths
    from core.trip_ledger import TripLedger, VehicleObservation, sumo_output_args
    from core.demand_manifest import TripRecord
    run_dir = sys.argv[1]
    binary = os.path.join(os.environ["SUMO_HOME"], "bin", "")
    net = os.path.join(run_dir, "g.net.xml")
    subprocess.run([binary + "netgenerate", "--grid", "--grid.x-number", "4", "--grid.y-number", "1",
                    "--grid.x-length", "100", "-L", "1", "-o", net], check=True, capture_output=True)
    # "blocker" stops on the last edge, so "past" teleports beyond the end of its route.
    trips = [("blocker", 0, "A0B0 B0C0 C0D0", "C0D0"), ("removed", 0, "D0C0 C0B0 B0A0", "B0A0"),
             ("clean", 1.5, "D0C0 C0B0", "C0B0"), ("past", 5, "A0B0 B0C0 C0D0", "C0D0"),
             ("wrong", 8, "A0B0 B0C0", "C0D0"), ("due", 120, "A0B0 B0C0", "B0C0"),
             ("next", 120.5, "A0B0 B0C0", "B0C0"), ("late", 500, "A0B0 B0C0", "B0C0")]
    with open(os.path.join(run_dir, "r.xml"), "w") as f:
        f.write("<routes>")
        for vid, depart, edges, _ in trips:
            stop = '<stop edge="C0D0" endPos="50" duration="900"/>' if vid == "blocker" else ""
            f.write('<vehicle id="%s" depart="%s"><route edges="%s"/>%s</vehicle>' % (vid, depart, edges, stop))
        f.write("</routes>")
    ledger = TripLedger([TripRecord(v, "controlled", e.split()[0], d, t) for v, t, e, d in trips], horizon=120)
    traci = resolve_traci_backend("libsumo", install=True)
    traci.start([binary + "sumo", "-n", net, "-r", os.path.join(run_dir, "r.xml"), "--time-to-teleport", "20",
                 "--no-step-log", "--no-warnings"] + sumo_output_args(run_dir))
    s, v = traci.simulation, traci.vehicle
    for step in range(120):
        traci.simulationStep()
        ledger.record_step(s.getTime(), s.getDepartedIDList(), s.getArrivedIDList(), s.getStartingTeleportIDList(),
                           s.getEndingTeleportIDList(), v.getTeleportingIDList(),
                           {i: VehicleObservation(v.getRoadID(i), v.getSpeed(i)) for i in v.getIDList()})
        if step == 9:
            v.remove("removed")
    ledger.finalize_horizon(s.getTime(), v.getIDList(), v.getTeleportingIDList())
    traci.close()
    paths = run_artifact_paths(run_dir)
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    print(json.dumps({"outcomes": {r["vehicle_id"]: r["outcome"] for r in ledger.rows()},
                      "reasons": ledger.trips["past"].teleport_reasons, "problems": ledger.check(),
                      "anomalies": ledger.anomalies,
                      "rows": sorted(v for v, s in ledger.trips.items() if s.tripinfo is None)}))
"""

# The last edge is full of stopped vehicles, so "past" keeps teleporting until it passes the end.
LATE_TELEPORT_REMOVAL = """
    import json, os, subprocess, sys
    from core.provenance import resolve_traci_backend, run_artifact_paths
    from core.trip_ledger import TripLedger, sumo_output_args
    from core.demand_manifest import TripRecord
    run_dir, horizon = sys.argv[1], int(sys.argv[2])
    binary = os.path.join(os.environ["SUMO_HOME"], "bin", "")
    net, routes = os.path.join(run_dir, "g.net.xml"), os.path.join(run_dir, "r.xml")
    subprocess.run([binary + "netgenerate", "--grid", "--grid.x-number", "4", "--grid.y-number", "1",
                    "--grid.x-length", "100", "-L", "1", "-o", net], check=True, capture_output=True)
    stopped = '<vehicle id="%s" depart="0" departPos="%s"><route edges="%s"/>' \\
              '<stop edge="%s" endPos="%s" duration="900"/></vehicle>'
    trips = [TripRecord("past", "controlled", "A0B0", "C0D0", 5), TripRecord("mid", "controlled", "B0C0", "B0C0", 0)]
    with open(routes, "w") as f:
        f.write("<routes>" + stopped % ("mid", 5, "B0C0", "B0C0", 50))
        for i, pos in enumerate(range(99, 4, -8)):
            f.write(stopped % ("full%d" % i, pos, "C0D0", "C0D0", pos + 0.5))
            trips.append(TripRecord("full%d" % i, "controlled", "C0D0", "C0D0", 0))
        f.write('<vehicle id="past" depart="5"><route edges="A0B0 B0C0 C0D0"/></vehicle></routes>')
    ledger = TripLedger(trips, horizon=horizon)
    traci = resolve_traci_backend("libsumo", install=True)
    traci.start([binary + "sumo", "-n", net, "-r", routes, "--time-to-teleport", "20", "--no-step-log",
                 "--no-warnings"] + sumo_output_args(run_dir))
    s, v = traci.simulation, traci.vehicle
    for _ in range(horizon):
        traci.simulationStep()
        ledger.record_step(s.getTime(), s.getDepartedIDList(), s.getArrivedIDList(), s.getStartingTeleportIDList(),
                           s.getEndingTeleportIDList(), v.getTeleportingIDList())
    ledger.finalize_horizon(s.getTime(), v.getIDList(), v.getTeleportingIDList())
    traci.close()
    paths = run_artifact_paths(run_dir)
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    state = ledger.trips["past"]
    print(json.dumps({"outcome": ledger.outcome("past").value, "arrival": state.tripinfo.arrival,
                      "left_at": state.left_at, "exit_time": ledger.exit_time("past"),
                      "alive": state.alive_at_end, "teleporting": state.teleporting_at_end,
                      "problems": ledger.check(), "anomalies": ledger.anomalies}))
"""

FULL_CHAIN = """
    import json, os, sys
    from core.provenance import (TrajectoryHasher, query_effective_options, resolve_traci_backend,
                                 run_artifact_paths)
    traci = resolve_traci_backend("libsumo", install=True)
    from controller.DijkstraController import DijkstraPolicy
    from core.STR_SUMO import StrSumo, build_runtime_sumocfg
    from core.Util import ConnectionInfo
    from core.target_vehicles_generation_protocols import target_vehicles_generator
    from core.trip_ledger import TripLedger, sumo_output_args
    run_dir, outputs = sys.argv[1], sys.argv[2] == "outputs"
    net, horizon, paths = "configurations/maps/simple_nyc.net.xml", 400, run_artifact_paths(run_dir)
    vehicles, manifest = target_vehicles_generator(net).generate_vehicles(
        200, 60, 2, None, net, spawn_interval=0.5, seed=6001, run_dir=run_dir, full_initial_route=True,
        exclude_same_edge=True, avoid_double_sampling=True, return_manifest=True)
    config = build_runtime_sumocfg("configurations/myconfig.sumocfg", True, paths["sumocfg"], paths["routes"])
    network, ledger, hasher = ConnectionInfo(net), TripLedger(manifest, horizon), TrajectoryHasher()
    traci.start([os.path.join(os.environ["SUMO_HOME"], "bin", "sumo"), "-c", config, "--no-step-log",
                 "--no-warnings", "--seed", "3", "--time-to-teleport", "40"]
                + (sumo_output_args(run_dir) if outputs else []))
    options = query_effective_options(traci)
    StrSumo(DijkstraPolicy(network), network, {v.vehicle_id: v for v in vehicles}, trip_ledger=ledger,
            preserve_scheduled_start_time=True, max_steps=horizon, trajectory_hasher=hasher).run(verbose=False)
    traci.close()
    if outputs:
        ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    print(json.dumps({"hash": hasher.trajectory_hash(), "events": hasher.event_hash(), "summary": ledger.summary(),
                      "steps": len(hasher.step_digests), "teleport_option": options["time-to-teleport"]}))
"""


class TestRealSumo:
    @pytest.fixture(autouse=True)
    def needs_libsumo(self):
        pytest.importorskip("libsumo")

    def test_edge_case_outcomes(self, tmp_path):
        result = run_script(EDGE_CASES, tmp_path)
        assert result["outcomes"] == {
            "blocker": "UNFINISHED", "removed": "REMOVED_OTHER", "clean": "ARRIVED_CLEAN",
            "past": "TELEPORTED_PAST_DESTINATION", "wrong": "ARRIVED_WRONG_EDGE",
            "due": "NOT_INSERTED", "next": "NOT_INSERTED", "late": "NOT_INSERTED"}
        assert result["reasons"] == ["blocked"]
        assert result["rows"] == ["late", "next"], "SUMO reports every trip due by the last step"
        assert result["problems"] == [] and result["anomalies"] == []

    @pytest.mark.parametrize("horizon, outcome, arrival, left_at, exit_time, teleporting", [
        (139, "UNFINISHED", -1.0, None, None, True),
        # Removed in the last step: no arrived event, and still in the teleporting list.
        (140, "TELEPORTED_PAST_DESTINATION", 139.0, None, 140.0, True),
        (141, "TELEPORTED_PAST_DESTINATION", 139.0, 141.0, 140.0, False),
        (200, "TELEPORTED_PAST_DESTINATION", 139.0, 141.0, 140.0, False)])
    def test_teleport_removal_is_reported_one_step_late(
            self, tmp_path, horizon, outcome, arrival, left_at, exit_time, teleporting):
        assert run_script(LATE_TELEPORT_REMOVAL, tmp_path, horizon) == {
            "outcome": outcome, "arrival": arrival, "left_at": left_at, "exit_time": exit_time,
            "alive": False, "teleporting": teleporting, "problems": [], "anomalies": []}

    def test_full_chain_is_deterministic_and_reconciles(self, tmp_path):
        jobs = [("a", "outputs", "0"), ("b", "outputs", "11"), ("c", "none", "0")]
        with ThreadPoolExecutor(3) as pool:
            first, other_hash_seed, no_outputs = pool.map(
                lambda job: run_script(FULL_CHAIN, create_isolated_run_dir(tmp_path, job[0]), job[1],
                                       hash_seed=job[2]), jobs)
        assert first == other_hash_seed
        assert (first["hash"], first["events"]) == (no_outputs["hash"], no_outputs["events"])
        summary = first["summary"]
        assert summary["problems"] == [] and summary["anomalies"] == []
        assert first["steps"] == 400 and first["teleport_option"] == "40"
        controlled = summary["controlled"]
        assert sum(controlled["outcomes"].values()) == controlled["trips"] == 200
        assert controlled["teleport_starts"] == sum(controlled["teleport_reasons"].values()) > 0
        assert controlled["mean_cost"] >= controlled["mean_cost_ts2"] >= controlled["mean_cost_ts1"]
