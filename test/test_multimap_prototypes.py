"""Stage MM-0.5 of the multi-map study: junction matrices, bends, signals, clearance and the prototype runner.

The nets are built once with the real netconvert. Negative tests change one thing in a design and expect the
check for it to fail.
"""

import copy
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

from tools import multimap_geometry as mg
from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import prototype_junctions as pj
from tools.build_fixed_nyc_map import BuildError
from tools.multimap_protocol import MULTIMAP_ROOT, SeedGuardError

SINGLES = tuple(mg.JUNCTION_PROTOTYPES)
LOCKED = mg.LOCKED_ALL_RED


@pytest.fixture(scope="module")
def plans():
    return {name: mg.prototype_plan(name, LOCKED) for name in mg.PROTOTYPES}


@pytest.fixture(scope="module")
def nets(plans, tmp_path_factory):
    root = tmp_path_factory.mktemp("nets")
    with ThreadPoolExecutor(4) as pool:
        data = dict(zip(plans, pool.map(lambda n: mg.build_net(plans[n], root / n), plans)))
    return {name: mg.BuiltNet(net) for name, net in data.items()}


def pairs_of(plan, net):
    return [p for s in plan.sites.values() if s.kind != mg.TERMINAL for p in mg.classify_junction_conflicts(net, s.name)]


def with_program(name, stages, greens, all_red):
    """A prototype whose signal program is written out as the movements of each stage."""
    plan = mg.prototype_plan(name)
    links, phases = plan.sites["J"].links(), []
    for stage, seconds in zip(stages, greens):
        for duration, letter in ((seconds, "G"), (mg.YELLOW, "y"), (all_red, "r")):
            phases.append((duration, "".join(letter if (k.arm, k.turn) in stage else "r" for k in links)))
    return replace(plan, programs={"J": mg.SignalProgram("test", all_red, 0, tuple(phases), tuple(greens))})


# --------------------------------------------------------------------------
# Matrices and layouts
# --------------------------------------------------------------------------
class TestMatrices:
    def test_there_are_sixteen_types_with_the_planned_number_of_links(self):
        assert set(mg.MATRICES) == set(mg.LINKS_PER_NODE) == set(mg._ARMS)
        assert len(mg.MATRICES) == 16
        for kind, expected in mg.LINKS_PER_NODE.items():
            for rotation in range(4):
                assert len(mg.make_site(kind, rotate=rotation).links()) == expected

    @pytest.mark.parametrize("layout, edges, lanes, nodes, signals, links, movements, landings", [
        (mg.map_a_plan, 168, 336, 53, 41, 496, 396, 12), (mg.map_b_plan, 134, 266, 44, 32, 385, 300, 18)])
    def test_the_maps_have_the_planned_totals(self, layout, edges, lanes, nodes, signals, links, movements, landings):
        plan = layout()
        turns = plan.turns()
        assert len(plan.edges) == edges
        assert sum(mg.ROAD_CLASSES[e.road_class].lanes for e in plan.edges.values()) == lanes
        assert len(plan.sites) == nodes
        assert sum(s.signalized for s in plan.sites.values()) == signals
        assert len(turns) == sum(mg.LINKS_PER_NODE[s.kind] for s in plan.sites.values()) == links
        assert len({(k.from_edge, k.to_edge) for k in turns}) == movements
        assert len(mg.left_only_landings(plan)) == landings
        assert mg.continuity_problems(plan) == []

    def test_one_target_per_direction_and_no_uturn(self):
        for plan in (mg.map_a_plan(), mg.map_b_plan()):
            targets = {}
            for link, turn in plan.turns().items():
                targets.setdefault((link.from_edge, turn), set()).add(link.to_edge)
                assert plan.edges[link.to_edge].to_site != plan.edges[link.from_edge].from_site
            assert all(len(found) == 1 for found in targets.values())

    def test_only_left_turns_at_t_junctions_fan_out(self):
        for kind in mg.MATRICES:
            fans = Counter((k.arm, k.lane, k.turn) for k in mg.make_site(kind).links())
            for (_, _, turn), n in fans.items():
                assert n == 1 or (n == 2 and turn == "l" and kind in mg.T_TYPES)

    def test_every_fan_out_lane_is_needed(self):
        for plan in (mg.map_a_plan(), mg.map_b_plan()):
            assert mg.unneeded_fan_out_lanes(plan) == []

    def test_the_bypass_turns_left_into_lane_1_alone(self, monkeypatch):
        plan = mg.map_b_plan()
        into = {str(k) for k in plan.link_ids("E1H5") if k.to_edge == "C_H5_E1H5toE2H5"}
        assert into == {"BY_BY_BYEtoE1H5_1->C_H5_E1H5toE2H5_1", "C_E1_E1H4toE1H5_0->C_H5_E1H5toE2H5_0"}
        assert len(plan.link_ids("E1H5")) == mg.LINKS_PER_NODE["T2-BY-east"] == 8
        # With the general T2 matrix, no vehicle would need lane 1 there.
        monkeypatch.setitem(mg.MATRICES, "T2-BY-east", mg.MATRICES["T2"])
        assert [str(k) for k in mg.unneeded_fan_out_lanes(mg.map_b_plan())] == ["BY_BY_BYEtoE1H5_1->C_H5_E1H5toE2H5_1"]

    @pytest.mark.parametrize("kind", mg.T_TYPES)
    def test_routes_that_force_every_branch_of_a_fan_out(self, kind):
        plan, site = mg.prototype_plan(kind + "-downstream", LOCKED), mg.downstream_site(kind)[1]
        for link in plan.link_ids(site):
            for route in mg.forcing_routes(plan, link):
                assert route[:2] == (link.from_edge, link.to_edge)
                assert route[2:] in mg.continuations(plan, link.to_edge, link.to_lane)
                assert not any(route[2:] in mg.continuations(plan, k.to_edge, k.to_lane)
                               for k in plan.link_ids(site) if k[:3] == link[:3] and k != link)

    def test_an_isolated_fan_out_cannot_be_forced(self):
        plan = mg.prototype_plan("T3")
        fan = next(k for k in plan.link_ids("J") if plan.turns()[k] == "l" and k.from_edge.startswith("L"))
        with pytest.raises(ValueError):
            mg.forcing_routes(plan, fan)

    def test_dead_lanes_and_merges_are_found(self, monkeypatch):
        broken = {"C": {"r": ((0, 0),), "s": ((0, 0), (1, 0)), "l": ((0, 0),)}}
        monkeypatch.setitem(mg.MATRICES, "CxC", broken)
        problems = " ".join(mg.continuity_problems(mg.prototype_plan("CxC")))
        assert "has no feeder" in problems and "lanes merge" in problems

    def test_a_site_that_does_not_fit_its_type_is_refused(self):
        with pytest.raises(ValueError):
            mg.Site("J", "T2", 0, 0, {0: "C", 2: "C"})
        with pytest.raises(ValueError):
            mg.Site("J", "AxA", 0, 0, {0: "L", 1: "A", 2: "L", 3: "A"})


# --------------------------------------------------------------------------
# Built nets
# --------------------------------------------------------------------------
class TestBuiltNets:
    @pytest.mark.parametrize("name", mg.PROTOTYPES)
    def test_the_net_is_what_was_planned(self, plans, nets, name):
        plan, net = plans[name], nets[name]
        assert mg.matrix_problems(plan, net) == []
        assert mg.direction_problems(plan, net) == []
        assert mg.signal_problems(plan, net) == []
        assert mg.internal_lane_problems(net) == []
        assert net.not_keep_clear == []
        assert all(net.junctions[s.name].kind == ("traffic_light" if s.signalized else "priority")
                   for s in plan.sites.values() if s.kind != mg.TERMINAL)

    def test_speeds_never_exceed_the_curve_speed(self, plans, nets, tmp_path):
        uncapped = mg.BuiltNet(mg.build_net(plans["AxC"], tmp_path / "net", cap_speeds=False))
        for link, built in nets["AxC"].links.items():
            assert built.speed <= uncapped.links[link].speed + 1e-9
            if built.turn == "r":
                assert built.speed < 7  # A right turn of about 8 m radius.

    def test_without_speed_ceilings_s23_fails(self, plans, tmp_path):
        net = mg.BuiltNet(mg.build_net(plans["BY-corridor-full"], tmp_path / "net", cap_speeds=False))
        problems = mg.internal_lane_problems(net)
        assert problems and all("allows" in p for p in problems)

    def test_two_builds_have_the_same_bytes(self, plans, tmp_path):
        first, second = (mg.build_net(plans["X5-B-west"], tmp_path / name) for name in ("a", "b/deeper"))
        assert first == second
        assert b"generated on" not in first and str(tmp_path).encode() not in first

    def test_any_message_of_netconvert_is_an_error(self, plans, tmp_path):
        files = mg.plain_xml(plans["CxC"])
        files["plan.con.xml"] = files["plan.con.xml"].replace('toLane="1"', 'toLane="7"', 1)
        with pytest.raises(BuildError):
            mg.run_netconvert(files, tmp_path / "net")

    def test_a_changed_signal_is_noticed(self, plans, nets):
        shifted = replace(plans["T1"], programs={"J": replace(plans["T1"].programs["J"], offset=5)})
        assert mg.signal_problems(shifted, nets["T1"])


# --------------------------------------------------------------------------
# Bends
# --------------------------------------------------------------------------
class TestBends:
    @pytest.mark.parametrize("name", mg.PROTOTYPES)
    def test_lengths_and_swept_paths(self, plans, nets, name):
        assert mg.length_report(plans[name], nets[name])["problems"] == []
        assert mg.swept_path_problems(nets[name]) == []

    @pytest.mark.parametrize("name", mg.CORRIDOR_PROTOTYPES)
    def test_roads_and_link_meet_in_one_direction(self, plans, nets, name):
        report = mg.tangent_report(plans[name], nets[name])
        assert report["problems"] == [] and 0 <= report["worst_deg"] <= 1.0
        for link in nets[name].links.values():
            if plans[name].sites[link.junction].is_bend:
                assert link.turn == "s" and link.length > 0.9

    @pytest.mark.parametrize("kind", mg.BEND_RADIUS)
    def test_the_arc_is_dense_symmetric_and_has_the_planned_radius(self, kind):
        site = mg.make_site(kind)
        halves = [np.array(mg.bend_half(site, arm)) for arm in site.arms]
        assert np.allclose(halves[0][-1], halves[1][-1])
        for half in halves:
            angles = [mg.heading(a, b) for a, b in zip(half, half[1:])]
            assert max(mg.angle_between(a, b) for a, b in zip(angles, angles[1:])) <= 1.0 + 1e-6
            chord = np.hypot(*(half[1] - half[0]))
            assert chord == pytest.approx(2 * mg.BEND_RADIUS[kind] * np.sin(np.radians(0.5)))
        # The last pieces are one straight line through the node.
        (a, node), (b, _) = halves[0][-2:], halves[1][-2:]
        assert mg.angle_between(mg.heading(a, node), mg.heading(node, b)) == pytest.approx(0, abs=1e-6)

    def test_diverter_halves_keep_their_distance(self, plans, nets):
        for name in ("diverter-alpha-full", "diverter-beta-full"):
            assert mg.diverter_gap(plans[name], nets[name]) >= mg.DIVERTER_GAP_M
        assert mg.diverter_gap(plans["AxA"], nets["AxA"]) is None

    def test_a_kinked_bend_fails(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mg, "BEND_HALF_CHORD", 0.5)
        monkeypatch.setattr(mg, "BEND_END_OFFSET", 0.0)
        plan = mg.prototype_plan("diverter-alpha-full")
        net = mg.BuiltNet(mg.build_net(plan, tmp_path / "net"))
        assert mg.tangent_report(plan, net)["problems"]

    def test_a_wrong_radius_fails_s11(self, plans, nets, monkeypatch):
        monkeypatch.setitem(mg.BEND_RADIUS, "C-corner", 34.0)
        assert mg.length_report(plans["C-corner-full"], nets["C-corner-full"])["problems"]

    def test_a_vehicle_outside_of_the_junction_fails_s29(self, nets):
        net = nets["AxA"]
        turn = next(k for k in net.links.values() if k.turn == "l")
        junction = net.junctions["J"]
        small = replace(junction, shape=junction.shape * 0.5)
        try:
            net.junctions["J"] = small
            assert mg.swept_path_excess(net, turn) > 0.5
        finally:
            net.junctions["J"] = junction


# --------------------------------------------------------------------------
# Conflicts
# --------------------------------------------------------------------------
class TestConflicts:
    @pytest.mark.parametrize("name", mg.PROTOTYPES)
    def test_geometry_signals_and_sumo_agree(self, plans, nets, name):
        pairs = pairs_of(plans[name], nets[name])
        assert mg.conflict_problems(pairs) == []
        assert mg.opposing_left_problems(pairs) == []
        for p in pairs:
            if p.a.id[:2] == p.b.id[:2]:
                assert p.conflict == mg.DIVERGING and not p.foes
            if p.conflict in (mg.MERGING, mg.CROSSING):
                assert p.foes and not p.green_together
        for p in mg.side_by_side_foes(pairs):
            assert p.distance == pytest.approx(mg.LANE_WIDTH, abs=0.05)

    def test_opposing_lefts(self, plans, nets):
        smallest = {name: min(p.distance for p in pairs_of(plans[name], nets[name]) if p.opposing_lefts)
                    for name in SINGLES if plans[name].sites["J"].kind in mg.FOUR_LEG}
        assert smallest.pop("CxL") == pytest.approx(2.93, abs=0.02)
        assert min(smallest.values()) >= mg.OPPOSING_LEFT_CLEARANCE

    def test_cxl_never_serves_opposing_lefts_together(self, plans, nets):
        assert plans["CxL"].programs["J"].template == "X4-split"
        assert plans["CxL"].programs["J"].greens == (20, 20, 13, 13)
        assert not any(p.green_together for p in pairs_of(plans["CxL"], nets["CxL"]) if p.opposing_lefts)

    def test_close_opposing_lefts_are_caught(self, tmp_path):
        through = [{(a, t) for a in axis for t in "rs"} for axis in ((1, 3), (0, 2))]
        lefts = [{(a, "l") for a in axis} for axis in ((1, 3), (0, 2))]
        plan = with_program("CxL", (through[0], lefts[0], through[1], lefts[1]), (22, 11, 22, 11), 3)
        pairs = pairs_of(plan, mg.BuiltNet(mg.build_net(plan, tmp_path / "net")))
        assert Counter(p.conflict for p in pairs)[mg.OPPOSING] == 2
        assert len(mg.opposing_left_problems(pairs)) == 2

    def test_a_crossing_without_foe_or_with_common_green_is_caught(self, plans, nets):
        crossing = next(p for p in pairs_of(plans["AxA"], nets["AxA"]) if p.conflict == mg.CROSSING)
        assert "no foes" in mg.conflict_problems([crossing._replace(foes=False)])[0]
        assert "green together" in mg.conflict_problems([crossing._replace(green_together=True)])[0]

    def test_unexpected_foes_are_caught(self, plans, nets):
        pairs = pairs_of(plans["AxA"], nets["AxA"])
        parallel = next(p for p in pairs if p.conflict == mg.PARALLEL and p.a.id.to_edge != p.b.id.to_edge)
        assert mg.conflict_problems([parallel._replace(foes=True)])
        beside = mg.side_by_side_foes(pairs)[0]
        assert mg.conflict_problems([beside]) == []
        assert mg.conflict_problems([beside._replace(green_together=True)])

    @pytest.mark.parametrize("distance, tolerated", [(2.21, False), (2.99, False), (3.0, True), (3.2, True), (3.5, True), (3.51, False)])
    def test_side_by_side_needs_the_distance_of_one_lane(self, plans, nets, distance, tolerated):
        beside = mg.side_by_side_foes(pairs_of(plans["AxA"], nets["AxA"]))[0]._replace(distance=distance)
        assert (mg.side_by_side_foes([beside]) == [beside]) is tolerated
        assert (mg.conflict_problems([beside]) == []) is tolerated

    def test_side_by_side_needs_neighbouring_lanes(self, plans, nets):
        beside = mg.side_by_side_foes(pairs_of(plans["AxA"], nets["AxA"]))[0]
        for lane in (beside.a.id.to_lane, beside.a.id.to_lane + 2):
            other = beside._replace(b=replace(beside.b, id=beside.b.id._replace(to_lane=lane)))
            assert mg.side_by_side_foes([other]) == [] and mg.conflict_problems([other])


# --------------------------------------------------------------------------
# Signals and clearance
# --------------------------------------------------------------------------
class TestSignals:
    def test_templates_fill_the_cycle(self):
        assert set(mg.GREENS_7S) == set(mg.GREENS_6S)
        for greens, intergreen in ((mg.GREENS_6S, 6), (mg.GREENS_7S, 7)):
            for name, seconds in greens.items():
                assert sum(seconds) + intergreen * len(seconds) == mg.CYCLE, name
                assert min(seconds) >= 10
        assert mg.GREENS_7S["X1"] == (20, 11, 20, 11) and mg.GREENS_7S["X2"] == (23, 10, 19, 10)
        assert mg.GREENS_7S["T1"] == mg.LOCKED_GREENS_7S["T1"] == (26, 13, 30)
        assert mg.GREENS_7S["X3"] == mg.LOCKED_GREENS_7S["AxL"] == (30, 12, 10, 10)
        assert {kind for kind, seconds in mg.LOCKED_ALL_RED.items() if seconds == 4} == {"AxL", "T1"}
        for kind, greens in mg.LOCKED_GREENS_7S.items():
            program = mg.make_program(mg.make_site(kind), LOCKED[kind])
            assert (program.greens, program.intergreen, program.cycle) == (greens, 7, 90)

    @pytest.mark.parametrize("kind", (*mg.FOUR_LEG, *mg.T_TYPES))
    def test_programs(self, kind):
        site = mg.make_site(kind)
        for all_red in (3, 4):
            for split in ((False, True) if kind in mg.FOUR_LEG else (False,)):
                program = mg.make_program(site, all_red, split)
                assert mg.program_problems(site, program) == []
                assert program.intergreen == 3 + all_red
                if split:
                    links = site.links()
                    assert all(links[i].arm == links[j].arm for i, j in program.green_pairs())

    @pytest.mark.parametrize("kind, seconds", [("T1", 47), ("T2", 51), ("T2-BY-west", 58), ("T2-BY-east", 58), ("T3", 61)])
    def test_the_straight_main_road_stays_green(self, kind, seconds):
        site = mg.make_site(kind)
        arm = next(a for a, role in site.roles().items() if role == "main_left")
        index = next(i for i, k in enumerate(site.links()) if (k.arm, k.turn) == (arm, "s"))
        phases = mg.make_program(site).phases
        assert sum(d for d, state in phases if state[index] == "G") == seconds
        assert [state[index] for _, state in phases[:4]] == ["G"] * 4

    @pytest.mark.parametrize("kind, greens", [("T2", (31, 14, 27)), ("T2-BY-west", (34, 18, 20)), ("T2-BY-east", (22, 30, 20))])
    def test_the_ends_of_the_bypass_have_their_own_greens(self, kind, greens):
        program = mg.make_program(mg.make_site(kind), LOCKED[kind])
        assert (program.template, program.greens, program.intergreen, program.cycle) == (kind, greens, 6, 90)
        assert mg.GREENS_7S[kind] == tuple(g - 1 for g in greens)

    def test_more_green_leads_out_of_the_bypass_than_into_it(self, plans):
        """Lane-seconds of green per cycle, without the intergreen that a movement keeps between two stages."""
        def green(site, choose):
            program, links = plans["BY-corridor-full"].programs[site], plans["BY-corridor-full"].link_ids(site)
            stages = program.phases[::3]  # Green, yellow, all-red.
            lanes = {}
            for i, k in enumerate(links):
                if choose(k):  # A lane counts once, however many links it has.
                    on = {n for n, (_, state) in enumerate(stages) if state[i] == "G"}
                    lanes.setdefault((k.from_edge, k.from_lane), set()).update(on)
            return sum(program.greens[n] for on in lanes.values() for n in on)

        for site, other in (("W", "E"), ("E", "W")):
            leaving = green(site, lambda k: k.from_edge.startswith("BY_"))
            entering = green(other, lambda k: k.to_edge.startswith("BY_"))
            assert leaving > entering, site

    def test_arterials_get_the_main_phase(self):
        for rotation in (0, 1):
            site = mg.make_site("AxC", rotate=rotation)
            first = mg.make_program(site).phases[0][1]
            assert {site.arms[k.arm] for k, s in zip(site.links(), first) if s == "G"} == {"A"}


class TestClearance:
    @pytest.mark.parametrize("name", SINGLES)
    def test_the_chosen_templates_are_safe(self, nets, name):
        transitions = mg.check_discrete_clearance(nets[name], "J")
        assert transitions and mg.clearance_problems(transitions) == []

    @pytest.mark.parametrize("name", ["AxL", "T1"])
    def test_six_seconds_are_too_short_for_the_widest_crossings(self, name, tmp_path):
        net = mg.BuiltNet(mg.build_net(mg.prototype_plan(name, 3), tmp_path / "net"))
        found = mg.check_discrete_clearance(net, "J")
        assert mg.clearance_problems(found)
        assert max(t.needed for t in found if t.available == 6) == 7

    @pytest.mark.parametrize("name, greens", [("CxL", (21, 21, 14, 14)), ("T2", (32, 15, 28)), ("X5-B-west", (18, 12, 20, 20))])
    def test_two_seconds_of_all_red_are_caught(self, name, greens, tmp_path):
        plan = mg.prototype_plan(name)
        plan = replace(plan, programs={"J": mg.make_program(plan.sites["J"], 2, greens=greens)})
        assert plan.programs["J"].cycle == mg.CYCLE
        problems = mg.clearance_problems(mg.check_discrete_clearance(mg.BuiltNet(mg.build_net(plan, tmp_path / "net")), "J"))
        assert problems and all("has 5 s" in p for p in problems)

    def test_the_change_from_the_last_to_the_first_phase_is_checked(self, nets, plans):
        site, found = plans["T2"].sites["J"], mg.check_discrete_clearance(nets["T2"], "J")
        stem = plans["T2"].edge_into["J", next(a for a, r in site.roles().items() if r == "stem")]
        assert any(t.clearing.id.from_edge == stem and t.available == 6 for t in found)

    def test_steps_by_hand(self):
        # From rest with 1.5 m/s2: 1.5, 4.5, 9, 15, 22.5, 31.5 m. The rear is 5 m behind.
        assert mg.clearing_steps(26.5, 0.0, 20.0)[0] == 6
        assert mg.clearing_steps(26.6, 0.0, 20.0)[0] == 7
        assert mg.braking_distance(4.5) == 0
        assert mg.braking_distance(10.0) == pytest.approx(5.5 + 1.0)

    def test_more_distance_or_less_speed_never_needs_less_time(self):
        steps = [mg.clearing_steps(d, 11.18, 9.0)[0] for d in (5, 10, 20, 30, 40)]
        assert steps == sorted(steps)
        assert mg.clearing_steps(25, 13.89, 5.0)[0] >= mg.clearing_steps(25, 13.89, 10.0)[0]


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
@pytest.fixture()
def root(tmp_path):
    folder = tmp_path / "runs_multimap"
    folder.mkdir()
    return folder


class TestGuards:
    def test_seeds_of_the_stage_are_in_their_blocks(self):
        for seeds in pj.SEEDS.values():
            assert pj.guard_seeds(seeds, "prototypes") == seeds
        everything = [s for seeds in pj.SEEDS.values() for s in seeds]
        assert len(set(everything)) == len(everything)
        assert min(everything) >= 101100  # Those below were used for development.
        assert pj.guard_seeds(pj.NYC_SEEDS, "nyc_gate_ref") == pj.NYC_SEEDS

    def test_the_saturated_hour_has_five_seeds_for_the_bypass_and_no_seed_of_an_earlier_run(self):
        assert pj.saturated_seeds("BY-corridor-full") == (101166, 101167, 101168, 101169, 101170)
        for name in mg.PROTOTYPES:
            assert min(pj.saturated_seeds(name)) > 101165
            assert name == "BY-corridor-full" or pj.saturated_seeds(name) == (101171,)

    @pytest.mark.parametrize("seed", [101200, 100000, 40000, 50000, 60000, -1, 101000.0])
    def test_other_seeds_are_refused(self, root, seed):
        job = {"kind": "signal", "prototype": "T2", "all_red": 3, "net": "unused", "seed": seed}
        with pytest.raises(SeedGuardError):
            pj.run_job(job, root / "run", root)
        with pytest.raises(SeedGuardError):
            pj.Runner(root / "stage", 1, root).run({"signal/x": job})
        assert not (root / "stage").exists()

    def test_nyc_runs_need_the_nyc_block(self, root):
        with pytest.raises(SeedGuardError):
            pj.run_nyc_job({"kind": "nyc", "arm": "A0t", "seed": 101000, "audited": True}, root / "run", root)

    def test_output_stays_inside(self, root, tmp_path):
        with pytest.raises(mp.MultimapContainmentError):
            pj.run_stage(tmp_path / "elsewhere", 1, root)
        (root / "link").symlink_to(tmp_path)
        with pytest.raises(mp.MultimapContainmentError):
            pj.run_stage(root / "link" / "stage", 1, root)
        with pytest.raises(mp.MultimapContainmentError):
            pj.build("T2", 3, tmp_path / "nets", root)
        assert not (tmp_path / "elsewhere").exists() and not (tmp_path / "nets").exists()

    def test_the_command_line_refuses_bad_arguments(self, tmp_path, capsys):
        assert pj.main(["--output-dir", str(tmp_path / "x")]) == 2
        assert pj.main(["--output-dir", str(MULTIMAP_ROOT / "never_made"), "--workers", "99"]) == 2
        assert not (MULTIMAP_ROOT / "never_made").exists()

    def test_the_worker_of_the_command_line_has_the_root_of_the_study(self, root, tmp_path):
        job = {"kind": "signal", "prototype": "T2", "all_red": 3, "net": "unused", "seed": 101000}
        with pytest.raises(mp.MultimapContainmentError):
            pj.main(["--worker", json.dumps(job), str(root / "run")])
        with pytest.raises(SystemExit):  # There is no argument for another root.
            pj.main(["--worker", json.dumps(job), str(root / "run"), str(root)])
        assert not (root / "run").exists()

        command = pj.Runner(MULTIMAP_ROOT / "never_made", 1).command(job, MULTIMAP_ROOT / "never_made" / "x")
        assert command[2:4] == [str(Path(pj.__file__).resolve()), "--worker"] and len(command) == 6
        assert "--worker" not in pj.Runner(root / "stage", 1, root).command(job, root / "stage" / "x")

    def test_results_are_never_overwritten(self, root):
        (root / "stage").mkdir()
        with pytest.raises(FileExistsError):
            pj.run_stage(root / "stage", 1, root)


FAN = "T3-downstream"  # The smallest junction with a fan-out, and the next junctions around it.
FAN_SITE = mg.downstream_site("T3")[1]


class TestSimulations:
    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("sim") / "runs_multimap"
        root.mkdir()
        nets = {offset: pj.build("T3", 3, root / "nets", root, offset) for offset in (0, pj.SIGNAL_OFFSET)}
        fan, free = pj.build(FAN, LOCKED, root / "nets", root), pj.build(mg.FREE_BYPASS, LOCKED, root / "nets", root)
        job, there = {"prototype": "T3", "all_red": 3}, {"prototype": FAN, "all_red": LOCKED, "net": fan[0], "site": FAN_SITE}
        jobs = {"signal/T3": dict(job, kind="signal", net=nets[pj.SIGNAL_OFFSET][0], seed=101000, offset=pj.SIGNAL_OFFSET),
                "signal/wrong": dict(job, kind="signal", net=nets[pj.SIGNAL_OFFSET][0], seed=101000, offset=90 - pj.SIGNAL_OFFSET),
                "clearance/T3": dict(there, kind="clearance", seed=101010),
                "blockage/blocked": dict(there, kind="blockage", seed=101060, blocked=True),
                "blockage/control": dict(there, kind="blockage", seed=101060, blocked=False),
                "bend/free": {"kind": "bend", "prototype": mg.FREE_BYPASS, "all_red": LOCKED, "net": free[0], "seed": 101030},
                "discharge/T3": dict(job, kind="discharge", net=nets[0][0], seed=101040)}
        assert nets[0][2] and nets[pj.SIGNAL_OFFSET][2] and fan[2]
        return fan[1], pj.Runner(root / "stage", 4, root).run(jobs)

    def test_live_signals_follow_the_plan_and_the_sign_of_the_offset(self, runs):
        assert runs[1]["signal/T3"]["problems"] == []
        assert runs[1]["signal/T3"]["first_green_onsets"] == {"J": [17, 107]}
        assert runs[1]["signal/wrong"]["problems"]

    def test_the_sweep_is_complete_and_the_solver_is_a_bound(self, runs):
        net, results = runs
        result = results["clearance/T3"]
        verdict = pj.clearance_verdict(net, FAN_SITE, result)
        assert verdict["pass"], verdict["problems"]
        assert verdict["coverage"]["covered"] == verdict["coverage"]["required"] > 0
        assert result["outcomes"]["cleared"] > 1000 and "not_inserted_clearing" not in result["outcomes"]

    def test_vehicles_really_use_every_branch_of_a_fan_out(self, runs):
        net, results = runs
        expected = {str(k.id) for k in net.links_at(FAN_SITE)}
        for role in ("clearing", "entering"):
            assert set(results["clearance/T3"]["links"][role]) == expected
            assert all(set(n) == set(pj.DRIVERS) for n in results["clearance/T3"]["links"][role].values())

    def test_a_link_that_was_planned_but_not_used_fails(self, runs):
        """The vehicles of one branch of the fan-out took the other branch, as on the isolated T-junction."""
        net, results = runs
        plan = mg.prototype_plan(FAN, LOCKED)
        fan = [k for k in plan.link_ids(FAN_SITE) if k.from_edge.startswith("L") and plan.turns()[k] == "l"]
        used, unused = map(str, fan)
        result = copy.deepcopy(results["clearance/T3"])
        for role in result["links"]:
            for who, n in result["links"][role].pop(unused).items():
                result["links"][role][used][who] += n
        assert any("nobody was clearing on " + unused in p for p in pj.clearance_verdict(net, FAN_SITE, result)["problems"])
        result = copy.deepcopy(results["clearance/T3"])
        result["transitions"] = [t for t in result["transitions"] if unused not in (t["clearing"], t["entering"])]
        assert any(unused in p and "never tested" in p for p in pj.clearance_verdict(net, FAN_SITE, result)["problems"])

    def test_bad_sweeps_fail(self, runs):
        net, results = runs

        def problems(change):
            result = copy.deepcopy(results["clearance/T3"])
            change(result)
            verdict = pj.clearance_verdict(net, FAN_SITE, result)
            assert verdict["pass"] is (not verdict["problems"])
            return " ".join(verdict["problems"])

        def nothing(r):
            r.update(cycles=0, outcomes={}, transitions=[], links={"clearing": {}, "entering": {}})

        assert problems(lambda r: None) == ""
        assert "nothing was measured" in problems(nothing) and "never tested" in problems(nothing)
        for name in ("cleared_after_green", "not_inserted_clearing", "not_inserted_entering", "unfinished"):
            assert name.replace("_", " ") in problems(lambda r: r["outcomes"].update({name: 1}))
        assert "clearing vehicles, but" in problems(lambda r: r["outcomes"].update(cleared=r["outcomes"]["cleared"] - 1))
        assert "conflict_zone_overlaps" in problems(lambda r: r["safety"].update(conflict_zone_overlaps=1))
        # Every measurement counts, not only the slowest one of all links. Slow drivers have the intergreen as their limit.
        solved = {(str(t.clearing.id), str(t.entering.id)): t for t in mg.check_discrete_clearance(net, FAN_SITE)}
        for i, m in enumerate(results["clearance/T3"]["transitions"]):
            t = solved[m["clearing"], m["entering"]]
            limit = t.available if m["driver"].startswith("factor 0.8") else t.needed
            assert "the solver says" in problems(lambda r: r["transitions"][i].update(steps=limit + 1))
            assert problems(lambda r: r["transitions"][i].update(steps=limit)) == ""
        assert "never tested" in problems(lambda r: r["transitions"][0].update(met=0))

    def test_every_receiving_lane_has_traffic_and_is_really_closed(self, runs):
        plan, results = mg.prototype_plan(FAN, LOCKED), runs[1]
        recovery = pj.recovery_of([results["blockage/blocked"]], [results["blockage/control"]])
        assert set(recovery) == {"{}_{}".format(*k[2:]) for k in plan.link_ids(FAN_SITE)}
        for r in recovery.values():
            assert r["blocker_still_s"] == [pj.BLOCK_S]
            assert r["obstruction_lane"]["control"] > 0 and r["recovery_lane"]["control"] > 0
            # A lane with two vehicles in this time can take both behind the obstacle.
            assert r["obstruction_lane"]["blocked"] <= r["obstruction_lane"]["control"]
        assert sum(r["obstruction_lane"]["blocked"] for r in recovery.values()) < 0.5 * sum(
            r["obstruction_lane"]["control"] for r in recovery.values())

    def test_the_bypass_without_signals_flows_freely(self, runs):
        result = runs[1]["bend/free"]
        assert pj.bend_problems({"x": result}) == []
        assert 3 < result["lateral_acceleration"]["median"] < 5
        assert result["congestion"]["share_below_half_speed"] < 0.01

    def test_every_lane_and_turn_discharges(self, runs):
        seconds = runs[1]["discharge/T3"]["seconds_vehicle_5_to_12"]
        assert len(seconds) == 7 and all(10 < s < 25 for s in seconds.values())

    def test_the_options_of_the_study_were_used(self, runs):
        assert all(r["safety"]["collisions"] == 0 for r in runs[1].values())  # Read from SUMO's collision output.


class ScriptedSumo:
    """In the place of libsumo: vehicles are where the script says."""

    def __init__(self, script):
        self.script, self.now = script, 0
        self.constants = SimpleNamespace(VAR_LANE_ID=1, VAR_LANEPOSITION=2, VAR_SPEED=3)
        self.simulation = SimpleNamespace(
            getOption=lambda name: mp.AUDITED_EFFECTIVE_OPTIONS[name], getTime=lambda: self.now, getDepartedIDList=lambda: (),
            getStartingTeleportIDList=lambda: (), getEndingTeleportIDList=lambda: ())
        self.vehicle = SimpleNamespace(getLeader=lambda name: None, getAllSubscriptionResults=lambda: {
            name: dict(zip((1, 2, 3), state)) for name, state in self.script[self.now - 1].items()})
        self.trafficlight = SimpleNamespace(getRedYellowGreenState=lambda name: "G" * 99)

    def start(self, command):
        pass

    def getVersion(self):
        return 0, "SUMO " + pj.SUMO_VERSION

    def simulationStep(self):
        self.now += 1


class TestLaneChangeInsideAJunction:
    def test_the_occupied_link_follows_the_vehicle(self, plans, nets, tmp_path, monkeypatch):
        """Two parallel links and one that crosses both. A vehicle changes from the near link to the far one."""
        name = "AxA"
        net = nets[name]
        straight = [k for k in net.links_at("J") if k.turn == "s" and k.id.from_edge == "A_H_JWtoJ"]
        near, far = sorted(straight, key=lambda k: k.id.from_lane)
        path = tmp_path / "net.xml"
        path.write_bytes(mg.build_net(plans[name], tmp_path / "work"))
        crossing = next(k for k in net.links_at("J") if k.turn == "s" and k.id.from_edge == "A_V_JStoJ")
        a0, a1 = pj.Simulation._zone(near, crossing)
        c0, c1 = pj.Simulation._zone(crossing, near)
        d0, d1 = pj.Simulation._zone(crossing, far)
        # The other vehicle has left the zone of one of the links, and is still in that of the other.
        link, other, at = (near, far, (d1 + c1) / 2 + mg.VEHICLE_LENGTH) if c1 > d1 else (far, near, (c1 + d1) / 2 + mg.VEHICLE_LENGTH)
        assert abs(c1 - d1) > 1 and (a0 + a1) / 2 < link.length
        here, approach = (a0 + a1) / 2, "{}_{}".format(*link.id[:2])
        inner = {k.id: k.inner[0].id for k in (link, other, crossing)}
        assert all(len(k.inner) == 1 for k in (link, other, crossing))
        start = {"a": (approach, net.lanes[approach].length - 1, 5.0),
                 "b": ("{}_{}".format(*crossing.id[:2]), net.lane(*crossing.id[:2]).length - 1, 5.0)}
        script = [start, {"a": (inner[link.id], here, 5.0), "b": (inner[crossing.id], at, 5.0)},
                  {"a": (inner[other.id], here, 0.0), "b": (inner[crossing.id], at, 0.0)},
                  {"a": (inner[other.id], here, 0.0), "b": (inner[crossing.id], at, 0.0)},
                  {"a": (inner[link.id], here, 0.0), "b": (inner[crossing.id], at, 0.0)}]
        monkeypatch.setitem(sys.modules, "libsumo", ScriptedSumo(script))
        sim = pj.Simulation(str(path), tmp_path, 101000)
        for _ in range(2):
            sim.step()
        assert sim.on_link["a"].id == link.id
        assert [o["time"] for o in sim.overlaps] == [2]
        for _ in range(2):
            sim.step()
        assert sim.on_link["a"].id == sim.last_link["a"].id == other.id and sim.front("a")[0].id == other.id
        assert [o["time"] for o in sim.overlaps] == [2]  # Not in conflict on the link where it is now.
        sim.step()
        assert [o["time"] for o in sim.overlaps] == [2, 5]
        assert [k.id for v, k, _ in sim.crossings if v == "a"] == [link.id]  # The stop line was crossed once, there.


class TestLaneChangeBehindAJunction:
    """The front is on the road behind the junction, the rear still inside, and the vehicle changes lanes there."""

    @staticmethod
    def simulate(plan, link, other_lane, tmp_path, monkeypatch):
        """"a" drives on ``link`` and changes to ``other_lane``. There is a queue on its old lane, at 6 m."""
        path = tmp_path / "net.xml"
        path.write_bytes(mg.build_net(plan, tmp_path / "work"))
        net = mg.BuiltNet(path.read_bytes())
        approach, old = "{}_{}".format(*link[:2]), "{}_{}".format(*link[2:])
        new = "{}_{}".format(link.to_edge, other_lane)
        still = {"queue": (old, 6.0 + mg.VEHICLE_LENGTH, 0.0), "ahead": (new, 40.0 + mg.VEHICLE_LENGTH, 0.0)}
        script = [{"a": (approach, net.lanes[approach].length - 1, 5.0), **still},
                  {"a": (net.links[link].inner[0].id, 4.0, 5.0), **still}, {"a": (old, 1.0, 1.0), **still},
                  {"a": (new, 2.0, 1.0), **still}, {"a": (new, 3.0, 1.0), **still}, {"a": (new, 9.0, 6.0), **still}]
        monkeypatch.setitem(sys.modules, "libsumo", ScriptedSumo(script))
        sim = pj.Simulation(str(path), tmp_path, 101000)
        for _ in script[:3]:
            sim.step()
        assert sim.on_link["a"].id == link and sim.passages["a"]["history"][-1]["storage_m"] == 6.0
        return sim, new

    @pytest.mark.parametrize("first, second", [(0, 1), (1, 0)])
    def test_the_vehicle_is_on_the_link_into_its_new_lane(self, first, second, plans, tmp_path, monkeypatch):
        plan = plans["T3"]
        fans = sorted(k for k in plan.link_ids("J") if k.from_edge.startswith("L") and plan.turns()[k] == "l")
        assert [k.to_lane for k in fans] == [0, 1] and fans[0][:3] == fans[1][:3]
        sim, new = self.simulate(plan, fans[first], second, tmp_path, monkeypatch)
        for seconds in (4, 5):
            sim.step()
            assert sim.on_link["a"].id == sim.last_link["a"].id == fans[second]
            assert sim.front("a") == (sim.net.links[fans[second]], sim.net.links[fans[second]].length + seconds - 2)
            sample = sim.passages["a"]["history"][-1]
            assert (sample["time"], sample["lane"], sample["link"], sample["storage_m"]) == (seconds, new, str(fans[second]), 40.0)
        # What was counted before does not change, and nothing is counted twice.
        assert [k.id for _, k, _ in sim.crossings] == [fans[first]]
        assert [(k.id, lane) for _, k, lane, _ in sim.receiving_entries] == [(fans[first], "{}_{}".format(*fans[first][2:]))]
        sim.step()
        assert "a" not in sim.on_link

    def test_without_a_link_into_the_new_lane_only_the_storage_follows(self, plans, tmp_path, monkeypatch):
        plan = plans["T2-BY-east"]
        left = [k for k in plan.link_ids("J") if k.from_edge.startswith("BY_") and plan.turns()[k] == "l"]
        assert [k.to_lane for k in left] == [1]  # The bypass turns left into lane 1 alone.
        sim, new = self.simulate(plan, left[0], 0, tmp_path, monkeypatch)
        sim.step()
        assert sim.on_link["a"].id == left[0]  # Its rear is still where it drove.
        assert sim.passages["a"]["history"][-1]["lane"] == new and sim.passages["a"]["history"][-1]["storage_m"] == 40.0

    @pytest.mark.parametrize("name", mg.PROTOTYPES)
    def test_one_link_at_most_leads_from_a_road_into_a_lane(self, plans, name):
        links = list(plans[name].turns())
        assert len({(k.from_edge, k.to_edge, k.to_lane) for k in links}) == len(links)


class TestReceivingEntries:
    def test_a_lane_change_inside_the_junction_counts_for_the_lane_that_was_reached(self, plans, nets, tmp_path, monkeypatch):
        net = nets["AxA"]
        near, far = sorted((k for k in net.links_at("J") if k.turn == "s" and k.id.from_edge == "A_H_JWtoJ"), key=lambda k: k.id.from_lane)
        path = tmp_path / "net.xml"
        path.write_bytes(mg.build_net(plans["AxA"], tmp_path / "work"))
        approach, receiving = "{}_{}".format(*near.id[:2]), "{}_{}".format(*far.id[2:])
        script = [{"a": (approach, net.lanes[approach].length - 1, 5.0)}, {"a": (near.inner[0].id, 4.0, 5.0)},
                  {"a": (far.inner[0].id, 9.0, 5.0)},
                  # "b" is put on the road behind the junction, like the obstacle of P11. It never came through the junction.
                  {"a": (receiving, 2.0, 8.0), "b": (receiving, 30.0, 0.0)}, {"a": (receiving, 10.0, 8.0), "b": (receiving, 31.0, 1.0)}]
        monkeypatch.setitem(sys.modules, "libsumo", ScriptedSumo(script))
        sim = pj.Simulation(str(path), tmp_path, 101000)
        for _ in script[:3]:
            sim.step()
        assert sim.receiving_entries == []
        sim.step()
        # The rear of "a" is still inside. The storage goes to the other vehicle, not to "a" itself.
        assert sim.passages["a"]["history"][-1]["storage_m"] == 30 - mg.VEHICLE_LENGTH
        assert [s["storage_m"] for s in sim.passages["a"]["history"][:2]] == [round(net.lanes[receiving].length, 3)] * 2
        assert [s["time"] for s in sim.passages["a"]["history"]] == [2, 3, 4] and sim.passages["a"]["entered"] == 2
        sim.step()
        assert [(v, k.id) for v, k, _ in sim.crossings] == [("a", near.id)]
        assert [(v, k.id, lane, t) for v, k, lane, t in sim.receiving_entries] == [("a", far.id, receiving, 3.75)]

    @staticmethod
    def observed(plan, site):
        """A simulation that is over: one vehicle crossed the stop line for lane 0 and came out on lane 1, 3 s later."""
        near, far = next((a, b) for a in plan.link_ids(site) for b in plan.link_ids(site)
                         if a[:3] == b[:3] and (a.to_lane, b.to_lane) == (0, 1))
        near, far = (SimpleNamespace(id=k, junction=site) for k in (near, far))
        at = pj.WARM_UP_CYCLES * mg.CYCLE + 5.0
        return far.id, SimpleNamespace(
            now=0, run_until=lambda *_: None, crossings=[("a", near, at)],
            receiving_entries=[("a", far, "{}_{}".format(*far.id[2:]), at + 3)])

    def test_p10_and_p11_use_it(self):
        plan = mg.prototype_plan(FAN, LOCKED)
        far, sim = self.observed(plan, FAN_SITE)
        assert pj.fan_out_job(sim, plan, {"prototype": FAN})["counts"] == {str(far): 1}
        # P11 tests the lanes one after the other. Move the vehicle into the six cycles of the lane that it reached.
        block = sorted({k[2:] for k in plan.link_ids(FAN_SITE)}).index(far[2:]) * pj.BLOCK_PERIOD_CYCLES * mg.CYCLE
        name, link, lane, t = sim.receiving_entries[0]
        sim.receiving_entries = [(name, link, lane, t + block)]
        entries = pj.blockage_job(sim, plan, {"site": FAN_SITE, "blocked": False})["entries"]
        assert entries[lane] == {"road": [8.0], "lane": [8.0]}
        assert not any(e["lane"] for k, e in entries.items() if k != lane)


class TestOverlapClasses:
    """The boundary of "confirmed spillback". The first event has the numbers of BY-corridor-full, seed 101102, 2922 s."""
    SPEED = (8.68, 7.14, 3.71, 1.19, 0.0, 0.92, 0.53, 0.37, 0.37, 0.55, 0.61)
    STORAGE = (6.15, -2.31, -0.86, -0.45, -0.03, 0.39, 0.65, 1.05, 1.63, 2.17, 2.65)
    BEFORE = 6  # Seconds from the entry at 2912 s to the last one before the green at 2918 s.

    def event(self, speed=SPEED, storage=STORAGE, gap=0.8, on_path=True, entered=2918, onset=2918, signal="r"):
        def sample(i):
            return {"time": 2912 + i, "speed": speed[i], "storage_m": storage[i], "leader": "c", "leader_gap_m": gap,
                    "leader_on_path": on_path}

        clearing = {"vehicle": "a", "entered": 2912, "green_onset": 2850, "link": "x", "signal": signal,
                    "history": [sample(i) for i in range(len(speed))]}
        entering = {"vehicle": "b", "entered": entered, "green_onset": onset, "link": "y", "signal": "G", "history": []}
        return {"time": 2922, "vehicles": ["b", "a"], "passages": [entering, clearing]}  # The order means nothing.

    @staticmethod
    def p8(event, collisions=0):
        """The class, and the problems of P8 if the simulation has this overlap."""
        found, reason = pj.classify_overlap(event, collisions)
        safety = dict(dict.fromkeys(pj.SAFETY_COUNTS, 0), collisions=collisions, conflict_zone_overlaps=1, **{found + "_overlaps": 1})
        assert reason
        return found, pj.safety_problems("P8", {"x": {"safety": safety}})

    def test_a_queue_that_holds_the_vehicle_until_the_green_is_spillback(self):
        assert self.p8(self.event()) == ("confirmed_spillback", [])

    def test_a_slow_vehicle_with_room_behind_the_junction_fails(self):
        assert self.p8(self.event(storage=[50.0] * 11)) == ("free_downstream", ["x: 1 free_downstream_overlaps"])
        # Exactly the room of one vehicle is room.
        assert self.p8(self.event(storage=[7.5] * 11))[0] == "free_downstream"
        assert self.p8(self.event(storage=[7.49] * 11))[0] == "confirmed_spillback"

    def test_a_lane_that_is_full_only_at_the_overlap_fails(self):
        assert self.p8(self.event(storage=[50.0] * 10 + [2.0])) == ("unclassified", ["x: 1 unclassified_overlaps"])

    @pytest.mark.parametrize("second", range(10))
    def test_one_second_with_room_is_enough_to_fail(self, second):
        storage = list(self.STORAGE)
        storage[second] = 7.5
        assert self.p8(self.event(storage=storage))[0] == "unclassified"

    def test_a_lane_that_has_room_again_at_the_overlap_fails(self):
        assert self.p8(self.event(storage=self.STORAGE[:-1] + (7.5,)))[0] == "unclassified"

    @pytest.mark.parametrize("collisions", [1, 3])
    def test_a_collision_is_never_exempted(self, collisions):
        found, problems = self.p8(self.event(), collisions)
        assert found == "unclassified"
        assert problems == ["x: {} collisions".format(collisions), "x: 1 unclassified_overlaps"]

    def test_a_fast_vehicle_that_is_still_inside_is_a_clearance_failure(self):
        assert self.p8(self.event(speed=[4.0] * 11))[0] == "free_downstream"
        assert self.p8(self.event(speed=[4.0] * self.BEFORE + [0.0] * 5))[0] == "free_downstream"  # Slow after the green only.

    @pytest.mark.parametrize("change", [
        {"on_path": False}, {"gap": 7.6},  # The leader is on another way, or too far ahead to be the cause.
        {"speed": SPEED[:5] + (3.0,) + SPEED[6:]},  # Not held in the last second before the green.
        {"speed": (4.0,) * 5 + (1.2,) + SPEED[6:]},  # Slow for one second only, and never standing.
        {"onset": None}, {"onset": 2912}, {"entered": 2915}, {"entered": None}, {"entered": 2912}, {"signal": "G"}, {"signal": None}])
    def test_missing_or_ambiguous_evidence_fails(self, change):
        found, problems = self.p8(self.event(**change))
        assert found == "unclassified" and problems

    def test_a_gap_in_the_history_fails(self):
        for missing in (0, 4, 10):
            event = self.event()
            del event["passages"][1]["history"][missing]
            assert self.p8(event)[0] == "unclassified"

    def test_every_overlap_needs_a_class_and_its_evidence(self):
        safety = dict(dict.fromkeys(pj.SAFETY_COUNTS, 0), conflict_zone_overlaps=2, confirmed_spillback_overlaps=2, overlaps=[{}, {}])
        assert pj.overlap_problems({"x": {"safety": safety}}) == []
        for change in ({"confirmed_spillback_overlaps": 1}, {"unclassified_overlaps": 1}, {"overlaps": [{}]}):
            assert pj.overlap_problems({"x": {"safety": dict(safety, **change)}})

    def test_the_summary_shows_every_overlap(self):
        def classified(event):
            event["class"], event["reason"] = pj.classify_overlap(event, 0)
            return event

        events = [classified(self.event()), classified(self.event(storage=[50.0] * 11)), classified(self.event(on_path=False)),
                  classified(self.event(entered=None))]
        safety = {"conflict_zone_overlaps": 4, "confirmed_spillback_overlaps": 1, "free_downstream_overlaps": 1,
                  "unclassified_overlaps": 2, "overlaps": events}
        text = "\n".join(pj._overlap_table({"net": safety}))
        assert "4 in all, 1 confirmed spillback, 1 free downstream, 2 unclassified" in text
        assert text.count("| net | 2922 | a, b |") == 4
        assert "before the green at 2918 s: storage -2.3 to 6.2 m, speed 0.0 to 8.7 m/s" in text


class TestDecisions:
    def test_the_nyc_comparison_removes_only_the_two_options(self, monkeypatch, root):
        seen = {}
        monkeypatch.setattr(mr, "execute_multimap_run", lambda spec, run_dir, output_root: seen.setdefault(
            len(seen), (spec, mp.unified_sumo_options(run_dir))))
        original = mp.unified_sumo_options
        for audited in (True, False):
            pj.run_nyc_job({"kind": "nyc", "arm": "FR-len", "seed": 100000, "audited": audited}, root / "run", root)
        (spec, audited), (_, plain) = seen[0], seen[1]
        assert mp.unified_sumo_options is original
        assert (spec.purpose, spec.pattern, spec.arm) == ("nyc_gate_ref", 2, "FR-len")
        assert [x for x in audited if x not in plain] == ["--collision.check-junctions", "true",
                                                          "--emergencydecel.warning-threshold", "0.01"]

    def test_nyc_verdict(self):
        same = {"collision_count": 0, "trajectory_hash": "a" * 64, "event_hash": "b" * 64, "manifest_sha256": "0" * 64}
        options = {True: pj.NYC_AUDITED, False: pj.NYC_PLAIN}
        results = {(a, s, f): dict(same, effective_options=options[f]) for a in pj.NYC_ARMS for s in pj.NYC_SEEDS for f in (True, False)}
        assert pj.nyc_verdict(results)["pass"]
        results["A0t", 100000, False]["effective_options"] = pj.NYC_AUDITED  # The options were never removed.
        assert "SUMO ran with" in pj.nyc_verdict(results)["problems"][0]
        results["A0t", 100000, False]["effective_options"] = pj.NYC_PLAIN
        results["A0t", 100001, False]["event_hash"] = "c" * 64
        assert "differ" in pj.nyc_verdict(results)["problems"][0]
        results["A0t", 100001, True]["collision_count"] = 1
        assert "not established" in pj.nyc_verdict(results)["problems"][0]

    def test_discharge_rates(self):
        runs = [{"seconds_vehicle_5_to_12": {"x": s, "y": y}} for s, y in ((10, 10), (18, None))]
        assert pj.discharge_rates(runs) == {"x": 0.5, "y": None}

    @pytest.mark.parametrize("change, message", [
        ({"collision_count": 1}, "not established"), ({"trajectory_hash": None}, "not a SHA-256"),
        ({"event_hash": ""}, "not a SHA-256"), ({"manifest_sha256": "x" * 64}, "not a SHA-256"),
        ({"trajectory_hash": "a" * 63}, "not a SHA-256")])
    @pytest.mark.parametrize("which", [(True,), (False,), (True, False)])
    def test_nyc_runs_need_no_collision_and_real_hashes_on_both_sides(self, change, message, which):
        same = {"collision_count": 0, "trajectory_hash": "a" * 64, "event_hash": "b" * 64, "manifest_sha256": "0" * 64}
        results = {(a, s, f): dict(same, effective_options=pj.NYC_AUDITED if f else pj.NYC_PLAIN)
                   for a in pj.NYC_ARMS for s in pj.NYC_SEEDS for f in (True, False)}
        for audited in which:
            results["FR-len", 100002, audited].update(change)
        verdict = pj.nyc_verdict(results)
        assert not verdict["pass"] and message in verdict["problems"][0]

    @staticmethod
    def blockage(lane=(280, 285), road=(280, 285, 290, 295)):
        """A blocked and a control run of one lane, released at 121 s. Its second full cycle is 270 to 360 s."""
        control = {"entries": {"e_0": {"lane": [70.0, *lane], "road": [70.0, *road]}}}
        return dict(copy.deepcopy(control), blocked_from_to={"e_0": [61, 121]}, blocker_still_s={"e_0": 60}), control

    PLAN = SimpleNamespace(link_ids=lambda site: [mg.LinkId("d", 0, "e", 0)])

    def test_recovery_uses_the_second_full_cycle_after_the_release(self):
        blocked, control = self.blockage()
        blocked["entries"]["e_0"]["road"] = [70.0, 200.0, 269.9, 270.0, 280, 285, 360.0]
        r = pj.recovery_of([blocked], [control])["e_0"]
        assert r["recovery_road"] == {"blocked": 3, "control": 4} and r["ratio"] == 0.75
        assert "3 vehicles after the obstruction" in pj.recovery_problems(self.PLAN, "J", {"e_0": r})[0]

    def test_a_closed_lane_without_traffic_proves_nothing(self):
        assert pj.recovery_problems(self.PLAN, "J", pj.recovery_of(*[[r] for r in self.blockage()])) == []
        blocked, control = self.blockage(lane=())  # The road recovers, but by its other lanes alone.
        found = pj.recovery_of([blocked], [control])
        assert found["e_0"]["ratio"] == 1.0
        assert any("no traffic in the recovery window" in p for p in pj.recovery_problems(self.PLAN, "J", found))
        blocked, control = self.blockage()
        control["entries"]["e_0"]["lane"].remove(70.0)
        found = pj.recovery_of([blocked], [control])
        assert any("no traffic in the obstruction window" in p for p in pj.recovery_problems(self.PLAN, "J", found))

    def test_an_obstruction_that_moves_or_a_lane_that_is_left_out_fails(self):
        blocked, control = self.blockage()
        blocked["blocker_still_s"]["e_0"] = 59
        assert any("stood for" in p for p in pj.recovery_problems(self.PLAN, "J", pj.recovery_of([blocked], [control])))
        assert pj.recovery_problems(self.PLAN, "J", {}) == ["e_0 was not tested"]

    @staticmethod
    def discharge_results(plans):
        runs = {n: [{"seconds_vehicle_5_to_12": dict.fromkeys(pj.discharge_limits(p), 14.0)} for _ in pj.SEEDS["discharge"]]
                for n, p in plans.items()}
        flows = {n: [{"seconds": 1800, "counts": {str(k): 100 for k in plans[n].turns()}}] for n in SINGLES}
        return runs, flows

    def proofs(self, plans, runs, flows):
        found = {p: pj.proof([]) for p in pj.PROOFS}
        return {**found, "P9": pj.discharge_proof(plans, runs, flows, flows)}

    def test_the_stage_fails_if_p9_did_not_measure_every_movement(self, plans):
        runs, flows = self.discharge_results(plans)
        assert pj.all_pass(self.proofs(plans, runs, flows))
        movement = next(iter(pj.discharge_limits(plans["T3"])))

        everywhere = copy.deepcopy(runs)
        for r in everywhere["T3"]:
            del r["seconds_vehicle_5_to_12"][movement]
        once = copy.deepcopy(runs)
        del once["T3"][3]["seconds_vehicle_5_to_12"][movement]
        for incomplete in (everywhere, once):
            proofs = self.proofs(plans, incomplete, flows)
            assert not pj.all_pass(proofs) and "T3: {} was not measured".format(movement) in proofs["P9"]["problems"]
        for incomplete in ({n: r for n, r in runs.items() if n != "T3"}, {**runs, "T3": runs["T3"][:-1]}):
            assert not pj.all_pass(self.proofs(plans, incomplete, flows))
        proofs = self.proofs(plans, runs, flows)
        del proofs["P4"]
        assert not pj.all_pass(proofs)

    def test_discharge_limits_depend_on_the_class_of_the_road(self, plans):
        assert pj.LIMITS["P9_straight_veh_s"] == {"A": .45, "C": .45, "XB": .45, "XN": .45, "BY": .45, "L": .38}
        limits = pj.discharge_limits(plans["AxL"])
        assert limits["L_V_JNtoJ_0:s"] == 0.38 and limits["A_H_JWtoJ_0:s"] == 0.45 and limits["L_V_JNtoJ_0:l"] == 0.35
        assert set(pj.discharge_limits(plans["diverter-alpha-full"]).values()) == {0.38}
        assert set(pj.discharge_limits(plans["C-corner-full"]).values()) == {0.45}
        slow = [{"seconds_vehicle_5_to_12": {m: 7 / (limit - 0.001) for m, limit in limits.items()}}]
        assert len(pj.discharge_problems(plans["AxL"], slow, 1)) == len(limits)

    def test_receiving_lanes_need_a_share_and_enough_vehicles(self):
        assert pj.receiving_problems({"x": {"0": 0.9, "1": 0.1}}, {"x": 100}) == []
        assert "gets 9.0%" in pj.receiving_problems({"x": {"0": 0.91, "1": 0.09}}, {"x": 100})[0]
        assert "99 vehicles" in pj.receiving_problems({"x": {"0": 0.5, "1": 0.5}}, {"x": 99})[0]

    def test_too_little_free_flow_fails_p7(self):
        assert pj.bend_problems({"x": {"lateral_acceleration": {"free_traversals": 200}}}) == []
        assert pj.bend_problems({"x": {"lateral_acceleration": {"free_traversals": 199}}})

    def test_movements_without_traffic_fail_p8(self, plans):
        plan = plans["T3"]
        flow = {str(k): 20 for k in plan.turns()}
        assert pj.saturated_problems(plan, {"flow_veh_h": flow}) == []
        single = next(k for k in plan.turns() if sum(j[:3] == k[:3] for j in plan.turns()) == 1)
        assert len(pj.saturated_problems(plan, {"flow_veh_h": {**flow, str(single): 19}})) == 1

    def test_safety_criteria(self):
        clean = {"safety": dict.fromkeys(pj.SAFETY_COUNTS, 0)}
        assert set(pj.SAFETY_CRITERIA) == {"P3", "P6", "P7", "P8", "P9", "P10", "P11"}
        for name, criteria in pj.SAFETY_CRITERIA.items():
            assert {"collisions", "unexplained_teleports", "warnings"} <= set(criteria)
            # Only P8 tells the overlaps apart. The others allow none.
            assert ("conflict_zone_overlaps" in criteria) is (name != "P8")
            assert pj.safety_problems(name, {"x": clean}) == []
            for what in pj.SAFETY_COUNTS:
                bad = {"x": {"safety": dict(clean["safety"], **{what: 2})}}
                assert pj.safety_problems(name, bad) == (["x: 2 " + what] if what in criteria else [])
                totals = pj.safety_totals(name, bad)
                assert {**totals["must_be_zero"], **totals["reported_only"]}[what] == 2  # Never left out of the report.

    def test_p8_allows_confirmed_spillback_only(self):
        assert set(pj.SAFETY_CRITERIA["P8"]) == {
            "collisions", "free_downstream_overlaps", "unclassified_overlaps", "unexplained_teleports", "hard_braking", "warnings"}
        assert {"conflict_zone_overlaps", "confirmed_spillback_overlaps"} <= set(pj.SAFETY_COUNTS)

    def test_a_proof_with_a_problem_fails(self):
        assert pj.proof([])["pass"] and not pj.proof(["x"])["pass"]
        json.dumps(pj.proof(["x"], limits=pj.LIMITS))
