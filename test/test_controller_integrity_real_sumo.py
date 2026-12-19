"""Integrity checks against real SUMO runs on the two-route network (docs/fix_design_2026-12.md F4, A2).

With full initial routes every vehicle arrives even if the controller does nothing, so completion
alone cannot tell a working controller from a dead one. These runs must fail the integrity check.
"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scratch_two_route"))

traci = pytest.importorskip("traci")
from sumolib import checkBinary  # noqa: E402

from core.vehicle_outcomes import COMPLETED_STATES, IntegrityError, check_controller_integrity  # noqa: E402


@pytest.fixture(scope="module")
def two_route(tmp_path_factory):
    # Not train_two_route: importing it replaces traci with libsumo for the whole process.
    from two_route_common import AV_IDS, DEPARTS, NET, ROUTE0

    out = tmp_path_factory.mktemp("two_route")
    rou = str(out / "r.rou.xml")
    controlled = {str(v) for v in AV_IDS}
    with open(rou, "w") as fh:  # full initial route for every vehicle, as train_two_route now writes
        fh.write("<routes>\n")
        for vid, dep in sorted(DEPARTS, key=lambda x: x[1]):
            fh.write(f'  <vehicle id="{vid}" depart="{dep:.1f}"><route edges="{ROUTE0}"/></vehicle>\n')
        fh.write("</routes>\n")
    departs = {str(v): float(t) for v, t in DEPARTS}
    return NET, rou, controlled, departs, out


def _run(two_route, scheduler_factory, extra=()):
    from core.STR_SUMO import StrSumo
    from core.Util import ConnectionInfo, Vehicle

    net, rou, controlled, departs, _out = two_route
    vehicles = {v: Vehicle(v, "E2", departs[v], 10_000.0) for v in sorted(controlled)}
    connection_info = ConnectionInfo(net)
    sim = StrSumo(scheduler_factory(connection_info), connection_info, vehicles)
    traci.start([checkBinary("sumo"), "-n", net, "-r", rou, "--no-step-log", "--no-warnings", *extra])
    try:
        return sim.run(verbose=False, return_stats=True, print_runtime_summary=False)[3]
    finally:
        traci.close()


class DoNothing:
    def make_decisions(self, vehicles, connection_info):
        return {}


def test_do_nothing_controller_completes_but_fails_integrity(two_route):
    stats = _run(two_route, lambda ci: DoNothing())
    assert stats["completion_rate"] == 1.0  # full initial routes: completion says nothing
    assert stats["decision_requests"] > 0
    for arm in ("dijkstra_distance", "mappo"):
        with pytest.raises(IntegrityError):
            check_controller_integrity(stats, arm)


def test_working_dijkstra_passes_integrity(two_route):
    from controller.DijkstraController import DijkstraPolicy

    stats = _run(two_route, lambda ci: DijkstraPolicy(ci))
    assert stats["completion_rate"] == 1.0
    assert stats["decisions_returned"] > 0
    check_controller_integrity(stats, "dijkstra_distance")


class StopOne(DoNothing):
    """Stops one controlled vehicle so SUMO teleports it; the run must still account for it."""

    def __init__(self):
        self.stopped = None

    def make_decisions(self, vehicles, connection_info):
        if self.stopped is None and vehicles:
            self.stopped = sorted(v.vehicle_id for v in vehicles)[0]
            traci.vehicle.setSpeed(self.stopped, 0.0)
        return {}


def test_teleported_vehicle_is_accounted_for(two_route):
    stopper = StopOne()
    stats = _run(two_route, lambda ci: stopper, extra=("--time-to-teleport", "5"))
    assert stats["vehicles_teleported"] >= 1
    assert stats["outcome_vanished"] == 0
    states = stats["final_state_by_vehicle"]
    assert len(states) == len(two_route[2])
    assert states[stopper.stopped] in set(COMPLETED_STATES) | {"ended_elsewhere", "capped"}
