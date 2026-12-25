"""Proof that live-ETA version lane-group-3 equals lane-group-2 on one net.

Version 3 differs only where several lanes of an edge lead into the same lane. The
artifact lists every static value and a set of discharge rates under both versions, as
exact float hex. ``tools/compare_maps.py`` needs it to compare old runs on the Original
net with new runs on the Fixed net.

    python -m tools.eta_golden --net configurations/maps/simple_nyc.net.xml --output golden.json
"""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

OLD_VERSION, NEW_VERSION = "lane-group-2", "lane-group-3"
SCHEMA_VERSION = 2
REPO = Path(__file__).resolve().parent.parent
ORIGINAL_NET = REPO / "configurations/maps/simple_nyc.net.xml"
ORIGINAL_NET_SHA256 = "f5fd8aee7623a169db83bb3746b9f67dafc39cfd754e6498c03bd16f40d946f4"  # Frozen.
LIVE_ETA = REPO / "core/live_eta.py"
TABLES = ("capacity", "mu0", "effective_lanes", "discharge_rate")
# Rows on the Original net: movements, lane groups, lane groups, groups x states x 2 limits.
EXPECTED_ROWS = {"capacity": 203, "mu0": 148, "effective_lanes": 148, "discharge_rate": 2072}
# (discharged vehicles, queued seconds): empty, blocked, normal, and rates above any limit.
DISCHARGE_STATES = ((0.0, 0.0), (0.0, 60.0), (0.0, 120.0), (1.0, 7.0), (31.0, 97.0), (48.0, 120.0), (90.0, 3.0))


class GoldenError(ValueError):
    """The artifact does not prove that both versions agree."""


# --------------------------------------------------------------------------
# lane-group-2, kept here unchanged as the reference. Do not update it.
# --------------------------------------------------------------------------
def old_capacity(network, source: str, target: str) -> float:
    per_lane: Dict[str, float] = {}
    for link in network._links.get((source, target), ()):
        per_lane[link.lane] = network.config.mu0(link.direction, bool(link.tls_id))
    return sum(per_lane.values())


def old_group_mu0(network, group) -> float:
    def lane_mu0(lane):
        rates = [network.config.mu0(link.direction, bool(link.tls_id))
                 for movement in group.movements for link in network._links[movement] if link.lane == lane]
        return sum(rates) / len(rates)
    return sum(lane_mu0(lane) for lane in group.lanes)


def old_discharge_rate(network, group, discharged: float, queued: float, saturation_flow: Optional[float]) -> float:
    mu0 = old_group_mu0(network, group)
    rate = (discharged + 1.0) / (queued + 1.0 / mu0)
    if saturation_flow is not None:
        rate = min(rate, max(saturation_flow * len(group.lanes), mu0))
    return rate


# --------------------------------------------------------------------------
# Artifact
# --------------------------------------------------------------------------
def compare_versions(network) -> Dict[str, Dict[str, list]]:
    """table -> name -> [lane-group-2, lane-group-3], as float hex."""
    from dataclasses import replace
    from core.live_eta import LiveETAEstimator
    tables: Dict[str, Dict[str, list]] = defaultdict(dict)

    def add(table, name, old, new):
        tables[table][name] = [float(old).hex(), float(new).hex()]

    for source, target in sorted(network.serving_lanes):
        add("capacity", "{}->{}".format(source, target),
            old_capacity(network, source, target), network.capacity(source, target))
    for group_id, group in sorted(network.groups.items()):
        add("mu0", group_id, old_group_mu0(network, group), group.mu0)
        add("effective_lanes", group_id, len(group.lanes), group.effective_lanes)
    for limit in (network.config.saturation_flow, None):
        estimator = LiveETAEstimator(network=network, config=replace(network.config, saturation_flow=limit))
        for group_id, group in sorted(network.groups.items()):
            for discharged, queued in DISCHARGE_STATES:
                state = estimator._groups[group_id]
                state.discharged, state.queued_seconds = discharged, queued
                add("discharge_rate", "{} N={} E={} limit={}".format(group_id, discharged, queued, limit),
                    old_discharge_rate(network, group, discharged, queued, limit), estimator.discharge_rate(group_id))
    return dict(tables)


def _digest(payload: Mapping[str, Any]) -> str:
    content = {k: v for k, v in payload.items() if k != "payload_sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def build_golden(net_path) -> Dict[str, Any]:
    """Compare both versions on a net. The result may be unequal; see ``validate_golden``."""
    from dataclasses import asdict
    import sumolib
    from core.live_eta import LaneNetwork
    from core.provenance import sha256_file
    from core.run_config import ETA_ESTIMATOR_VERSION
    if ETA_ESTIMATOR_VERSION != NEW_VERSION:
        raise GoldenError("The running estimator is {}, not {}".format(ETA_ESTIMATOR_VERSION, NEW_VERSION))
    network = LaneNetwork(net=sumolib.net.readNet(str(net_path), withPrograms=True))
    payload = {
        "schema_version": SCHEMA_VERSION, "orig_net_sha256": sha256_file(net_path),
        "live_eta_sha256": sha256_file(LIVE_ETA),
        "old_version": OLD_VERSION, "new_version": NEW_VERSION, "config": asdict(network.config),
        "tables": compare_versions(network)}
    return dict(payload, payload_sha256=_digest(payload))


@lru_cache(maxsize=1)
def _expected(live_eta_sha256: str) -> Dict[str, Any]:
    """The artifact as the code in this checkout makes it from the frozen Original net."""
    from core.provenance import sha256_file
    if not ORIGINAL_NET.exists() or sha256_file(ORIGINAL_NET) != ORIGINAL_NET_SHA256:
        raise GoldenError("{} is not the frozen Original net".format(ORIGINAL_NET))
    return build_golden(ORIGINAL_NET)


def validate_golden(payload: Mapping[str, Any], orig_net_sha256: str) -> None:
    """Raise ``GoldenError`` unless the artifact proves equality on exactly this net.

    The artifact's own hash only finds damage: anyone can recompute it. So the net, the
    configuration, the estimator code, the row names and the values are all checked against
    this checkout.
    """
    from dataclasses import asdict
    from core.live_eta import LiveETAConfig
    from core.provenance import sha256_file
    if not isinstance(payload, Mapping) or payload.get("schema_version") != SCHEMA_VERSION:
        raise GoldenError("Not a golden-equivalence artifact of schema {}".format(SCHEMA_VERSION))
    if payload.get("payload_sha256") != _digest(payload):
        raise GoldenError("The golden artifact does not match its own hash")
    if (payload.get("old_version"), payload.get("new_version")) != (OLD_VERSION, NEW_VERSION):
        raise GoldenError("The golden artifact compares other versions")
    if payload.get("orig_net_sha256") != orig_net_sha256:
        raise GoldenError("The golden artifact belongs to another net")
    if orig_net_sha256 != ORIGINAL_NET_SHA256:
        raise GoldenError("The golden artifact is not for the frozen Original net")
    if payload.get("config") != asdict(LiveETAConfig()):
        raise GoldenError("The golden artifact does not have the complete default LiveETAConfig")
    code = sha256_file(LIVE_ETA)
    if payload.get("live_eta_sha256") != code:
        raise GoldenError("The golden artifact was made with another core/live_eta.py")
    tables = payload.get("tables")
    if not isinstance(tables, Mapping) or set(tables) != set(TABLES):
        raise GoldenError("The golden artifact needs exactly the tables {}".format(", ".join(TABLES)))
    expected = _expected(code)["tables"]
    for name in TABLES:
        rows = tables[name]
        if (not isinstance(rows, Mapping) or len(rows) != EXPECTED_ROWS[name] or set(rows) != set(expected[name])):
            raise GoldenError("The golden artifact is incomplete: {} needs the {} rows of the Original net".format(
                name, EXPECTED_ROWS[name]))
        different = [key for key, values in rows.items()
                     if not isinstance(values, (list, tuple)) or len(values) != 2 or values[0] != values[1]]
        if different:
            raise GoldenError("{} differs for {} entries, e.g. {}".format(name, len(different), different[0]))
        wrong = [key for key, values in rows.items() if list(values) != expected[name][key]]
        if wrong:
            raise GoldenError("{} has {} values that the estimator does not give, e.g. {}".format(
                name, len(wrong), wrong[0]))


def write_golden(net_path, output) -> Dict[str, Any]:
    """Write the artifact, but only if both versions agree."""
    payload = build_golden(net_path)
    validate_golden(payload, payload["orig_net_sha256"])
    with open(output, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--net", default=str(ORIGINAL_NET), help="must be the frozen Original net")
    parser.add_argument("--output", required=True, type=Path, help="new file")
    args = parser.parse_args(argv)
    try:
        payload = write_golden(args.net, args.output)
    except (GoldenError, FileExistsError) as error:
        raise SystemExit(str(error))
    print("{} equals {} on {}: {}".format(NEW_VERSION, OLD_VERSION, args.net, ", ".join(
        "{} {}".format(len(payload["tables"][name]), name) for name in TABLES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
