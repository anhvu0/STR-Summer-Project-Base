"""Immutable demand manifest and destination strata.

The manifest lists every *requested* trip before SUMO starts. ``duarouter
--ignore-errors`` drops unroutable background trips without a message, so the
manifest compares the trip file with the route file and records each drop.

sumolib is imported lazily; network arguments may be a path or a loaded net.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

CONTROLLED = "controlled"
BACKGROUND = "background"

STRATUM_L_2F = "L_2f"
STRATUM_L_1F = "L_1f"
STRATUM_M = "M"
STRATUM_X = "X"
STRATA = (STRATUM_L_2F, STRATUM_L_1F, STRATUM_M, STRATUM_X)
UNCLASSIFIED = "UNCLASSIFIED"  # Not an eligible destination, or no stratum map given.
MIN_REACHABLE_ORIGINS = 20

DROPPED_BY_DUAROUTER = "dropped_by_duarouter"
MISSING_FROM_ROUTE_FILE = "missing_from_route_file"

MANIFEST_VERSION = 1


# --------------------------------------------------------------------------
# Network helpers (passenger traffic only)
# --------------------------------------------------------------------------
def load_net(net_or_path):
    if hasattr(net_or_path, "getEdges"):
        return net_or_path
    import sumolib
    return sumolib.net.readNet(str(net_or_path), withPrograms=True)


def is_passenger(item) -> bool:
    return item.allows("passenger")


def passenger_edges(net) -> List[Any]:
    """Passenger edges in ID order, so results never depend on file order."""
    return sorted((e for e in net.getEdges() if is_passenger(e)), key=lambda e: e.getID())


def passenger_connections(edge) -> List[Any]:
    """Outgoing lane connections a passenger car can use."""
    return [
        connection
        for target in edge.getOutgoing() if is_passenger(target)
        for connection in edge.getConnections(target)
        if is_passenger(connection.getFromLane()) and is_passenger(connection.getToLane())
    ]


def build_feeder_map(net, use: Optional[Callable[[Any], bool]] = None) -> Dict[str, Set[str]]:
    """edge ID -> IDs of the edges that feed it. ``use`` can exclude connections."""
    feeders: Dict[str, Set[str]] = {edge.getID(): set() for edge in passenger_edges(net)}
    for edge in passenger_edges(net):
        for connection in passenger_connections(edge):
            if use is None or use(connection):
                feeders[connection.getTo().getID()].add(edge.getID())
    return feeders


def edges_reaching(destination: str, feeders: Mapping[str, Set[str]]) -> Set[str]:
    """All edges with a path to ``destination``, including itself."""
    seen = {destination}
    queue = deque([destination])
    while queue:
        for feeder in feeders.get(queue.popleft(), ()):
            if feeder not in seen:
                seen.add(feeder)
                queue.append(feeder)
    return seen


def eligible_origins(net) -> List[str]:
    """Same rule as the generator: has an exit and does not lead into a dead end."""
    return [e.getID() for e in passenger_edges(net)
            if passenger_connections(e) and e.getToNode().getType() != "dead_end"]


def eligible_destinations(net, feeders: Optional[Mapping[str, Set[str]]] = None) -> List[str]:
    """Same rule as the generator: has an entry and does not leave a dead end."""
    feeders = build_feeder_map(net) if feeders is None else feeders
    return [e.getID() for e in passenger_edges(net)
            if feeders[e.getID()] and e.getFromNode().getType() != "dead_end"]


# --------------------------------------------------------------------------
# Strata
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DestinationInfo:
    edge_id: str
    stratum: str
    lanes: int
    feeder_edges: Tuple[str, ...]
    reachable_origins: int  # Eligible origins other than the destination itself.


def classify_destinations(net_or_path, min_origins: int = MIN_REACHABLE_ORIGINS) -> Dict[str, DestinationInfo]:
    """Assign each eligible destination to one stratum.

    X is tested first (fewer than ``min_origins`` other origins can reach it),
    then M (two or more lanes), then L_2f / L_1f by number of feeder edges.
    """
    net = load_net(net_or_path)
    feeders = build_feeder_map(net)
    origins = set(eligible_origins(net))
    result = {}
    for edge_id in eligible_destinations(net, feeders):
        reachable = len((edges_reaching(edge_id, feeders) & origins) - {edge_id})
        lanes = sum(1 for lane in net.getEdge(edge_id).getLanes() if is_passenger(lane))
        if reachable < min_origins:
            stratum = STRATUM_X
        elif lanes >= 2:
            stratum = STRATUM_M
        elif len(feeders[edge_id]) >= 2:
            stratum = STRATUM_L_2F
        else:
            stratum = STRATUM_L_1F
        result[edge_id] = DestinationInfo(
            edge_id, stratum, lanes, tuple(sorted(feeders[edge_id])), reachable)
    return result


def build_stratum_map(net_or_path, min_origins: int = MIN_REACHABLE_ORIGINS) -> Dict[str, str]:
    """destination edge ID -> stratum, ready to pass to the generator."""
    return {k: v.stratum for k, v in classify_destinations(net_or_path, min_origins).items()}


def stratum_counts(stratum_map: Mapping[str, Any]) -> Dict[str, int]:
    counts = Counter(getattr(value, "stratum", value) for value in stratum_map.values())
    return {stratum: counts.get(stratum, 0) for stratum in STRATA}


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TripRecord:
    vehicle_id: str
    vehicle_class: str
    origin_edge: str
    destination_edge: str
    scheduled_depart: float
    stratum: str = UNCLASSIFIED
    scenario_seed: Optional[int] = None
    routed: bool = True
    drop_reason: Optional[str] = None

    def __post_init__(self):
        if self.vehicle_class not in (CONTROLLED, BACKGROUND):
            raise ValueError("Unknown vehicle_class {!r}".format(self.vehicle_class))
        if self.routed == bool(self.drop_reason):
            raise ValueError("Trip {!r}: exactly the unrouted trips need a drop_reason".format(self.vehicle_id))
        object.__setattr__(self, "vehicle_id", str(self.vehicle_id))
        object.__setattr__(self, "scheduled_depart", float(self.scheduled_depart))


@dataclass(frozen=True)
class DemandManifest:
    trips: Tuple[TripRecord, ...]
    scenario_seed: Optional[int] = None
    net_sha256: Optional[str] = None

    def __post_init__(self):
        trips = tuple(sorted(self.trips, key=lambda t: (t.scheduled_depart, t.vehicle_class, t.vehicle_id)))
        repeated = [vid for vid, n in Counter(t.vehicle_id for t in trips).items() if n > 1]
        if repeated:
            raise ValueError("Duplicate vehicle IDs in manifest: {}".format(sorted(repeated)[:5]))
        object.__setattr__(self, "trips", trips)

    def __len__(self):
        return len(self.trips)

    def of_class(self, vehicle_class: str) -> Tuple[TripRecord, ...]:
        return tuple(t for t in self.trips if t.vehicle_class == vehicle_class)

    @property
    def controlled(self) -> Tuple[TripRecord, ...]:
        return self.of_class(CONTROLLED)

    @property
    def background(self) -> Tuple[TripRecord, ...]:
        return self.of_class(BACKGROUND)

    @property
    def dropped(self) -> Tuple[TripRecord, ...]:
        return tuple(t for t in self.trips if not t.routed)

    @property
    def scenario_stratum(self) -> Optional[str]:
        """Stratum of the scenario if all controlled trips share one, else None."""
        strata = {t.stratum for t in self.controlled}
        return strata.pop() if len(strata) == 1 else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "scenario_seed": self.scenario_seed,
            "net_sha256": self.net_sha256,
            "trips": [asdict(trip) for trip in self.trips],
        }

    def manifest_hash(self) -> str:
        """Hash of the content only. Paths and timestamps are not part of it."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def save(self, path) -> str:
        """Write the manifest once. An existing file is never overwritten."""
        digest = self.manifest_hash()
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(dict(self.to_dict(), manifest_sha256=digest), handle, indent=1)
        return digest

    @classmethod
    def load(cls, path) -> "DemandManifest":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("version") != MANIFEST_VERSION:
            raise ValueError("Unsupported manifest version {!r}".format(payload.get("version")))
        manifest = cls(
            trips=tuple(TripRecord(**trip) for trip in payload["trips"]),
            scenario_seed=payload["scenario_seed"],
            net_sha256=payload["net_sha256"],
        )
        if manifest.manifest_hash() != payload.get("manifest_sha256"):
            raise ValueError("Manifest {} does not match its stored hash".format(path))
        return manifest


def read_requested_trips(trip_file) -> List[Dict[str, Any]]:
    """Trips written by randomTrips.py, before routing."""
    return [
        {"id": node.get("id"), "origin": node.get("from"), "destination": node.get("to"),
         "depart": float(node.get("depart"))}
        for node in ET.parse(trip_file).getroot().iter("trip")
    ]


def read_routed_ids(route_file) -> Set[str]:
    return {node.get("id") for node in ET.parse(route_file).getroot().iter("vehicle")}


def build_demand_manifest(
    trip_file,
    route_file,
    controlled_trips: Sequence[Tuple[str, str, str, float]],
    scenario_seed: Optional[int] = None,
    stratum_map: Optional[Mapping[str, str]] = None,
    net_sha256: Optional[str] = None,
) -> DemandManifest:
    """Compare requested trips with the final route file.

    ``controlled_trips`` holds ``(vehicle_id, origin, destination, depart)``.

    The generator numbers controlled vehicles from the last *routed* background
    ID, so a dropped background trip can share its ID with a controlled vehicle.
    Such a trip never enters SUMO; it is stored as ``dropped-background:<id>`` to
    keep manifest IDs unique without renaming any simulated vehicle.
    """
    strata = stratum_map or {}
    in_route_file = read_routed_ids(route_file)
    controlled_ids = {str(trip[0]) for trip in controlled_trips}
    records = []
    for vehicle_id, origin, destination, depart in controlled_trips:
        routed = str(vehicle_id) in in_route_file
        records.append(TripRecord(
            str(vehicle_id), CONTROLLED, origin, destination, depart,
            strata.get(destination, UNCLASSIFIED), scenario_seed, routed,
            None if routed else MISSING_FROM_ROUTE_FILE))
    for trip in read_requested_trips(trip_file):
        reused = trip["id"] in controlled_ids
        routed = trip["id"] in in_route_file and not reused
        records.append(TripRecord(
            "dropped-background:" + trip["id"] if reused else trip["id"],
            BACKGROUND, trip["origin"], trip["destination"], trip["depart"],
            strata.get(trip["destination"], UNCLASSIFIED), scenario_seed, routed,
            None if routed else DROPPED_BY_DUAROUTER))
    unexplained = in_route_file - {r.vehicle_id for r in records}
    if unexplained:
        raise ValueError("Route file has vehicles that were never requested: {}".format(
            sorted(unexplained)[:5]))
    return DemandManifest(tuple(records), scenario_seed, net_sha256)
