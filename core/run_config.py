"""Frozen run configuration shared by training and evaluation.

The configuration is split in two because the two halves have different rules:

* ``ModelInterfaceConfig`` describes what the network was trained to read. Any
  difference between a checkpoint and the running code silently corrupts the
  observations, so a mismatch is an error.
* ``EvalProtocolConfig`` describes how a policy is simulated and scored. It may
  legitimately differ from training (``H=6000``, another map), so differences are
  allowed but always reported.

This module has no SUMO, TraCI or torch dependency.
"""

import hashlib
import json
from dataclasses import dataclass, field, fields, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

RUN_CONFIG_KEY = "run_config"
OBSERVATION_SCHEMA_VERSIONS = ("v1", "v2")
TELEPORT_POLICIES = ("cap",)  # Option A: teleport-assisted trips are charged to H.
GENERATOR_MODES = ("G1", "G2")
ROUTE_EXECUTORS = ("junction", "matched")
BACKENDS = ("libsumo", "traci")
# Version of core.live_eta. Raise it whenever the same traffic would give another ETA.
# lane-group-3 caps lanes that merge into one receiving lane. On a net without such merges
# (the Original NYC net) it equals lane-group-2 bit for bit; tools/eta_golden.py proves that.
# The version is part of interface_hash. Live-ETA checkpoints of another version are refused,
# and so is any checkpoint with metadata if the caller passes a run_config of another version.
# The feature serving_lane_count_norm still counts sending lanes.
ETA_ESTIMATOR_VERSION = "lane-group-3"


class CheckpointCompatibilityError(ValueError):
    """The checkpoint cannot be read correctly by the current model interface."""


class _FrozenDict(dict):
    """A dict that rejects mutation but still copies, pickles and serializes."""

    def _blocked(self, *args, **kwargs):
        raise TypeError("edge_embeddings is immutable")

    __setitem__ = __delitem__ = __ior__ = _blocked
    clear = pop = popitem = setdefault = update = _blocked

    def __reduce__(self):
        return (type(self), (dict(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _from_dict(cls, payload: Mapping[str, Any]):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(payload) - known)
    _require(not unknown, "Unknown {} fields: {}".format(cls.__name__, unknown))
    return cls(**payload)


def deterministic_edge_embedding(edge_id: str, dim: int = 8, scale: float = 0.1) -> Tuple[float, ...]:
    """Embedding that depends only on the edge ID, never on file order.

    Used for edges that a checkpoint has never seen (for example on a repaired
    map). Values are roughly normal with standard deviation ``scale``.
    """
    from statistics import NormalDist

    values = []
    for index in range(int(dim)):
        digest = hashlib.sha256("{}\x1f{}".format(edge_id, index).encode("utf-8")).digest()
        uniform = (int.from_bytes(digest[:6], "big") + 0.5) / float(1 << 48)
        values.append(NormalDist(0.0, float(scale)).inv_cdf(uniform))
    return tuple(values)


@dataclass(frozen=True)
class ModelInterfaceConfig:
    """What the network reads. Must match the checkpoint."""

    observation_schema_version: str = "v1"
    max_simulation_steps: int = 4000  # Normalizes time features; not the horizon H.
    route_k: int = 4
    edge_embedding_dim: int = 8
    loop_window: int = 12
    edge_embeddings: Mapping[str, Tuple[float, ...]] = field(default_factory=dict, hash=False)
    # What the candidates and their features come from.
    generator_mode: str = "G1"
    live_eta: bool = False
    # Who carries out a route: "junction" is the historical stack, where junction
    # heuristics act between route decisions. "matched" only installs full routes.
    route_executor: str = "junction"
    first_meaningful_branch: bool = False  # F2, see core.route_authority. Needs "matched".
    f3_cadence: bool = False  # F3. Needs "matched" and live_eta.
    # Live ETA: expected red-light wait on top of the measured queue. Uncertified, see
    # the calibration gate in eval_suite.py.
    include_signal_delay: bool = False
    eta_estimator_version: str = ETA_ESTIMATOR_VERSION
    # With live_eta: whether the fastest live route is always among the G2 candidates.
    # False keeps the candidate set of a run without live_eta.
    pin_live_shortest: bool = True
    # Historical defects, for replaying old results only: lane occupancy between 0 and 1%
    # read as a share, first instead of nearest serving lane, revisits never detected.
    legacy_replay: bool = False

    def __post_init__(self):
        _require(
            self.observation_schema_version in OBSERVATION_SCHEMA_VERSIONS,
            "observation_schema_version must be one of {}".format(OBSERVATION_SCHEMA_VERSIONS),
        )
        for name in ("max_simulation_steps", "route_k", "edge_embedding_dim", "loop_window"):
            _require(int(getattr(self, name)) > 0, "{} must be positive".format(name))
            object.__setattr__(self, name, int(getattr(self, name)))
        _require(self.generator_mode in GENERATOR_MODES,
                 "generator_mode must be one of {}".format(GENERATOR_MODES))
        _require(self.route_executor in ROUTE_EXECUTORS,
                 "route_executor must be one of {}".format(ROUTE_EXECUTORS))
        for name in ("live_eta", "first_meaningful_branch", "f3_cadence", "include_signal_delay",
                     "pin_live_shortest", "legacy_replay"):
            object.__setattr__(self, name, bool(getattr(self, name)))
        _require(self.route_executor == "matched" or not (self.first_meaningful_branch or self.f3_cadence),
                 "first_meaningful_branch and f3_cadence need route_executor='matched'")
        _require(self.live_eta or not self.f3_cadence, "f3_cadence needs live_eta for its switching gain")
        _require(self.route_executor == "junction" or not self.legacy_replay,
                 "legacy_replay is only for the junction executor")
        table = {}
        for edge_id, vector in (self.edge_embeddings or {}).items():
            vector = tuple(float(value) for value in vector)
            _require(
                len(vector) == self.edge_embedding_dim,
                "Embedding for edge {!r} has {} values, expected {}".format(
                    edge_id, len(vector), self.edge_embedding_dim),
            )
            table[str(edge_id)] = vector
        object.__setattr__(self, "edge_embeddings", _FrozenDict(table))

    def to_dict(self) -> Dict[str, Any]:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["edge_embeddings"] = {k: list(v) for k, v in self.edge_embeddings.items()}
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelInterfaceConfig":
        payload = dict(payload)
        # Checkpoints from before this field existed were trained with the signal delay.
        payload.setdefault("include_signal_delay", bool(payload.get("live_eta", False)))
        return _from_dict(cls, payload)

    def interface_hash(self) -> str:
        return _sha256_json(self.to_dict())

    def with_edges(self, edge_ids: Iterable[str]) -> "ModelInterfaceConfig":
        """Keep the persisted table and add embeddings for edges it lacks."""
        table = dict(self.edge_embeddings)
        for edge_id in edge_ids:
            if edge_id not in table:
                table[edge_id] = deterministic_edge_embedding(edge_id, self.edge_embedding_dim)
        return replace(self, edge_embeddings=table)


@dataclass(frozen=True)
class EvalProtocolConfig:
    """How a policy is simulated and scored. May differ, but is always audited."""

    horizon: int = 4000
    density_refresh_every: int = 1
    detour_throttle: bool = False
    route_reservations: bool = False
    teleport_policy: str = "cap"
    time_to_teleport: int = 300
    backend: str = "libsumo"
    net_sha256: Optional[str] = None  # Makes a change of map visible in the audit.

    def __post_init__(self):
        _require(int(self.horizon) > 0, "horizon must be positive")
        _require(int(self.density_refresh_every) > 0, "density_refresh_every must be positive")
        _require(self.teleport_policy in TELEPORT_POLICIES,
                 "teleport_policy must be one of {}".format(TELEPORT_POLICIES))
        _require(self.backend in BACKENDS, "backend must be one of {}".format(BACKENDS))
        for name in ("horizon", "density_refresh_every", "time_to_teleport"):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ("detour_throttle", "route_reservations"):
            object.__setattr__(self, name, bool(getattr(self, name)))

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvalProtocolConfig":
        return _from_dict(cls, payload)

    def protocol_hash(self) -> str:
        return _sha256_json(self.to_dict())

    def sumo_args(self) -> Tuple[str, ...]:
        return ("--time-to-teleport", str(self.time_to_teleport))


@dataclass(frozen=True)
class CompatibilityReport:
    """Result of a successful check. Log it next to every evaluation."""

    checkpoint_interface_hash: str
    runtime_interface_hash: str
    checkpoint_protocol_hash: str
    runtime_protocol_hash: str
    protocol_overrides: Mapping[str, Tuple[Any, Any]]  # field -> (checkpoint, runtime)
    added_edges: Tuple[str, ...] = ()
    missing_edges: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["protocol_overrides"] = {k: list(v) for k, v in self.protocol_overrides.items()}
        payload["added_edges"] = list(self.added_edges)
        payload["missing_edges"] = list(self.missing_edges)
        return payload


@dataclass(frozen=True)
class RunConfig:
    interface: ModelInterfaceConfig = field(default_factory=ModelInterfaceConfig)
    protocol: EvalProtocolConfig = field(default_factory=EvalProtocolConfig)

    def interface_hash(self) -> str:
        return self.interface.interface_hash()

    def protocol_hash(self) -> str:
        return self.protocol.protocol_hash()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interface": self.interface.to_dict(),
            "protocol": self.protocol.to_dict(),
            "interface_hash": self.interface_hash(),
            "protocol_hash": self.protocol_hash(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunConfig":
        """Rebuild a config, rejecting content that no longer matches its hashes."""
        config = cls(
            interface=ModelInterfaceConfig.from_dict(payload["interface"]),
            protocol=EvalProtocolConfig.from_dict(payload["protocol"]),
        )
        for part in ("interface", "protocol"):
            stored = payload.get(part + "_hash")
            # Hash what was stored: fields added since then were not part of it.
            _require(
                stored is None or stored in (_sha256_json(payload[part]), getattr(config, part + "_hash")()),
                "Stored {}_hash does not match the stored configuration".format(part),
            )
        return config

    def checkpoint_metadata(self) -> Dict[str, Any]:
        """Entry to merge into a checkpoint dictionary."""
        return {RUN_CONFIG_KEY: self.to_dict()}

    def validate_checkpoint_compatibility(
        self,
        checkpoint_meta: Mapping[str, Any],
        allow_protocol_overrides: bool = True,
    ) -> CompatibilityReport:
        """Check that this run can use a checkpoint.

        Raises ``CheckpointCompatibilityError`` on any interface mismatch. For
        embeddings, every edge known to both sides must have the same vector, and
        an edge the checkpoint lacks must use ``deterministic_edge_embedding``.
        Protocol differences are returned in the report, or rejected when
        ``allow_protocol_overrides`` is False.
        """
        payload = checkpoint_meta.get(RUN_CONFIG_KEY, checkpoint_meta)
        if not isinstance(payload, Mapping) or "interface" not in payload or "protocol" not in payload:
            raise CheckpointCompatibilityError(
                "Checkpoint has no run_config metadata, so its interface cannot be verified "
                "(checkpoints saved before core/run_config.py existed look like this).")
        try:
            saved = RunConfig.from_dict(payload)
        except (TypeError, ValueError) as exc:
            raise CheckpointCompatibilityError("Invalid checkpoint run_config: {}".format(exc)) from exc

        problems = []
        for f in fields(ModelInterfaceConfig):
            if f.name == "edge_embeddings":
                continue
            old, new = getattr(saved.interface, f.name), getattr(self.interface, f.name)
            if old != new:
                problems.append("{}: checkpoint={!r}, runtime={!r}".format(f.name, old, new))

        old_table, new_table = saved.interface.edge_embeddings, self.interface.edge_embeddings
        added = tuple(sorted(set(new_table) - set(old_table)))
        missing = tuple(sorted(set(old_table) - set(new_table)))
        if bool(old_table) != bool(new_table):
            problems.append("edge_embeddings: only the {} has a persisted table".format(
                "checkpoint" if old_table else "runtime"))
        elif not problems:
            changed = sorted(e for e in old_table if e in new_table and old_table[e] != new_table[e])
            if changed:
                problems.append("edge_embeddings: {} shared edges differ, e.g. {}".format(
                    len(changed), changed[:3]))
            dim = self.interface.edge_embedding_dim
            improper = [e for e in added if new_table[e] != deterministic_edge_embedding(e, dim)]
            if improper:
                problems.append(
                    "edge_embeddings: {} new edges are not ID-derived, e.g. {}; use with_edges()".format(
                        len(improper), improper[:3]))
        if problems:
            raise CheckpointCompatibilityError("Model interface mismatch: " + "; ".join(problems))

        old_protocol, new_protocol = saved.protocol.to_dict(), self.protocol.to_dict()
        overrides = {
            name: (old_protocol[name], new_protocol[name])
            for name in new_protocol if old_protocol[name] != new_protocol[name]
        }
        if overrides and not allow_protocol_overrides:
            raise CheckpointCompatibilityError("Protocol overrides are not allowed here: {}".format(overrides))
        return CompatibilityReport(
            checkpoint_interface_hash=saved.interface_hash(),
            runtime_interface_hash=self.interface_hash(),
            checkpoint_protocol_hash=saved.protocol_hash(),
            runtime_protocol_hash=self.protocol_hash(),
            protocol_overrides=overrides,
            added_edges=added,
            missing_edges=missing,
        )
