"""Provenance, determinism and per-run isolation helpers.

SUMO, TraCI and torch are only imported inside the functions that need them, so
this module can be loaded before a backend is chosen.
"""

import hashlib
import importlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

BACKENDS = ("libsumo", "traci")
DEFAULT_EFFECTIVE_OPTIONS = (
    "seed", "step-length", "begin", "end", "time-to-teleport", "time-to-teleport.highways",
    "time-to-teleport.disconnected", "time-to-teleport.remove", "collision.action",
    "max-depart-delay", "waiting-time-memory", "ignore-route-errors",
    "default.departlane", "default.departspeed",
)


class BackendError(RuntimeError):
    """The requested SUMO backend is unavailable or a different one is active."""


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------
def backend_name(module: Any) -> str:
    """Real backend behind a module, even if it is registered as ``traci``."""
    return str(getattr(module, "__name__", "")).split(".")[0]


def resolve_traci_backend(backend: str, allow_fallback: bool = False, install: bool = False):
    """Import exactly the requested backend and return the module.

    With ``allow_fallback=False`` a missing backend raises ``BackendError``.
    With ``allow_fallback=True`` a missing libsumo gives traci plus a warning;
    record ``backend_name(module)`` rather than the requested name.

    ``install=True`` also registers the module as ``traci`` for this process. Call
    it before importing anything that does ``import traci``: modules imported
    earlier would keep the old backend, so that case raises.
    """
    if backend not in BACKENDS:
        raise ValueError("backend must be one of {}, got {!r}".format(BACKENDS, backend))
    # Checked before the import below, because importing libsumo also imports traci.
    active = sys.modules.get("traci")
    try:
        module = importlib.import_module(backend)
    except ImportError as exc:
        if not (allow_fallback and backend == "libsumo"):
            raise BackendError("SUMO backend {!r} is not available: {}".format(backend, exc)) from exc
        warnings.warn("libsumo is unavailable, falling back to traci", RuntimeWarning, stacklevel=2)
        backend = "traci"
        try:
            module = importlib.import_module(backend)
        except ImportError as fallback_exc:
            raise BackendError("No SUMO backend is available: {}".format(fallback_exc)) from fallback_exc
    if backend_name(module) != backend:
        raise BackendError("Requested {!r} but {!r} is registered under that name".format(
            backend, backend_name(module)))

    if install:
        if active is not None and backend_name(active) != backend:
            raise BackendError("{!r} was already imported as traci; choose the backend first".format(
                backend_name(active)))
        sys.modules["traci"] = module
        if getattr(module, "constants", None) is not None:
            sys.modules["traci.constants"] = module.constants
    return module


def assert_backend(module: Any, expected: str) -> None:
    if backend_name(module) != expected:
        raise BackendError("Expected backend {!r}, active backend is {!r}".format(
            expected, backend_name(module)))


# --------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------
def derive_stream_seed(run_seed: int, stream: str) -> int:
    """Independent, stable seed for a named stream such as ``sumo`` or ``minibatch``."""
    digest = hashlib.sha256("{}:{}".format(int(run_seed), stream).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31 - 1)


def seed_all_rngs(run_seed: int, torch_seed: Optional[int] = None) -> Dict[str, Optional[int]]:
    """Seed Python, NumPy and torch, and return the seeds that were used.

    ``torch_seed`` separates network initialization from the other streams; it
    defaults to ``run_seed``. SUMO needs its own ``--seed`` argument, and
    ``PYTHONHASHSEED`` only takes effect when set before the interpreter starts.
    """
    run_seed = int(run_seed)
    if run_seed < 0:
        raise ValueError("run_seed must be non-negative")
    used: Dict[str, Optional[int]] = {"python": run_seed, "numpy": None, "torch": None}
    random.seed(run_seed)
    try:
        import numpy
    except ImportError:
        pass
    else:
        used["numpy"] = run_seed % (2 ** 32)
        numpy.random.seed(used["numpy"])
    try:
        import torch
    except ImportError:
        pass
    else:
        used["torch"] = run_seed if torch_seed is None else int(torch_seed)
        torch.manual_seed(used["torch"])
    return used


# --------------------------------------------------------------------------
# Hashes
# --------------------------------------------------------------------------
def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trip_ledger_sha256() -> str:
    """Hash of the code that turns events into outcomes and costs."""
    return sha256_file(Path(__file__).resolve().with_name("trip_ledger.py"))


def sha256_directory(path, ignore: Iterable[str] = ("__pycache__",)) -> str:
    """Hash of every file's relative path and content, independent of listing order."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    ignored = set(ignore)
    entries = []
    for file_path in root.rglob("*"):
        relative = file_path.relative_to(root)
        if file_path.is_file() and not ignored.intersection(relative.parts):
            entries.append((relative.as_posix(), sha256_file(file_path)))
    return hashlib.sha256(json.dumps(sorted(entries)).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Isolated run directories
# --------------------------------------------------------------------------
OUTPUT_ROOT_VARIABLE = "PART_B_OUTPUT_ROOT"


class OutputContainmentError(ValueError):
    """An output path leads out of the directory that ``PART_B_OUTPUT_ROOT`` allows."""


def require_contained_output(*paths) -> None:
    """Call this immediately before a write. Does nothing unless ``PART_B_OUTPUT_ROOT`` is set.

    Every path must be strictly inside that directory, and no symlink may be on the way, also
    not one that stays inside. The variable holds a real path, so a root that has become a
    symlink since is noticed too. Worker processes inherit the variable.
    """
    root = os.environ.get(OUTPUT_ROOT_VARIABLE)
    if root is None:
        return
    if not os.path.isabs(root) or os.path.realpath(root) != root:
        raise OutputContainmentError("{} must be a real absolute path, got {!r}".format(OUTPUT_ROOT_VARIABLE, root))
    for path in paths:
        real = os.path.realpath(path)
        if real == root or os.path.commonpath([root, real]) != root:
            raise OutputContainmentError("{} -> {} is outside of {}".format(path, real, root))
        if os.path.abspath(path) != real:
            raise OutputContainmentError("{} goes through a symlink to {}".format(path, real))


def create_isolated_run_dir(base_dir, run_id: str) -> Path:
    """Create ``base_dir/run_id``. An existing directory is an error, never reused.

    With ``PART_B_OUTPUT_ROOT``, it must be inside, see ``require_contained_output``.
    """
    run_id = str(run_id)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._=+-]*", run_id):
        raise ValueError("run_id must be a plain directory name, got {!r}".format(run_id))
    require_contained_output(os.path.join(base_dir, run_id))  # Before resolve() hides a symlink.
    base = Path(base_dir).resolve()
    run_dir = base / run_id
    require_contained_output(run_dir)
    base.mkdir(parents=True, exist_ok=True)
    require_contained_output(run_dir)
    run_dir.mkdir(exist_ok=False)
    require_contained_output(run_dir)
    return run_dir


def run_artifact_paths(run_dir) -> Dict[str, str]:
    """Standard file names inside a run directory."""
    names = {
        "trips": "trips.trips.xml",
        "routes": "routes.rou.xml",
        "routes_alt": "routes.rou.alt.xml",  # Written by duarouter next to the routes.
        "sumocfg": "run.sumocfg",
        "tripinfo": "tripinfo.xml",
        "message_log": "sumo.message.log",
        "error_log": "sumo.error.log",
        "manifest": "demand_manifest.json",
        "ledger": "trip_ledger.json",
        "journal": "events.jsonl",
        "provenance": "provenance.json",
    }
    return {key: os.path.join(str(run_dir), name) for key, name in names.items()}


# --------------------------------------------------------------------------
# Trajectory hashing
# --------------------------------------------------------------------------
def _canonical_number(value: Any) -> str:
    value = float(value)
    return "0" if value == 0.0 else repr(value)  # -0.0 and 0.0 are the same state.


class TrajectoryHasher:
    """Order-independent hashes of vehicle states and events, one step at a time.

    Rows and events are sorted within each step because the order of TraCI lists
    carries no meaning. Each step digest is chained to the previous one, so the
    first differing entry of ``step_digests`` is the first divergence.
    """

    def __init__(self):
        self._trajectory = hashlib.sha256(b"trajectory-v1")
        self._events = hashlib.sha256(b"events-v1")
        self.step_digests: List[Tuple[float, str]] = []
        self.event_count = 0

    def update_step(self, time: float, rows: Iterable[Sequence[Any]]) -> str:
        """Add one step. Each row is ``(vehicle, edge, lane, position, speed)``."""
        canonical = sorted(
            [str(vid), str(edge), str(lane), _canonical_number(pos), _canonical_number(speed)]
            for vid, edge, lane, pos, speed in rows
        )
        self._trajectory.update(json.dumps([_canonical_number(time), canonical]).encode("utf-8"))
        digest = self._trajectory.hexdigest()
        self.step_digests.append((float(time), digest))
        return digest

    def update_events(self, time: float, events: Mapping[str, Iterable[str]]) -> None:
        """Add one step of events as ``{kind: vehicle_ids}``."""
        canonical = sorted([str(kind), str(vid)] for kind, ids in events.items() for vid in ids)
        if canonical:
            self.event_count += len(canonical)
            self._events.update(json.dumps([_canonical_number(time), canonical]).encode("utf-8"))

    def trajectory_hash(self) -> str:
        return self._trajectory.hexdigest()

    def event_hash(self) -> str:
        return self._events.hexdigest()

    def first_divergence(self, other: "TrajectoryHasher") -> Optional[float]:
        """Time of the first differing step, or None if the trajectories match."""
        for mine, theirs in zip(self.step_digests, other.step_digests):
            if mine != theirs:
                return min(mine[0], theirs[0])
        shorter = min(len(self.step_digests), len(other.step_digests))
        longer = max(self.step_digests, other.step_digests, key=len)
        return longer[shorter][0] if len(longer) > shorter else None


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def query_effective_options(traci_module, names: Iterable[str] = DEFAULT_EFFECTIVE_OPTIONS) -> Dict[str, str]:
    """Read options from a running simulation, after config file and CLI are merged."""
    options = {}
    for name in names:
        try:
            options[name] = str(traci_module.simulation.getOption(name))
        except Exception as exc:  # Option names differ between SUMO versions.
            options[name] = "<unavailable: {}>".format(type(exc).__name__)
    return options


def sumo_version(sumo_binary: str) -> str:
    result = subprocess.run([str(sumo_binary), "--version"], capture_output=True, text=True, check=True)
    return result.stdout.strip().splitlines()[0]


def _git_state(repo_dir) -> Tuple[Optional[str], Optional[bool]]:
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_dir)] + list(args),
                              capture_output=True, text=True, check=True).stdout.strip()
    try:
        tracked_changes = git("status", "--porcelain", "--untracked-files=no", "--", "*.py")
        return git("rev-parse", "HEAD"), bool(tracked_changes)
    except (OSError, subprocess.CalledProcessError):
        return None, None


@dataclass(frozen=True)
class RunProvenance:
    """Everything needed to say whether two runs were set up identically."""

    backend: str
    sumo_version: str
    sumo_command: Tuple[str, ...]
    effective_options: Mapping[str, str]
    file_hashes: Mapping[str, Optional[str]]
    config_hashes: Mapping[str, str]
    seeds: Mapping[str, Optional[int]]
    python_hash_seed: Optional[str]
    evaluation_mode: str
    python_version: str
    numpy_version: Optional[str]
    torch_version: Optional[str]
    device: str
    git_commit: Optional[str]
    git_python_dirty: Optional[bool]
    trajectory_hash: Optional[str] = None
    event_hash: Optional[str] = None
    trip_ledger_sha256: Optional[str] = None  # None only in files from before it was recorded.
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        traci_module,
        sumo_version_string: str,
        sumo_command: Sequence[str] = (),
        effective_options: Optional[Mapping[str, str]] = None,
        files: Optional[Mapping[str, Any]] = None,
        run_config=None,
        seeds: Optional[Mapping[str, Optional[int]]] = None,
        evaluation_mode: str = "greedy",
        device: str = "cpu",
        trajectory_hasher: Optional[TrajectoryHasher] = None,
        extra: Optional[Mapping[str, Any]] = None,
        ledger_sha256: Optional[str] = None,
    ) -> "RunProvenance":
        """Collect a manifest.

        ``files`` maps labels (net, demand, config, checkpoint) to paths. A None
        path is kept as None so an absent input is visible; a wrong path raises.
        ``ledger_sha256`` is ``trip_ledger_sha256()`` from when the run started; by
        default it is computed now.
        """
        def version(name):
            try:
                return str(importlib.import_module(name).__version__)
            except ImportError:
                return None

        commit, dirty = _git_state(Path(__file__).resolve().parent.parent)
        return cls(
            backend=backend_name(traci_module),
            sumo_version=str(sumo_version_string),
            sumo_command=tuple(str(part) for part in sumo_command),
            effective_options=dict(effective_options or {}),
            file_hashes={
                label: None if path is None else sha256_file(path)
                for label, path in (files or {}).items()
            },
            config_hashes={} if run_config is None else {
                "interface": run_config.interface_hash(),
                "protocol": run_config.protocol_hash(),
            },
            seeds=dict(seeds or {}),
            python_hash_seed=os.environ.get("PYTHONHASHSEED"),
            evaluation_mode=str(evaluation_mode),
            python_version=platform.python_version(),
            numpy_version=version("numpy"),
            torch_version=version("torch"),
            device=str(device),
            git_commit=commit,
            git_python_dirty=dirty,
            trajectory_hash=None if trajectory_hasher is None else trajectory_hasher.trajectory_hash(),
            event_hash=None if trajectory_hasher is None else trajectory_hasher.event_hash(),
            trip_ledger_sha256=ledger_sha256 or trip_ledger_sha256(),
            extra=dict(extra or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["sumo_command"] = list(self.sumo_command)
        return payload

    def provenance_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path) -> "RunProvenance":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["sumo_command"] = tuple(payload["sumo_command"])
        return cls(**payload)
