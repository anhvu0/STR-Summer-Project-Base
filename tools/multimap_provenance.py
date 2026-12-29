"""Output containment, protected files and validation of the multi-map study (Phase 1 Plan v3, MM-0).

Four independent parts:

* ``require_inside_multimap_root``: everything the study writes stays inside ``runs_multimap/``.
* ``capture_protected_inventory`` / ``verify_protected_inventory``: nothing frozen has changed.
* ``validate_multimap_run`` and ``reconcile_two_chain_demand``: a finished run is what it claims to be.
* ``archive_events_jsonl``: lossless compression of the largest file of a run.

SUMO and torch are only imported inside the functions that need them.
"""

import contextlib
import glob
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from core.provenance import OUTPUT_ROOT_VARIABLE, derive_stream_seed, run_artifact_paths, sha256_file
from tools.multimap_protocol import (
    BUNDLE_ARMS, FIXED_NYC_NET_SHA256, MULTIMAP_ROOT, REPO, SeedGuardError, canonical_sha256, guard_seeds, is_integer,
    number_problems, run_key_of)

REPLAY_ARM = "FR-replay"
FIXED_ROUTE_ARMS = ("FR-len", "FR-time", REPLAY_ARM)
LEARNED_ARMS = ("L*",)
LIVE_ETA_ARMS = ("A3", "A4-G2", "A4*")
RUN_ARCHIVES = ("runs_deliverable_new_NYC", "runs_part_b")


# --------------------------------------------------------------------------
# Output containment
# --------------------------------------------------------------------------
class MultimapContainmentError(ValueError):
    """An output path is outside of ``runs_multimap/`` or goes through a symlink."""


def _real_root(root) -> str:
    absolute = os.path.abspath(root)
    real = os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute))
    if os.path.realpath(absolute) != real:
        raise MultimapContainmentError("The output root {} is a symlink".format(root))
    repo = os.path.realpath(REPO)
    allowed = os.path.join(repo, MULTIMAP_ROOT.name)
    common = os.path.commonpath([repo, real])
    if common == real or (common == repo and os.path.commonpath([allowed, real]) != allowed):
        raise MultimapContainmentError("The output root {} is not {}".format(real, allowed))
    return real


def require_inside_multimap_root(path, root=MULTIMAP_ROOT) -> Path:
    """The real path, if it is strictly inside ``root`` and no symlink is on the way.

    Call it immediately before a write. Tests pass their own ``root``; inside the repository, only
    ``runs_multimap/`` is accepted as one.
    """
    real_root = _real_root(root)
    absolute, real = os.path.abspath(path), os.path.realpath(path)
    if real == real_root or os.path.commonpath([real_root, real]) != real_root:
        raise MultimapContainmentError("{} -> {} is outside of {}".format(path, real, real_root))
    for base in (os.path.abspath(root), real_root):
        if absolute.startswith(base + os.sep) and os.path.join(real_root, os.path.relpath(absolute, base)) == real:
            return Path(real)
    raise MultimapContainmentError("{} goes through a symlink to {}".format(path, real))


def multimap_worker_env(root=MULTIMAP_ROOT, base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The environment of a worker process. Creates ``root/tmp``, and changes nothing in this process.

    With ``PART_B_OUTPUT_ROOT``, the functions of ``core.provenance`` check every path as well.
    """
    tmp = require_inside_multimap_root(os.path.join(os.path.abspath(root), "tmp"), root)
    tmp.mkdir(parents=True, exist_ok=True)
    require_inside_multimap_root(tmp, root)
    env = dict(os.environ if base is None else base)
    env.update({
        OUTPUT_ROOT_VARIABLE: _real_root(root), "TMPDIR": str(tmp), "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join([str(REPO)] + [p for p in [env.get("PYTHONPATH")] if p])})
    if env.get("SUMO_HOME"):
        env["SUMO_HOME"] = os.path.abspath(env["SUMO_HOME"])
    else:
        import sumo
        env["SUMO_HOME"] = sumo.SUMO_HOME
    return env


def _fsync_directory(path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _staged_file(path, root):
    """A new open file next to ``path``, as ``(handle, its path)``. The caller renames it to ``path``.

    Its name is random and it is created exclusively, so a prepared file or symlink is never opened. It
    is deleted if anything raises.
    """
    target = require_inside_multimap_root(path, root)
    if str(target.parent) != _real_root(root):
        require_inside_multimap_root(target.parent, root)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".{}.".format(target.name), suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o644)  # mkstemp makes it readable for the owner only.
            yield handle, Path(temporary)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def write_atomic(path, data: bytes, root=MULTIMAP_ROOT) -> None:
    """Write next to the target, flush to disk, then rename. The target must be inside of ``root``."""
    path = require_inside_multimap_root(path, root)
    with _staged_file(path, root) as (handle, temporary):
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        require_inside_multimap_root(path, root)
        os.replace(temporary, path)
    _fsync_directory(path.parent)


# --------------------------------------------------------------------------
# Protected inventory
# --------------------------------------------------------------------------
# Plan v3, section 2.2. A path may be a pattern, and may be absent: then its absence is recorded.
DEFAULT_PROTECTED_PATHS: Tuple[str, ...] = (
    "configurations/maps/simple_nyc.net.xml",
    "configurations/myconfig.sumocfg",
    "configurations/maps/original_map/osm.net.xml.gz",
    "configurations/rou/str_sumo_nyc.rou.xml",
    "configurations/maps/simple_nyc_fixed.net.xml",
    "configurations/TEST_BLOCK_OPENED.json",
    "configurations/TEST_BLOCK_OPENED_PART_B.json",
    "configurations/model",
    "configurations/fixed/model",
    "configurations/rl_*.csv",
    "tools/audit_map.py",
    "eval_suite.py",
    "tools/part_b_eval.py",
    "tools/part_b_stats.py",
    "tools/part_b_replay.py",
    "tools/stats_protocol.py",
    "core",
    "controller",
    *RUN_ARCHIVES,
)
INVENTORY_VERSION = 1


class InventoryEntry(NamedTuple):
    """One path as ``lstat`` sees it. Directories have no size and times: ignored files change them."""
    rel_path: str
    exists: bool
    kind: Optional[str] = None  # "file", "dir", "symlink", "other", or "behind-symlink".
    inode: Optional[int] = None
    size: Optional[int] = None
    mtime_ns: Optional[int] = None
    ctime_ns: Optional[int] = None
    symlink_target: Optional[str] = None
    sha256: Optional[str] = None


def _inventory_entry(root: str, rel: str) -> InventoryEntry:
    path = os.path.join(root, rel)
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return InventoryEntry(rel, False)
    if stat.S_ISLNK(info.st_mode):
        return InventoryEntry(rel, True, "symlink", info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
                              os.readlink(path))
    if stat.S_ISDIR(info.st_mode):
        return InventoryEntry(rel, True, "dir", info.st_ino)
    kind = "file" if stat.S_ISREG(info.st_mode) else "other"
    return InventoryEntry(rel, True, kind, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _walk_inventory(root: str, rel: str, skip_bytecode: bool) -> Iterable[InventoryEntry]:
    entry = _inventory_entry(root, rel)
    yield entry
    if entry.kind != "dir":
        return
    for name in sorted(os.listdir(os.path.join(root, rel))):
        if skip_bytecode and (name == "__pycache__" or name.endswith(".pyc")):
            continue
        yield from _walk_inventory(root, rel + "/" + name, skip_bytecode)


def capture_protected_inventory(paths: Optional[Sequence[str]] = None, full_sha256: bool = False,
                                repo_root=REPO) -> Dict[str, Any]:
    """The state of all protected paths, which are relative to ``repo_root``. Follows no symlink.

    ``entries`` maps each relative path to an ``InventoryEntry``. Python bytecode is left out, except
    in the run archives. ``full_sha256`` reads every file, which takes minutes for the default paths.
    """
    root = os.path.realpath(repo_root)
    paths = list(DEFAULT_PROTECTED_PATHS if paths is None else map(str, paths))
    entries: Dict[str, InventoryEntry] = {}
    for given in paths:
        rel = os.path.normpath(given)
        if os.path.isabs(rel) or rel.split(os.sep)[0] in ("..", "."):
            raise ValueError("Protected paths are relative to the repository, got {!r}".format(given))
        matches = [rel]
        if glob.has_magic(rel):
            # Without a match, there is nothing to list. A later match is then an addition.
            matches = sorted(os.path.relpath(p, root) for p in glob.glob(os.path.join(glob.escape(root), rel)))
        for match in matches:
            parent = os.path.join(root, os.path.dirname(match))
            if os.path.realpath(parent) != os.path.normpath(parent):
                entries[match] = InventoryEntry(match, True, "behind-symlink", symlink_target=os.path.realpath(parent))
                continue
            for entry in _walk_inventory(root, match, match.split(os.sep)[0] not in RUN_ARCHIVES):
                entries[entry.rel_path] = entry
    if full_sha256:
        files = [e.rel_path for e in entries.values() if e.kind == "file"]
        with ThreadPoolExecutor(8) as pool:
            for rel, digest in zip(files, pool.map(lambda r: sha256_file(os.path.join(root, r)), files)):
                entries[rel] = entries[rel]._replace(sha256=digest)
    return {"version": INVENTORY_VERSION, "repo_root": root, "paths": paths, "full_sha256": bool(full_sha256),
            "entries": entries}


def verify_protected_inventory(baseline: Mapping[str, Any], current: Optional[Mapping[str, Any]] = None,
                               full_sha256: bool = False) -> List[Dict[str, Any]]:
    """Every difference from the baseline, as ``{path, change, field, before, after}``. Empty: unchanged.

    ``change`` is "added", "deleted", "type", "symlink", "metadata" or "sha256". Without ``current``,
    the paths of the baseline are captured again. ``full_sha256`` also compares the content, and
    needs a baseline that has it.
    """
    if full_sha256 and not baseline["full_sha256"]:
        raise ValueError("The baseline has no SHA-256 of the files, so their content cannot be compared")
    if current is None:
        current = capture_protected_inventory(baseline["paths"], full_sha256, baseline["repo_root"])
    elif full_sha256 and not current["full_sha256"]:
        raise ValueError("The current inventory has no SHA-256 of the files")
    violations = []

    def report(path, change, field, before, after):
        violations.append({"path": path, "change": change, "field": field, "before": before, "after": after})

    old_entries, new_entries = baseline["entries"], current["entries"]
    for path in sorted(set(old_entries) | set(new_entries)):
        old = old_entries.get(path) or InventoryEntry(path, False)
        new = new_entries.get(path) or InventoryEntry(path, False)
        if old == new:
            continue
        if old.exists != new.exists:
            report(path, "added" if new.exists else "deleted", "exists", old.exists, new.exists)
        elif old.kind != new.kind:
            report(path, "type", "kind", old.kind, new.kind)
        else:
            if old.symlink_target != new.symlink_target:
                report(path, "symlink", "symlink_target", old.symlink_target, new.symlink_target)
            for field in ("inode", "size", "mtime_ns", "ctime_ns"):
                if getattr(old, field) != getattr(new, field):
                    report(path, "metadata", field, getattr(old, field), getattr(new, field))
            if old.sha256 and new.sha256 and old.sha256 != new.sha256:
                report(path, "sha256", "sha256", old.sha256, new.sha256)
    return violations


def save_protected_inventory(inventory: Mapping[str, Any], path, root=MULTIMAP_ROOT) -> None:
    """Write a gzip file once. The default inventory has about 400,000 entries."""
    payload = dict(inventory, entries=[list(entry) for entry in inventory["entries"].values()])
    if os.path.lexists(path):
        raise FileExistsError("{} exists already. A baseline is never overwritten.".format(path))
    write_atomic(path, gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 6, mtime=0), root)


def load_protected_inventory(path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("version") != INVENTORY_VERSION:
        raise ValueError("Unsupported inventory version {!r}".format(payload.get("version")))
    entries = [InventoryEntry(*row) for row in payload["entries"]]
    return dict(payload, entries={entry.rel_path: entry for entry in entries})


ARCHIVE_MANIFEST_ENTRIES = 76


def verify_archive_manifest(manifest_path=REPO / "runs_part_b/archive_manifest.json", repo_root=REPO,
                            expected_entries: Optional[int] = ARCHIVE_MANIFEST_ENTRIES) -> Dict[str, Any]:
    """Compare every file that the archive manifest seals with its size and SHA-256.

    Returns ``{ok, verified, total, failures}``. A manifest with another number of entries is not ok.
    """
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    sealed = [(section, rel, entry) for section in ("archive", "frozen") for rel, entry in payload[section].items()]
    failures = []
    if expected_entries is not None and len(sealed) != expected_entries:
        failures.append({"path": str(manifest_path), "reason": "has {} entries, expected {}".format(
            len(sealed), expected_entries)})
    verified = 0
    for section, rel, entry in sealed:
        path = os.path.join(repo_root, rel)
        if os.path.islink(path) or not os.path.isfile(path):
            reason = "missing or not a regular file"
        elif os.path.getsize(path) != entry["size"]:
            reason = "size {} instead of {}".format(os.path.getsize(path), entry["size"])
        elif sha256_file(path) != entry["sha256"]:
            reason = "SHA-256 differs"
        else:
            verified += 1
            continue
        failures.append({"path": rel, "section": section, "reason": reason})
    return {"ok": not failures, "verified": verified, "total": len(sealed), "failures": failures}


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------
class MultimapValidationError(ValueError):
    """A run, checkpoint or its demand is not what it should be. ``problems`` lists every reason."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else [str(p) for p in problems]
        super().__init__("; ".join(self.problems))


def edge_embeddings_sha256(table: Mapping[str, Sequence[float]]) -> str:
    """The hash that ``eval_suite`` stores under this name."""
    payload = {edge: list(vector) for edge, vector in table.items()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def expected_embedding_table(saved: Mapping[str, Sequence[float]], eval_edges: Iterable[str],
                             dim: int = 8) -> Dict[str, Tuple[float, ...]]:
    """The saved vectors unchanged, and the ID-derived vector for every edge that was never trained on."""
    from core.run_config import deterministic_edge_embedding
    table = {edge: tuple(float(v) for v in vector) for edge, vector in saved.items()}
    for edge in eval_edges:
        if edge not in table:
            table[edge] = deterministic_edge_embedding(edge, dim)
    return table


def describe_multimap_checkpoint(ckpt_path, eval_net_path, expected_train_net_sha256: str = FIXED_NYC_NET_SHA256,
                                 require_completion: bool = False) -> Dict[str, Any]:
    """What a checkpoint is, and what the policy must read on the evaluation net. Writes nothing.

    ``expected_runtime_interface_hash`` is that of the saved interface plus the passenger edges of the
    evaluation net. ``require_completion`` also needs a ``completion.json`` next to the checkpoint that
    belongs to it and says that the training is complete and promotable. ``recipe_identity`` is the
    recipe hash, or for older trainings without one the hash of what the checkpoint says of its training.
    """
    import torch

    import eval_suite
    from core import training_mixture as tm
    from core.demand_manifest import load_net, passenger_edges
    from core.run_config import RUN_CONFIG_KEY, RunConfig

    path = str(ckpt_path)
    digest = sha256_file(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    training = dict(checkpoint.get("training_provenance") or {})
    if checkpoint.get(RUN_CONFIG_KEY) is None:
        raise MultimapValidationError("{} has no run_config, so its interface is unknown".format(path))
    try:
        saved = RunConfig.from_dict(checkpoint[RUN_CONFIG_KEY]).interface  # Checks the stored hash.
    except (KeyError, TypeError, ValueError) as error:
        raise MultimapValidationError("{} has an invalid run_config: {}".format(path, error)) from error
    if training.get("net_sha256") != expected_train_net_sha256:
        raise MultimapValidationError("{}: training net_sha256 is {}, expected {}".format(
            path, training.get("net_sha256"), expected_train_net_sha256))

    recipe_hash, completion_sha256 = training.get("recipe_hash"), None
    if os.path.exists(tm.completion_path(path)):
        try:
            completion = tm.load_completion(path, training)
        except tm.MixtureIntegrityError as error:
            raise MultimapValidationError("completion.json: {}".format(error)) from error
        if not is_integer(completion.get("train_seed")):  # 101.0 equals the seed in the checkpoint.
            raise MultimapValidationError("completion.json: train_seed is {!r}, expected an integer".format(
                completion.get("train_seed")))
        recipe_hash, completion_sha256 = completion["recipe_hash"], completion["completion_sha256"]
        promotable = (completion.get("promotable") is True and completion.get("smoke") is False
                      and training.get("promotable") is True)  # 1 and 0 are not accepted.
        if require_completion and not promotable:
            raise MultimapValidationError("{} is not promotable according to its completion.json".format(path))
    else:
        promotable = training.get("promotable")
        if require_completion:
            raise MultimapValidationError("{} has no completion.json".format(path))

    eval_net_sha256 = sha256_file(eval_net_path)
    eval_edges = [edge.getID() for edge in passenger_edges(load_net(eval_net_path))]
    if sha256_file(eval_net_path) != eval_net_sha256 or sha256_file(path) != digest:
        raise MultimapValidationError("The checkpoint or the net changed while it was read")
    runtime = saved.with_edges(eval_edges)
    legacy = eval_suite._legacy_recipe({"path": path, "training": training})
    return {
        "path": path, "checkpoint_sha256": digest, "training_net_sha256": training["net_sha256"],
        "train_seed": training.get("train_seed"), "mixture": training.get("mixture"),
        "recipe_hash": recipe_hash, "completion_sha256": completion_sha256, "promotable": promotable,
        "recipe_identity": recipe_hash or "legacy:" + hashlib.sha256(
            json.dumps(legacy, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
        "saved_interface_hash": saved.interface_hash(),
        "saved_edge_embeddings": {edge: list(vector) for edge, vector in saved.edge_embeddings.items()},
        "edge_embedding_dim": saved.edge_embedding_dim,
        "live_eta": saved.live_eta, "first_meaningful_branch": saved.first_meaningful_branch,
        "f3_cadence": saved.f3_cadence, "include_signal_delay": saved.include_signal_delay,
        "route_executor": saved.route_executor,
        "eval_net_sha256": eval_net_sha256, "eval_passenger_edges": eval_edges,
        "expected_runtime_interface_hash": runtime.interface_hash(),
        "expected_edge_embeddings_sha256": edge_embeddings_sha256(runtime.edge_embeddings),
    }


def promotion_problems(checkpoint: Mapping[str, Any]) -> List[str]:
    """Why a policy must not be evaluated, from ``describe_multimap_checkpoint``.

    A mixture needs its ``completion.json`` and its training seed, and must be promotable. Older trainings
    are no mixture and may store none of them, so for them each may be None.
    """
    problems, promotable, seed = [], checkpoint.get("promotable"), checkpoint.get("train_seed")
    if checkpoint.get("mixture") and not (checkpoint.get("completion_sha256") and promotable is True):
        problems.append("{}: the training of the mixture is not proven complete".format(checkpoint.get("path")))
    if promotable is not None and promotable is not True:
        problems.append("{} is not promotable: a pilot or a smoke run made it".format(checkpoint.get("path")))
    if (checkpoint.get("mixture") or seed is not None) and not is_integer(seed):
        problems.append("{}: train_seed is {!r}, expected an integer".format(checkpoint.get("path"), seed))
    return problems


def validate_checkpoint_group(checkpoints: Sequence[Mapping[str, Any]]) -> None:
    """The policies of one campaign group must be one recipe trained with different seeds, all promotable.

    ``checkpoints`` come from ``describe_multimap_checkpoint``.
    """
    if not checkpoints:
        raise MultimapValidationError("A checkpoint group is empty")
    problems = [problem for checkpoint in checkpoints for problem in promotion_problems(checkpoint)]
    if len({c["recipe_hash"] is None for c in checkpoints}) > 1:
        problems.append("mixed recipe hashes: trainings with and without one")
    elif len({c["recipe_identity"] for c in checkpoints}) > 1:
        problems.append("mixed recipe hashes: {}".format(sorted({c["recipe_identity"] for c in checkpoints})))
    for field, name in (("saved_interface_hash", "model interfaces"), ("training_net_sha256", "training nets"),
                        ("eval_net_sha256", "evaluation nets")):
        if len({c[field] for c in checkpoints}) > 1:
            problems.append("different {}".format(name))
    for field, name in (("checkpoint_sha256", "checkpoint file"), ("train_seed", "training seed")):
        if len({c[field] for c in checkpoints}) != len(checkpoints):
            problems.append("one {} is used more than once".format(name))
    if problems:
        raise MultimapValidationError(problems)


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------
COLLISIONS, RESULT, MONITOR = "collisions.xml", "result.json", "monitor.json"
UNIFIED_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("--collision.check-junctions", "true"),
    ("--collision.action", "teleport"),
    ("--emergencydecel.warning-threshold", "0.01"),
)
# What SUMO itself must report about the options above.
AUDITED_EFFECTIVE_OPTIONS = {
    "collision.check-junctions": "true", "collision.action": "teleport", "no-warnings": "false"}
STEP_LENGTH, WARNING_THRESHOLD = 1.0, 0.01  # Also as reported by SUMO, compared as numbers.


def unified_sumo_options(run_dir) -> List[str]:
    """The frozen option set of every simulation of this study. Warnings stay on."""
    options = ["--no-step-log"]
    for name, value in UNIFIED_OPTIONS:
        options += [name, value]
    return options + ["--collision-output", os.path.join(str(run_dir), COLLISIONS)]


def count_collisions(path) -> int:
    return sum(1 for _ in ET.parse(path).getroot().iter("collision"))


def _read_json(path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_events(run_dir) -> List[Dict[str, Any]]:
    """The event journal of a run, from ``events.jsonl`` or its verified archive."""
    raw = Path(run_artifact_paths(run_dir)["journal"])
    if raw.exists():
        with open(raw, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]
    verify_events_archive(run_dir)
    with gzip.open(Path(run_dir) / EVENTS_ARCHIVE, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


_STEP_KINDS = {"departed": "departed", "arrived": "arrived", "teleport_start": "teleport_started",
               "teleport_end": "teleport_ended"}


def rebuild_ledger(run_dir, manifest, horizon: float, final_time: float,
                   events: Optional[Sequence[Mapping[str, Any]]] = None):
    """``(TripLedger, event hash)`` made again from the journal, tripinfo and SUMO's logs.

    Outcomes, costs and endpoints follow from them, so nothing saved in ``trip_ledger.json`` or
    ``result.json`` has to be believed. Only the stalled time needs every step and is not restored.
    ``events`` is the journal, if it was already read.
    """
    from core.provenance import TrajectoryHasher
    from core.trip_ledger import TripLedger, VehicleObservation
    paths, ledger, hasher = run_artifact_paths(run_dir), TripLedger(manifest, horizon), TrajectoryHasher()
    steps: Dict[float, Dict[str, List[str]]] = {}
    seen: Dict[float, Dict[str, VehicleObservation]] = {}
    at_end: Dict[str, List[str]] = {"alive_at_end": [], "teleporting_at_end": []}
    for number, event in enumerate(read_events(run_dir) if events is None else events):
        if not _same(event["sequence"], number):
            raise ValueError("event {} has the number {}".format(number, event["sequence"]))
        kind, time, vehicle = event["kind"], float(event["time"]), event["vehicle_id"]
        if kind in _STEP_KINDS:
            steps.setdefault(time, {}).setdefault(kind, []).append(vehicle)
        elif kind == "first_observed":
            steps.setdefault(time, {})
            seen.setdefault(time, {})[vehicle] = VehicleObservation(event["data"].get("edge"))
        elif kind in at_end:
            at_end[kind].append(vehicle)
    for time in sorted(steps):
        ledger.record_step(time, observations=seen.get(time),
                           **{_STEP_KINDS[kind]: vehicles for kind, vehicles in steps[time].items()})
        hasher.update_events(time, steps[time])
    ledger.finalize_horizon(final_time, alive=at_end["alive_at_end"], teleporting=at_end["teleporting_at_end"])
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    return ledger, hasher.event_hash()


def _option_values(command: Sequence[str], name: str) -> List[Optional[str]]:
    """Values of an option, given as ``--name value`` or ``--name=value``."""
    values: List[Optional[str]] = []
    for index, part in enumerate(command):
        if part == name:
            values.append(command[index + 1] if index + 1 < len(command) else None)
        elif part.startswith(name + "="):
            values.append(part.split("=", 1)[1])
    return values


def _same_number(value: Any, expected: float) -> bool:
    try:
        return float(value) == float(expected)
    except (TypeError, ValueError):  # Also options that SUMO could not report.
        return False


def _same(found: Any, expected: Any) -> bool:
    """``==``, but at every depth an integer only equals an integer: not 1.0, and not True.

    Where a float is expected, an equal integer is accepted: JSON files may have 1 for 1.0.
    """
    if isinstance(found, dict) and isinstance(expected, dict):
        return found.keys() == expected.keys() and all(_same(found[name], expected[name]) for name in expected)
    if isinstance(found, list) and isinstance(expected, list):
        return len(found) == len(expected) and all(map(_same, found, expected))
    if is_integer(expected):
        return is_integer(found) and found == expected
    return isinstance(found, bool) == isinstance(expected, bool) and found == expected


def _net_file_problems(command: Sequence[str], expected: Mapping[str, Any]) -> List[str]:
    """The net on the command line. ``run.sumocfg`` names NYC, so without the option SUMO loads that one."""
    found = [value for name in ("--net-file", "--net", "-n") for value in _option_values(command, name)]
    if len(found) != 1 or not found[0]:
        return ["the SUMO command needs --net-file exactly once, got {}".format(found)]
    path, problems = os.path.join(REPO, found[0]), []  # The runs start in the repository.
    if expected.get("net") and os.path.basename(path) != os.path.basename(str(expected["net"])):
        problems.append("--net-file of the SUMO command is {}, expected {}".format(found[0], expected["net"]))
    if os.path.lexists(path):  # The net may have been moved since. Then its recorded hash is compared.
        digest = sha256_file(path) if os.path.isfile(path) else None
        if digest != expected["net_sha256"]:
            problems.append("--net-file of the SUMO command has SHA-256 {}, expected {}".format(
                digest, expected["net_sha256"]))
    return problems


def _command_problems(provenance: Mapping[str, Any], expected: Mapping[str, Any], run_dir: Path) -> List[str]:
    command = [str(part) for part in provenance["sumo_command"]]
    problems = _net_file_problems(command, expected)
    configs = [value for name in ("-c", "--configuration-file", "--configuration")
               for value in _option_values(command, name)]
    config = run_artifact_paths(run_dir)["sumocfg"]
    if [os.path.basename(c or "") for c in configs] != [os.path.basename(config)]:
        problems.append("the SUMO command needs -c with run.sumocfg exactly once, got {}".format(configs))
    recorded = provenance["file_hashes"].get("sumocfg")
    if recorded != sha256_file(config):
        problems.append("run.sumocfg is not the file that was simulated")
    for value in configs:
        path = os.path.join(REPO, value or "")
        if value and os.path.lexists(path):  # The run may have been moved since. Then only the file above is left.
            digest = sha256_file(path) if os.path.isfile(path) else None
            if digest is None or digest != recorded:
                problems.append("-c of the SUMO command has SHA-256 {}, expected {}".format(digest, recorded))
    if any(part == "-W" or part.split("=", 1)[0] == "--no-warnings" for part in command):
        problems.append("the SUMO command has --no-warnings")
    wanted = dict(UNIFIED_OPTIONS)
    wanted["--time-to-teleport"] = str(int(expected["time_to_teleport"]))
    wanted["--seed"] = str(derive_stream_seed(int(expected["scenario_seed"]),
                                              "sumo:{}".format(int(expected["sumo_replicate"]))))
    for name, value in wanted.items():
        found = _option_values(command, name)
        if found != [value]:
            problems.append("the SUMO command needs {} {} exactly once, got {}".format(name, value, found))
    outputs = {"--collision-output": COLLISIONS}
    outputs.update({name: os.path.basename(run_artifact_paths(run_dir)[key]) for name, key in (
        ("--tripinfo-output", "tripinfo"), ("--message-log", "message_log"), ("--error-log", "error_log"))})
    for name, value in outputs.items():  # The directory may have been moved since.
        found = _option_values(command, name)
        if [os.path.basename(f or "") for f in found] != [value]:
            problems.append("the SUMO command needs {} with {}, got {}".format(name, value, found))
    effective = provenance["effective_options"]
    for name, value in AUDITED_EFFECTIVE_OPTIONS.items():
        if effective.get(name) != value:
            problems.append("SUMO ran with {}={!r}, expected {!r}".format(name, effective.get(name), value))
    if str(effective.get("seed")) != wanted["--seed"]:
        problems.append("SUMO ran with seed={!r}, expected {!r}".format(effective.get("seed"), wanted["--seed"]))
    for name, value in (("time-to-teleport", int(expected["time_to_teleport"])), ("step-length", STEP_LENGTH),
                        ("emergencydecel.warning-threshold", WARNING_THRESHOLD)):
        if not _same_number(effective.get(name), value):
            problems.append("SUMO ran with {}={!r}, expected {}".format(name, effective.get(name), value))
    if "1.27.0" not in provenance["sumo_version"].split():
        problems.append("SUMO version is {!r}, expected 1.27.0".format(provenance["sumo_version"]))
    return problems


# Fields of the settings that must be recorded as expected. Paths are compared by their hash.
_SPEC_FIELDS = (
    "arm", "scenario_seed", "pattern", "controlled", "background", "spawn_interval", "horizon", "sumo_replicate",
    "policy_seed", "finalist", "include_signal_delay", "time_to_teleport", "backend", "purpose", "map_key", "stage",
    "load_cell", "variant_id", "replay_source")
REQUIRED_SPEC_FIELDS = (*_SPEC_FIELDS, "net_sha256", "checkpoint_sha256", "replay_sha256")


def _differences(what: str, found: Mapping[str, Any], expected: Mapping[str, Any]) -> List[str]:
    return ["{}: {} is {!r}, expected {!r}".format(what, name, found.get(name), value)
            for name, value in expected.items() if not _same(found.get(name), value)]


def _identity_problems(result: Mapping[str, Any], expected: Mapping[str, Any], manifest,
                       checkpoint: Optional[Mapping[str, Any]]) -> List[str]:
    """The fields of ``result.json`` by which later steps tell the runs apart, next to its spec and key."""
    policy = checkpoint or {}
    wanted = {name: expected[name] for name in (
        "arm", "scenario_seed", "sumo_replicate", "net_sha256", "checkpoint_sha256", "replay_sha256")}
    wanted.update(stratum=manifest.scenario_stratum, train_seed=policy.get("train_seed"),
                  completion_sha256=policy.get("completion_sha256"))
    missing = [name for name in wanted if name not in result]
    problems = ["result: no {}".format(", ".join(missing))] if missing else []
    problems += _differences("result", result, wanted)
    try:
        guard_seeds([expected["scenario_seed"]], expected["purpose"], expected["map_key"])
    except SeedGuardError as error:
        problems.append("scenario seed: {}".format(error))
    return problems


def _final_time_problems(final_time: Any, horizon: float, events: Sequence[Mapping[str, Any]]) -> List[str]:
    earliest = max((float(event["time"]) for event in events), default=0.0)
    if isinstance(final_time, (int, float)) and not isinstance(final_time, bool) and (
            math.isfinite(final_time) and earliest <= final_time <= horizon):
        return []
    return ["result: final_time is {!r}, expected a time from {} (last event) to {} (horizon)".format(
        final_time, earliest, horizon)]


REPLAY_MODES = ("recorded_steps", "departure")


def _is_command(command: Any) -> bool:
    if not isinstance(command, dict):
        return False
    when, vehicle_id, route = (command.get(name) for name in ("time", "vehicle_id", "route"))
    return ((is_integer(when) or isinstance(when, float) and math.isfinite(when))
            and isinstance(vehicle_id, str) and bool(vehicle_id)
            and isinstance(route, list) and bool(route) and all(isinstance(edge, str) and edge for edge in route))


def validate_replay_file(path, *, expected_replay_sha256: str, replay_source: str, net_sha256: str, scenario_seed: int,
                         sumo_replicate: int, manifest_sha256: Optional[str] = None) -> Dict[str, Any]:
    """The replay in a file, if it has these bytes and belongs to this run. Used before and after a run.

    A relative path starts at the repository. A run without any reroute has an empty list of commands,
    which must also match its hash. ``manifest_sha256`` is None as long as the demand is not known.
    Raises ``MultimapValidationError`` with everything that is wrong.
    """
    name = "the replay file {}".format(path)
    try:
        data = Path(REPO, path).read_bytes()  # Once: what is hashed is what is parsed.
    except OSError as error:
        raise MultimapValidationError("{} cannot be read: {!r}".format(name, error)) from error
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_replay_sha256:
        raise MultimapValidationError("{} has SHA-256 {}, expected {}".format(name, digest, expected_replay_sha256))
    try:
        replay = json.loads(data)
    except (ValueError, RecursionError) as error:
        raise MultimapValidationError("{} cannot be read: {!r}".format(name, error)) from error
    if not isinstance(replay, dict):
        raise MultimapValidationError("{} is not a replay".format(name))
    expected = {"version": 1, "replay_source": replay_source, "net_sha256": net_sha256,
                "scenario_seed": scenario_seed, "sumo_replicate": sumo_replicate}
    if manifest_sha256 is not None:
        expected["manifest_sha256"] = manifest_sha256
    problems = _differences(name, replay, expected)
    mode, commands = replay.get("mode"), replay.get("commands")
    if mode not in REPLAY_MODES:
        problems.append("{}: unknown mode {!r}".format(name, mode))
    elif not str(replay_source).endswith(":" + mode):
        problems.append("{}: mode {!r} is not that of replay_source {!r}".format(name, mode, replay_source))
    if not isinstance(commands, list) or not all(map(_is_command, commands)):
        problems.append("{}: commands must be a list of {{time, vehicle_id, route}}".format(name))
    else:
        try:
            commands_sha256 = canonical_sha256(commands)
        except ValueError:  # NaN in a field that no command has.
            commands_sha256 = None
        if commands_sha256 is None or replay.get("commands_sha256") != commands_sha256:
            problems.append("{}: commands_sha256 is {!r}, which is not the hash of the commands".format(
                name, replay.get("commands_sha256")))
    if problems:
        raise MultimapValidationError(problems)
    return replay


def _replay_problems(provenance: Mapping[str, Any], expected: Mapping[str, Any], manifest) -> List[str]:
    digest = provenance["file_hashes"].get("replay")
    if (expected["replay_sha256"] is not None) != (expected["arm"] == REPLAY_ARM):
        return ["expected spec: replay_sha256 is {!r} for arm {}".format(expected["replay_sha256"], expected["arm"])]
    problems = []
    if digest != expected["replay_sha256"]:
        problems.append("the replay file has SHA-256 {}, expected {}".format(digest, expected["replay_sha256"]))
    if expected["arm"] != REPLAY_ARM:
        return problems
    path = expected.get("replay_routes_path") or provenance["extra"]["spec"].get("replay_routes_path")
    if not path:
        return problems + ["the replay file has no path in the expected spec or the provenance"]
    try:
        validate_replay_file(
            path, expected_replay_sha256=expected["replay_sha256"], replay_source=expected["replay_source"],
            net_sha256=expected["net_sha256"], scenario_seed=expected["scenario_seed"],
            sumo_replicate=expected["sumo_replicate"], manifest_sha256=manifest.manifest_hash())
    except MultimapValidationError as error:
        problems += error.problems
    return problems


def _interface_problems(provenance: Mapping[str, Any], result: Mapping[str, Any], expected: Mapping[str, Any],
                        checkpoint: Optional[Mapping[str, Any]]) -> List[str]:
    """What the controller read, and when it could act."""
    from core.route_authority import LEGACY_CADENCE, rules_for_bundle
    from core.run_config import ModelInterfaceConfig
    extra, arm, problems = provenance["extra"], expected["arm"], []
    interface = dict(extra["run_config"]["interface"])
    table: Dict[str, Any] = {}
    if arm in LEARNED_ARMS:
        if checkpoint is None:
            return ["arm {} needs the expected checkpoint".format(arm)]
        problems += _differences("provenance", extra, {name: checkpoint[name] for name in (
            "checkpoint_sha256", "saved_interface_hash", "expected_runtime_interface_hash", "training_net_sha256",
            "recipe_hash", "recipe_identity", "completion_sha256", "train_seed")})
        # Hashed from the file after the run, apart from the hash of the loaded policy above.
        problems += _differences("provenance file_hashes", provenance["file_hashes"], {
            "checkpoint": checkpoint["checkpoint_sha256"]})
        problems += _differences("expected checkpoint", checkpoint, {
            "checkpoint_sha256": expected["checkpoint_sha256"], "eval_net_sha256": expected["net_sha256"],
            "include_signal_delay": bool(expected["include_signal_delay"])})
        saved = checkpoint["saved_edge_embeddings"]
        table = expected_embedding_table(saved, checkpoint["eval_passenger_edges"], checkpoint["edge_embedding_dim"])
        digest = edge_embeddings_sha256(table)
        if digest != checkpoint["expected_edge_embeddings_sha256"]:
            problems.append("expected checkpoint: shared edges are not unchanged or new edges are not ID-derived")
        for name, found in (("provenance", extra), ("result", result)):
            problems += _differences(name, found, {"edge_embeddings_sha256": digest})
        if extra["interface_hash"] != checkpoint["expected_runtime_interface_hash"]:
            problems.append("interface_hash is {}, expected runtime interface {}".format(
                extra["interface_hash"], checkpoint["expected_runtime_interface_hash"]))
        rules = rules_for_bundle(expected["finalist"])
        if (rules.first_meaningful_branch, rules.switch_gain_s > 0) != (
                checkpoint["first_meaningful_branch"], checkpoint["f3_cadence"]):
            problems.append("finalist {} does not have the rules of the checkpoint".format(expected["finalist"]))
    elif checkpoint is not None or provenance["file_hashes"].get("checkpoint") is not None:
        problems.append("arm {} must not have a checkpoint".format(arm))
    delay = bool(expected["include_signal_delay"]) and arm in (*LIVE_ETA_ARMS, *LEARNED_ARMS)
    if not _same(interface.get("include_signal_delay"), delay):
        problems.append("include_signal_delay of the interface is {!r}, expected {!r}".format(
            interface.get("include_signal_delay"), delay))
    wanted = None if arm in FIXED_ROUTE_ARMS else asdict(
        rules_for_bundle(expected["finalist"]) if arm in BUNDLE_ARMS else LEGACY_CADENCE)
    for name, found in (("provenance", extra), ("result", result)):
        if not _same(found.get("rules"), wanted):
            problems.append("{}: rules are not those of {} with finalist {}".format(name, arm, expected["finalist"]))
    digest = ModelInterfaceConfig.from_dict(dict(interface, edge_embeddings=table)).interface_hash()
    if not digest == extra["interface_hash"] == result["interface_hash"] == provenance["config_hashes"]["interface"]:
        problems.append("interface_hash does not match the recorded interface")
    return problems


# Restored by rebuild_ledger. stalled_seconds and last_edge need the state of every step.
_REBUILT_ROW_FIELDS = (
    "vehicle_class", "stratum", "origin_edge", "destination_edge", "scheduled_depart", "departed_at", "exit_time",
    "outcome", "cost", "cost_ts1", "cost_ts2", "teleport_starts", "teleport_reasons", "arrival_edge")


def _ledger_problems(run_dir: Path, manifest, provenance: Mapping[str, Any], result: Mapping[str, Any],
                     expected: Mapping[str, Any]) -> List[str]:
    from core.provenance import trip_ledger_sha256
    from core.trip_ledger import LedgerIntegrityError
    saved = _read_json(run_artifact_paths(run_dir)["ledger"])
    summary, problems = saved["summary"], []
    if saved["summary"]["problems"] or result["problems"]:
        return ["TripLedger integrity: {}".format([*saved["summary"]["problems"], *result["problems"]])]
    if not provenance["trip_ledger_sha256"] == result["trip_ledger_sha256"] == trip_ledger_sha256():
        problems.append("core/trip_ledger.py is not the code that scored this run")
    digest = manifest.manifest_hash()
    for name, found in (("trip_ledger.json", summary), ("provenance", provenance["extra"]), ("result", result)):
        problems += _differences(name, found, {"manifest_sha256": digest})

    events, horizon = read_events(run_dir), float(expected["horizon"])
    failures = sum(1 for event in events if event["kind"] == "route_failed")
    if not _same(result.get("route_failures"), failures):
        problems.append("result: route_failures is {!r}, the events have {}".format(
            result.get("route_failures"), failures))
    wrong_time = _final_time_problems(result.get("final_time"), horizon, events)
    if wrong_time:  # The ledger cannot be closed at this time.
        return problems + wrong_time
    ledger, event_hash = rebuild_ledger(run_dir, manifest, horizon, float(result["final_time"]), events)
    try:
        ledger.require_integrity()
    except LedgerIntegrityError as error:
        return problems + ["TripLedger integrity of the rebuilt ledger: {}".format(error)]
    for name, found in (("provenance", provenance), ("result", result)):
        if found["event_hash"] != event_hash:
            problems.append("event_hash of {} does not match the events".format(name))
    if not re.fullmatch(r"[0-9a-f]{64}", str(result["trajectory_hash"])) or (
            result["trajectory_hash"] != provenance["trajectory_hash"]):
        problems.append("trajectory_hash differs between provenance and result")

    rows, rebuilt = {row["vehicle_id"]: row for row in saved["trips"]}, {r["vehicle_id"]: r for r in ledger.rows()}
    if len(rows) != len(saved["trips"]) or set(rows) != set(rebuilt):
        problems.append("trip_ledger.json does not have the trips of the manifest")
    else:
        wrong = [(vid, field) for vid, row in rebuilt.items() for field in _REBUILT_ROW_FIELDS
                 if not _same(rows[vid][field], row[field])]
        if wrong:
            problems.append("trip_ledger.json: {} values are not those of TripLedger.cost(), e.g. {}".format(
                len(wrong), wrong[:3]))
        endpoints = ledger.endpoints()
        endpoints["stalled_veh_s"] = math.fsum(
            row["stalled_seconds"] for row in rows.values() if row["vehicle_class"] == "controlled")
        for name, value in endpoints.items():
            found = result.get(name)
            same = _same(found, value) or (name == "stalled_veh_s" and isinstance(found, (int, float))
                                           and not isinstance(found, bool) and math.isclose(found, value, rel_tol=1e-9))
            if not same:
                problems.append("result: {} is {!r}, TripLedger.endpoints() gives {!r}".format(name, found, value))
        if not _same(result["controlled_outcomes"], ledger.summary()["controlled"]["outcomes"]):
            problems.append("result: controlled_outcomes do not match the ledger")
    return problems


def _monitor_problems(monitor: Mapping[str, Any]) -> List[str]:
    """The counters of ``monitor.json`` need their own check: the other records are compared with them."""
    greens = monitor["live_conflicting_greens"]
    problems = ["monitor.json: {} is {!r}, expected an integer that is not negative".format(name, value)
                for name, value in (("live_conflicting_greens.count", greens["count"]),
                                    ("live_conflicting_greens.yielding_count", greens["yielding_count"]),
                                    ("identical_reinstalls", monitor["identical_reinstalls"]))
                if not is_integer(value) or value < 0]
    wrong = [entry.get("accepted") for entry in monitor["route_change_log"]
             if not isinstance(entry.get("accepted"), bool)]
    if wrong:
        problems.append("monitor.json: accepted must be true or false in the route_change_log, got {!r}".format(wrong[:3]))
    return problems


def _validate_run(run_dir: Path, expected: Mapping[str, Any], checkpoint: Optional[Mapping[str, Any]]) -> List[str]:
    from core.demand_manifest import DemandManifest, route_hashes
    paths = run_artifact_paths(run_dir)
    names = [os.path.basename(paths[key]) for key in (
        "provenance", "ledger", "manifest", "tripinfo", "message_log", "error_log", "routes", "trips", "sumocfg")]
    missing = [name for name in (*names, RESULT, COLLISIONS, MONITOR) if not (run_dir / name).is_file()]
    if not Path(paths["journal"]).is_file() and not (run_dir / EVENTS_ARCHIVE).is_file():
        missing.append("events.jsonl")
    if missing:
        return ["missing files: {}".format(", ".join(sorted(missing)))]
    provenance, result = _read_json(paths["provenance"]), _read_json(run_dir / RESULT)
    manifest = DemandManifest.load(paths["manifest"])
    extra = provenance["extra"]

    problems = _command_problems(provenance, expected, run_dir)
    problems += _identity_problems(result, expected, manifest, checkpoint)
    problems += _replay_problems(provenance, expected, manifest)
    if checkpoint is not None:
        problems += ["expected checkpoint: {}".format(problem) for problem in promotion_problems(checkpoint)]
    net = expected["net_sha256"]
    for where, found in (("file_hashes", provenance["file_hashes"].get("net")),
                         ("protocol", extra["run_config"]["protocol"]["net_sha256"]),
                         ("demand manifest", manifest.net_sha256), ("run key", extra["multimap_run_key"]["net_sha256"])):
        if found != net:
            problems.append("net_sha256 of the {} is {}, expected {}".format(where, found, net))
    if checkpoint is not None and checkpoint["eval_net_sha256"] != net:
        problems.append("the expected checkpoint was described for another net")

    settings = {name: expected[name] for name in _SPEC_FIELDS}
    settings["spawn_interval"] = float(settings["spawn_interval"])  # 1 and 1.0 are the same run, also in its key.
    for where, found in (("provenance", extra["spec"]), ("result", result["spec"])):
        problems += _differences("spec of " + where, found, settings)
    key = run_key_of(expected)
    for where, found in (("provenance", extra), ("result", result)):
        if not _same(found["multimap_run_key"], key.to_dict()) or found["run_id"] != key.run_id():
            problems.append("multimap_run_key of {} is not that of the expected run".format(where))
    problems += _differences("protocol", extra["run_config"]["protocol"], {
        "horizon": expected["horizon"], "time_to_teleport": expected["time_to_teleport"],
        "backend": expected["backend"], "teleport_policy": "cap"})
    if provenance["backend"] != expected["backend"]:
        problems.append("backend is {!r}, expected {!r}".format(provenance["backend"], expected["backend"]))
    if not _same(manifest.scenario_seed, expected["scenario_seed"]):
        problems.append("the demand has scenario seed {}".format(manifest.scenario_seed))
    if (len(manifest.controlled), len(manifest.background)) != (expected["controlled"], expected["background"]):
        problems.append("the manifest has {} controlled and {} background trips, expected {} and {}".format(
            len(manifest.controlled), len(manifest.background), expected["controlled"], expected["background"]))

    # The deadlines are not in the run directory, so their hash is only compared between files.
    routes = route_hashes(paths["routes"], {t.vehicle_id: 0.0 for t in manifest.controlled})
    if provenance["file_hashes"].get("routes") != sha256_file(paths["routes"]):
        problems.append("routes.rou.xml is not the file that was simulated")
    for name, value in routes.items():
        value = extra.get(name) if name == "controlled_deadlines_sha256" else value
        for where, found in (("provenance", extra), ("result", result)):
            problems += _differences(where, found, {name: value})

    problems += _interface_problems(provenance, result, expected, checkpoint)
    problems += _ledger_problems(run_dir, manifest, provenance, result, expected)

    monitor = _read_json(run_dir / MONITOR)
    malformed = _monitor_problems(monitor)
    if malformed:  # Nothing can be compared with them.
        return problems + malformed
    counts = {"collision_count": count_collisions(run_dir / COLLISIONS),
              "hard_braking_count": len(monitor["step_hard_braking_events"]),
              "live_conflicting_greens": monitor["live_conflicting_greens"]["count"],
              "route_change_log_summary": summarize_route_changes(
                  monitor["route_change_log"], monitor["identical_reinstalls"])}
    for where, found in (("provenance", extra), ("result", result)):
        problems += _differences(where, found, counts)
    if expected["arm"] == "FR-len" and (monitor["route_change_log"] or monitor["identical_reinstalls"]):
        problems.append("FR-len gave route commands")
    return problems


def summarize_route_changes(log: Sequence[Mapping[str, Any]], identical_reinstalls: int) -> Dict[str, int]:
    return {"changes": len(log), "accepted": sum(1 for entry in log if entry["accepted"]),
            "vehicles": len({entry["vehicle_id"] for entry in log}), "identical_reinstalls": identical_reinstalls}


def validate_multimap_run(run_dir, expected_spec: Mapping[str, Any],
                          expected_checkpoint: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Check a finished run against what was planned, and return its ``result.json``.

    ``expected_spec`` is ``MultimapRunSpec.expected()``: the settings of the run and the hashes of its
    net, checkpoint and replay file. ``expected_checkpoint`` comes from ``describe_multimap_checkpoint`` on that net
    and is needed for a learned arm. Raises ``MultimapValidationError`` with everything that is wrong.
    """
    missing = [name for name in REQUIRED_SPEC_FIELDS if name not in expected_spec]
    if missing:
        raise MultimapValidationError("The expected spec has no {}".format(", ".join(missing)))
    wrong = number_problems(expected_spec)
    if wrong:  # The hashes and the key below would be those of another run.
        raise MultimapValidationError(["expected spec: {}".format(problem) for problem in wrong])
    run_dir = Path(run_dir)
    try:
        problems = _validate_run(run_dir, expected_spec, expected_checkpoint)
    except MultimapValidationError:
        raise
    except (OSError, EOFError, LookupError, TypeError, ValueError, RuntimeError, AttributeError,
            ET.ParseError) as error:
        raise MultimapValidationError("{} cannot be read: {!r}".format(run_dir, error)) from error
    if problems:
        raise MultimapValidationError(["{}: {}".format(run_dir.name, problem) for problem in problems])
    return _read_json(run_dir / RESULT)


# --------------------------------------------------------------------------
# Demand
# --------------------------------------------------------------------------
def _duplicates(ids: Iterable[str]) -> List[str]:
    return sorted(vehicle_id for vehicle_id, n in Counter(ids).items() if n > 1)


def _strict_duarouter(net_path, trips: Path, root) -> Tuple[Dict[str, Tuple[str, ...]], List[str], List[str]]:
    """Route a copy of the trips without --ignore-errors and --no-warnings.

    Returns the routes, the problems and the warnings.
    """
    import sumolib
    from core.demand_manifest import read_routes
    env = multimap_worker_env(root)
    with tempfile.TemporaryDirectory(prefix="duarouter_", dir=env["TMPDIR"]) as directory:
        copy, net_copy = os.path.join(directory, "trips.xml"), os.path.join(directory, "net.net.xml")
        output = os.path.join(directory, "strict.rou.xml")
        shutil.copyfile(trips, copy)
        shutil.copyfile(net_path, net_copy)
        done = subprocess.run([sumolib.checkBinary("duarouter"), "-n", net_copy, "-r", copy, "-o", output,
                               "--begin", "0", "--no-step-log"], capture_output=True, text=True, env=env, cwd=directory)
        warnings = [line for line in (done.stdout + "\n" + done.stderr).splitlines() if line.startswith("Warning")]
        if done.returncode != 0:
            return {}, ["strict duarouter failed with code {}: {}".format(
                done.returncode, done.stderr.strip()[-500:])], warnings
        rows = read_routes(output)
        twice = _duplicates(row.vehicle_id for row in rows)
        failures = ["strict duarouter wrote duplicate IDs: {}".format(twice[:3])] if twice else []
        return {row.vehicle_id: row.edges for row in rows}, failures, warnings


def _is_reverse(net, origin: str, destination: str) -> bool:
    """The destination is the other direction of the origin's street."""
    if destination == "-" + origin or origin == "-" + destination:
        return True
    a, b = net.getEdge(origin), net.getEdge(destination)
    return a.getFromNode() is b.getToNode() and a.getToNode() is b.getFromNode()


def reverse_edge_audit(net, trips: Iterable[Tuple[str, str, Sequence[str]]]) -> Dict[str, Any]:
    """Trips that end on the other direction of the street they start on, from ``(origin, destination, route)``.

    They are only counted. The detour ratio is the length of the route over that of the two edges alone,
    which is what a U-turn at the end of the origin would drive.
    """
    total, ratios = 0, []
    for origin, destination, route in trips:
        total += 1
        if origin != destination and _is_reverse(net, origin, destination):
            shortest = net.getEdge(origin).getLength() + net.getEdge(destination).getLength()
            ratios.append(sum(net.getEdge(edge).getLength() for edge in route) / shortest)
    return {"trips": total, "count": len(ratios), "mean_detour_ratio": math.fsum(ratios) / len(ratios) if ratios else None}


def reconcile_two_chain_demand(run_dir, net_path, expected_controlled: int, expected_background: int,
                               run_strict_duarouter: bool = True, root=MULTIMAP_ROOT) -> Dict[str, Any]:
    """Follow every requested trip from the request to the ledger. Raises ``MultimapValidationError``.

    Background: trip file, a strict second ``duarouter`` pass, route file, manifest, ledger. Controlled:
    manifest, full initial route in the route file, ledger. Every file must have exactly the same IDs, each
    once. ``root`` holds the temporary copies.
    """
    wrong = ["{} must be an integer of at least {}, got {!r}".format(name, least, value)
             for name, value, least in (("expected_controlled", expected_controlled, 1),
                                        ("expected_background", expected_background, 0))
             if not is_integer(value) or value < least]
    if wrong:
        raise MultimapValidationError(wrong)
    try:
        report, problems = _reconcile(
            Path(run_dir), net_path, expected_controlled, expected_background, run_strict_duarouter, root)
    except (MultimapValidationError, MultimapContainmentError):
        raise
    except (OSError, LookupError, TypeError, ValueError, ET.ParseError) as error:
        raise MultimapValidationError("The demand of {} cannot be read: {!r}".format(run_dir, error)) from error
    if problems:
        raise MultimapValidationError(["{}: {}".format(Path(run_dir).name, problem) for problem in problems])
    return report


def _reconcile(run_dir: Path, net_path, expected_controlled: int, expected_background: int, strict: bool, root):
    from core.demand_manifest import (
        BACKGROUND, CONTROLLED, DemandManifest, load_net, passenger_connections, passenger_edges, read_requested_trips,
        read_routes)
    paths, net, problems = run_artifact_paths(run_dir), load_net(net_path), []
    manifest = DemandManifest.load(paths["manifest"])
    if manifest.net_sha256 != sha256_file(net_path):
        problems.append("the demand was made on another net")
    requested = read_requested_trips(paths["trips"])
    route_rows = read_routes(paths["routes"])
    routes = {row.vehicle_id: row for row in route_rows}
    ledger_rows = _read_json(paths["ledger"])["trips"]
    ledger = {row["vehicle_id"]: row for row in ledger_rows}
    follows = {edge.getID(): {c.getTo().getID() for c in passenger_connections(edge)} for edge in passenger_edges(net)}

    def check(name, problems_of):
        """``problems_of``: vehicle ID and what is wrong."""
        if problems_of:
            problems.append("{} for {} trips, e.g. {}".format(name, len(problems_of), problems_of[:3]))

    def drives(name, route, origin, destination):
        # randomTrips.py also draws background trips that end on their first edge.
        shortest = 1 if name == BACKGROUND and origin == destination else 2
        return (route is not None and len(route.edges) >= shortest and route.edges[0] == origin
                and route.edges[-1] == destination
                and all(b in follows.get(a, ()) for a, b in zip(route.edges, route.edges[1:])))

    for name, trips, expected in ((CONTROLLED, manifest.controlled, expected_controlled),
                                  (BACKGROUND, manifest.background, expected_background)):
        if len(trips) != expected:
            problems.append("{} chain: {} trips in the manifest, expected {}".format(name, len(trips), expected))
        check("{} chain: not routed".format(name), [t.vehicle_id for t in trips if not t.routed])
        check("{} chain: no full route from origin to destination in the route file".format(name), [
            t.vehicle_id for t in trips if t.routed and not drives(
                name, routes.get(t.vehicle_id), t.origin_edge, t.destination_edge)])
        check("{} chain: departure in the route file differs".format(name), [
            t.vehicle_id for t in trips if t.vehicle_id in routes
            and abs(routes[t.vehicle_id].depart - t.scheduled_depart) > 1e-9])
        check("{} chain: the ledger has another class, departure, origin or destination".format(name), [
            t.vehicle_id for t in trips if t.vehicle_id not in ledger or tuple(ledger[t.vehicle_id][k] for k in (
                "vehicle_class", "scheduled_depart", "origin_edge", "destination_edge")) != (
                    name, t.scheduled_depart, t.origin_edge, t.destination_edge)])
    # The dictionaries above keep one row of each ID, so duplicates are looked for in the rows.
    known, asked = {t.vehicle_id for t in manifest.trips}, {t["id"] for t in requested}
    for name, ids in (("trip file", [t["id"] for t in requested]), ("manifest", [t.vehicle_id for t in manifest.trips]),
                      ("route file", [row.vehicle_id for row in route_rows]),
                      ("ledger", [row["vehicle_id"] for row in ledger_rows])):
        check("duplicate IDs in the {}".format(name), _duplicates(ids))
    check("vehicles outside of the manifest", sorted((set(routes) | set(ledger)) - known))
    check("trips of the manifest that the route file does not have", sorted(known - set(routes)))
    check("trips of the manifest that the ledger does not have", sorted(known - set(ledger)))
    check("background chain: trips only in the trip file or only in the manifest", sorted(
        asked ^ {t.vehicle_id for t in manifest.background}))
    if len(route_rows) != expected_controlled + expected_background:
        problems.append("{} vehicles in the route file, expected {}".format(
            len(route_rows), expected_controlled + expected_background))

    if len(requested) != expected_background:
        problems.append("background chain: {} trips in the trip file, expected {}".format(
            len(requested), expected_background))
    found = {t.vehicle_id: (t.scheduled_depart, t.origin_edge, t.destination_edge) for t in manifest.background}
    check("background chain: the manifest does not have the requested trip", [
        t["id"] for t in requested if found.get(t["id"]) != (t["depart"], t["origin"], t["destination"])])
    warnings: List[str] = []
    if strict and requested:
        strict_routes, failures, warnings = _strict_duarouter(net_path, Path(paths["trips"]), root)
        problems += ["background chain: {}".format(failure) for failure in failures]
        if not failures:
            check("background chain: vehicles only in the strict duarouter pass or only in the trip file", sorted(
                asked ^ set(strict_routes)))
            check("background chain: the strict duarouter pass gives no or another route", [
                t["id"] for t in requested if t["id"] not in routes
                or strict_routes.get(t["id"]) != routes[t["id"]].edges])

    routed = {name: [(t.origin_edge, t.destination_edge, routes[t.vehicle_id].edges) for t in trips
                     if t.vehicle_id in routes]
              for name, trips in ((CONTROLLED, manifest.controlled), (BACKGROUND, manifest.background))}
    return {
        "controlled": len(manifest.controlled), "background": len(manifest.background),
        "strict_duarouter": bool(strict and requested), "strict_duarouter_warnings": warnings,
        "same_edge_background": sum(1 for t in manifest.background if t.origin_edge == t.destination_edge),
        "repeated_edge_routes": sum(1 for r in routes.values() if len(set(r.edges)) != len(r.edges)),
        "reverse_edge_trips": {name: reverse_edge_audit(net, trips) for name, trips in routed.items()}}, problems


# --------------------------------------------------------------------------
# Archive of the event journal
# --------------------------------------------------------------------------
EVENTS_ARCHIVE, EVENTS_ARCHIVE_MANIFEST = "events.jsonl.gz", "events_archive_manifest.json"


class EventsArchiveError(MultimapValidationError):
    """The compressed journal is missing, damaged or not that of the raw file."""


def _sha256_of_gzip(path) -> Tuple[str, int]:
    """SHA-256 and size of the decompressed content, read in blocks."""
    digest, size = hashlib.sha256(), 0
    try:
        with gzip.open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                size += len(chunk)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        raise EventsArchiveError("{} cannot be decompressed: {!r}".format(path, error)) from error
    return digest.hexdigest(), size


def archive_events_jsonl(run_dir, root=MULTIMAP_ROOT) -> Dict[str, Any]:
    """Replace ``events.jsonl`` by ``events.jsonl.gz`` and return the manifest of the archive.

    The raw file is deleted last, after the archive was read back and both files are on the disk. A
    call that was interrupted can simply be repeated.
    """
    run_dir = require_inside_multimap_root(run_dir, root)
    raw, archive = run_dir / "events.jsonl", run_dir / EVENTS_ARCHIVE
    manifest_path = run_dir / EVENTS_ARCHIVE_MANIFEST
    for path in (raw, archive, manifest_path):
        require_inside_multimap_root(path, root)
    if not raw.exists():
        return verify_events_archive(run_dir)
    raw_sha256, raw_bytes = sha256_file(raw), raw.stat().st_size
    if archive.exists():  # Interrupted before the raw file was deleted.
        manifest = verify_events_archive(run_dir)
        if manifest["raw_sha256"] != raw_sha256:
            raise EventsArchiveError("{} is not the archive of {}".format(archive, raw))
    else:
        with _staged_file(archive, root) as (target, temporary):
            with open(raw, "rb") as source, gzip.GzipFile("", "wb", 6, target, mtime=0) as packed:
                shutil.copyfileobj(source, packed, 1 << 20)  # No name or time: same bytes every time.
            target.flush()
            os.fsync(target.fileno())
            if _sha256_of_gzip(temporary) != (raw_sha256, raw_bytes):
                raise EventsArchiveError("The archive of {} does not reproduce it".format(raw))
            manifest = {"version": 1, "codec": "gzip", "level": 6, "raw_name": raw.name, "raw_sha256": raw_sha256,
                        "raw_bytes": raw_bytes, "gz_name": archive.name, "gz_sha256": sha256_file(temporary),
                        "gz_bytes": temporary.stat().st_size}
            write_atomic(manifest_path, json.dumps(manifest, indent=1).encode("utf-8"), root)
            require_inside_multimap_root(archive, root)
            os.replace(temporary, archive)
        _fsync_directory(run_dir)
    if sha256_file(raw) != raw_sha256:
        raise EventsArchiveError("{} changed while it was archived".format(raw))
    raw.unlink()
    _fsync_directory(run_dir)
    return manifest


def verify_events_archive(run_dir) -> Dict[str, Any]:
    """Read the whole archive and compare it with its manifest. Raises ``EventsArchiveError``."""
    archive, manifest_path = Path(run_dir) / EVENTS_ARCHIVE, Path(run_dir) / EVENTS_ARCHIVE_MANIFEST
    try:
        manifest = _read_json(manifest_path)
        expected = manifest["gz_sha256"], manifest["gz_bytes"], (manifest["raw_sha256"], manifest["raw_bytes"])
        found = sha256_file(archive), archive.stat().st_size
    except (OSError, ValueError, LookupError, TypeError) as error:
        raise EventsArchiveError("The events archive of {} cannot be read: {!r}".format(run_dir, error)) from error
    if found != expected[:2]:
        raise EventsArchiveError("{} does not match its manifest".format(archive))
    if _sha256_of_gzip(archive) != expected[2]:
        raise EventsArchiveError("{} does not decompress to the recorded events".format(archive))
    return manifest
