"""Where a training run writes, and the claim that keeps other runs out.

A run owns its checkpoints, the records named after them and, with the junction executor,
its runtime directory. ``claim_outputs`` reserves all of it before the first write: every
output has a marker next to it, ``<output>.run_claim``, so two runs that share any output
want the same marker. The run keeps its markers locked while it is going, and nobody can
take them then, not even with overwrite. Afterwards the markers stay, so a later run
cannot replace a finished or a crashed one unless it is told to overwrite it.

This module must not import TraCI: train_rl.py uses it before it chooses the backend.
"""

import errno
import fcntl
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from core.provenance import sha256_file

CLAIM_SUFFIX = ".run_claim"
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class OutputClaimError(RuntimeError):
    """The outputs of this run belong to another one."""


def network_path(sumocfg_path: str) -> str:
    """The network of a SUMO config, which is relative to the config."""
    node = ET.parse(sumocfg_path).getroot().find(".//net-file")
    if node is None or not node.get("value"):
        raise ValueError("No net-file in {}".format(sumocfg_path))
    return os.path.join(os.path.dirname(sumocfg_path), node.get("value"))


def run_directory(runs_root: str, sumocfg_path: str, run_name: str, seed: Optional[int]) -> str:
    """``<runs_root>/<first 8 characters of the network hash>/<run_name>/seed<seed>``."""
    if not _RUN_NAME.fullmatch(run_name):
        raise ValueError("A run name has only letters, digits, '.', '_' and '-', and starts with a letter or "
                         "digit, got {!r}".format(run_name))
    map8 = sha256_file(network_path(sumocfg_path))[:8]
    return os.path.join(runs_root, map8, run_name, "seed{}".format(seed or 0))


def default_best_path(model_output: str) -> str:
    root, ext = os.path.splitext(model_output)
    return root + ".best" + ext if ext else model_output + ".best"


def matched_records(model_output: str) -> Dict[str, str]:
    """Records of the matched executor. All are named after the checkpoint."""
    root = os.path.splitext(model_output)[0]
    return {
        "episodes": root + ".clean_episodes.csv",
        "eval": root + ".clean_frozen_eval.csv",
        "provenance": root + ".clean_provenance.jsonl",
        "failed_runs": root + ".clean_runs",
    }


def runtime_config_path(sumocfg_path: str, fast_mode: bool) -> str:
    """What ``build_runtime_sumocfg(sumocfg_path, fast_mode)`` returns, without writing it."""
    path = os.path.abspath(sumocfg_path)
    return os.path.splitext(path)[0] + ".fast.sumocfg" if fast_mode else path


# Written by an unnamed junction run but never deleted by it: the first is an input of the config too.
KEPT_RECORDS = ("route_file", "trips_file")

# The only outputs that are directories. Any other one is a file, and a directory in its place is never deleted.
DIR_RECORDS = frozenset({"failed_runs", "runtime"})

# The <output> options of SUMO 1.27.0 that name a file to write, with their synonyms (sumo --save-template stdout).
# Any other option there is a setting, or a file that SUMO reads (*.input-file).
SUMO_OUTPUT_FILE_TAGS = frozenset({
    "netstate-dump", "ndump", "netstate", "netstate-output",
    "emission-output", "battery-output", "elechybrid-output",
    "chargingstations-output", "overheadwiresegments-output", "substations-output",
    "fcd-output", "person-fcd-output", "person-fcd",
    "full-output", "queue-output", "vtk-output", "amitran-output",
    "summary-output", "summary", "person-summary-output",
    "tripinfo-output", "tripinfo", "personinfo-output", "personinfo",
    "vehroute-output", "vehroutes", "personroute-output", "personroutes",
    "link-output", "railsignal-block-output", "railsignal-vehicle-output",
    "bt-output", "lanechange-output", "stop-output", "collision-output",
    "edgedata-output", "lanedata-output", "statistic-output", "statistics-output",
    "deadlock-output", "save-state.prefix", "save-state.files",
    "pedestrian.jupedsim.wkt", "pedestrian.jupedsim.py",
})

# Values of those options that are not files. SUMO knows exactly these spellings.
SUMO_STREAMS = frozenset({"stdout", "STDOUT", "stderr", "STDERR", "-", "/dev/null", "nul", "NUL"})

# Where SUMO puts the suffix: before the trailing extensions, which have at most four characters each.
_SUMO_EXTENSIONS = re.compile(r"(?:\.[^.]{0,4})*\Z")


def sumo_output_files(tag: str, value: Optional[str]) -> List[str]:
    """The files that an ``<output>`` option names, as written there. Empty for settings and streams."""
    if tag not in SUMO_OUTPUT_FILE_TAGS:
        return []
    files = (value or "").split(",") if tag == "save-state.files" else [value or ""]
    return [path for path in map(str.strip, files) if path and path not in SUMO_STREAMS]


# SUMO replaces these in file names and affixes, always by text without a path. Other names in ${} are
# environment variables, which may hold any path.
_SAFE_SUBSTITUTIONS = re.compile(r"\$\{(?:PID|LOCALTIME|UTC)\}")


def isolate_sumo_outputs(root: ET.Element) -> None:
    """Drop the directories from the ``<output>`` files of an isolated run's SUMO config.

    SUMO resolves them against the config, so they go to the directory where it is. Raises ValueError if a
    file could still end up elsewhere, because of output-prefix, output-suffix or what SUMO substitutes.
    """
    def refuse_substitutions(tag, value):
        # SUMO replaces ~ by $HOME and decodes %2F to a slash and %24 to a dollar sign, though not everywhere.
        if "$" in _SAFE_SUBSTITUTIONS.sub("", value) or "%" in value or "~" in value:
            raise ValueError("Isolated run cannot use {} {!r}: SUMO may replace the variable, ~ or %XX by a "
                             "path".format(tag, value))

    for node in root.iterfind("output/*"):
        value = node.get("value") or ""
        if node.tag in ("output-prefix", "output-suffix"):
            if any(part in value for part in ("/", "\\", os.sep, "..")):
                raise ValueError("Isolated run cannot use path-traversing output-prefix/output-suffix {!r}".format(value))
            refuse_substitutions(node.tag, value)
        names = [os.path.basename(path) for path in sumo_output_files(node.tag, value)]
        for name in names:
            if name in ("", ".", ".."):
                raise ValueError("Isolated run cannot use {} {!r}: it names no file".format(node.tag, value))
            refuse_substitutions(node.tag, name)
        if names:
            node.set("value", ",".join(names))


def _apply_sumo_output_affixes(path: str, prefix: str, suffix: str) -> str:
    """The file SUMO 1.27.0 writes for ``path`` with this output-prefix and output-suffix.

    With ``px_`` and ``_sx``: sub/d.xml -> sub/px_d_sx.xml, d.xml.gz -> px_d_sx.xml.gz, but
    trips.trips.xml -> px_trips.trips_sx.xml since ".trips" is too long for an extension.
    """
    directory, name = os.path.split(path)
    end = _SUMO_EXTENSIONS.search(name).start()
    return os.path.join(directory, prefix + name[:end] + suffix + name[end:])


def junction_records(model_output: str, sumocfg_path: str, isolated_dir: Optional[str],
                     fast_mode: bool = True, decision_debug_csv: Optional[str] = None) -> Dict[str, str]:
    """Records of the junction executor: in the run's own runtime directory, or without one next to the
    config. The latter are shared by all such runs, which therefore exclude each other.

    ``decision_debug_csv`` is relative to the same directory. An absolute one may be shared even by
    isolated runs. Fast mode does not write it.

    Raises ValueError if SUMO would write files that the records do not cover."""
    root, ext = os.path.splitext(model_output)
    records = {"frozen_eval_model": root + ".frozen_eval_current" + ext}
    directory = os.path.dirname(sumocfg_path)
    if isolated_dir:
        directory = records["runtime"] = os.path.join(isolated_dir, "runtime")
        if not fast_mode:  # Only a check here, so that a bad config is refused before anything is claimed.
            isolate_sumo_outputs(ET.parse(sumocfg_path).getroot())
    records["episodes"] = os.path.join(directory, "rl_episode_metrics.csv")
    records["eval"] = os.path.join(directory, "rl_frozen_eval_metrics.csv")
    if not isolated_dir:
        _add_shared_records(records, sumocfg_path, directory, fast_mode)
    if decision_debug_csv and not fast_mode:
        records["decision_debug_csv"] = os.path.join(directory, decision_debug_csv)
    return records


def _add_shared_records(records: Dict[str, str], sumocfg_path: str, directory: str, fast_mode: bool) -> None:
    """What a junction run without a directory of its own writes next to the config."""
    root = ET.parse(sumocfg_path).getroot()
    node = root.find(".//route-files")
    if node is None or not node.get("value"):
        raise ValueError("No route-files in {}".format(sumocfg_path))
    records["route_file"] = os.path.join(directory, node.get("value"))
    records["trips_file"] = os.path.abspath("trips.trips.xml")  # The demand generator uses the working directory.
    if fast_mode:
        records["runtime_sumocfg"] = runtime_config_path(sumocfg_path, True)
        return  # That config has no outputs.
    nodes = list(root.iterfind("output/*"))
    options = [(node.tag, node.get("value") or "") for node in nodes]  # A tag may occur more than once.
    _refuse_unpredictable_outputs(options)
    # SUMO ignores an empty duplicate, and does not start if two have a value.
    prefix, suffix = (([value for tag, value in options if tag == affix and value] or [""])[-1]
                      for affix in ("output-prefix", "output-suffix"))
    files = {"tripinfo": "trips.trips.xml"}  # From the command line, but with prefix and suffix too.
    for i, node in enumerate(nodes):
        for j, value in enumerate(sumo_output_files(node.tag, node.get("value"))):
            files["sumo_output_{}".format(i) + ("_{}".format(j) if j else "")] = value
    known = set(map(os.path.realpath, records.values()))
    for name, value in files.items():
        path = _apply_sumo_output_affixes(os.path.join(directory, value), prefix, suffix)
        if os.path.realpath(path) not in known:
            known.add(os.path.realpath(path))
            records[name] = path


def _refuse_unpredictable_outputs(options: Iterable[Tuple[str, str]]) -> None:
    """Raise ValueError if SUMO would write files whose names are not known before the run.

    ``options`` are the (tag, value) pairs of the config. Every occurrence of a tag is checked."""
    options = list(options)

    def values(name):
        return [value for tag, value in options if tag == name and value.strip()]

    prefixes, suffixes = values("output-prefix"), values("output-suffix")
    if any("TIME" in prefix for prefix in prefixes) or values("output.compression") \
            or any(part in affix for affix in prefixes + suffixes for part in ("/", "\\", os.sep, "..")):
        raise ValueError(
            "Unnamed non-fast junction runs cannot use dynamic/path-altering SUMO output options (output-prefix with "
            "TIME/path, output-suffix with path, or output.compression); pass --run-name to isolate the run")
    files = [path for tag, value in options for path in sumo_output_files(tag, value)]
    if any(char in value for value in (*prefixes, *suffixes, *files) for char in "$%~"):
        raise ValueError(
            "Unnamed non-fast junction runs cannot use $, % or ~ in SUMO output options: SUMO replaces ${PID}, "
            "environment variables, ~ and %XX, so the file names are not known; pass --run-name to isolate the run")
    dynamic = [tag for tag in ("save-state.prefix", "vtk-output")
               if any(sumo_output_files(tag, value) for value in values(tag))]
    if any("TIME" in suffix for suffix in suffixes):
        dynamic.append("output-suffix with TIME")
    # SUMO has a default prefix for states. Periodic ones always use it, the others only without save-state.files.
    if any(value.strip() != "-1" for value in values("save-state.period")):
        dynamic.append("save-state.period")
    if values("save-state.times") and not values("save-state.files"):
        dynamic.append("save-state.times")
    if dynamic:
        raise ValueError(
            "Unnamed non-fast junction runs cannot use {}: SUMO puts a time in those file names; pass "
            "--run-name to isolate the run".format(", ".join(dynamic)))


def _all_outputs(model_output: str, best_model_output: str, records: Mapping[str, str]) -> List[str]:
    return [model_output, best_model_output, best_model_output + ".meta.json", *records.values()]


def directory_outputs(records: Mapping[str, str]) -> List[str]:
    """The outputs that are directories."""
    return [path for name, path in records.items() if name in DIR_RECORDS]


def _directories_in_place_of_files(outputs: Iterable[str], dir_outputs: Iterable[str]) -> List[str]:
    """File outputs where there is a directory, or a link to one."""
    allowed = set(map(_location, dir_outputs))
    return [path for path in outputs if os.path.isdir(path) and _location(path) not in allowed]


_DIRECTORY_MESSAGE = "Output path {} is a directory; refusing to overwrite a directory with a file"


def planned_outputs(model_output: str, best_model_output: str, records: Mapping[str, str]) -> List[str]:
    """Everything a run may write. Raises ValueError if two of its outputs are the same file, if a
    checkpoint is named like a claim or if there is a directory where a file should go."""
    for path in (model_output, best_model_output):
        if path.endswith(CLAIM_SUFFIX) or os.path.realpath(path).endswith(CLAIM_SUFFIX):
            raise ValueError("{} is not usable as a checkpoint: {} files mark the outputs of a run".format(
                path, CLAIM_SUFFIX))
    if os.path.realpath(model_output) == os.path.realpath(best_model_output):
        raise ValueError("The best checkpoint and the final one are the same file: {}".format(model_output))
    outputs = _all_outputs(model_output, best_model_output, records)
    reserved = outputs + claim_paths(model_output, best_model_output, records)
    if len({os.path.realpath(path) for path in reserved}) != len(reserved):
        raise ValueError("The checkpoint paths {} and {} collide with other outputs of the same run".format(
            model_output, best_model_output))
    directories = _directories_in_place_of_files(outputs, directory_outputs(records))
    if directories:
        raise ValueError(_DIRECTORY_MESSAGE.format(", ".join(directories)))
    return outputs


def _location(path: str) -> str:
    """Absolute path of the directory entry: links are followed except in the last part."""
    directory, name = os.path.split(os.path.abspath(path))
    return os.path.join(os.path.realpath(directory), name)


def claim_paths(model_output: str, best_model_output: str, records: Mapping[str, str]) -> List[str]:
    """One marker per output, in the order in which every run locks them.

    An output that is a link has two, since overwriting may replace the link or its target.
    """
    outputs = _all_outputs(model_output, best_model_output, records)
    claims = [name(path) + CLAIM_SUFFIX for path in outputs for name in (os.path.realpath, _location)]
    return sorted(dict.fromkeys(claims), key=os.path.realpath)


def refuse_existing(paths: Iterable[str]) -> None:
    existing = [path for path in paths if os.path.lexists(path)]
    if existing:
        raise OutputClaimError(
            "Another run already wrote or claimed: {}. Choose another --run-name or --model-output, or pass "
            "--overwrite to replace it".format(", ".join(existing)))


class RunClaim:
    """The locks of a run. ``release`` gives them up but leaves the markers on disk."""

    def __init__(self, fds: List[int], paths: List[str]):
        self._fds = list(fds)
        self.paths = list(paths)

    def release(self) -> None:
        while self._fds:
            os.close(self._fds.pop())

    def __enter__(self) -> "RunClaim":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


def _make_directories(directory: str) -> List[str]:
    """Create a directory and its parents. Returns those that were missing, outermost first."""
    missing: List[str] = []
    parent = directory
    while not os.path.lexists(parent):
        missing.insert(0, parent)
        parent = os.path.dirname(parent)
    os.makedirs(directory, exist_ok=True)
    return missing


def _lock_claim(path: str, overwrite: bool, new_directories: List[str]) -> Tuple[int, bool]:
    """Open and lock one marker. Returns its descriptor and whether this call created the file."""
    for _ in range(100):
        new_directories.extend(_make_directories(os.path.dirname(path)))
        created = True
        try:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
            except FileExistsError:
                if not overwrite:
                    raise OutputClaimError(
                        "Another run already claimed {}. Choose another --run-name or --model-output, or pass "
                        "--overwrite to replace it".format(path)) from None
                created = False
                fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)  # Not truncated: it may be in use.
        except FileNotFoundError:
            continue  # A run that gave up removed the directory it had made.
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A run that gave up may have deleted the file before we locked it. Then the lock is worthless.
            if os.path.exists(path) and os.path.samestat(os.fstat(fd), os.stat(path)):
                return fd, created
        except OSError as error:
            os.close(fd)
            if error.errno in (errno.EAGAIN, errno.EACCES):
                # Even if we created the file: whoever locked it first owns it now.
                raise OutputClaimError("Another active run currently holds the lock on {}. Wait until it ends or "
                                       "choose another --run-name or --model-output".format(path)) from None
            if error.errno != errno.ENOENT:
                raise
            continue
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    raise OutputClaimError("Could not claim {}: it keeps disappearing".format(path))


def _refuse_nested_runs(outputs: Iterable[str], own: set) -> None:
    """Refuse outputs inside the directory of another run, and directories with another run's outputs."""
    for output in map(os.path.realpath, outputs):
        parent = os.path.dirname(output)
        while parent != os.path.dirname(parent):
            if parent + CLAIM_SUFFIX not in own and os.path.lexists(parent + CLAIM_SUFFIX):
                raise OutputClaimError("{} is inside {}, which belongs to another run".format(output, parent))
            parent = os.path.dirname(parent)
        for directory, _, names in os.walk(output):
            for name in names:
                if name.endswith(CLAIM_SUFFIX) and os.path.join(directory, name) not in own:
                    raise OutputClaimError("{} contains outputs of another run: {}".format(
                        output, os.path.join(directory, name)))


def claim_outputs(claims: List[str], outputs: List[str], info: Mapping[str, Any], overwrite: bool = False,
                  dir_outputs: Iterable[str] = ()) -> RunClaim:
    """Reserve and lock ``outputs``, or raise OutputClaimError and leave everything as it was.

    With ``overwrite`` existing outputs are allowed, but not those of a run that is still going, and
    directories only if they are in ``dir_outputs``.
    """
    text = json.dumps(dict(info), sort_keys=True) + "\n"
    claims = sorted(dict.fromkeys(map(_location, claims)), key=os.path.realpath)
    own = set(claims)
    acquired_fds: List[int] = []
    newly_created: List[str] = []
    new_directories: List[str] = []

    def only_our_markers(path):
        """A directory that exists because a marker is in it."""
        path = os.path.realpath(path)
        return path in new_directories and all(os.path.join(path, name) in own for name in os.listdir(path))

    if not overwrite:  # Usually finds everything. What counts is the check under the locks.
        refuse_existing([*claims, *outputs])
    try:
        for path in claims:
            fd, created = _lock_claim(path, overwrite, new_directories)
            acquired_fds.append(fd)
            if created:
                newly_created.append(path)
        _refuse_nested_runs(outputs, own)
        if not overwrite:
            refuse_existing([path for path in outputs if not only_our_markers(path)])
        directories = _directories_in_place_of_files(outputs, dir_outputs)
        if directories:  # They may be newer than the plan of the run.
            raise OutputClaimError(_DIRECTORY_MESSAGE.format(", ".join(directories)))
        for fd in acquired_fds:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, text.encode("utf-8"))
    except BaseException:
        for path in newly_created:  # While they are still locked, so that nobody else can own them.
            os.unlink(path)
        for fd in acquired_fds:
            os.close(fd)
        for directory in reversed(new_directories):
            try:
                os.rmdir(directory)
            except OSError:
                pass  # Another run uses it by now.
        raise
    return RunClaim(acquired_fds, claims)


def purge_outputs(paths: Iterable[str], keep: Iterable[str] = (), dir_paths: Iterable[str] = ()) -> None:
    """Delete files, links and the directories in ``dir_paths``. Missing ones are fine.

    Raises OutputClaimError, before deleting anything, if another path is a directory.
    The markers in ``keep`` stay, and so do the directories they are in: deleting a locked
    marker would let another run create and lock a new one.
    """
    kept = set(map(_location, keep))
    directories = set(map(_location, dir_paths))
    paths = [path for path in map(_location, paths) if path not in kept]

    def check(path):
        if path not in directories and os.path.isdir(path) and not os.path.islink(path):
            raise OutputClaimError(_DIRECTORY_MESSAGE.format(path))

    for path in paths:
        check(path)
    for path in paths:
        check(path)
        try:
            if path not in directories or os.path.islink(path) or not os.path.isdir(path):
                os.unlink(path)  # Fails if it became a directory just now.
            elif any(marker.startswith(path + os.sep) for marker in kept):
                children = [os.path.join(path, name) for name in os.listdir(path)]
                purge_outputs(children, kept, dir_paths=children)
            else:
                shutil.rmtree(path)
        except FileNotFoundError:
            pass
