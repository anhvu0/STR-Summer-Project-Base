"""Evaluation driver of Part B (Plan v3, stage S1a). Wraps ``eval_suite.run_many``.

    export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 SUMO_HOME=$PWD/.venv/lib/python3.14/site-packages/sumo
    python tools/part_b_eval.py --purpose ladder_l1 --regime H0 --pattern 3 --workers 8 \
        --net configurations/maps/simple_nyc_fixed.net.xml --seeds 30410-30414 \
        --output-dir runs_part_b/t3_l1_H0

Everything is checked before the first directory is made: the output must be a new directory
inside ``runs_part_b/``, the map must be Fixed NYC, and TEST seeds are refused. ``plan.json`` is
written before the first simulation. ``tools/part_b_stats.py`` checks the results against it.

Stage S4 names its scenarios with ``--seed-set`` instead of ``--seeds``. A set has one purpose,
and the seeds of S4 are refused for every other one. Only ``s4_reference`` has none: its scenarios
are those that select the checkpoints of a mixture, and follow from ``--regime``.

A4* exists once per F2/F3 bundle, for example ``A4*-F1F2``. ``eval_suite`` calls all of them
A4*, so each bundle runs in a directory of its own and gets its full name when merged.
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import eval_suite  # noqa: E402
from core.provenance import OUTPUT_ROOT_VARIABLE  # noqa: E402
from core import training_mixture as tm  # noqa: E402
from core.training_mixture import P3_PILOT_REGIMES  # noqa: E402
from tools.stats_protocol import (  # noqa: E402
    DEFAULT_QUOTAS, S4_SEED_SETS, freeze_seeds, pattern2_classifier, refuse_s4_seeds, refuse_test_seeds,
    resolve_seed_set)

PART_B_ROOT = REPO / "runs_part_b"
PLAN_NAME = "plan.json"
MAIN_SUBDIR = "sub_main"
# simple_nyc_fixed.net.xml, the only map of Part B.
FIXED_NYC_NET_SHA256 = "93ed94a7030f55b2c8204ff95ca6338aa9018388cbe8ad09c6413328d721f2ab"
MAX_WORKERS = 12  # Threads of the machine.
CSV_FIELDS = (*eval_suite.CSV_FIELDS, "net_sha256")
MULTI = "MULTI"  # Stratum of every Pattern 3 scenario.
LEARNED = "L*"
PURPOSES = ("ladder_l1", "ladder_l2", "pilot", "zeroshot", "dev_screen", "val_screen", "repeat", "s4_pilot",
            "s4_reference", "s4_screen", "s4_retry", "s4_confirm")
S4_GATE_PURPOSES = ("s4_screen", "s4_retry", "s4_confirm")
DEFAULT_ARMS = {
    "ladder_l1": ("A0t", "A4-G2"),
    "ladder_l2": ("A0t", "A3", "A4-G2", "A4*-F1F2", "A4*-F1F2F3"),
    "s4_pilot": (LEARNED, "A3", "A0t"),
    **dict.fromkeys(S4_GATE_PURPOSES, (LEARNED, "A4*-F1F2", "A4*-F1F2F3", "A3", "A0t")),
    "zeroshot": (LEARNED, "A4*-F1F2", "A4*-F1F2F3", "A3", "A4-G2", "A0t", "A0-leg"),
}
FIXED_NYC_NET = REPO / "configurations/maps/simple_nyc_fixed.net.xml"
S4_SEED_SETS_NAME = "s4_seed_sets.json"  # In PART_B_ROOT, written by part_b_stats.py --freeze-s4-refs.
S4_CONFIRM_P2 = "S4-CONFIRM-P2"
MIN_FREE_BYTES = 20 * 10 ** 9  # An evaluation of the S4 screen writes about 13 GB in all.
_BUNDLE_ARM = re.compile(r"A4\*-((?:F[123])+)")


class PreflightError(ValueError):
    """The evaluation must not start. Nothing has been written."""


# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------
def require_inside_part_b(path, what: str = "The output directory") -> Path:
    """The real path, with symlinks resolved, if it is strictly inside ``runs_part_b/``."""
    root = os.path.abspath(PART_B_ROOT)
    if os.path.realpath(root) != os.path.join(os.path.realpath(os.path.dirname(root)), os.path.basename(root)):
        raise PreflightError("{} is a symlink".format(root))
    root, real = os.path.realpath(root), os.path.realpath(path)
    if real == root or os.path.commonpath([root, real]) != root:
        raise PreflightError("{} must be inside {}, got {} -> {}".format(what, root, path, real))
    return Path(real)


def require_writable(path, what: str = "The output") -> Path:
    """Call this immediately before every write: ``path`` is inside, and no symlink is on the way.

    Paths were checked before, but a directory may have become a symlink since.
    """
    real = require_inside_part_b(path, what)
    root, absolute = os.path.abspath(PART_B_ROOT), os.path.abspath(path)
    real_root = os.path.realpath(root)
    for base in (root, real_root):
        if absolute.startswith(base + os.sep):
            if os.path.join(real_root, os.path.relpath(absolute, base)) == str(real):
                return real
    raise PreflightError("{} {} goes through a symlink to {}".format(what, path, real))


def require_new_output_dir(path) -> Path:
    real = require_writable(path, "The output directory")
    if os.path.lexists(path) or os.path.lexists(real):
        raise PreflightError("{} exists already. Results are never overwritten.".format(path))
    return real


def write_text(path, text: str, new: bool = True, what: str = "The output") -> None:
    """The only way in which the tools of Part B write a file. ``new``: it must not exist yet."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_EXCL if new else os.O_TRUNC)
    with open(os.open(require_writable(path, what), flags, 0o666), "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def require_fixed_net(sha256: str, allow_other_net: bool = False) -> None:
    """``allow_other_net`` is for unit tests. No command-line option sets it."""
    if sha256 != FIXED_NYC_NET_SHA256 and not allow_other_net:
        raise PreflightError("The net must be Fixed NYC ({}), got {}".format(FIXED_NYC_NET_SHA256, sha256))


def require_workers(workers: int) -> None:
    if not 1 <= workers <= MAX_WORKERS:
        raise PreflightError("The number of workers must be between 1 and {}, got {}".format(MAX_WORKERS, workers))


@contextmanager
def worker_environment(create_tmp: bool = True):
    """Settings that the worker processes inherit. The old ones return at the end.

    TMPDIR must be inside ``runs_part_b/``. Without one, ``runs_part_b/tmp`` is used.
    PART_B_OUTPUT_ROOT makes the workers check every path themselves before they write.
    """
    wanted = os.environ.get("TMPDIR") or str(PART_B_ROOT / "tmp")
    tmp = require_writable(wanted, "TMPDIR")
    settings = {"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
                OUTPUT_ROOT_VARIABLE: os.path.realpath(PART_B_ROOT)}
    if create_tmp:
        require_writable(wanted, "TMPDIR").mkdir(parents=True, exist_ok=True)
        settings["TMPDIR"] = str(tmp)
    if not os.environ.get("SUMO_HOME"):
        import sumo
        settings["SUMO_HOME"] = sumo.SUMO_HOME
    with _environment(settings):
        yield


@contextmanager
def _environment(settings: Mapping[str, str]):
    old = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def parse_seeds(items: Iterable[str]) -> Tuple[int, ...]:
    """Seeds from ``30410`` and inclusive ranges such as ``30410-30414``."""
    seeds: List[int] = []
    for item in items:
        if re.fullmatch(r"-\d+(?:-+\d+)?", str(item)):
            raise PreflightError("Negative scenario seeds are not allowed: {!r}".format(item))
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", str(item))
        if not match:
            raise PreflightError("Not a seed or a range of seeds: {!r}".format(item))
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first:
            raise PreflightError("Empty range of seeds: {}".format(item))
        seeds.extend(range(first, last + 1))
    if len(set(seeds)) != len(seeds):
        raise PreflightError("Duplicate scenario seeds")
    return tuple(seeds)


def require_free_disk(purpose: str) -> None:
    """The large evaluations of S4 do not start without ``MIN_FREE_BYTES``."""
    if purpose in S4_GATE_PURPOSES:
        free = shutil.disk_usage(PART_B_ROOT).free
        if free < MIN_FREE_BYTES:
            raise PreflightError("Purpose {} needs {:.0f} GB of free disk space, {:.1f} GB are left".format(
                purpose, MIN_FREE_BYTES / 1e9, free / 1e9))


@lru_cache(maxsize=1)
def fixed_net_classifier():
    """Stratum and destination of a Pattern 2 seed on Fixed NYC."""
    from core.provenance import sha256_file
    require_fixed_net(sha256_file(FIXED_NYC_NET))
    return pattern2_classifier(str(FIXED_NYC_NET))


def reference_seeds(regime: str) -> Tuple[int, ...]:
    """The scenarios that select the checkpoints of a mixture: the 40 of VAL-select, or those of the regime."""
    if regime == "P2":
        return tuple(freeze_seeds(
            fixed_net_classifier(), {"VAL-select": DEFAULT_QUOTAS["VAL-select"]}).seeds("VAL-select"))
    return tm.MIXTURES["t3_mix_v1"].regime(regime).select_seeds


def load_s4_seed_sets() -> Dict[str, Tuple[int, ...]]:
    """The sets that ``--freeze-s4-refs`` froze: S4-CONFIRM-P2, whose seeds depend on the map."""
    path = PART_B_ROOT / S4_SEED_SETS_NAME
    try:
        frozen = json.loads(require_writable(path, "The frozen seed sets").read_text(encoding="utf-8"))
        content = {k: v for k, v in frozen.items() if k != "sets_sha256"}
        if (frozen["version"], frozen["purpose"], frozen["net_sha256"]) != (1, "s4_seed_sets", FIXED_NYC_NET_SHA256):
            raise ValueError("not the seed sets of S4 on Fixed NYC")
        if frozen["sets_sha256"] != tm.content_sha256(content) or set(frozen["sets"]) != {S4_CONFIRM_P2}:
            raise ValueError("it was changed after it was frozen")
        return {name: tuple(seeds) for name, seeds in frozen["sets"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise PreflightError("{} is not usable, make it with part_b_stats.py --freeze-s4-refs: {!r}".format(path, error))


def s4_seeds(name: str) -> Tuple[int, ...]:
    """The scenarios of an S4 seed set. Those of the confirmation need the user's approval."""
    if S4_SEED_SETS[name].purpose == "s4_confirm":
        tm.load_confirmation_plan()
    if name != S4_CONFIRM_P2:
        return resolve_seed_set(name)
    seeds = resolve_seed_set(name, classify=fixed_net_classifier())
    if load_s4_seed_sets()[name] != seeds:
        raise PreflightError("{} is not the list that was frozen in {}".format(name, S4_SEED_SETS_NAME))
    return seeds


def check_seed_use(purpose: str, seed_set: Optional[str], seeds: Sequence[int], regime: Optional[str] = None) -> None:
    """S4 purposes use exactly their seed set, and other purposes no seed that S4 keeps."""
    refuse_test_seeds(seeds, "part_b_eval.py")
    if purpose == "s4_reference":
        if seed_set is not None:
            raise PreflightError("Purpose s4_reference has no --seed-set: --regime gives its scenarios")
        if regime not in tm.S4_REGIMES:
            raise PreflightError("Purpose s4_reference needs --regime, one of {}".format(", ".join(tm.S4_REGIMES)))
        if tuple(seeds) != reference_seeds(regime):
            raise PreflightError("The scenarios are not those of the reference at {}".format(regime))
        return
    if seed_set is None:
        if purpose in {s.purpose for s in S4_SEED_SETS.values()}:
            raise PreflightError("Purpose {} needs --seed-set, one of {}".format(
                purpose, ", ".join(sorted(s.name for s in S4_SEED_SETS.values() if s.purpose == purpose))))
        refuse_s4_seeds(seeds, "Purpose {} without --seed-set".format(purpose))
        return
    if seed_set not in S4_SEED_SETS or S4_SEED_SETS[seed_set].purpose != purpose:
        raise PreflightError("Seed set {} is not for purpose {}".format(seed_set, purpose))
    if tuple(seeds) != s4_seeds(seed_set):
        raise PreflightError("The scenarios are not those of seed set {}".format(seed_set))


def requested_seeds(args) -> Tuple[int, ...]:
    """The scenarios of ``--seeds`` or ``--seed-set``, checked against the purpose."""
    if args.seed_set and args.seeds:
        raise PreflightError("--seed-set and --seeds exclude each other")
    if args.seed_set:  # Without a matching purpose, the set is not even resolved.
        if S4_SEED_SETS[args.seed_set].purpose != args.purpose:
            raise PreflightError("Seed set {} is not for purpose {}".format(args.seed_set, args.purpose))
        seeds = s4_seeds(args.seed_set)
    elif args.seeds:
        seeds = parse_seeds(args.seeds)
    elif args.purpose == "s4_reference" and args.regime in tm.S4_REGIMES:
        seeds = reference_seeds(args.regime)
    else:
        raise PreflightError("Pass --seeds, or --seed-set for a purpose of stage S4")
    check_seed_use(args.purpose, args.seed_set, seeds, args.regime)
    return seeds


def s4_regimes_of(seed_set: str) -> Tuple[str, ...]:
    """The values of ``--regime`` that a seed set allows."""
    if S4_SEED_SETS[seed_set].regime:
        return (S4_SEED_SETS[seed_set].regime,)
    return {"P3": ("H0", "H1", "H2"), "P2": ("P2",)}.get(seed_set[-2:], (seed_set[-3:],))  # Or P2A, P2B.


def _check_s4_load(settings: Mapping[str, Any]) -> None:
    """The load and the SUMO seeds of an S4 purpose follow from the regime. Does nothing for others.

    One SUMO seed at Pattern 3 and for the references. The gates at Pattern 2 have the default of
    1 or 3, like the evaluations of P2_300 that they are compared with. ``settings`` are the
    options of the command line or a plan.
    """
    purpose, seed_set, name = settings["purpose"], settings.get("seed_set"), settings["regime"]
    if purpose == "s4_reference":
        what, allowed = "The reference", tm.S4_REGIMES
    elif seed_set is not None:
        what, allowed = "Seed set {}".format(seed_set), s4_regimes_of(seed_set)
    else:
        return
    if purpose == "s4_pilot":
        regime = P3_PILOT_REGIMES[allowed[0]]
    elif name in allowed and name in tm.S4_REGIMES:
        regime = tm.MIXTURES["t3_mix_v1"].regime(name)
    else:  # P2A and P2B have the load of P2. A wrong name is refused below.
        regime = tm.MIXTURES["t3_mix_v1"].regime("P2" if allowed[0].startswith("P2") else allowed[0])
    sumo_seeds = settings["sumo_seeds"]
    if regime.pattern == 3:
        sumo_seeds = sumo_seeds or 1
    found = (name, *(settings[field] for field in ("pattern", "controlled", "background", "spawn_interval")), sumo_seeds)
    expected = (name if name in allowed else " or ".join(allowed), regime.pattern, regime.controlled, regime.background,
                regime.spawn_interval, 1 if regime.pattern == 3 or purpose == "s4_reference" else None)
    if found != expected:
        raise PreflightError("{} needs regime, pattern, controlled, background, spawn interval and SUMO seeds "
                             "{}, got {}".format(what, expected, found))


def split_arm(label: str) -> Tuple[str, Optional[str]]:
    """("A4*", "F1F2") for "A4*-F1F2", and (label, None) for an arm of eval_suite."""
    match = _BUNDLE_ARM.fullmatch(label)
    if match:
        eval_suite.arm_rules(eval_suite.ARMS["A4*"], match[1])  # Rejects an unknown bundle.
        return "A4*", match[1]
    if label == "A4*":
        raise PreflightError("A4* needs a bundle, for example A4*-F1F2")
    eval_suite.get_arm(label)
    return label, None


def _repo_path(path) -> str:
    """Relative to the repository if inside it: that is where the workers run."""
    absolute = os.path.abspath(path)
    if not os.path.isfile(absolute):
        raise PreflightError("{} does not exist".format(path))
    inside = os.path.commonpath([str(REPO), absolute]) == str(REPO)
    return os.path.relpath(absolute, REPO) if inside else absolute


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------
class PlannedRun(NamedTuple):
    label: str  # Arm name in the merged results.
    run_id: str  # Unique in the merged results.
    subdir: str
    spec: eval_suite.RunSpec

    @property
    def run_dir(self) -> str:
        return self.subdir + "/" + self.spec.run_id


@dataclass(frozen=True)
class Campaign:
    plan: Mapping[str, Any]  # What plan.json holds.
    runs: Tuple[PlannedRun, ...]


def _require_promotable(path: str, training: Mapping[str, Any], purpose: str) -> Optional[str]:
    """A policy of the S4 pilot is only for the pilot gate, and one of a smoke run for nothing.

    A policy of a mixture needs the ``completion.json`` of its training, whose hash is returned.
    """
    if training.get("mixture") is not None:
        if training.get("s4_smoke") or training.get("promotable") is not True:
            raise PreflightError("{} is not promotable: a smoke run of a mixture made it".format(path))
        try:
            return tm.load_completion(path, training)["completion_sha256"]
        except tm.MixtureIntegrityError as error:
            raise PreflightError(str(error))
    if training.get("promotable", True) is True and not training.get("s4_smoke"):
        return None
    if training.get("s4_smoke") or not training.get("p3_pilot"):
        raise PreflightError("{} is not promotable: a smoke run or another check made it".format(path))
    if purpose != "s4_pilot":
        raise PreflightError("{} is a policy of the S4 pilot. Only purpose s4_pilot may evaluate it".format(path))
    return None


def _describe_checkpoints(paths: Sequence[str], train_seeds: Optional[Sequence[int]], purpose: str) -> Dict[str, Any]:
    """Settings of L* and one entry per checkpoint. Its training seed must be the stored one."""
    from core.mappo import describe_checkpoint
    try:
        finalist = eval_suite.describe_finalist(paths, train_seeds, allow_non_promotable=purpose == "s4_pilot")
    except SystemExit as error:
        raise PreflightError(str(error))
    entries = []
    for train_seed, path in finalist["checkpoints"].items():
        info = describe_checkpoint(path)
        completion = _require_promotable(path, info["training"] or {}, purpose)
        stored = (info["training"] or {}).get("train_seed")
        if stored is not None and int(stored) != train_seed:
            raise PreflightError("{} was trained with seed {}, not {}".format(path, stored, train_seed))
        entries.append({"train_seed": train_seed, "stored_train_seed": stored, "path": path,
                        "sha256": info["sha256"], "interface_hash": info["interface_hash"],
                        "recipe_hash": info["recipe_hash"], "stored_device": info["stored_device"],
                        "promotable": info["promotable"], "completion_sha256": completion})
    if len({entry["sha256"] for entry in entries}) != len(entries):
        raise PreflightError("Two finalist checkpoints are the same file under different training seeds")
    # A finalist without F1 to F3 has the plain cadence, which is also that of "F1".
    return {"bundle": finalist["bundle"] or "F1", "include_signal_delay": finalist["include_signal_delay"],
            "checkpoints": entries}


def _run_entry(run: PlannedRun) -> Dict[str, Any]:
    """A run as plan.json lists it."""
    return {"run_id": run.run_id, "arm": run.label, "run_dir": run.run_dir, "scenario_seed": run.spec.scenario_seed,
            "sumo_replicate": run.spec.sumo_replicate, "policy_seed": run.spec.policy_seed,
            "train_seed": run.spec.train_seed, "finalist": run.spec.finalist}


# Settings that all runs of a plan share.
_COMMON_SETTINGS = ("pattern", "controlled", "background", "spawn_interval", "horizon", "time_to_teleport", "backend",
                    "include_signal_delay")


def _check_runs(campaign: Campaign) -> None:
    """Whether the runs are those of the plan, and the checkpoint files still what the plan says.

    The files are read again: hash, training seed, settings and whether this purpose may evaluate them.
    """
    plan = campaign.plan
    _check_s4_load(plan)
    if [_run_entry(run) for run in campaign.runs] != list(plan["runs"]):
        raise PreflightError("The runs are not those that the plan lists")
    policies = {entry["train_seed"]: entry["path"] for entry in plan["checkpoints"]}
    for run in campaign.runs:
        wrong = [name for name in _COMMON_SETTINGS if getattr(run.spec, name) != plan[name]]
        if run.spec.arm != split_arm(run.label)[0]:
            wrong.append("arm")
        if run.spec.checkpoint != (policies.get(run.spec.train_seed, "missing") if run.label == LEARNED else None):
            wrong.append("checkpoint")
        if wrong:
            raise PreflightError("{}: {} of the run is not that of the plan".format(run.run_id, ", ".join(wrong)))
    if (LEARNED in plan["arms"]) != bool(policies):
        raise PreflightError("L* and checkpoints need each other")
    if policies:
        try:
            found = _describe_checkpoints(list(policies.values()), list(policies), plan["purpose"])
        except OSError as error:
            raise PreflightError("A checkpoint cannot be read: {!r}".format(error))
        planned = {"bundle": plan["finalist"], "include_signal_delay": plan["include_signal_delay"],
                   "checkpoints": list(plan["checkpoints"])}
        if found != planned:
            raise PreflightError("The checkpoints changed since the plan was made: found {}, planned {}".format(
                found, planned))


def build_campaign(args, allow_other_net: bool = False) -> Campaign:
    """Check the options and list every run. Writes nothing."""
    from core.provenance import sha256_file, trip_ledger_sha256
    seeds = requested_seeds(args)
    _check_s4_load(vars(args))
    labels = tuple(args.arms or DEFAULT_ARMS.get(args.purpose, ()))
    if not labels:
        raise PreflightError("Purpose {} has no default arms. Pass --arms.".format(args.purpose))
    if len(set(labels)) != len(labels):
        raise PreflightError("Duplicate arms")
    arms = {label: split_arm(label) for label in labels}
    if (LEARNED in arms) != bool(args.finalist_checkpoints):
        raise PreflightError("L* and --finalist-checkpoints need each other")
    if args.controlled < 1 or args.background < 0 or not args.spawn_interval > 0:
        raise PreflightError("Need controlled >= 1, background >= 0 and spawn-interval > 0")
    require_workers(args.workers)
    if min(args.policy_seeds, 1 if args.sumo_seeds is None else args.sumo_seeds) < 1:
        raise PreflightError("SUMO seeds and policy seeds must be at least 1")

    net = _repo_path(args.net)
    net_sha256 = sha256_file(REPO / net)
    require_fixed_net(net_sha256, allow_other_net)
    learned = {"bundle": None, "include_signal_delay": False, "checkpoints": []}
    if args.finalist_checkpoints:
        learned = _describe_checkpoints([_repo_path(p) for p in args.finalist_checkpoints], args.train_seeds,
                                        args.purpose)
    replicates = dict.fromkeys(seeds, args.sumo_seeds or 1)
    if args.pattern == 2 and args.sumo_seeds is None:  # As in eval_suite: one-lane destinations are chaotic.
        classify = pattern2_classifier(str(REPO / net))
        replicates = {seed: 3 if classify(seed).stratum.startswith("L_") else 1 for seed in seeds}

    base = eval_suite.RunSpec(
        "A0", 0, controlled=args.controlled, background=args.background, spawn_interval=args.spawn_interval,
        pattern=args.pattern, net=net, finalist=learned["bundle"] or eval_suite.DEFAULT_FINALIST,
        include_signal_delay=learned["include_signal_delay"])
    runs = []
    for label, (name, bundle) in arms.items():
        policies = {e["train_seed"]: e["path"] for e in learned["checkpoints"]} if name == LEARNED else {0: None}
        for seed in seeds:
            for replicate in range(replicates[seed]):
                for train_seed, checkpoint in policies.items():
                    for policy_seed in range(args.policy_seeds if eval_suite.ARMS[name].uses_policy_seed else 1):
                        spec = replace(base, arm=name, scenario_seed=seed, sumo_replicate=replicate,
                                       policy_seed=policy_seed, train_seed=train_seed, checkpoint=checkpoint,
                                       finalist=bundle or base.finalist)
                        run_id = spec.run_id
                        subdir = MAIN_SUBDIR
                        if bundle:
                            run_id = run_id.replace("A4star", "A4star-" + bundle, 1)
                            subdir = "sub_A4star-" + bundle
                        runs.append(PlannedRun(label, run_id, subdir, spec))
    if len({run.run_id for run in runs}) != len(runs):
        raise PreflightError("Two runs have the same ID")

    plan = {
        "version": 1, "purpose": args.purpose, "regime": args.regime, "pattern": args.pattern,
        "controlled": args.controlled, "background": args.background, "spawn_interval": args.spawn_interval,
        "horizon": base.horizon, "time_to_teleport": base.time_to_teleport, "backend": base.backend,
        "net": {"path": net, "sha256": net_sha256}, "trip_ledger_sha256": trip_ledger_sha256(),
        "arms": list(labels), "seeds": list(seeds), "sumo_seeds": args.sumo_seeds,
        "replicates": {str(seed): n for seed, n in replicates.items()}, "policy_seeds": args.policy_seeds,
        "finalist": learned["bundle"], "include_signal_delay": base.include_signal_delay,
        "checkpoints": learned["checkpoints"], "workers": args.workers,
        "runs": [_run_entry(run) for run in runs]}
    if args.seed_set:
        plan["seed_set"] = args.seed_set
    return Campaign(plan, tuple(runs))


# --------------------------------------------------------------------------
# Descriptive calibration
# --------------------------------------------------------------------------
class FreeFlowTimes:
    """Driving time of the fastest route at the speed limits, without signals or other traffic."""

    def __init__(self, net_path):
        from core.demand_manifest import load_net
        self._net = load_net(str(net_path))
        self._times: Dict[Tuple[str, str], float] = {}

    def __call__(self, origin: str, destination: str) -> float:
        key = origin, destination
        if key not in self._times:
            path, _ = self._net.getOptimalPath(
                self._net.getEdge(origin), self._net.getEdge(destination), fastest=True, vClass="passenger")
            if path is None:
                raise ValueError("No route from {} to {}".format(origin, destination))
            self._times[key] = sum(edge.getLength() / edge.getSpeed() for edge in path)
        return self._times[key]


def peak_active(trips: Iterable[Mapping[str, Any]]) -> int:
    """Largest number of vehicles in the network at one time. Exits come before entries."""
    changes = []
    for trip in trips:
        if trip["departed_at"] is not None:
            changes.append((trip["departed_at"], 1))
            if trip["exit_time"] is not None:
                changes.append((trip["exit_time"], -1))
    active = peak = 0
    for _, change in sorted(changes):
        active += change
        peak = max(peak, active)
    return peak


def run_calibration(ledger: Mapping[str, Any], free_flow) -> Dict[str, Any]:
    """Load and flow of one run, from its ``trip_ledger.json``. Costs are of the controlled trips.

    A trip that was never inserted has waited until the horizon, as in its cost.
    """
    horizon = ledger["summary"]["horizon"]
    counts = {}
    for vehicle_class in ("controlled", "background"):
        trips = [t for t in ledger["trips"] if t["vehicle_class"] == vehicle_class]
        counts[vehicle_class] = {
            "requested": len(trips), "routed": sum(t["outcome"] != "NOT_ROUTED" for t in trips),
            "inserted": sum(t["departed_at"] is not None for t in trips),
            "finished": sum(t["outcome"] in ("ARRIVED_CLEAN", "ARRIVED_AFTER_TELEPORT") for t in trips)}
    trips = [t for t in ledger["trips"] if t["vehicle_class"] == "controlled"]
    waits = [(horizon if t["departed_at"] is None else t["departed_at"]) - t["scheduled_depart"] for t in trips]
    return {
        "counts": counts,
        "clean_arrival_times": [t["exit_time"] for t in trips if t["outcome"] == "ARRIVED_CLEAN"],
        "mean_cost": float(np.mean([t["cost"] for t in trips])),
        "mean_ff": float(np.mean([free_flow(t["origin_edge"], t["destination_edge"]) for t in trips])),
        "mean_insertion_delay": float(np.mean(waits)),
        "peak_active_vehicles": peak_active(ledger["trips"])}


def summarize_calibration(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """One arm in one load cell. Every run has the same number of trips, so means are plain means."""
    counts = {c: {k: sum(r["counts"][c][k] for r in rows) for k in ("requested", "routed", "inserted", "finished")}
              for c in ("controlled", "background")}
    arrivals = [t for r in rows for t in r["clean_arrival_times"]]
    requested = counts["controlled"]["requested"]
    cost, free_flow, insertion = (
        float(np.mean([r[name] for r in rows])) for name in ("mean_cost", "mean_ff", "mean_insertion_delay"))
    return {
        "runs": len(rows), "counts": counts,
        "clean_arrival_pct": 100.0 * len(arrivals) / requested,
        "unfinished_pct": 100.0 * (1.0 - counts["controlled"]["finished"] / requested),
        "mean_cost": cost, "mean_ff": free_flow, "rho": cost / free_flow,
        "mean_insertion_delay": insertion, "insertion_delay_share": insertion / cost,
        "max_clean_arrival_s": max(arrivals) if arrivals else None,
        "p95_clean_arrival_s": float(np.percentile(arrivals, 95)) if arrivals else None,
        "peak_active_vehicles": max(r["peak_active_vehicles"] for r in rows)}


def calibrate(output_dir: Path, rows: Sequence[Mapping[str, Any]], net_path) -> Dict[str, Any]:
    """arm -> summary, over the runs without problems."""
    free_flow, by_arm = FreeFlowTimes(net_path), defaultdict(list)
    for row in rows:
        if not row["problems"]:
            ledger = json.loads((output_dir / row["run_dir"] / "trip_ledger.json").read_text(encoding="utf-8"))
            by_arm[row["arm"]].append(run_calibration(ledger, free_flow))
    return {arm: summarize_calibration(found) for arm, found in by_arm.items()}


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def merged_row(run: PlannedRun, result: Mapping[str, Any], pattern: int, output_dir: Path,
               net_sha256: str) -> Dict[str, Any]:
    """The result under its full name, with the hash of the net that the run says it used."""
    row = dict(result, arm=run.label, run_id=run.run_id, run_dir=run.run_dir, net_sha256=None)
    if not row["problems"]:
        try:
            provenance = json.loads((output_dir / run.run_dir / "provenance.json").read_text(encoding="utf-8"))
            row["net_sha256"] = provenance["file_hashes"]["net"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            row["problems"] = ["no net SHA-256 in the provenance: {!r}".format(error)]
        else:
            if row["net_sha256"] != net_sha256:
                row["problems"] = ["simulated on another net: {}".format(row["net_sha256"])]
    if pattern == 3:
        row.update(stratum=MULTI, destination="scenario:{}".format(run.spec.scenario_seed))
    return row


def write_outputs(output_dir: Path, rows: Sequence[Mapping[str, Any]], report: Mapping[str, Any],
                  new: bool) -> None:
    """Like ``eval_suite.write_outputs``, with the hash of the net and a check of every path."""
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(dict(row, problems="; ".join(row["problems"])) for row in rows)
    write_text(output_dir / "results.csv", table.getvalue(), new)
    write_text(output_dir / "results.json", json.dumps({"report": report, "results": list(rows)}, indent=1), new)


def execute(campaign: Campaign, output_dir: Path, workers: int, timeout: Optional[float] = None,
            allow_other_net: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Write the plan, run everything, write ``results.json`` and ``results.csv``.

    Repeats the checks of ``main``, for callers that did not go through it and for changes since.
    """
    from core.provenance import sha256_file
    plan, output_dir = campaign.plan, Path(os.path.abspath(output_dir))
    refuse_test_seeds([run.spec.scenario_seed for run in campaign.runs], "part_b_eval.py")
    require_free_disk(plan["purpose"])
    check_seed_use(plan["purpose"], plan.get("seed_set"),
                   list(dict.fromkeys(run.spec.scenario_seed for run in campaign.runs)), plan.get("regime"))
    require_workers(workers)
    net_sha256 = plan["net"]["sha256"]
    require_fixed_net(net_sha256, allow_other_net)
    if {run.spec.net for run in campaign.runs} != {plan["net"]["path"]}:
        raise PreflightError("The runs do not use the net of the plan")
    if sha256_file(REPO / plan["net"]["path"]) != net_sha256:
        raise PreflightError("{} changed since the plan was made".format(plan["net"]["path"]))
    _check_runs(campaign)
    require_new_output_dir(output_dir)
    require_writable(output_dir).mkdir(parents=True, exist_ok=False)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_text(output_dir / PLAN_NAME, json.dumps(dict(plan, created_at=created), indent=1))

    def progress(result):
        print("{:32s} {}".format(result["run_id"], "; ".join(result["problems"]) or "cost={:.1f} teleports={} {:.0f}s"
                                 .format(result["mean_cost"], result["teleports"], result["wall_seconds"])), flush=True)

    found: Dict[str, Dict[str, Any]] = {}
    for subdir in dict.fromkeys(run.subdir for run in campaign.runs):
        group = [run for run in campaign.runs if run.subdir == subdir]
        print("{}: {} runs".format(subdir, len(group)), flush=True)
        with _environment({OUTPUT_ROOT_VARIABLE: os.path.realpath(PART_B_ROOT)}):  # Also without main().
            results = eval_suite.run_many(
                [run.spec for run in group], require_writable(output_dir / subdir), workers, timeout, progress)
        found.update((run.run_id, merged_row(run, result, plan["pattern"], output_dir, net_sha256))
                     for run, result in zip(group, results))
    rows = [found[run.run_id] for run in campaign.runs]
    report = {"purpose": plan["purpose"], "regime": plan["regime"], "runs": len(rows),
              "problems": eval_suite.check_results(rows)}
    # Saved first: an error in the summary must not lose the simulations.
    write_outputs(output_dir, rows, dict(report, incomplete=True), new=True)
    report["calibration"] = calibrate(output_dir, rows, REPO / plan["net"]["path"])
    write_outputs(output_dir, rows, report, new=False)
    return rows, report


def describe_layout(campaign: Campaign, output_dir: Path) -> str:
    plan = campaign.plan
    lines = ["{} runs, {} arms, {} scenarios".format(len(campaign.runs), len(plan["arms"]), len(plan["seeds"])),
             "purpose {purpose}, regime {regime}, pattern {pattern}, {controlled} controlled + {background} background "
             "every {spawn_interval} s".format(**plan),
             "net {path} {sha256}".format(**plan["net"]),
             "arms: " + ", ".join("{} ({})".format(arm, sum(run.label == arm for run in campaign.runs))
                                  for arm in plan["arms"]),
             "seeds: " + " ".join(map(str, plan["seeds"]))]
    lines += ["checkpoint seed {train_seed}: {path} {sha256}".format(**entry) for entry in plan["checkpoints"]]
    lines.append("{}/".format(output_dir))
    lines += ["  " + name for name in (PLAN_NAME, "results.json", "results.csv")]
    for subdir in dict.fromkeys(run.subdir for run in campaign.runs):
        ids = [run.spec.run_id for run in campaign.runs if run.subdir == subdir]
        lines.append("  {}/  {} run directories, e.g. {}".format(subdir, len(ids), ids[0]))
    return "\n".join(lines)


def format_calibration(calibration: Mapping[str, Mapping[str, Any]]) -> str:
    def number(value):
        return "-" if value is None else "{:.0f}".format(value)
    lines = ["{:12s} {:>7s} {:>8s} {:>8s} {:>8s} {:>6s} {:>7s} {:>8s} {:>8s} {:>6s}".format(
        "arm", "clean%", "unfin%", "cost", "ff", "rho", "insert%", "max_arr", "p95_arr", "peak")]
    for arm, c in calibration.items():
        lines.append("{:12s} {:7.1f} {:8.2f} {:8.1f} {:8.1f} {:6.2f} {:7.1f} {:>8s} {:>8s} {:6d}".format(
            arm, c["clean_arrival_pct"], c["unfinished_pct"], c["mean_cost"], c["mean_ff"], c["rho"],
            100.0 * c["insertion_delay_share"], number(c["max_clean_arrival_s"]), number(c["p95_clean_arrival_s"]),
            c["peak_active_vehicles"]))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--purpose", choices=PURPOSES, required=True)
    parser.add_argument("--regime", help="name of the load, for example H0, H1 or H2. P2, H1, H2 or H0 for s4_reference")
    parser.add_argument("--pattern", type=int, choices=(2, 3), required=True)
    parser.add_argument("--controlled", type=int, default=450)
    parser.add_argument("--background", type=int, default=150)
    parser.add_argument("--spawn-interval", type=float, default=0.5)
    parser.add_argument("--net", required=True, help="must be the Fixed NYC map")
    parser.add_argument("--arms", nargs="+", metavar="ARM",
                        help="arms of eval_suite, and A4*-F1F2 or A4*-F1F2F3. Default: depends on the purpose")
    parser.add_argument("--finalist-checkpoints", nargs="+", metavar="PATH", help="one per training seed: arm L*")
    parser.add_argument("--train-seeds", nargs="+", type=int, help="checked against those stored in the checkpoints")
    parser.add_argument("--seeds", nargs="+", metavar="SEED", help="for example 30410 or 30410-30414")
    parser.add_argument("--seed-set", choices=sorted(S4_SEED_SETS), metavar="NAME",
                        help="instead of --seeds, for the purposes of stage S4: {}".format(", ".join(S4_SEED_SETS)))
    parser.add_argument("--sumo-seeds", type=int,
                        help="SUMO seeds per scenario. Default: 1, but 3 for one-lane destinations of pattern 2")
    parser.add_argument("--policy-seeds", type=int, default=3, help="repeats of the random arms A5 and A6")
    parser.add_argument("--workers", type=int, default=1, help="1 to {}".format(MAX_WORKERS))
    parser.add_argument("--timeout", type=float, help="seconds per run")
    parser.add_argument("--output-dir", required=True, help="new directory inside runs_part_b/")
    parser.add_argument("--dry-run", action="store_true", help="only print the plan. Creates nothing")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.time()
    try:
        output_dir = require_new_output_dir(args.output_dir)
        require_free_disk(args.purpose)
        requested_seeds(args)
        with worker_environment(create_tmp=False):
            campaign = build_campaign(args)
    except (ValueError, OSError) as error:  # Includes PreflightError and SeedProtocolError.
        raise SystemExit("REFUSED: {}".format(error))
    print(describe_layout(campaign, output_dir))
    if args.dry_run:
        return 0
    with worker_environment():
        _, report = execute(campaign, output_dir, args.workers, args.timeout)
    print(format_calibration(report["calibration"]))
    for problem in report["problems"]:
        print("PROBLEM", problem)
    print("Written to {} in {:.0f} s".format(output_dir, time.time() - started))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
