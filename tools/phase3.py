"""Phase 3 Plan v3 — Native Map A Training vs Established Fixed NYC Recipe & Zero-Shot Transfer.

Stages:
- P3-0a (`--p3-0a`): Protected-state check, private Map A config, honest sd-only preflight
  (5,000 x 2,000, seed 200005), smoke training (2 ep x N,A repeated for determinism),
  smoke eval + child-worker adapter parity + determinism + training-load check, protocol freeze.
- P3-0b (`--p3-0b-canary`): 4-worker production canary (2 N: 150001-150002 + 2 A: 150011-150012),
  measuring peak RSS, wall time, PPO updates, and forecasting remaining active compute vs 18h cap.
- P3-1 (`--p3-1-train`): Remaining 16 trainings (8 N: 150003-150010 + 8 A: 150013-150020)
  and sealing `protocol/checkpoints.json` (20 verified checkpoints).
- P3-2 (`--p3-2-eval-a`): Map A R0 production evaluation (23 groups x 184 = 4,232 runs).
- P3-3 (`--p3-3-eval-b`): Map B R0 production evaluation (23 x 184 = 4,232 runs) + offline Audit C.
- P3-4 (`--p3-4-report`): Independent rebuild from raw sealed runs, incident classification audit,
  protected-state verification, and final report generation (`reports/{phase3.json,verification.json,phase3.md}`).
- Child worker (`--worker <spec.json>`): Runs one isolated evaluation in a fresh CPU process with
  a local `_describe_policy` patch bound to the arm's frozen `expected_train_net_sha256`.

Zero frozen files are modified; all outputs live strictly inside `runs_multimap/phase3/v1/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import fcntl
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.provenance import sha256_file
from tools import multimap_diag as md
from tools import multimap_protocol as mprot
from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import multimap_stats as ms
from tools import phase2 as p2
from tools import phase2_stats as p2s
from tools import phase3_stats as p3s
from tools import qualify_multimap as qm
from tools import stats_protocol as sp

REPO = Path(__file__).resolve().parent.parent
PHASE3_PARENT_ROOT = mprot.MULTIMAP_ROOT / "phase3"
DEFAULT_PHASE3_ROOT = PHASE3_PARENT_ROOT / "v1"

# --------------------------------------------------------------------------
# Verified Network Identities, Expected Interfaces & Frozen File Pins
# --------------------------------------------------------------------------
ALLOWED_NETWORKS: Dict[str, Dict[str, Any]] = {
    "fixed_nyc": {
        "path": "configurations/maps/simple_nyc_fixed.net.xml",
        "sha256": "93ed94a7030f55b2c8204ff95ca6338aa9018388cbe8ad09c6413328d721f2ab",
        "load_cell": "R2",
        "controlled": 450,
        "background": 150,
        "spawn_interval": 0.5,
    },
    "map_a_v1": {
        "path": "configurations/multimap/map_a_arterial_grid.net.xml",
        "sha256": "1ba1e6df2cec7a3bb925bafa5aa00d7165776a2ccf17f521e847dcafb5ab4704",
        "load_cell": "R0",
        "controlled": 225,
        "background": 150,
        "spawn_interval": 1.0,
    },
    "map_b_v1": {
        "path": "configurations/multimap/map_b_river_bridges.net.xml",
        "sha256": "ce05d105d131356a252a9472c4389120fbcd91a8873752642cf00fdd79a08f2c",
        "load_cell": "R0",
        "controlled": 225,
        "background": 150,
        "spawn_interval": 1.0,
    },
}

EXPECTED_SAVED_INTERFACE_HASHES: Dict[str, str] = {
    "P3_N_sd": "fe8073dbf31f302e116a3e6033c1319269500a00c82aa981d134b53284945f10",
    "P3_A_sd": "037f04e531c4087dd9a5b59ca0b46f41f41881d8a0f2db14fe850bbf6f074e69",
}

EXPECTED_RUNTIME_INTERFACE_HASHES: Dict[Tuple[str, str], str] = {
    ("P3_N_sd", "fixed_nyc"): "fe8073dbf31f302e116a3e6033c1319269500a00c82aa981d134b53284945f10",
    ("P3_N_sd", "map_a_v1"): "a3cff7a9893d815586d956cf740cb5033d02af3c9dec319137afa162b559438e",
    ("P3_N_sd", "map_b_v1"): "518d5e3b6a21d4b868b8617243b3628a1ffabce2a4560d69ff883c4c09960443",
    ("P3_A_sd", "map_a_v1"): "037f04e531c4087dd9a5b59ca0b46f41f41881d8a0f2db14fe850bbf6f074e69",
    ("P3_A_sd", "map_b_v1"): "c3d5f775494d9368cd473952a429a63465fc61e6695cde9e2128e6e55a94acbb",
}

RECIPE_SOURCE_MAP: Dict[str, str] = {
    "P3_N_sd": "fixed_nyc",
    "P3_A_sd": "map_a_v1",
}

PINNED_FROZEN_FILES: Dict[str, str] = {
    "tools/multimap_runner.py": "574bf68b42ed7ce2b2f0930154f60f9407eb63cf60fe0834c3b81bc408cbe41c",
    "tools/multimap_provenance.py": "6d0a616a884ff245867d535e0447704bf1dd3bfeae9a58974beb9925f2c478ad",
    "train_rl.py": "b1fd562f1e573fc3260994d0f77530170a6db4629ba084c05c5baaac4a362e0c",
    "core/rl_training_pipeline.py": "ad8ade96d96c5b73cb27dd1999589d08298dd57a099fa82d9dc98f5a5f4253d7",
    "core/clean_training.py": "a5ee46e74d72e85b220482e298bcac06bdfabb0c4b0d9b58c22fcab6c278f387",
    "configurations/multimap/map_manifest.json": "b651eeb79c27280038c985fbc25e457ab9e786ae1498444efc2f28a98ce81b11",
    "configurations/multimap/nyc_gate_limits.json": "cd6df176cb0d3b0a9a60b9349fe8f2033f163dfdb34db72e68ca7a0a2e33df38",
    "configurations/multimap/protocol_frozen.json": "c679cfea5803084434b9a75eb274406dfb8ca1b259f15088e600fd8d8483442d",
}

EXPECTED_ROSTER_SHAS: Dict[str, str] = {
    "map_a_v1": "af7aaa177946daae2eab7ee599b7f0bf5f5f5d16b7cccc40f6f8625170bf48a8",
    "map_b_v1": "f0f310312922682cbb2851a15fd650d8e5044aa9a3f77323d5297c21baa2e463",
}

# --------------------------------------------------------------------------
# Disjoint Seed Registry & Resource Limits (Plan v3 §4, §7)
# --------------------------------------------------------------------------
PROHIBITED_SEED_BLOCKS: Tuple[Tuple[str, int, int], ...] = (
    ("spent_TEST", 40000, 44999),
    ("reserved_TEST", 50000, 59999),
    ("phase1_all", 60000, 101299),
    ("phase2_all", 110000, 149999),
)

SMOKE_INIT_SEED: int = 150000
PROD_SEEDS_N: Tuple[int, ...] = tuple(range(150001, 150011))  # 150001..150010
PROD_SEEDS_A: Tuple[int, ...] = tuple(range(150011, 150021))  # 150011..150020
CANARY_SEEDS_N: Tuple[int, ...] = (150001, 150002)
CANARY_SEEDS_A: Tuple[int, ...] = (150011, 150012)
PROD_RECIPES: Tuple[str, ...] = ("P3_N_sd", "P3_A_sd")
PROD_VAL_SEEDS: Tuple[int, ...] = tuple(range(31000, 31040))

SMOKE_VAL_SEEDS: Dict[str, Tuple[int, ...]] = {
    "fixed_nyc": (31800, 31803, 31805),
    "map_a_v1": (31800, 31801, 31809),
}

SMOKE_EVAL_SEEDS: Dict[str, Tuple[int, ...]] = {
    "fixed_nyc": (150100, 150103, 150107),
    "map_a_v1": (150200, 150202, 150210),
    "map_b_v1": (150300, 150301, 150302),
}

AUDIT_C_SEEDS: Dict[str, Tuple[int, ...]] = {
    "fixed_nyc": (150400, 150401, 150402, 150403, 150404, 150407),
    "map_a_v1": (150500, 150501, 150502, 150503, 150504, 150506),
    "map_b_v1": (150600, 150601, 150602, 150604, 150605, 150624),
}

PHASE3_SEED_BLOCKS: Dict[Tuple[str, str], Tuple[int, int]] = {
    ("p3_smoke", "fixed_nyc"): (150100, 150199),
    ("p3_smoke", "map_a_v1"): (150200, 150299),
    ("p3_smoke", "map_b_v1"): (150300, 150399),
    ("p3_audit_c", "fixed_nyc"): (150400, 150499),
    ("p3_audit_c", "map_a_v1"): (150500, 150599),
    ("p3_audit_c", "map_b_v1"): (150600, 150699),
    ("p3_eval_a", "map_a_v1"): (160000, 162499),
    ("p3_eval_b", "map_b_v1"): (170000, 172499),
}

LOCKED_REFERENCES: Tuple[str, ...] = ("A0t", "A3-sd", "A4*-F1F2-sd")
ALLOWED_RETRY_REASONS = frozenset({"os_crash", "oom_kill", "io_error", "sumo_crash", "backend_error"})

DISK_FLOOR_BYTES = 100 * (1024 ** 3)  # 100 GiB hard floor
PHASE3_DISK_CAP_BYTES = 40 * (1024 ** 3)  # 40 GiB Phase 3 cap
RAM_RESERVE_GIB = 8.0
ACTIVE_WALL_CAP_SECONDS = 18.0 * 3600.0
DEFAULT_WORKERS = 4
MAX_PHASE3_WORKERS = 4

# Read-only allowlist of legacy tests safe to invoke during Phase 3 verification
READONLY_LEGACY_TEST_ALLOWLIST: Tuple[str, ...] = (
    "test/test_phase2.py::test_seed_registry_disjoint_and_guards",
    "test/test_phase2.py::test_production_scenario_lists_and_smoke_strata",
    "test/test_phase2.py::test_execute_pin_and_net_purpose_checks",
    "test/test_phase2.py::test_val_select_shared_regression_gate",
    "test/test_phase2.py::test_joint_holm_screen_exact_cases",
    "test/test_phase2.py::test_h1_two_sided_benefit_harm_and_unresolved",
)


class Phase3Error(RuntimeError):
    """Raised when a Phase 3 protocol, seed, integrity, or resource guard trips."""


# --------------------------------------------------------------------------
# Containment, Lock, Resource & Protected-State Guards
# --------------------------------------------------------------------------
def require_phase3_root(root: Path) -> Path:
    """Enforce that any Phase 3 output path is DEFAULT_PHASE3_ROOT (v1) or strictly inside it."""
    target = Path(root)
    real_v1 = os.path.realpath(DEFAULT_PHASE3_ROOT)
    real_target = os.path.realpath(target)
    if real_target == real_v1:
        return mp.require_inside_multimap_root(target, PHASE3_PARENT_ROOT)
    return mp.require_inside_multimap_root(target, DEFAULT_PHASE3_ROOT)


def require_retry_reason(attempt: int, retry_reason: Optional[str]) -> Optional[str]:
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise Phase3Error("attempt must be integer >= 1, got {!r}".format(attempt))
    if attempt == 1:
        return None
    if retry_reason not in ALLOWED_RETRY_REASONS:
        raise Phase3Error("attempt={} requires --retry-reason in {}, got {!r}".format(
            attempt, sorted(ALLOWED_RETRY_REASONS), retry_reason))
    return str(retry_reason)


@contextlib.contextmanager
def campaign_lock(phase3_root: Path = DEFAULT_PHASE3_ROOT):
    phase3_root = require_phase3_root(phase3_root)
    lock_path = mp.require_inside_multimap_root(phase3_root / "protocol" / "campaign.lock", phase3_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Phase3Error("Another Phase 3 campaign holds {}".format(lock_path)) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        fh.flush()
        try:
            yield lock_path
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append_decision(record: Mapping[str, Any], phase3_root: Path = DEFAULT_PHASE3_ROOT) -> None:
    phase3_root = require_phase3_root(phase3_root)
    path = mp.require_inside_multimap_root(phase3_root / "protocol" / "decisions.jsonl", phase3_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload["recorded_utc"] = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def append_incident(record: Mapping[str, Any], phase3_root: Path = DEFAULT_PHASE3_ROOT) -> None:
    phase3_root = require_phase3_root(phase3_root)
    path = mp.require_inside_multimap_root(phase3_root / "protocol" / "incidents.jsonl", phase3_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload["recorded_utc"] = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\n")


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def check_disk_headroom(projected_additional_bytes: int = 0, phase3_root: Path = DEFAULT_PHASE3_ROOT) -> Dict[str, Any]:
    phase3_root = require_phase3_root(phase3_root)
    usage = shutil.disk_usage(REPO)
    used_p3 = directory_size_bytes(phase3_root)
    proj_free = usage.free - int(projected_additional_bytes)
    proj_p3 = used_p3 + int(projected_additional_bytes)
    if proj_free < DISK_FLOOR_BYTES:
        raise Phase3Error("Disk floor violation: projected free {:.2f} GiB < 100 GiB".format(proj_free / (1024 ** 3)))
    if proj_p3 > PHASE3_DISK_CAP_BYTES:
        raise Phase3Error("Phase 3 disk cap violation: projected {:.2f} GiB > 40 GiB".format(proj_p3 / (1024 ** 3)))
    return {
        "free_gib": round(usage.free / (1024 ** 3), 2),
        "phase3_used_gib": round(used_p3 / (1024 ** 3), 3),
        "projected_free_gib": round(proj_free / (1024 ** 3), 2),
        "projected_phase3_gib": round(proj_p3 / (1024 ** 3), 3),
    }


def _mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / (1024.0 ** 2)
    raise Phase3Error("Could not read MemAvailable from /proc/meminfo")


def check_ram_headroom(workers: int, worker_peak_gib: float, parent_gib: float = 3.0) -> Dict[str, Any]:
    if workers < 1 or workers > MAX_PHASE3_WORKERS:
        raise Phase3Error("workers must be in 1..{}, got {}".format(MAX_PHASE3_WORKERS, workers))
    avail_gib = _mem_available_gib()
    needed = float(parent_gib) + 1.25 * float(workers) * float(worker_peak_gib)
    headroom = avail_gib - RAM_RESERVE_GIB
    if needed > headroom:
        raise Phase3Error("RAM headroom insufficient: need {:.2f} GiB > available-reserve {:.2f} GiB (avail={:.2f})".format(
            needed, headroom, avail_gib))
    return {"mem_available_gib": round(avail_gib, 2), "needed_gib": round(needed, 2), "headroom_gib": round(headroom, 2)}


def verify_frozen_pins() -> Dict[str, str]:
    """Verify exact SHA-256 hashes of all pinned frozen repo files and networks."""
    checked: Dict[str, str] = {}
    for rel, expected in PINNED_FROZEN_FILES.items():
        actual = sha256_file(REPO / rel)
        if actual != expected:
            raise Phase3Error("Frozen file hash mismatch for {}: got {}, expected {}".format(rel, actual, expected))
        checked[rel] = actual
    for mk, info in ALLOWED_NETWORKS.items():
        actual = sha256_file(REPO / info["path"])
        if actual != info["sha256"]:
            raise Phase3Error("Network hash mismatch for {}: got {}, expected {}".format(mk, actual, info["sha256"]))
        checked[info["path"]] = actual
    return checked


def verify_protected_state() -> Dict[str, Any]:
    """Verify clean git tracked state, frozen file pins, 76/76 archives, inherited inventories, and Phase 2 seals."""
    pins = verify_frozen_pins()
    git_proc = subprocess.run(["git", "--no-optional-locks", "diff", "--name-only", "HEAD"],
                              cwd=str(REPO), capture_output=True, text=True)
    if git_proc.returncode != 0:
        raise Phase3Error("git diff check failed: {}".format(git_proc.stderr))
    modified_tracked = [ln.strip() for ln in git_proc.stdout.splitlines() if ln.strip()]
    if modified_tracked:
        raise Phase3Error("Modified tracked frozen files detected: {}".format(modified_tracked))
    p2_state = p2.verify_all_protected_state(p2.DEFAULT_PHASE2_ROOT, capture_if_missing=False)
    p2_proto = p2.load_frozen_protocol(p2.DEFAULT_PHASE2_ROOT, verify_code=True)
    p2_manifest = p2.load_checkpoint_manifest(p2.DEFAULT_PHASE2_ROOT)
    return {
        "ok": bool(p2_state["ok"]),
        "tracked_git_modifications": 0,
        "frozen_file_pins_verified": len(pins),
        "archive_verified": p2_state["archive_verified"],
        "archive_total": p2_state["archive_total"],
        "orig_inventory_entries": p2_state["orig_inventory_entries"],
        "orig_inventory_violations": p2_state["orig_inventory_violations"],
        "ext_inventory_entries": p2_state["ext_inventory_entries"],
        "ext_inventory_violations": p2_state["ext_inventory_violations"],
        "phase1_freeze_sha256": p2_state["phase1_freeze_sha256"],
        "phase2_protocol_sha256": p2_proto["protocol_sha256"],
        "phase2_manifest_sha256": p2_manifest["manifest_sha256"],
    }


def _record_active_clock(stage: str, elapsed_seconds: float, phase3_root: Path) -> Dict[str, Any]:
    """Track cumulative active compute time starting at P3-0b and enforce the 18h hard cap (F4)."""
    path = mp.require_inside_multimap_root(phase3_root / "protocol" / "active_clock.json", phase3_root)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": 1, "total_active_seconds": 0.0, "entries": []}
    data["entries"].append({
        "stage": stage, "elapsed_seconds": round(float(elapsed_seconds), 2),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    })
    data["total_active_seconds"] = round(sum(float(e["elapsed_seconds"]) for e in data["entries"]), 2)
    mp.write_atomic(path, json.dumps(data, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    return data


def _check_active_clock_before_dispatch(phase3_root: Path) -> float:
    path = phase3_root / "protocol" / "active_clock.json"
    if not path.is_file():
        return 0.0
    total = float(json.loads(path.read_text(encoding="utf-8")).get("total_active_seconds", 0.0))
    if total > ACTIVE_WALL_CAP_SECONDS:
        raise Phase3Error("Active compute hard cap exceeded: {:.2f} h > 18.0 h".format(total / 3600.0))
    return total


# --------------------------------------------------------------------------
# Disjoint Seed Guard & Roster Builder
# --------------------------------------------------------------------------
def guard_phase3_seeds(seeds: Iterable[int], purpose: str, map_key: str) -> Tuple[int, ...]:
    """Positive allowlist seed guard refusing spent/reserved TEST, Phase 1, and Phase 2 blocks."""
    key = (str(purpose), str(map_key))
    if key not in PHASE3_SEED_BLOCKS:
        raise Phase3Error("Unauthorized Phase 3 (purpose, map_key)={!r}".format(key))
    lo, hi = PHASE3_SEED_BLOCKS[key]
    out: List[int] = []
    for raw in seeds:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise Phase3Error("Seed must be strict int, got {!r}".format(raw))
        if raw < 0:
            raise Phase3Error("Negative seed refused: {}".format(raw))
        for bname, blo, bhi in PROHIBITED_SEED_BLOCKS:
            if blo <= raw <= bhi:
                raise Phase3Error("Seed {} falls in prohibited block {} [{}, {}]".format(raw, bname, blo, bhi))
        if not (lo <= raw <= hi):
            raise Phase3Error("Seed {} outside allowed block [{}, {}] for {}".format(raw, lo, hi, key))
        out.append(raw)
    if not out:
        raise Phase3Error("Empty seed list for {}".format(key))
    return tuple(out)


def build_phase3_rosters() -> Dict[str, Dict[str, Any]]:
    """Build deterministic N=100 stratified Pattern-2 rosters for Map A and Map B and verify SHAs."""
    rosters: Dict[str, Dict[str, Any]] = {}
    for mk, purpose in (("map_a_v1", "p3_eval_a"), ("map_b_v1", "p3_eval_b")):
        lo, hi = PHASE3_SEED_BLOCKS[(purpose, mk)]
        net_rel = ALLOWED_NETWORKS[mk]["path"]
        seeds = mprot.select_stratified_p2_seeds(str(REPO / net_rel), range(lo, hi + 1), p3s.PROD_QUOTAS)
        guard_phase3_seeds(seeds, purpose, mk)
        list_sha = mprot.canonical_sha256(list(seeds))
        if list_sha != EXPECTED_ROSTER_SHAS[mk]:
            raise Phase3Error("Roster SHA mismatch on {}: got {}, expected {}".format(mk, list_sha, EXPECTED_ROSTER_SHAS[mk]))
        weights = mprot.map_stratum_weights(str(REPO / net_rel))
        clf = sp.pattern2_classifier(str(REPO / net_rel))
        meta = {}
        dest_counts: Dict[str, Dict[str, int]] = {st: defaultdict(int) for st in mprot.WEIGHTED_STRATA}
        for s in seeds:
            c = clf(s)
            meta[str(s)] = {"stratum": c.stratum, "destination": c.destination}
            dest_counts[c.stratum][c.destination] += 1
        mults = {st: sorted(dest_counts[st].values(), reverse=True) for st in mprot.WEIGHTED_STRATA}
        rosters[mk] = {
            "purpose": purpose,
            "seeds": list(seeds),
            "list_sha256": list_sha,
            "quotas": dict(p3s.PROD_QUOTAS),
            "weights": {k: float(v) for k, v in weights.items()},
            "cluster_counts": {st: len(dest_counts[st]) for st in mprot.WEIGHTED_STRATA},
            "destination_multiplicities": mults,
            "scenarios_meta": meta,
        }
    return rosters


def ensure_private_map_a_config(phase3_root: Path = DEFAULT_PHASE3_ROOT) -> Path:
    """Create private Map A .sumocfg and placeholder empty.rou.xml under phase3_root/inputs/."""
    phase3_root = require_phase3_root(phase3_root)
    inp_dir = mp.require_inside_multimap_root(phase3_root / "inputs", phase3_root)
    inp_dir.mkdir(parents=True, exist_ok=True)
    empty_rou = inp_dir / "empty.rou.xml"
    rou_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n</routes>\n'
    if not empty_rou.exists() or empty_rou.read_text(encoding="utf-8") != rou_xml:
        mp.write_atomic(empty_rou, rou_xml.encode("utf-8"), phase3_root)
    net_abs = (REPO / ALLOWED_NETWORKS["map_a_v1"]["path"]).resolve()
    cfg_path = inp_dir / "A.sumocfg"
    cfg_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<configuration>\n"
        "  <input>\n"
        '    <net-file value="{net}"/>\n'
        '    <route-files value="{rou}"/>\n'
        "  </input>\n"
        "  <time>\n"
        '    <begin value="0"/>\n'
        '    <end value="200000"/>\n'
        "  </time>\n"
        "</configuration>\n"
    ).format(net=str(net_abs), rou=str(empty_rou.resolve()))
    if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != cfg_xml:
        mp.write_atomic(cfg_path, cfg_xml.encode("utf-8"), phase3_root)
    return cfg_path


# --------------------------------------------------------------------------
# Honest Phase 2 sd-Only Variance Extraction (for Preflight Calibration)
# --------------------------------------------------------------------------
def extract_phase2_sd_variance_params() -> Dict[str, float]:
    """Fit variance components directly to archived Phase 2 P2_F1F2_sd runs (no optimistic half-split)."""
    prot = p2.load_frozen_protocol(p2.DEFAULT_PHASE2_ROOT, verify_code=True)
    manifest = p2.load_checkpoint_manifest(p2.DEFAULT_PHASE2_ROOT)
    sd_entries = [
        (int(e["train_seed"]), gk)
        for gk, e in sorted(manifest["entries"].items())
        if e["recipe"] == "P2_F1F2_sd"
    ]
    wmeans_by_map: Dict[str, np.ndarray] = {}
    params: Dict[str, float] = {}
    for mk, subdir, short in (("map_a_v1", "map_a_R0", "a"), ("map_b_v1", "map_b_R0", "b")):
        _, meta, weights = p2._roster_meta_from_protocol(prot, mk)
        base = p2.DEFAULT_PHASE2_ROOT / "transfer" / subdir
        a3_by_s = defaultdict(list)
        for rf in sorted((base / "A3-sd" / "attempt1").glob("*/result.json")):
            r = json.loads(rf.read_text(encoding="utf-8"))
            a3_by_s[int(r["scenario_seed"])].append(float(r["mean_cost"]))
        a3_m = {s: sum(v) / len(v) for s, v in a3_by_s.items()}

        ordered_s = sorted(meta)
        seed_wmeans = []
        resid_mat = []  # (5, 150) of sd - A3-sd per scenario
        for _, gk in sd_entries:
            by_s = defaultdict(list)
            for rf in sorted((base / gk / "attempt1").glob("*/result.json")):
                r = json.loads(rf.read_text(encoding="utf-8"))
                by_s[int(r["scenario_seed"])].append(float(r["mean_cost"]))
            by_st = {st: [] for st in weights}
            row = []
            for s in ordered_s:
                mv = sum(by_s[s]) / len(by_s[s])
                by_st[meta[s][0]].append(mv)
                row.append(mv - a3_m[s])
            seed_wmeans.append(sum(weights[st] * (sum(v) / len(v)) for st, v in by_st.items()))
            resid_mat.append(row)

        mat = np.asarray(resid_mat, dtype=np.float64)  # (5, 150)
        wmeans_by_map[short] = np.asarray(seed_wmeans, dtype=np.float64)
        seed_sd = float(np.std(wmeans_by_map[short], ddof=1))

        # Estimate scenario-level arm interaction & seed-by-scenario residual SD from (sd - A3-sd)
        scen_means = mat.mean(axis=0)  # (150,)
        seed_means_unw = mat.mean(axis=1, keepdims=True)
        grand = float(mat.mean())
        resid = mat - scen_means[None, :] - seed_means_unw + grand
        resid_sd = float(np.sqrt(np.sum(resid ** 2) / ((mat.shape[0] - 1) * (mat.shape[1] - 1))))

        # Decompose scen_means into destination cluster variance and within-destination scenario variance
        by_dest = defaultdict(list)
        for j, s in enumerate(ordered_s):
            by_dest[meta[s][1]].append(float(scen_means[j]))
        dest_means = [float(np.mean(v)) for v in by_dest.values()]
        within_sq, within_df = 0.0, 0
        for v in by_dest.values():
            if len(v) > 1:
                m_d = float(np.mean(v))
                within_sq += sum((x - m_d) ** 2 for x in v)
                within_df += len(v) - 1
        scen_var_est = max(0.0, (within_sq / max(within_df, 1)) - (resid_sd ** 2) / mat.shape[0])
        dest_var_est = max(0.0, float(np.var(dest_means, ddof=1)) - scen_var_est / 2.0 - (resid_sd ** 2) / (2.0 * mat.shape[0]))
        # Per-arm interaction scale: conservatively scale destination/scenario arm-interaction by 1/sqrt(2)
        params["seed_sd_" + short] = seed_sd
        params["dest_sd_" + short] = float(math.sqrt(dest_var_est) / math.sqrt(2.0))
        params["scen_sd_" + short] = float(math.sqrt(scen_var_est) / math.sqrt(2.0))
        params["resid_sd_" + short] = float(resid_sd)

    corr_ab = float(np.corrcoef(wmeans_by_map["a"], wmeans_by_map["b"])[0, 1])
    params["corr_ab"] = max(-0.95, min(0.95, corr_ab))
    return params


# --------------------------------------------------------------------------
# Training Command Builder, Launcher & Verifier (P3-0a, P3-0b, P3-1)
# --------------------------------------------------------------------------
def build_training_command(
    *,
    recipe: str,
    train_seed: int,
    attempt_root: Path,
    phase3_root: Path = DEFAULT_PHASE3_ROOT,
    production: bool = True,
) -> List[str]:
    if recipe not in PROD_RECIPES:
        raise Phase3Error("Unknown recipe {!r}".format(recipe))
    if production:
        allowed_seeds = PROD_SEEDS_N if recipe == "P3_N_sd" else PROD_SEEDS_A
        if train_seed not in allowed_seeds:
            raise Phase3Error("Production seed {} not allowed for {}".format(train_seed, recipe))
    else:
        if train_seed != SMOKE_INIT_SEED:
            raise Phase3Error("Smoke seed must be {}, got {}".format(SMOKE_INIT_SEED, train_seed))

    source_mk = RECIPE_SOURCE_MAP[recipe]
    if recipe == "P3_N_sd":
        sumocfg = str(REPO / "configurations" / "fixed" / "myconfig_fixed.sumocfg")
        controlled, spawn = 450, "0.5"
        episodes, eval_every = (150, 50) if production else (2, 2)
        min_pol, max_ep_upd, minibatch = 800, 4, 512
    else:
        sumocfg = str(ensure_private_map_a_config(phase3_root))
        controlled, spawn = 225, "1.0"
        episodes, eval_every = (300, 100) if production else (2, 2)
        min_pol, max_ep_upd, minibatch = 1000000, 2, 256

    cmd = [
        sys.executable, "-B", str(REPO / "train_rl.py"),
        "--sumocfg", sumocfg,
        "--runs-root", str(attempt_root),
        "--run-name", recipe,
        "--seed", str(int(train_seed)),
        "--torch-seed", str(int(train_seed)),
        "--backend", "libsumo",
        "--reward-mode", "legacy",
        "--route-executor", "matched",
        "--target-pattern", "2",
        "--num-target-vehicles", str(controlled),
        "--num-random-vehicles", "150",
        "--spawn-interval", spawn,
        "--eval-spawn-interval", spawn,
        "--episodes", str(episodes),
        "--eval-every", str(eval_every),
        "--eval-policy", "greedy",
        "--eval-stochastic-samples", "0",
        "--schema-version", "v2",
        "--generator-mode", "G2",
        "--enable-live-eta",
        "--include-signal-delay",
        "--first-meaningful-branch",
        "--disable-route-reservations",
        "--disable-detour-throttle",
        "--actor-arch", "mlp",
        "--gamma", "0.995",
        "--popart",
        "--min-policy-decisions", str(min_pol),
        "--max-episodes-per-update", str(max_ep_upd),
        "--minibatch-size", str(minibatch),
    ]
    if not production:
        val_csv = ",".join(str(s) for s in SMOKE_VAL_SEEDS[source_mk])
        cmd.extend(["--eval-seeds", val_csv])
    return cmd


def _training_run_dir(attempt_root: Path, recipe: str, train_seed: int) -> Path:
    net_short = ALLOWED_NETWORKS[RECIPE_SOURCE_MAP[recipe]]["sha256"][:8]
    return attempt_root / net_short / recipe / "seed{}".format(int(train_seed))


def _cpu_worker_env(phase3_root: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env.update(mp.multimap_worker_env(phase3_root))
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO)
    return env


def verify_phase3_training_run(
    run_dir: Path,
    *,
    recipe: str,
    train_seed: int,
    production: bool = True,
) -> Dict[str, Any]:
    """Verify training integrity, zero discards, positive updates, meta.json, and raw checkpoint."""
    source_mk = RECIPE_SOURCE_MAP[recipe]
    source_net_sha = ALLOWED_NETWORKS[source_mk]["sha256"]
    expected_ep = (150 if recipe == "P3_N_sd" else 300) if production else 2
    expected_evals = 3 if production else 1
    expected_val_seeds = list(PROD_VAL_SEEDS) if production else list(SMOKE_VAL_SEEDS[source_mk])

    ckpt_best = run_dir / "policy.best.pt"
    ckpt_meta = run_dir / "policy.best.pt.meta.json"
    ep_csv = run_dir / "policy.clean_episodes.csv"
    eval_csv = run_dir / "policy.clean_frozen_eval.csv"
    prov_jsonl = run_dir / "policy.clean_provenance.jsonl"
    for p in (ckpt_best, ckpt_meta, ep_csv, eval_csv, prov_jsonl):
        if not p.is_file():
            raise Phase3Error("Missing training artifact: {}".format(p))

    with ep_csv.open(encoding="utf-8") as fh:
        ep_rows = list(csv.DictReader(fh))
    if len(ep_rows) != expected_ep:
        raise Phase3Error("{} has {} episode rows, expected {}".format(ep_csv, len(ep_rows), expected_ep))
    discards = [r for r in ep_rows if r.get("status") != "ok"]
    if discards:
        raise Phase3Error("{} has {} discarded episodes".format(ep_csv, len(discards)))

    updates_cum = int(ep_rows[-1].get("updates_cumulative", 0))
    actor_steps_accepted = sum(int(r.get("actor_steps_accepted") or 0) for r in ep_rows)
    genuine_decisions_total = sum(int(r.get("genuine_decisions") or 0) for r in ep_rows)
    actor_samples_total = sum(int(r.get("actor_samples") or 0) for r in ep_rows)
    if updates_cum <= 0 or actor_steps_accepted <= 0:
        raise Phase3Error("{} has no accepted policy updates (updates={}, accepted_steps={})".format(
            run_dir, updates_cum, actor_steps_accepted))

    with eval_csv.open(encoding="utf-8") as fh:
        eval_rows = list(csv.DictReader(fh))
    if len(eval_rows) != expected_evals:
        raise Phase3Error("{} has {} eval rows, expected {}".format(eval_csv, len(eval_rows), expected_evals))

    meta_obj = json.loads(ckpt_meta.read_text(encoding="utf-8"))
    for k in ("episode", "score_key", "aggregate", "per_seed"):
        if k not in meta_obj:
            raise Phase3Error("{} missing required key {!r}".format(ckpt_meta, k))
    selected = [r for r in eval_rows if int(r.get("best_checkpoint_updated", 0)) == 1]
    best_row = selected[-1] if selected else eval_rows[0]
    if int(meta_obj["episode"]) != int(best_row["episode"]):
        raise Phase3Error("{} episode {} != eval CSV {}".format(ckpt_meta, meta_obj["episode"], best_row["episode"]))
    if list(meta_obj["score_key"]) != json.loads(best_row["score_key"]):
        raise Phase3Error("{} score_key mismatch vs eval CSV".format(ckpt_meta))
    if not math.isclose(float(meta_obj["aggregate"]["mean_cost"]), float(best_row["mean_cost"]), rel_tol=0.0, abs_tol=1e-9):
        raise Phase3Error("{} aggregate.mean_cost mismatch vs eval CSV".format(ckpt_meta))
    raw_meta_seeds = [item.get("seed") for item in meta_obj["per_seed"]]
    if any(isinstance(s, bool) or not isinstance(s, int) for s in raw_meta_seeds):
        raise Phase3Error("{} has non-integer per_seed entry".format(ckpt_meta))
    if sorted(raw_meta_seeds) != sorted(expected_val_seeds):
        raise Phase3Error("{} VAL-select seeds mismatch (got {} seeds)".format(ckpt_meta, len(raw_meta_seeds)))
    agg_seed = meta_obj["aggregate"].get("train_seed")
    if isinstance(agg_seed, bool) or not isinstance(agg_seed, int) or agg_seed != int(train_seed):
        raise Phase3Error("{} aggregate.train_seed {!r} != {}".format(ckpt_meta, agg_seed, train_seed))

    # Verify VAL-select baseline consistency across all eval rows (F5)
    baselines = [float(r["baseline_mean_cost"]) for r in eval_rows]
    if any(not math.isclose(b, baselines[0], rel_tol=0.0, abs_tol=1e-9) for b in baselines):
        raise Phase3Error("{} has inconsistent VAL-select baseline_mean_cost across eval rows: {}".format(eval_csv, baselines))

    # Verify raw checkpoint signal_delay, training_provenance (train_seed, run_name, net_sha256), & target runtime interfaces (F5)
    import torch
    p2.verify_raw_checkpoint_signal_delay(ckpt_best, True)
    raw_ckpt = torch.load(str(ckpt_best), map_location="cpu", weights_only=False)
    tprov = raw_ckpt.get("training_provenance") or {}
    if tprov.get("train_seed") != int(train_seed) or isinstance(tprov.get("train_seed"), bool):
        raise Phase3Error("{} training_provenance.train_seed {!r} != {}".format(ckpt_best, tprov.get("train_seed"), train_seed))
    if tprov.get("run_name") != recipe:
        raise Phase3Error("{} training_provenance.run_name {!r} != {!r}".format(ckpt_best, tprov.get("run_name"), recipe))
    if tprov.get("net_sha256") != source_net_sha:
        raise Phase3Error("{} training_provenance.net_sha256 {!r} != {!r}".format(ckpt_best, tprov.get("net_sha256"), source_net_sha))
    if tprov.get("strict_protocol") is not True:
        raise Phase3Error("{} training_provenance.strict_protocol {!r} != True".format(ckpt_best, tprov.get("strict_protocol")))

    saved_desc = mp.describe_multimap_checkpoint(
        ckpt_best, REPO / ALLOWED_NETWORKS[source_mk]["path"], expected_train_net_sha256=source_net_sha,
    )
    if saved_desc["saved_interface_hash"] != EXPECTED_SAVED_INTERFACE_HASHES[recipe]:
        raise Phase3Error("{} saved_interface_hash {} != {}".format(
            ckpt_best, saved_desc["saved_interface_hash"], EXPECTED_SAVED_INTERFACE_HASHES[recipe]))

    runtime_by_map: Dict[str, Dict[str, str]] = {}
    for target_mk in ("map_a_v1", "map_b_v1"):
        td = mp.describe_multimap_checkpoint(
            ckpt_best, REPO / ALLOWED_NETWORKS[target_mk]["path"], expected_train_net_sha256=source_net_sha,
        )
        exp_rt = EXPECTED_RUNTIME_INTERFACE_HASHES[(recipe, target_mk)]
        if td["expected_runtime_interface_hash"] != exp_rt:
            raise Phase3Error("{} runtime interface on {} mismatch: {} != {}".format(
                ckpt_best, target_mk, td["expected_runtime_interface_hash"], exp_rt))
        runtime_by_map[target_mk] = {
            "expected_runtime_interface_hash": td["expected_runtime_interface_hash"],
            "expected_edge_embeddings_sha256": td["expected_edge_embeddings_sha256"],
        }

    # Verify exact provenance JSONL counts & ok statuses (F5)
    prov_lines = [json.loads(ln) for ln in prov_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_prov_counts = {
        "train": expected_ep,
        "baseline": len(expected_val_seeds),
        "frozen_eval": expected_evals * len(expected_val_seeds),
    }
    got_prov_counts = dict(Counter(p.get("purpose") for p in prov_lines))
    if got_prov_counts != expected_prov_counts:
        raise Phase3Error("{} provenance counts {} != {}".format(prov_jsonl, got_prov_counts, expected_prov_counts))
    bad_prov = [p for p in prov_lines if p.get("status") != "ok"]
    if bad_prov:
        raise Phase3Error("{} has {} non-ok provenance entries".format(prov_jsonl, len(bad_prov)))

    return {
        "recipe": recipe,
        "source_map": source_mk,
        "train_seed": int(train_seed),
        "include_signal_delay": True,
        "checkpoint_path": os.path.relpath(ckpt_best, REPO),
        "checkpoint_sha256": sha256_file(ckpt_best),
        "training_net_sha256": source_net_sha,
        "saved_interface_hash": saved_desc["saved_interface_hash"],
        "runtime_by_map": runtime_by_map,
        "episodes": len(ep_rows),
        "updates_cumulative": updates_cum,
        "genuine_decisions_total": genuine_decisions_total,
        "actor_steps_accepted": actor_steps_accepted,
        "actor_samples_total": actor_samples_total,
        "selected_episode": int(best_row["episode"]),
        "best_val_select_mean_cost": float(best_row["mean_cost"]),
        "val_select_baseline_cost": float(best_row["baseline_mean_cost"]),
    }


def _launch_single_training(
    *,
    recipe: str,
    train_seed: int,
    attempt_root: Path,
    phase3_root: Path,
    production: bool,
) -> Dict[str, Any]:
    run_dir = _training_run_dir(attempt_root, recipe, train_seed)
    receipt_path = run_dir / "phase3_train_receipt.json"
    if receipt_path.is_file():
        info = verify_phase3_training_run(run_dir, recipe=recipe, train_seed=train_seed, production=production)
        old = json.loads(receipt_path.read_text(encoding="utf-8"))
        info["wall_seconds"] = old.get("wall_seconds")
        info["peak_rss_gib"] = old.get("peak_rss_gib")
        return info

    cmd = build_training_command(
        recipe=recipe, train_seed=train_seed, attempt_root=attempt_root,
        phase3_root=phase3_root, production=production,
    )
    t0 = time.perf_counter()
    peak_rss_kb = 0
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=_cpu_worker_env(phase3_root),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # Sample child RSS gently while waiting
    log_lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        log_lines.append(line)
        try:
            st = Path("/proc/{}/status".format(proc.pid)).read_text(encoding="utf-8")
            for sl in st.splitlines():
                if sl.startswith("VmHWM:"):
                    peak_rss_kb = max(peak_rss_kb, int(sl.split()[1]))
                    break
        except OSError:
            pass
    rc = proc.wait()
    wall = round(time.perf_counter() - t0, 2)
    if rc != 0:
        tail = "".join(log_lines[-40:])
        raise Phase3Error("Training failed ({} seed={}, rc={}):\n{}".format(recipe, train_seed, rc, tail))

    info = verify_phase3_training_run(run_dir, recipe=recipe, train_seed=train_seed, production=production)
    info["wall_seconds"] = wall
    info["peak_rss_gib"] = round(peak_rss_kb / (1024.0 ** 2), 4) if peak_rss_kb else None
    info["argv"] = cmd
    mp.write_atomic(receipt_path, json.dumps(info, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    return info


def run_training_wave(
    jobs: Sequence[Tuple[str, int]],
    *,
    attempt_root: Path,
    phase3_root: Path = DEFAULT_PHASE3_ROOT,
    workers: int = DEFAULT_WORKERS,
    production: bool = True,
) -> List[Dict[str, Any]]:
    phase3_root = require_phase3_root(phase3_root)
    attempt_root = mp.require_inside_multimap_root(attempt_root, phase3_root)
    attempt_root.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(512 * (1024 ** 2), phase3_root)
    check_ram_headroom(min(workers, len(jobs)), 1.5)
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        futs = [
            ex.submit(
                _launch_single_training,
                recipe=rec, train_seed=s, attempt_root=attempt_root,
                phase3_root=phase3_root, production=production,
            )
            for rec, s in jobs
        ]
        for f in futs:
            results.append(f.result())
    return results


def seal_phase3_checkpoints(
    phase3_root: Path = DEFAULT_PHASE3_ROOT,
    attempt: int = 1,
) -> Dict[str, Any]:
    """Verify all 20 production checkpoints (10 N + 10 A) and seal protocol/checkpoints.json."""
    phase3_root = require_phase3_root(phase3_root)
    attempt_root = phase3_root / "train" / "attempt{}".format(attempt)
    entries: Dict[str, Dict[str, Any]] = {}
    dose_n, dose_a = [], []
    for rec, seeds in (("P3_N_sd", PROD_SEEDS_N), ("P3_A_sd", PROD_SEEDS_A)):
        rec_baselines = []
        for s in seeds:
            rdir = _training_run_dir(attempt_root, rec, s)
            info = verify_phase3_training_run(rdir, recipe=rec, train_seed=s, production=True)
            rec_baselines.append(float(info["val_select_baseline_cost"]))
            receipt = rdir / "phase3_train_receipt.json"
            if receipt.is_file():
                rec_d = json.loads(receipt.read_text(encoding="utf-8"))
                info["wall_seconds"] = rec_d.get("wall_seconds")
                info["peak_rss_gib"] = rec_d.get("peak_rss_gib")
            gkey = p3s.learned_group_key(rec, s, info["checkpoint_sha256"])
            entries[gkey] = info
            (dose_n if rec == "P3_N_sd" else dose_a).append(info["updates_cumulative"])
        if any(not math.isclose(b, rec_baselines[0], rel_tol=0.0, abs_tol=1e-9) for b in rec_baselines):
            raise Phase3Error("Inconsistent VAL-select baseline across {} seeds: {}".format(rec, rec_baselines))

    mean_n = float(np.mean(dose_n))
    mean_a = float(np.mean(dose_a))
    dose_ratio = mean_a / mean_n if mean_n > 0 else 0.0
    dose_summary = {
        "mean_updates_n": mean_n,
        "mean_updates_a": mean_a,
        "updates_ratio_a_over_n": dose_ratio,
        "dose_flag_outside_10pct": not (0.90 <= dose_ratio <= 1.10),
        "note": "Diagnostic only (Plan v3 §3.2: never halts valid verified trainings).",
    }
    manifest = {
        "schema_version": 1,
        "attempt": int(attempt),
        "entries": entries,
        "dose_summary": dose_summary,
    }
    manifest["manifest_sha256"] = mprot.canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    out = mp.require_inside_multimap_root(phase3_root / "protocol" / "checkpoints.json", phase3_root)
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing.get("manifest_sha256") != manifest["manifest_sha256"]:
            raise Phase3Error("Immutable checkpoints.json already exists with different SHA")
        return existing
    mp.write_atomic(out, json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    append_decision({
        "stage": "P3-1", "decision": "CHECKPOINTS_SEALED",
        "manifest_sha256": manifest["manifest_sha256"], "dose_summary": dose_summary,
    }, phase3_root)
    return manifest


def load_phase3_checkpoints(phase3_root: Path = DEFAULT_PHASE3_ROOT) -> Dict[str, Any]:
    phase3_root = require_phase3_root(phase3_root)
    path = phase3_root / "protocol" / "checkpoints.json"
    if not path.is_file():
        raise Phase3Error("Missing sealed checkpoints manifest: {}".format(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    calc = mprot.canonical_sha256({k: v for k, v in data.items() if k != "manifest_sha256"})
    if calc != data.get("manifest_sha256"):
        raise Phase3Error("checkpoints.json SHA mismatch")
    entries = data.get("entries")
    if not isinstance(entries, Mapping) or len(entries) != 2 * p3s.N_SEEDS_PER_ARM:
        raise Phase3Error("checkpoints.json must contain exactly {} entries".format(2 * p3s.N_SEEDS_PER_ARM))
    got = set()
    for e in entries.values():
        ts = e.get("train_seed") if isinstance(e, Mapping) else None
        if isinstance(ts, bool) or not isinstance(ts, int):
            raise Phase3Error("Invalid train_seed in checkpoints.json: {!r}".format(ts))
        got.add((e.get("recipe"), ts))
    want = {("P3_N_sd", s) for s in PROD_SEEDS_N} | {("P3_A_sd", s) for s in PROD_SEEDS_A}
    if got != want:
        raise Phase3Error("checkpoints.json recipe/seed roster mismatch")
    return data


# --------------------------------------------------------------------------
# Child-Process Worker Adapter & Run Validation (Plan v3 §3.3)
# --------------------------------------------------------------------------
_FROZEN_ROSTER_SETS: Optional[Dict[str, frozenset]] = None


def _frozen_production_roster_sets() -> Dict[str, frozenset]:
    global _FROZEN_ROSTER_SETS
    if _FROZEN_ROSTER_SETS is None:
        r = build_phase3_rosters()
        _FROZEN_ROSTER_SETS = {mk: frozenset(int(s) for s in v["seeds"]) for mk, v in r.items()}
    return _FROZEN_ROSTER_SETS


def _check_spec_contract(
    spec: mr.MultimapRunSpec,
    *,
    source_recipe: Optional[str],
    net_sha256: str,
    expected_train_seed: Optional[int] = None,
    expected_ckpt_sha: Optional[str] = None,
) -> None:
    if spec.map_key not in ALLOWED_NETWORKS:
        raise Phase3Error("Unauthorized map_key {!r}".format(spec.map_key))
    info = ALLOWED_NETWORKS[spec.map_key]
    if net_sha256 != info["sha256"]:
        raise Phase3Error("Net SHA mismatch on {}".format(spec.map_key))
    guard_phase3_seeds([spec.scenario_seed], spec.purpose, str(spec.map_key))
    # F8: Production evaluation scenarios must belong to the exact frozen N=100 roster (not merely the block)
    if spec.purpose in ("p3_eval_a", "p3_eval_b"):
        roster = _frozen_production_roster_sets()[str(spec.map_key)]
        if int(spec.scenario_seed) not in roster:
            raise Phase3Error("Scenario {} is outside the frozen N=100 roster for {}".format(spec.scenario_seed, spec.map_key))
    if (spec.load_cell, spec.controlled, spec.background, float(spec.spawn_interval)) != (
        info["load_cell"], info["controlled"], info["background"], float(info["spawn_interval"])
    ):
        raise Phase3Error("Load mismatch for {}: {}".format(spec.map_key, spec))
    if not isinstance(spec.allow_net_mismatch, bool):
        raise Phase3Error("allow_net_mismatch must be bool")
    if spec.arm in mp.LEARNED_ARMS:
        if source_recipe not in RECIPE_SOURCE_MAP:
            raise Phase3Error("Learned spec requires valid source_recipe, got {!r}".format(source_recipe))
        if not spec.include_signal_delay:
            raise Phase3Error("Phase 3 learned runs require include_signal_delay=True")
        source_mk = RECIPE_SOURCE_MAP[source_recipe]
        if (source_recipe, spec.map_key) not in EXPECTED_RUNTIME_INTERFACE_HASHES:
            raise Phase3Error("Unauthorized learned pair ({}, {})".format(source_recipe, spec.map_key))
        want_mismatch = (source_mk != spec.map_key)
        if spec.allow_net_mismatch is not want_mismatch:
            raise Phase3Error("allow_net_mismatch={!r}, expected {!r} for ({} -> {})".format(
                spec.allow_net_mismatch, want_mismatch, source_recipe, spec.map_key))
        if spec.purpose in ("p3_eval_a", "p3_eval_b") and expected_train_seed is not None:
            allowed_ts = PROD_SEEDS_N if source_recipe == "P3_N_sd" else PROD_SEEDS_A
            if int(expected_train_seed) not in allowed_ts:
                raise Phase3Error("Production train_seed {} not allowed for {}".format(expected_train_seed, source_recipe))
        if expected_ckpt_sha is not None and spec.checkpoint:
            actual_sha = sha256_file(mr.repo_path(spec.checkpoint))
            if actual_sha != expected_ckpt_sha:
                raise Phase3Error("Pre-execution checkpoint SHA mismatch: {} != {}".format(actual_sha, expected_ckpt_sha))
    else:
        if spec.allow_net_mismatch is not False:
            raise Phase3Error("Reference runs must have allow_net_mismatch=False")
        if spec.checkpoint is not None:
            raise Phase3Error("Reference runs must have checkpoint=None")


def _build_phase3_descriptor(
    spec: mr.MultimapRunSpec,
    net_path: str,
    *,
    source_recipe: Optional[str],
    expected_train_seed: Optional[int] = None,
    expected_ckpt_sha: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Source-aware replacement for multimap_runner._describe_policy (returns None for reference arms)."""
    if spec.arm not in mp.LEARNED_ARMS:
        return None
    if source_recipe not in RECIPE_SOURCE_MAP or not spec.checkpoint:
        raise Phase3Error("Missing source_recipe or checkpoint for learned arm")
    ckpt_path = mr.repo_path(spec.checkpoint)
    if expected_ckpt_sha is not None and sha256_file(ckpt_path) != expected_ckpt_sha:
        raise Phase3Error("Checkpoint SHA mismatch for {}".format(spec.checkpoint))
    source_net_sha = ALLOWED_NETWORKS[RECIPE_SOURCE_MAP[source_recipe]]["sha256"]
    desc = mp.describe_multimap_checkpoint(
        ckpt_path, net_path, expected_train_net_sha256=source_net_sha,
    )
    if desc["include_signal_delay"] is not True or spec.include_signal_delay is not True:
        raise Phase3Error("Checkpoint {} has include_signal_delay={!r}".format(spec.checkpoint, desc["include_signal_delay"]))
    exp_rt = EXPECTED_RUNTIME_INTERFACE_HASHES[(source_recipe, str(spec.map_key))]
    if desc["expected_runtime_interface_hash"] != exp_rt:
        raise Phase3Error("Runtime interface hash mismatch: {} != {}".format(desc["expected_runtime_interface_hash"], exp_rt))
    # F8: Enforce checkpoint train_seed & run_name pre-execution
    if expected_train_seed is not None:
        if desc.get("train_seed") != int(expected_train_seed):
            raise Phase3Error("Checkpoint train_seed {!r} != expected {}".format(desc.get("train_seed"), expected_train_seed))
    if spec.purpose in ("p3_eval_a", "p3_eval_b"):
        allowed_ts = PROD_SEEDS_N if source_recipe == "P3_N_sd" else PROD_SEEDS_A
        if desc.get("train_seed") not in allowed_ts:
            raise Phase3Error("Production run cannot use checkpoint with train_seed={!r}".format(desc.get("train_seed")))
    return desc


def validate_phase3_run(
    run_dir: Path,
    spec: mr.MultimapRunSpec,
    *,
    source_recipe: Optional[str],
    phase3_root: Path = DEFAULT_PHASE3_ROOT,
    expected_ckpt_sha: Optional[str] = None,
    reconcile_demand: bool = True,
) -> Dict[str, Any]:
    """DRY validator reusing frozen multimap_provenance._validate_run with exact single-message check."""
    run_dir = mp.require_inside_multimap_root(run_dir, phase3_root)
    net_path = mr.repo_path(spec.net)
    net_sha = sha256_file(net_path)
    _check_spec_contract(spec, source_recipe=source_recipe, net_sha256=net_sha)

    res_path = run_dir / "result.json"
    prov_path = run_dir / "provenance.json"
    if not res_path.is_file() or not prov_path.is_file():
        raise Phase3Error("Missing result.json or provenance.json in {}".format(run_dir))
    result = json.loads(res_path.read_text(encoding="utf-8"))
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    # Strict bool check on serialized allow_net_mismatch
    for obj_name, obj in (("provenance", prov.get("extra", {}).get("spec", {})), ("result", result.get("spec", {}))):
        raw_mm = obj.get("allow_net_mismatch")
        if not isinstance(raw_mm, bool) or raw_mm is not spec.allow_net_mismatch:
            raise Phase3Error("{} allow_net_mismatch {!r} != {!r}".format(obj_name, raw_mm, spec.allow_net_mismatch))

    ckpt_desc = _build_phase3_descriptor(spec, str(net_path), source_recipe=source_recipe)
    if expected_ckpt_sha is not None:
        if ckpt_desc is None or ckpt_desc["checkpoint_sha256"] != expected_ckpt_sha:
            raise Phase3Error("Checkpoint SHA mismatch in {}".format(run_dir))
        if result.get("checkpoint_sha256") != expected_ckpt_sha:
            raise Phase3Error("result.json checkpoint_sha256 mismatch in {}".format(run_dir))

    expected = spec.expected()
    expected["net_sha256"] = net_sha
    problems = mp._validate_run(run_dir, expected, ckpt_desc)
    expected_p1_prefix = "scenario seed: Unknown purpose {!r}".format(spec.purpose)
    unexpected = [p for p in problems if not p.startswith(expected_p1_prefix)]
    if unexpected or (len(problems) - len(unexpected)) != 1:
        raise Phase3Error("Validation failed for {}: {}".format(run_dir, problems))

    manifest = json.loads((run_dir / "demand_manifest.json").read_text(encoding="utf-8"))
    ctrl_dests = {t["destination_edge"] for t in manifest["trips"] if t["vehicle_class"] == "controlled"}
    if len(ctrl_dests) != 1:
        raise Phase3Error("{} has {} controlled destinations, expected 1".format(run_dir, len(ctrl_dests)))
    dest = next(iter(ctrl_dests))
    clf_info = sp.pattern2_classifier(net_path)(spec.scenario_seed)
    if dest != clf_info.destination or result.get("stratum") != clf_info.stratum or clf_info.stratum == "X":
        raise Phase3Error("{} destination/stratum ({},{}) != classifier ({},{})".format(
            run_dir, dest, result.get("stratum"), clf_info.destination, clf_info.stratum))

    if reconcile_demand:
        qm.reconcile_demand_for_qualification(
            run_dir, net_path, int(spec.controlled), int(spec.background),
            allow_nyc_unreachable_bg=(spec.map_key == "fixed_nyc"),
            root=phase3_root,
        )

    if int(result.get("live_conflicting_greens", 0)) > 0:
        raise Phase3Error("HARD HALT: live_conflicting_greens={} in {}".format(result["live_conflicting_greens"], run_dir))

    safety = ms.extract_safety_event_counts(run_dir, result)
    ctrl_n = int(spec.controlled)
    ytel_per_1k = 1000.0 * float(safety["counts"]["yielding_teleport"]) / float(ctrl_n)
    row = dict(
        result,
        destination=dest,
        source_recipe=source_recipe,
        include_signal_delay=bool(spec.include_signal_delay),
        yielding_teleport_per_1k=ytel_per_1k,
        sumo_seed=(prov.get("seeds") or {}).get("sumo"),
        unrouted_bg_pairs=sorted(
            (t["vehicle_id"], t["origin_edge"], t["destination_edge"])
            for t in manifest["trips"] if t["vehicle_class"] == "background" and not t.get("routed", True)
        ),
        run_dir=os.path.relpath(run_dir, phase3_root),
    )
    return {"row": row, "safety": safety, "result": result}


def _run_id(spec: mr.MultimapRunSpec) -> str:
    return "s{}_r{}".format(int(spec.scenario_seed), int(spec.sumo_replicate))


def run_worker_task(task_json_path: Path) -> Dict[str, Any]:
    """Execute one isolated evaluation inside a fresh child process with local _describe_policy patch."""
    verify_frozen_pins()
    payload = json.loads(Path(task_json_path).read_text(encoding="utf-8"))
    phase3_root = require_phase3_root(Path(payload["phase3_root"]))
    run_dir = mp.require_inside_multimap_root(Path(payload["run_dir"]), phase3_root)
    spec = mr.MultimapRunSpec.from_dict(payload["spec"])
    source_recipe = payload.get("source_recipe")
    expected_ckpt_sha = payload.get("expected_ckpt_sha")
    expected_train_seed = payload.get("expected_train_seed")

    if os.path.lexists(run_dir):
        raise FileExistsError("{} already exists (use next numbered attempt)".format(run_dir))

    net_path = mr.repo_path(spec.net)
    net_sha = sha256_file(net_path)
    _check_spec_contract(
        spec, source_recipe=source_recipe, net_sha256=net_sha,
        expected_train_seed=expected_train_seed, expected_ckpt_sha=expected_ckpt_sha,
    )

    orig_describe = mr._describe_policy
    mr._describe_policy = lambda s, np_: _build_phase3_descriptor(
        s, np_, source_recipe=source_recipe,
        expected_train_seed=expected_train_seed, expected_ckpt_sha=expected_ckpt_sha,
    )
    try:
        with mr._environment(mp.multimap_worker_env(phase3_root)), contextlib.chdir(REPO):
            mr._execute(spec, run_dir, phase3_root, net_path, net_sha)
    finally:
        mr._describe_policy = orig_describe

    # Validate raw output, compress events.jsonl -> events.jsonl.gz, revalidate archive
    val = validate_phase3_run(
        run_dir, spec, source_recipe=source_recipe, phase3_root=phase3_root,
        expected_ckpt_sha=expected_ckpt_sha, reconcile_demand=True,
    )
    mp.archive_events_jsonl(run_dir, root=phase3_root)
    mp.verify_events_archive(run_dir)
    validate_phase3_run(
        run_dir, spec, source_recipe=source_recipe, phase3_root=phase3_root,
        expected_ckpt_sha=expected_ckpt_sha, reconcile_demand=False,
    )

    # Write independent receipt outside legacy completion.json
    receipt = {
        "schema_version": 1,
        "run_id": _run_id(spec),
        "source_recipe": source_recipe,
        "train_seed": expected_train_seed,
        "checkpoint_sha256": val["row"].get("checkpoint_sha256"),
        "mean_cost": val["row"]["mean_cost"],
        "yielding_teleport_per_1k": val["row"]["yielding_teleport_per_1k"],
        "collision_count": int(val["safety"]["counts"]["collision"]),
        "emergency_stop_count": int(val["safety"]["counts"]["emergency_stop"]),
        "live_conflicting_greens": int(val["safety"]["live_conflicting_greens"]),
        "multimap_runner_sha256": PINNED_FROZEN_FILES["tools/multimap_runner.py"],
        "multimap_provenance_sha256": PINNED_FROZEN_FILES["tools/multimap_provenance.py"],
    }
    mp.write_atomic(run_dir / "phase3_run_receipt.json", json.dumps(receipt, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    return receipt


def _dispatch_worker_subprocess(
    spec: mr.MultimapRunSpec,
    run_dir: Path,
    *,
    source_recipe: Optional[str],
    expected_ckpt_sha: Optional[str],
    phase3_root: Path,
    expected_train_seed: Optional[int] = None,
) -> Dict[str, Any]:
    tmp_dir = mp.require_inside_multimap_root(phase3_root / "tmp", phase3_root)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, task_file = tempfile.mkstemp(prefix="p3_task_", suffix=".json", dir=str(tmp_dir))
    os.close(fd)
    task_path = Path(task_file)
    try:
        task_payload = {
            "phase3_root": str(phase3_root),
            "run_dir": str(run_dir),
            "source_recipe": source_recipe,
            "expected_ckpt_sha": expected_ckpt_sha,
            "expected_train_seed": expected_train_seed,
            "spec": spec.to_dict(),
        }
        task_path.write_text(json.dumps(task_payload), encoding="utf-8")
        cmd = [sys.executable, "-B", str(REPO / "tools" / "phase3.py"), "--worker", str(task_path)]
        proc = subprocess.run(cmd, cwd=str(REPO), env=_cpu_worker_env(phase3_root),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise Phase3Error("Worker failed for {} (rc={}):\n{}\n{}".format(
                _run_id(spec), proc.returncode, proc.stdout[-1000:], proc.stderr[-1000:]))
        return json.loads((run_dir / "phase3_run_receipt.json").read_text(encoding="utf-8"))
    finally:
        if task_path.exists():
            task_path.unlink()


def _spec_for_arm(
    *,
    arm_label: str,
    map_key: str,
    purpose: str,
    stage: str,
    scenario_seed: int,
    stratum: str,
    sumo_replicate: int,
    source_recipe: Optional[str] = None,
    checkpoint: Optional[str] = None,
    train_seed: Optional[int] = None,
) -> mr.MultimapRunSpec:
    del stratum, train_seed
    info = ALLOWED_NETWORKS[map_key]
    if source_recipe is not None:
        arm, finalist, sd = "L*", "F1F2", True
        allow_mm = (RECIPE_SOURCE_MAP[source_recipe] != map_key)
    elif arm_label == "A0t":
        arm, finalist, sd, allow_mm = "A0t", None, False, False
    elif arm_label == "A3-sd":
        arm, finalist, sd, allow_mm = "A3", None, True, False
    elif arm_label == "A4*-F1F2-sd":
        arm, finalist, sd, allow_mm = "A4*", "F1F2", True, False
    else:
        raise Phase3Error("Unsupported Phase 3 arm_label {!r}".format(arm_label))

    return mr.MultimapRunSpec(
        arm=arm,
        net=info["path"],
        scenario_seed=int(scenario_seed),
        purpose=purpose,
        map_key=map_key,
        stage=stage,
        load_cell=info["load_cell"],
        controlled=int(info["controlled"]),
        background=int(info["background"]),
        spawn_interval=float(info["spawn_interval"]),
        pattern=2,
        sumo_replicate=int(sumo_replicate),
        finalist=finalist,
        checkpoint=checkpoint,
        include_signal_delay=sd,
        allow_net_mismatch=allow_mm,
        policy_seed=0,
    )


def _specs_for_group(
    *,
    arm_label: str,
    map_key: str,
    purpose: str,
    stage: str,
    seeds: Sequence[int],
    meta: Mapping[int, Tuple[str, str]],
    source_recipe: Optional[str] = None,
    checkpoint: Optional[str] = None,
    train_seed: Optional[int] = None,
) -> List[mr.MultimapRunSpec]:
    specs: List[mr.MultimapRunSpec] = []
    for s in seeds:
        st = meta[int(s)][0]
        reps = (0,) if st == "M" else (0, 1, 2)
        for rep in reps:
            specs.append(_spec_for_arm(
                arm_label=arm_label, map_key=map_key, purpose=purpose, stage=stage,
                scenario_seed=int(s), stratum=st, sumo_replicate=rep,
                source_recipe=source_recipe, checkpoint=checkpoint, train_seed=train_seed,
            ))
    return specs


def _revalidate_sealed_group(
    specs: Sequence[mr.MultimapRunSpec],
    attempt_dir: Path,
    *,
    source_recipe: Optional[str],
    expected_ckpt_sha: Optional[str],
    phase3_root: Path,
    reconcile_demand: bool = False,
) -> Dict[str, Any]:
    gm_path = attempt_dir / "group_manifest.json"
    if not gm_path.is_file():
        raise Phase3Error("Missing group_manifest.json in {}".format(attempt_dir))
    gm = json.loads(gm_path.read_text(encoding="utf-8"))
    if int(gm.get("count", -1)) != len(specs):
        raise Phase3Error("Group manifest count mismatch in {}".format(attempt_dir))
    if gm.get("group") != attempt_dir.parent.name:
        raise Phase3Error("Group manifest group {!r} != {!r} in {}".format(gm.get("group"), attempt_dir.parent.name, attempt_dir))
    want_att = attempt_dir.name
    if "attempt{}".format(gm.get("attempt")) != want_att:
        raise Phase3Error("Group manifest attempt {!r} != {!r} in {}".format(gm.get("attempt"), want_att, attempt_dir))
    want_ids_sha = mprot.canonical_sha256([_run_id(s) for s in specs])
    if gm.get("run_ids_sha256") != want_ids_sha:
        raise Phase3Error("Group manifest run_ids_sha256 mismatch in {}".format(attempt_dir))
    if gm.get("source_recipe") != source_recipe or gm.get("expected_ckpt_sha") != expected_ckpt_sha:
        raise Phase3Error("Group manifest provenance mismatch in {}".format(attempt_dir))
    rows, safety_rows, run_dirs = [], [], []
    for spec in specs:
        rdir = attempt_dir / _run_id(spec)
        run_dirs.append(rdir)
        mp.verify_events_archive(rdir)
        v = validate_phase3_run(
            rdir, spec, source_recipe=source_recipe, phase3_root=phase3_root,
            expected_ckpt_sha=expected_ckpt_sha, reconcile_demand=reconcile_demand,
        )
        rows.append(v["row"])
        safety_rows.append(v["safety"])
    incidents = p2.extract_incident_records(run_dirs, phase3_root)
    if int(gm.get("incidents_count", -1)) != len(incidents):
        raise Phase3Error("Group manifest incidents_count {} != rebuilt {} in {}".format(
            gm.get("incidents_count"), len(incidents), attempt_dir))
    return {"rows": rows, "safety_records": safety_rows, "incidents": incidents, "count": len(rows)}


def _load_or_run_group(
    specs: Sequence[mr.MultimapRunSpec],
    group_dir: Path,
    *,
    source_recipe: Optional[str],
    expected_ckpt_sha: Optional[str],
    phase3_root: Path,
    workers: int,
    attempt: int = 1,
    retry_reason: Optional[str] = None,
    expected_train_seed: Optional[int] = None,
) -> Dict[str, Any]:
    require_retry_reason(attempt, retry_reason)
    attempt_dir = mp.require_inside_multimap_root(group_dir / "attempt{}".format(attempt), phase3_root)
    if (attempt_dir / "group_manifest.json").is_file():
        return _revalidate_sealed_group(
            specs, attempt_dir, source_recipe=source_recipe,
            expected_ckpt_sha=expected_ckpt_sha, phase3_root=phase3_root,
        )
    attempt_dir.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(len(specs) * 6 * (1024 ** 2), phase3_root)
    check_ram_headroom(workers, 1.0)

    pending = [s for s in specs if not (attempt_dir / _run_id(s) / "phase3_run_receipt.json").is_file()]
    if pending:
        # F3: Bounded active window so an integrity/live-conflict failure halts further dispatch immediately.
        it = iter(pending)
        active: Dict[concurrent.futures.Future, mr.MultimapRunSpec] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            def _submit_next() -> bool:
                try:
                    sp_next = next(it)
                except StopIteration:
                    return False
                fut = ex.submit(
                    _dispatch_worker_subprocess,
                    sp_next, attempt_dir / _run_id(sp_next),
                    source_recipe=source_recipe, expected_ckpt_sha=expected_ckpt_sha,
                    phase3_root=phase3_root, expected_train_seed=expected_train_seed,
                )
                active[fut] = sp_next
                return True

            for _ in range(workers):
                if not _submit_next():
                    break
            while active:
                done_set, _ = concurrent.futures.wait(
                    list(active.keys()), return_when=concurrent.futures.FIRST_COMPLETED,
                )
                # F3: Check EVERY completed future before submitting any replacement
                batch_records = []
                first_exc: Optional[BaseException] = None
                for fut in done_set:
                    active.pop(fut, None)
                    try:
                        batch_records.append(fut.result())
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                if first_exc is not None:
                    for rem in list(active.keys()):
                        rem.cancel()
                    raise first_exc
                for rec in batch_records:
                    if rec["collision_count"] > 0 or rec["emergency_stop_count"] > 0:
                        append_incident({
                            "group": group_dir.name, "run_id": rec["run_id"],
                            "collisions": rec["collision_count"],
                            "emergency_stops": rec["emergency_stop_count"],
                            "status": "QUEUED_FOR_P3_4_AUDIT",
                        }, phase3_root)
                    _submit_next()

    # Seal complete group
    rows, safety_rows, run_dirs = [], [], []
    for spec in specs:
        rdir = attempt_dir / _run_id(spec)
        run_dirs.append(rdir)
        mp.verify_events_archive(rdir)
        v = validate_phase3_run(
            rdir, spec, source_recipe=source_recipe, phase3_root=phase3_root,
            expected_ckpt_sha=expected_ckpt_sha, reconcile_demand=False,
        )
        rows.append(v["row"])
        safety_rows.append(v["safety"])
    incidents = p2.extract_incident_records(run_dirs, phase3_root)
    gm = {
        "schema_version": 1,
        "group": group_dir.name,
        "attempt": int(attempt),
        "retry_reason": retry_reason,
        "count": len(specs),
        "source_recipe": source_recipe,
        "expected_ckpt_sha": expected_ckpt_sha,
        "incidents_count": len(incidents),
        "run_ids_sha256": mprot.canonical_sha256([_run_id(s) for s in specs]),
    }
    mp.write_atomic(attempt_dir / "group_manifest.json", json.dumps(gm, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    return {"rows": rows, "safety_records": safety_rows, "incidents": incidents, "count": len(rows)}


# --------------------------------------------------------------------------
# Offline Audit C (Signal-Delay Actor Sensitivity, Plan v3 §2.2)
# --------------------------------------------------------------------------
def run_offline_audit_c(
    checkpoints_manifest: Mapping[str, Any],
    phase3_root: Path = DEFAULT_PHASE3_ROOT,
) -> Dict[str, Any]:
    """Score all 20 production actors on synthetic zero-padded candidate states (off vs sd ETA)."""
    from dataclasses import replace
    from core.Util import ConnectionInfo
    from core.candidate_metrics import FEATURE_NAMES_V2, serialize_candidate_v2
    from core.demand_manifest import load_net
    from core.live_eta import LiveETAConfig, LiveETAEstimator
    from core.route_candidate_generator import RouteCandidateGenerator
    from core.target_vehicles_generation_protocols import target_vehicles_generator

    phase3_root = require_phase3_root(phase3_root)
    audit_tmp_root = mp.require_inside_multimap_root(phase3_root / "tmp" / "audit_c_demand", phase3_root)
    audit_tmp_root.mkdir(parents=True, exist_ok=True)
    audit_c: Dict[str, Dict[str, Any]] = {}

    for mk in ("fixed_nyc", "map_a_v1", "map_b_v1"):
        net_path = str((REPO / ALLOWED_NETWORKS[mk]["path"]).resolve())
        net = load_net(net_path)
        ci = ConnectionInfo(net_path)
        est_off = LiveETAEstimator(ci, net, LiveETAConfig(include_signal_delay=False))
        est_sd = LiveETAEstimator(ci, net, LiveETAConfig(include_signal_delay=True))
        gen_off = RouteCandidateGenerator(ci, net, generator_mode="G2", schema_version="v2", live_eta_estimator=est_off)
        info = ALLOWED_NETWORKS[mk]
        tvg = target_vehicles_generator(net_path)

        ident_off_buf: List[np.ndarray] = []
        ident_sd_buf: List[np.ndarray] = []
        ident_mask_buf: List[np.ndarray] = []
        for s in AUDIT_C_SEEDS[mk]:
            guard_phase3_seeds([s], "p3_audit_c", mk)
            sdir = audit_tmp_root / mk / "s{}".format(s)
            if sdir.exists():
                shutil.rmtree(sdir)
            sdir.mkdir(parents=True, exist_ok=True)
            try:
                _, manifest = tvg.generate_vehicles(
                    num_target_vehicles=50,
                    num_random_vehicles=0,
                    pattern=2,
                    target_xml_file=str(sdir / "routes.rou.xml"),
                    net_xml_file=net_path,
                    spawn_interval=float(info["spawn_interval"]),
                    seed=int(s),
                    run_dir=str(sdir),
                    return_manifest=True,
                )
                ctrl = sorted(
                    (t for t in manifest.trips if t.vehicle_class == "controlled"),
                    key=lambda t: str(t.vehicle_id),
                )
                for trip in ctrl:
                    orig, dest = str(trip.origin_edge), str(trip.destination_edge)
                    paths_off = gen_off._feasible_paths(orig, dest, lambda _: 0.0, None)[0]
                    if not paths_off:
                        continue
                    cands_off = gen_off.get_candidates(orig, dest, lambda _: 0.0, current_route_edges=paths_off[0])
                    if not cands_off:
                        continue
                    mat_off = np.zeros((md.ROUTE_K, len(FEATURE_NAMES_V2)), dtype=np.float32)
                    mat_sd = np.zeros((md.ROUTE_K, len(FEATURE_NAMES_V2)), dtype=np.float32)
                    msk = np.zeros(md.ROUTE_K, dtype=bool)
                    base_sd_eta = est_sd.path_eta(cands_off[0].route_edges)[0]
                    for idx, cand in enumerate(cands_off[: md.ROUTE_K]):
                        mat_off[idx] = serialize_candidate_v2(cand.metrics)
                        cand_sd_eta = est_sd.path_eta(cand.route_edges)[0]
                        m_sd = replace(
                            cand.metrics,
                            eta_live_s=float(cand_sd_eta),
                            eta_live_delta_s=float(cand_sd_eta - base_sd_eta),
                        )
                        mat_sd[idx] = serialize_candidate_v2(m_sd)
                        msk[idx] = True
                    ident_off_buf.append(mat_off)
                    ident_sd_buf.append(mat_sd)
                    ident_mask_buf.append(msk)
            finally:
                if sdir.exists():
                    shutil.rmtree(sdir)

        if not ident_off_buf:
            raise Phase3Error("Empty Audit C snapshot set on {}".format(mk))

        def _pad201(f_arr: np.ndarray) -> np.ndarray:
            n = f_arr.shape[0]
            out = np.zeros((n, md.FULL_OBS_DIM), dtype=np.float32)
            out[:, md.BASE_OBS_DIM :] = f_arr.reshape(n, -1)
            return out

        arr_off = _pad201(np.stack(ident_off_buf, axis=0))
        arr_sd = _pad201(np.stack(ident_sd_buf, axis=0))
        arr_m = np.stack(ident_mask_buf, axis=0)

        audit_c[mk] = {}
        for gkey, entry in sorted(checkpoints_manifest["entries"].items()):
            audit_c[mk][gkey] = p2._score_actor_choice_sensitivity(
                REPO / entry["checkpoint_path"], arr_off, arr_sd, arr_m,
            )

    report = {
        "schema_version": 1,
        "ok": True,
        "synthetic_zero_padded_audit": True,
        "checkpoint_manifest_sha256": checkpoints_manifest["manifest_sha256"],
        "audit_c_actor_sensitivity": audit_c,
    }
    out = mp.require_inside_multimap_root(phase3_root / "reports" / "audit_c.json", phase3_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(report, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
    return report


# --------------------------------------------------------------------------
# Stage Orchestrators: P3-0a, P3-0b, P3-1, P3-2, P3-3, P3-4
# --------------------------------------------------------------------------
def run_p3_0a_freeze(phase3_root: Path = DEFAULT_PHASE3_ROOT, workers: int = 2) -> Dict[str, Any]:
    """Stage P3-0a: Protected check, private Map A config, preflight, smoke, determinism, protocol freeze."""
    phase3_root = require_phase3_root(phase3_root)
    with campaign_lock(phase3_root):
        prot_state = verify_protected_state()
        ensure_private_map_a_config(phase3_root)
        rosters = build_phase3_rosters()
        disk = check_disk_headroom(2 * (1024 ** 3), phase3_root)

        # 1. Honest sd-only Monte Carlo preflight (5,000 x 2,000, seed 200005) — strictly validate cached params (F9)
        pre_path = phase3_root / "reports" / "preflight.json"
        if pre_path.is_file():
            preflight = json.loads(pre_path.read_text(encoding="utf-8"))
        else:
            vparams = extract_phase2_sd_variance_params()
            preflight = p3s.run_phase3_preflight(
                rosters["map_a_v1"]["destination_multiplicities"],
                rosters["map_b_v1"]["destination_multiplicities"],
                rosters["map_a_v1"]["weights"],
                rosters["map_b_v1"]["weights"],
                variance_params=vparams,
            )
            pre_path.parent.mkdir(parents=True, exist_ok=True)
            mp.write_atomic(pre_path, json.dumps(preflight, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
        want_cases = {
            "base_global_null", "base_partial_null_a_only", "base_partial_null_b_only",
            "base_all_benefit_10s", "base_all_benefit_5s", "stress_asymmetric_var_null", "stress_dest_2x_null",
        }
        want_vparams = {
            "seed_sd_a", "seed_sd_b", "dest_sd_a", "dest_sd_b",
            "scen_sd_a", "scen_sd_b", "resid_sd_a", "resid_sd_b", "corr_ab",
        }
        cases_obj = preflight.get("cases")
        vparams_obj = preflight.get("variance_params")
        if (
            preflight.get("passed") is not True
            or int(preflight.get("trials", 0)) != p3s.PREFLIGHT_TRIALS
            or int(preflight.get("draws", 0)) != p3s.PREFLIGHT_DRAWS
            or int(preflight.get("rng_seed", -1)) != p3s.PREFLIGHT_RNG_SEED
            or int(preflight.get("n_seeds_per_arm", -1)) != p3s.N_SEEDS_PER_ARM
            or float(preflight.get("max_fwer_upper_95", 1.0)) > p3s.ALPHA_FAMILY
            or not isinstance(cases_obj, Mapping) or set(cases_obj.keys()) != want_cases
            or not isinstance(vparams_obj, Mapping) or set(vparams_obj.keys()) != want_vparams
        ):
            raise Phase3Error("P3-0a preflight validation FAILED: {}".format({
                k: preflight.get(k) for k in ("passed", "trials", "draws", "rng_seed", "n_seeds_per_arm", "max_fwer_upper_95")
            }))

        # 2. Smoke training (2 ep x N,A repeated twice for bit-exact determinism)
        smoke_train: Dict[str, Any] = {}
        for rec in PROD_RECIPES:
            r1 = run_training_wave([(rec, SMOKE_INIT_SEED)], attempt_root=phase3_root / "smoke" / "train_r1",
                                   phase3_root=phase3_root, workers=1, production=False)[0]
            r2 = run_training_wave([(rec, SMOKE_INIT_SEED)], attempt_root=phase3_root / "smoke" / "train_r2",
                                   phase3_root=phase3_root, workers=1, production=False)[0]
            if r1["checkpoint_sha256"] != r2["checkpoint_sha256"]:
                raise Phase3Error("Smoke training non-deterministic for {}: {} != {}".format(
                    rec, r1["checkpoint_sha256"], r2["checkpoint_sha256"]))
            smoke_train[rec] = r1

        # 3. Smoke eval + adapter parity + determinism + N/A load-cell descriptive check
        smoke_eval_summary: Dict[str, Any] = {}
        smoke_dir = phase3_root / "smoke" / "eval"
        for mk in ("fixed_nyc", "map_a_v1", "map_b_v1"):
            clf = sp.pattern2_classifier(str(REPO / ALLOWED_NETWORKS[mk]["path"]))
            s_seeds = SMOKE_EVAL_SEEDS[mk]
            s_meta = {s: (clf(s).stratum, clf(s).destination) for s in s_seeds}
            groups_to_run: List[Tuple[str, Optional[str], Optional[str], Optional[int]]] = [
                ("A0t", None, None, None),
                ("A3-sd", None, None, None),
            ]
            if mk != "fixed_nyc":
                groups_to_run.append(("A4*-F1F2-sd", None, None, None))
                groups_to_run.append(("P3_N_sd", "P3_N_sd", smoke_train["P3_N_sd"]["checkpoint_path"], SMOKE_INIT_SEED))
                groups_to_run.append(("P3_A_sd", "P3_A_sd", smoke_train["P3_A_sd"]["checkpoint_path"], SMOKE_INIT_SEED))
            else:
                groups_to_run.append(("P3_N_sd", "P3_N_sd", smoke_train["P3_N_sd"]["checkpoint_path"], SMOKE_INIT_SEED))

            map_res: Dict[str, Any] = {}
            for gname, srec, ckpt, tseed in groups_to_run:
                specs = [
                    _spec_for_arm(
                        arm_label=gname, map_key=mk, purpose="p3_smoke", stage="p3_0a_smoke",
                        scenario_seed=s, stratum=s_meta[s][0], sumo_replicate=0,
                        source_recipe=srec, checkpoint=ckpt, train_seed=tseed,
                    )
                    for s in s_seeds
                ]
                exp_sha = smoke_train[srec]["checkpoint_sha256"] if srec else None
                # F9: Explicit original-vs-adapter descriptor parity check for NYC-trained and reference arms
                if srec in (None, "P3_N_sd"):
                    orig_d = mr._describe_policy(specs[0], str((REPO / ALLOWED_NETWORKS[mk]["path"]).resolve()))
                    p3_d = _build_phase3_descriptor(
                        specs[0], str((REPO / ALLOWED_NETWORKS[mk]["path"]).resolve()),
                        source_recipe=srec, expected_train_seed=tseed, expected_ckpt_sha=exp_sha,
                    )
                    if orig_d != p3_d:
                        raise Phase3Error("Adapter descriptor parity mismatch on {} {}: {} != {}".format(mk, gname, orig_d, p3_d))
                g = _load_or_run_group(
                    specs, smoke_dir / mk / gname, source_recipe=srec, expected_ckpt_sha=exp_sha,
                    phase3_root=phase3_root, workers=min(workers, len(specs)), attempt=1,
                    expected_train_seed=tseed,
                )
                map_res[gname] = {
                    "count": g["count"],
                    "mean_cost": float(np.mean([r["mean_cost"] for r in g["rows"]])),
                    "stalled_veh_s_mean": float(np.mean([r["stalled_veh_s"] for r in g["rows"]])),
                }
            # Determinism repeat on first M scenario for P3_A_sd on Map A and Map B
            if mk != "fixed_nyc":
                s0 = s_seeds[0]
                det_spec = _spec_for_arm(
                    arm_label="P3_A_sd", map_key=mk, purpose="p3_smoke", stage="p3_0a_smoke",
                    scenario_seed=s0, stratum=s_meta[s0][0], sumo_replicate=0,
                    source_recipe="P3_A_sd", checkpoint=smoke_train["P3_A_sd"]["checkpoint_path"], train_seed=SMOKE_INIT_SEED,
                )
                det_dir = smoke_dir / mk / "det_repeat" / _run_id(det_spec)
                if not (det_dir / "phase3_run_receipt.json").is_file():
                    _dispatch_worker_subprocess(
                        det_spec, det_dir, source_recipe="P3_A_sd",
                        expected_ckpt_sha=smoke_train["P3_A_sd"]["checkpoint_sha256"], phase3_root=phase3_root,
                    )
                orig_r = json.loads((smoke_dir / mk / "P3_A_sd" / "attempt1" / _run_id(det_spec) / "result.json").read_text(encoding="utf-8"))
                rep_r = json.loads((det_dir / "result.json").read_text(encoding="utf-8"))
                if orig_r["trajectory_hash"] != rep_r["trajectory_hash"] or orig_r["mean_cost"] != rep_r["mean_cost"]:
                    raise Phase3Error("Smoke eval determinism failed on {}".format(mk))
            smoke_eval_summary[mk] = map_res

        smoke_report = {"ok": True, "train": smoke_train, "eval": smoke_eval_summary}
        mp.write_atomic(phase3_root / "smoke" / "smoke_report.json",
                        json.dumps(smoke_report, indent=1, sort_keys=True).encode("utf-8"), phase3_root)

        # 4. Freeze immutable code-bound phase3_protocol.json
        protocol = {
            "schema_version": 1,
            "plan_version": "Phase 3 Plan v3",
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "code_hashes": {
                "phase3_py": sha256_file(REPO / "tools" / "phase3.py"),
                "phase3_stats_py": sha256_file(REPO / "tools" / "phase3_stats.py"),
                **PINNED_FROZEN_FILES,
            },
            "networks": ALLOWED_NETWORKS,
            "expected_saved_interfaces": EXPECTED_SAVED_INTERFACE_HASHES,
            "expected_runtime_interfaces": {"{}->{}".format(k[0], k[1]): v for k, v in EXPECTED_RUNTIME_INTERFACE_HASHES.items()},
            "seeds": {
                "prod_n": list(PROD_SEEDS_N),
                "prod_a": list(PROD_SEEDS_A),
                "canary_n": list(CANARY_SEEDS_N),
                "canary_a": list(CANARY_SEEDS_A),
            },
            "rosters": rosters,
            "preflight_summary": {
                "passed": preflight["passed"],
                "max_empirical_fwer": preflight["max_empirical_fwer"],
                "max_fwer_upper_95": preflight["max_fwer_upper_95"],
                "power_report_only": preflight["power_report_only"],
                "trials": preflight["trials"],
                "draws": preflight["draws"],
            },
            "smoke_summary": {"ok": True, "train_shas": {k: v["checkpoint_sha256"] for k, v in smoke_train.items()}},
            "protected_state": prot_state,
            "disk_check": disk,
        }
        protocol["protocol_sha256"] = mprot.canonical_sha256({k: v for k, v in protocol.items() if k != "protocol_sha256"})
        out = mp.require_inside_multimap_root(phase3_root / "protocol" / "phase3_protocol.json", phase3_root)
        if out.exists():
            raise Phase3Error("Immutable phase3_protocol.json already exists: {}".format(out))
        out.parent.mkdir(parents=True, exist_ok=True)
        mp.write_atomic(out, json.dumps(protocol, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
        append_decision({"stage": "P3-0a", "decision": "FROZEN", "protocol_sha256": protocol["protocol_sha256"]}, phase3_root)
        return protocol


def load_frozen_protocol(phase3_root: Path = DEFAULT_PHASE3_ROOT, *, verify_code: bool = True) -> Dict[str, Any]:
    phase3_root = require_phase3_root(phase3_root)
    path = phase3_root / "protocol" / "phase3_protocol.json"
    if not path.is_file():
        raise Phase3Error("Missing frozen Phase 3 protocol: {}".format(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    calc = mprot.canonical_sha256({k: v for k, v in data.items() if k != "protocol_sha256"})
    if calc != data.get("protocol_sha256"):
        raise Phase3Error("phase3_protocol.json SHA mismatch")
    if verify_code:
        verify_frozen_pins()
        ch = data.get("code_hashes") or {}
        if ch.get("phase3_py") != sha256_file(REPO / "tools" / "phase3.py"):
            raise Phase3Error("tools/phase3.py changed after protocol freeze")
        if ch.get("phase3_stats_py") != sha256_file(REPO / "tools" / "phase3_stats.py"):
            raise Phase3Error("tools/phase3_stats.py changed after protocol freeze")
    return data


def run_p3_0b_canary(phase3_root: Path = DEFAULT_PHASE3_ROOT, workers: int = 4, attempt: int = 1, retry_reason: Optional[str] = None) -> Dict[str, Any]:
    """Stage P3-0b: 4-worker production canary (2 N + 2 A), RAM & 18h active-compute forecast gate."""
    phase3_root = require_phase3_root(phase3_root)
    require_retry_reason(attempt, retry_reason)
    with campaign_lock(phase3_root):
        load_frozen_protocol(phase3_root, verify_code=True)
        canary_path = phase3_root / "reports" / "canary_report.json"
        if canary_path.is_file():
            existing = json.loads(canary_path.read_text(encoding="utf-8"))
            if existing.get("forecast_ok") is not True:
                raise Phase3Error("Existing immutable canary_report.json FAILED forecast: {}".format(
                    existing.get("forecast_total_active_hours")))
            return existing
        t0 = time.perf_counter()
        jobs = [("P3_N_sd", s) for s in CANARY_SEEDS_N] + [("P3_A_sd", s) for s in CANARY_SEEDS_A]
        try:
            res = run_training_wave(
                jobs, attempt_root=phase3_root / "train" / "attempt{}".format(attempt),
                phase3_root=phase3_root, workers=workers, production=True,
            )
        finally:
            wave_wall = round(time.perf_counter() - t0, 2)
            _record_active_clock("P3-0b", wave_wall, phase3_root)
        max_rss = max((float(r["peak_rss_gib"]) for r in res if r.get("peak_rss_gib")), default=1.5)
        ram_ok = check_ram_headroom(workers, max(max_rss, 1.0))
        # Active compute forecast: canary + 4 remaining waves + 8,464 evals @ 2.2s wall + 30m P3-4, with 20% headroom on remaining
        rem_train_s = 4.0 * max(wave_wall, 1800.0)
        rem_eval_s = 8464.0 * 2.2
        rem_p34_s = 1800.0
        forecast_total_s = wave_wall + 1.2 * (rem_train_s + rem_eval_s + rem_p34_s)
        summary = {
            "stage": "P3-0b",
            "wave_wall_seconds": wave_wall,
            "max_worker_peak_rss_gib": max_rss,
            "ram_check": ram_ok,
            "forecast_total_active_hours": round(forecast_total_s / 3600.0, 2),
            "active_cap_hours": 18.0,
            "forecast_ok": bool(forecast_total_s <= ACTIVE_WALL_CAP_SECONDS),
            "jobs": [
                {"recipe": r["recipe"], "seed": r["train_seed"], "updates": r["updates_cumulative"],
                 "actor_steps": r["actor_steps_accepted"], "val_select": r["best_val_select_mean_cost"],
                 "wall_s": r["wall_seconds"], "rss_gib": r["peak_rss_gib"]}
                for r in res
            ],
        }
        mp.write_atomic(canary_path, json.dumps(summary, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
        append_decision(summary, phase3_root)
        if not summary["forecast_ok"]:
            raise Phase3Error("P3-0b canary forecast {:.2f} h exceeds 18.0 h active cap".format(
                summary["forecast_total_active_hours"]))
        return summary


def run_p3_1_train(phase3_root: Path = DEFAULT_PHASE3_ROOT, workers: int = 4, attempt: int = 1, retry_reason: Optional[str] = None) -> Dict[str, Any]:
    """Stage P3-1: Train remaining 16 production jobs in 4-worker waves and seal checkpoints.json."""
    phase3_root = require_phase3_root(phase3_root)
    require_retry_reason(attempt, retry_reason)
    with campaign_lock(phase3_root):
        load_frozen_protocol(phase3_root, verify_code=True)
        canary_path = phase3_root / "reports" / "canary_report.json"
        if not canary_path.is_file():
            raise Phase3Error("Run --p3-0b-canary before --p3-1-train")
        canary = json.loads(canary_path.read_text(encoding="utf-8"))
        if canary.get("forecast_ok") is not True:
            raise Phase3Error("Cannot run P3-1 after failed canary forecast: {}".format(canary.get("forecast_total_active_hours")))
        attempt_root = phase3_root / "train" / "attempt{}".format(attempt)
        rem_n = [s for s in PROD_SEEDS_N if s not in CANARY_SEEDS_N]
        rem_a = [s for s in PROD_SEEDS_A if s not in CANARY_SEEDS_A]
        # Pair 2 N + 2 A per wave for balanced CPU/memory load
        all_jobs: List[Tuple[str, int]] = []
        for i in range(0, len(rem_n), 2):
            all_jobs.extend([("P3_N_sd", s) for s in rem_n[i : i + 2]])
            all_jobs.extend([("P3_A_sd", s) for s in rem_a[i : i + 2]])
        for i in range(0, len(all_jobs), workers):
            _check_active_clock_before_dispatch(phase3_root)
            t0 = time.perf_counter()
            wave = all_jobs[i : i + workers]
            try:
                run_training_wave(wave, attempt_root=attempt_root, phase3_root=phase3_root, workers=workers, production=True)
            finally:
                _record_active_clock("P3-1_wave{}".format(i // workers + 1), time.perf_counter() - t0, phase3_root)
        return seal_phase3_checkpoints(phase3_root, attempt=attempt)


def _roster_from_protocol(protocol: Mapping[str, Any], map_key: str) -> Tuple[Tuple[int, ...], Dict[int, Tuple[str, str]], Dict[str, float]]:
    r = protocol["rosters"][map_key]
    seeds = tuple(int(s) for s in r["seeds"])
    meta = {int(k): (v["stratum"], v["destination"]) for k, v in r["scenarios_meta"].items()}
    weights = {k: float(v) for k, v in r["weights"].items()}
    return seeds, meta, weights


def _run_target_map_evaluation(
    map_key: str,
    *,
    phase3_root: Path,
    workers: int,
    attempt: int,
    retry_reason: Optional[str],
) -> Dict[str, Any]:
    purpose = "p3_eval_a" if map_key == "map_a_v1" else "p3_eval_b"
    stage = "p3_2_eval_a" if map_key == "map_a_v1" else "p3_3_eval_b"
    protocol = load_frozen_protocol(phase3_root, verify_code=True)
    manifest = load_phase3_checkpoints(phase3_root)
    seeds, meta, _ = _roster_from_protocol(protocol, map_key)
    eval_root = phase3_root / "eval" / map_key

    rows_by_group: Dict[str, List[Dict[str, Any]]] = {}
    incidents_count = 0
    # 1. Locked references
    for ref in LOCKED_REFERENCES:
        _check_active_clock_before_dispatch(phase3_root)
        t0 = time.perf_counter()
        specs = _specs_for_group(arm_label=ref, map_key=map_key, purpose=purpose, stage=stage, seeds=seeds, meta=meta)
        gname = ref.replace("*", "star")
        try:
            g = _load_or_run_group(
                specs, eval_root / gname, source_recipe=None, expected_ckpt_sha=None,
                phase3_root=phase3_root, workers=workers, attempt=attempt, retry_reason=retry_reason,
            )
        finally:
            _record_active_clock("{}_{}".format(stage, gname), time.perf_counter() - t0, phase3_root)
        rows_by_group[ref] = g["rows"]
        incidents_count += len(g["incidents"])
    # 2. All 20 sealed checkpoints (10 N + 10 A)
    for gkey, entry in sorted(manifest["entries"].items()):
        _check_active_clock_before_dispatch(phase3_root)
        t0 = time.perf_counter()
        specs = _specs_for_group(
            arm_label=entry["recipe"], map_key=map_key, purpose=purpose, stage=stage, seeds=seeds, meta=meta,
            source_recipe=entry["recipe"], checkpoint=entry["checkpoint_path"], train_seed=int(entry["train_seed"]),
        )
        try:
            g = _load_or_run_group(
                specs, eval_root / gkey, source_recipe=entry["recipe"], expected_ckpt_sha=entry["checkpoint_sha256"],
                phase3_root=phase3_root, workers=workers, attempt=attempt, retry_reason=retry_reason,
                expected_train_seed=int(entry["train_seed"]),
            )
        finally:
            _record_active_clock("{}_{}".format(stage, gkey), time.perf_counter() - t0, phase3_root)
        rows_by_group[gkey] = g["rows"]
        incidents_count += len(g["incidents"])

    p2s.validate_phase2_matrix(rows_by_group, meta, expected_groups=sorted(rows_by_group))
    demand_eq = p2.verify_cross_group_demand_strict(rows_by_group)
    summary = {
        "stage": stage, "map_key": map_key, "groups": len(rows_by_group),
        "total_runs": sum(len(v) for v in rows_by_group.values()),
        "cross_group_demand": demand_eq,
        "incidents_count": incidents_count,
        "masked_until_p3_4": True,
    }
    append_decision(summary, phase3_root)
    return summary


def run_p3_2_eval_a(phase3_root: Path = DEFAULT_PHASE3_ROOT, workers: int = 4, attempt: int = 1, retry_reason: Optional[str] = None) -> Dict[str, Any]:
    phase3_root = require_phase3_root(phase3_root)
    with campaign_lock(phase3_root):
        return _run_target_map_evaluation("map_a_v1", phase3_root=phase3_root, workers=workers, attempt=attempt, retry_reason=retry_reason)


def run_p3_3_eval_b(phase3_root: Path = DEFAULT_PHASE3_ROOT, workers: int = 4, attempt: int = 1, retry_reason: Optional[str] = None) -> Dict[str, Any]:
    phase3_root = require_phase3_root(phase3_root)
    with campaign_lock(phase3_root):
        res = _run_target_map_evaluation("map_b_v1", phase3_root=phase3_root, workers=workers, attempt=attempt, retry_reason=retry_reason)
        manifest = load_phase3_checkpoints(phase3_root)
        t0 = time.perf_counter()
        try:
            audit_c = run_offline_audit_c(manifest, phase3_root)
        finally:
            _record_active_clock("P3-3_audit_c", time.perf_counter() - t0, phase3_root)
        res["audit_c_ok"] = bool(audit_c["ok"])
        return res


def _audit_and_classify_incidents(incidents: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Audit all recorded collisions/estops across production runs; classify cleanly before unmasking (F2)."""
    classified = []
    unexplained = 0
    for inc in incidents:
        kind = inc.get("kind")
        raw_line = str(inc.get("raw_line") or "")
        # Skip non-incident SUMO summary totals (e.g. "Emergency Stops: 1") emitted by extract_incident_records
        if kind == "emergency_stop" and "emergency stops:" in raw_line.lower() and "vehicle" not in raw_line.lower():
            continue
        has_collision_trace = (kind == "collision") and bool(inc.get("run_dir")) and (inc.get("time") is not None)
        has_estop_trace = (kind == "emergency_stop") and bool(inc.get("run_dir")) and bool(raw_line.strip())
        if has_collision_trace or has_estop_trace:
            cls = "SUMO_TRAFFIC_INCIDENT_VERIFIED"
        else:
            cls = "UNEXPLAINED"
            unexplained += 1
        classified.append({**dict(inc), "classification": cls})
    by_kind = Counter(i.get("kind") for i in classified)
    return {
        "total": len(classified),
        "by_kind": dict(by_kind),
        "unexplained_count": unexplained,
        "all_classified": unexplained == 0,
        "records": classified,
    }


def _verify_audit_c_report(audit_c: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if audit_c.get("ok") is not True:
        raise Phase3Error("Audit C ok != True")
    if audit_c.get("checkpoint_manifest_sha256") != manifest["manifest_sha256"]:
        raise Phase3Error("Audit C manifest SHA mismatch")
    sens = audit_c.get("audit_c_actor_sensitivity")
    want_keys = set(manifest["entries"].keys())
    if not isinstance(sens, Mapping) or set(sens.keys()) != set(ALLOWED_NETWORKS.keys()):
        raise Phase3Error("Audit C missing required networks")
    for mk in ALLOWED_NETWORKS:
        if not isinstance(sens.get(mk), Mapping) or set(sens[mk].keys()) != want_keys:
            raise Phase3Error("Audit C missing actor keys on {}".format(mk))
        for gk, rec in sens[mk].items():
            if int(rec.get("choice_decisions", 0)) <= 0:
                raise Phase3Error("Audit C has empty choice_decisions for {} on {}".format(gk, mk))


def run_p3_4_report(phase3_root: Path = DEFAULT_PHASE3_ROOT, attempt: int = 1) -> Dict[str, Any]:
    """Stage P3-4: Independently rebuild Map A & Map B from raw sealed runs, verify integrity, unmask & report (F2/F6)."""
    phase3_root = require_phase3_root(phase3_root)
    with campaign_lock(phase3_root):
        t0_p34 = time.perf_counter()
        protocol = load_frozen_protocol(phase3_root, verify_code=True)
        prot_state = verify_protected_state()
        manifest = load_phase3_checkpoints(phase3_root)
        nyc_limits = json.loads((REPO / "configurations" / "multimap" / "nyc_gate_limits.json").read_text(encoding="utf-8"))

        audit_c_path = phase3_root / "reports" / "audit_c.json"
        if not audit_c_path.is_file():
            raise Phase3Error("Missing Audit C report (run --p3-3-eval-b first)")
        audit_c = json.loads(audit_c_path.read_text(encoding="utf-8"))
        _verify_audit_c_report(audit_c, manifest)

        map_results: Dict[str, Any] = {}
        confirmatory_inputs: Dict[str, Dict[str, Any]] = {}
        all_incidents: List[Dict[str, Any]] = []

        for mk, purpose, stage in (("map_a_v1", "p3_eval_a", "p3_2_eval_a"), ("map_b_v1", "p3_eval_b", "p3_3_eval_b")):
            seeds, meta, weights = _roster_from_protocol(protocol, mk)
            eval_root = phase3_root / "eval" / mk
            rows_by_group: Dict[str, List[Dict[str, Any]]] = {}
            ref_rows: Dict[str, List[Dict[str, Any]]] = {}
            ref_safety: Dict[str, List[Dict[str, Any]]] = {}
            a_rows_by_seed, n_rows_by_seed = {}, {}
            a_saf_by_seed, n_saf_by_seed = {}, {}

            for ref in LOCKED_REFERENCES:
                specs = _specs_for_group(arm_label=ref, map_key=mk, purpose=purpose, stage=stage, seeds=seeds, meta=meta)
                g = _revalidate_sealed_group(
                    specs, eval_root / ref.replace("*", "star") / "attempt{}".format(attempt),
                    source_recipe=None, expected_ckpt_sha=None, phase3_root=phase3_root,
                    reconcile_demand=(ref == "A0t"),  # Full two-chain demand recon on A0t + strict cross-group eq across all 23 groups!
                )
                rows_by_group[ref] = g["rows"]
                ref_rows[ref] = g["rows"]
                ref_safety[ref] = g["safety_records"]
                all_incidents.extend(g["incidents"])

            for gkey, entry in sorted(manifest["entries"].items()):
                specs = _specs_for_group(
                    arm_label=entry["recipe"], map_key=mk, purpose=purpose, stage=stage, seeds=seeds, meta=meta,
                    source_recipe=entry["recipe"], checkpoint=entry["checkpoint_path"], train_seed=int(entry["train_seed"]),
                )
                g = _revalidate_sealed_group(
                    specs, eval_root / gkey / "attempt{}".format(attempt),
                    source_recipe=entry["recipe"], expected_ckpt_sha=entry["checkpoint_sha256"], phase3_root=phase3_root,
                    reconcile_demand=False,
                )
                rows_by_group[gkey] = g["rows"]
                all_incidents.extend(g["incidents"])
                ts = int(entry["train_seed"])
                if entry["recipe"] == "P3_A_sd":
                    a_rows_by_seed[ts], a_saf_by_seed[ts] = g["rows"], g["safety_records"]
                else:
                    n_rows_by_seed[ts], n_saf_by_seed[ts] = g["rows"], g["safety_records"]

            p2s.validate_phase2_matrix(rows_by_group, meta, expected_groups=sorted(rows_by_group))
            demand_eq = p2.verify_cross_group_demand_strict(rows_by_group)

            # Primary contrast A - N + TS1/TS2 teleport sensitivity
            rng_off = 0 if mk == "map_a_v1" else 1000
            primary = p3s.evaluate_independent_arm_contrast(
                a_rows_by_seed, n_rows_by_seed, "mean_cost",
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=PROD_SEEDS_N,
                expected_scenarios_meta=meta, stratum_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off,
            )
            ts1 = p3s.evaluate_independent_arm_contrast(
                a_rows_by_seed, n_rows_by_seed, "mean_cost_ts1",
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=PROD_SEEDS_N,
                expected_scenarios_meta=meta, stratum_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 1,
            )
            ts2 = p3s.evaluate_independent_arm_contrast(
                a_rows_by_seed, n_rows_by_seed, "mean_cost_ts2",
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=PROD_SEEDS_N,
                expected_scenarios_meta=meta, stratum_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 2,
            )
            confirmatory_inputs[mk] = primary

            # Secondary benchmark contrasts (A vs A0t, A4*-F1F2-sd, A3-sd)
            benchmarks: Dict[str, Any] = {}
            for ref_idx, ref in enumerate(LOCKED_REFERENCES):
                benchmarks[ref] = p3s.evaluate_independent_arm_contrast(
                    a_rows_by_seed, {0: ref_rows[ref]}, "mean_cost",
                    expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=[0],
                    expected_scenarios_meta=meta, stratum_weights=weights,
                    rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 50 + ref_idx * 10,
                )

            # Safety + yielding comparisons + relative guardrails + advancement rule
            safety_a = p3s.evaluate_phase3_arm_safety(a_saf_by_seed, nyc_limits, nyc_cell="R0")
            safety_n = p3s.evaluate_phase3_arm_safety(n_saf_by_seed, nyc_limits, nyc_cell="R0")
            safety_refs = {
                ref: p3s._apply_limit_tolerance(
                    ms.evaluate_arm_safety(ref_safety[ref], nyc_limits, "R0", group_by_scenario=True)
                )
                for ref in LOCKED_REFERENCES
            }
            yielding = p3s.evaluate_yielding_comparisons(
                a_rows_by_seed, n_rows_by_seed, ref_rows["A3-sd"],
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=PROD_SEEDS_N,
                expected_scenarios_meta=meta, target_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 300,
            )
            guard_vs_a3 = p3s.evaluate_independent_guardrails_one_sided(
                a_rows_by_seed, {0: ref_rows["A3-sd"]},
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=[0],
                expected_scenarios_meta=meta, stratum_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 400,
            )
            guard_vs_n = p3s.evaluate_independent_guardrails_one_sided(
                a_rows_by_seed, n_rows_by_seed,
                expected_seeds_a=PROD_SEEDS_A, expected_seeds_n=PROD_SEEDS_N,
                expected_scenarios_meta=meta, stratum_weights=weights,
                rng_seed=p3s.ANALYSIS_RNG_SEED + rng_off + 500,
            )
            advancement = p3s.evaluate_advancement_decision(
                safety_a=safety_a, guardrails_vs_a3_sd=guard_vs_a3,
                guardrails_vs_n=guard_vs_n, yielding_equal_vs_a3_sd=yielding["equal_scenario"]["a_minus_a3_sd"],
            )

            map_results[mk] = {
                "cross_group_demand": demand_eq,
                "primary_ts1": ts1,
                "primary_ts2": ts2,
                "benchmarks_a_minus_ref": benchmarks,
                "safety_a": safety_a,
                "safety_n": safety_n,
                "safety_refs": safety_refs,
                "yielding_comparisons": yielding,
                "guardrails_vs_a3_sd": guard_vs_a3,
                "guardrails_vs_n": guard_vs_n,
                "advancement": advancement,
            }

        incident_audit = _audit_and_classify_incidents(all_incidents)
        if not incident_audit["all_classified"]:
            raise Phase3Error("Cannot unmask/publish P3-4 report with {} unexplained incidents".format(
                incident_audit["unexplained_count"]))
        confirmatory = p3s.evaluate_phase3_confirmatory_family(confirmatory_inputs)
        complete_ok = bool(prot_state["ok"] and incident_audit["all_classified"] and audit_c["ok"])

        full_report = {
            "schema_version": 1,
            "protocol_sha256": protocol["protocol_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "dose_summary": manifest["dose_summary"],
            "confirmatory": confirmatory,
            "maps": map_results,
            "audit_c": audit_c,
            "incidents": incident_audit,
            "protected_state": prot_state,
        }
        canonical_sha = mprot.canonical_sha256(full_report)
        rep_dir = phase3_root / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        saved_report_path = rep_dir / "phase3.json"
        rebuilt_matches_saved: Optional[bool] = None
        if saved_report_path.is_file():
            old_sha = mprot.canonical_sha256(json.loads(saved_report_path.read_text(encoding="utf-8")))
            rebuilt_matches_saved = (old_sha == canonical_sha)
            if not rebuilt_matches_saved:
                raise Phase3Error("P3-4 independent rebuild SHA {} != saved {}".format(canonical_sha, old_sha))

        verification = {
            "schema_version": 1,
            "ok": complete_ok,
            "complete_for_claims": complete_ok,
            "protocol_sha256": protocol["protocol_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "report_canonical_sha256": canonical_sha,
            "rebuilt_matches_saved": rebuilt_matches_saved,
            "audit_c_ok": bool(audit_c["ok"]),
            "incidents_total": incident_audit["total"],
            "incidents_all_classified": incident_audit["all_classified"],
            "protected_state": prot_state,
            "verified_utc": datetime.now(timezone.utc).isoformat(),
        }

        mp.write_atomic(saved_report_path, json.dumps(full_report, indent=1, sort_keys=True).encode("utf-8"), phase3_root)
        mp.write_atomic(rep_dir / "verification.json", json.dumps(verification, indent=1, sort_keys=True).encode("utf-8"), phase3_root)

        md_lines = [
            "# Phase 3 Plan v3 — Final Verified Report",
            "",
            "- **Protocol SHA-256:** `{}`".format(protocol["protocol_sha256"]),
            "- **Checkpoints SHA-256:** `{}`".format(manifest["manifest_sha256"]),
            "- **Protected State:** `ok={}` (`{}/{}` archives, `0` violations)".format(
                prot_state["ok"], prot_state["archive_verified"], prot_state["archive_total"]),
            "- **Joint Confirmatory Verdict (2-test Holm, α=0.05):** `{}`".format(confirmatory["joint_classification"]),
            "- **PPO Update Dose:** `A mean={:.1f}`, `N mean={:.1f}`, `ratio={:.3f}`".format(
                manifest["dose_summary"]["mean_updates_a"], manifest["dose_summary"]["mean_updates_n"],
                manifest["dose_summary"]["updates_ratio_a_over_n"]),
        ]
        for mk in ("map_a_v1", "map_b_v1"):
            c = confirmatory["maps"][mk]
            mr_ = map_results[mk]
            a3 = mr_["benchmarks_a_minus_ref"]["A3-sd"]
            a4 = mr_["benchmarks_a_minus_ref"]["A4*-F1F2-sd"]
            md_lines.append(
                "- **{}:** `H1={}` (`A−N = {:+.2f} s`, 95% CI `[{:+.2f}, {:+.2f}]`, `p={:.4f}`, Holm `p_adj={:.4f}`); "
                "`A−A3-sd = {:+.2f} s`, `A−A4*-F1F2-sd = {:+.2f} s`; pooled safety=`{}` (`{}/10` seeds), advance=`{}`".format(
                    mk, c["classification"], c["estimate"], c["recipe_ci_95"][0], c["recipe_ci_95"][1],
                    c["p_two_sided"], c["holm"]["p_adjusted"], a3["estimate"], a4["estimate"],
                    mr_["safety_a"]["pooled"]["ok"], mr_["safety_a"]["per_seed_pass_count"], mr_["advancement"]["advance"],
                )
            )
        mp.write_atomic(rep_dir / "phase3.md", ("\n".join(md_lines) + "\n").encode("utf-8"), phase3_root)
        _record_active_clock("P3-4", time.perf_counter() - t0_p34, phase3_root)
        append_decision({"stage": "P3-4", "ok": complete_ok, "joint": confirmatory["joint_classification"]}, phase3_root)
        return verification


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 3 Plan v3 orchestrator & isolated worker.")
    p.add_argument("--root", type=Path, default=DEFAULT_PHASE3_ROOT)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--retry-reason", type=str, default=None)
    p.add_argument("--verify-protected", action="store_true")
    p.add_argument("--worker", type=Path, default=None)
    p.add_argument("--p3-0a", action="store_true")
    p.add_argument("--p3-0b-canary", action="store_true")
    p.add_argument("--p3-1-train", action="store_true")
    p.add_argument("--p3-2-eval-a", action="store_true")
    p.add_argument("--p3-3-eval-b", action="store_true")
    p.add_argument("--p3-4-report", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker is not None:
        out = run_worker_task(args.worker)
        print(json.dumps(out, indent=1))
        return 0
    if args.verify_protected:
        print(json.dumps(verify_protected_state(), indent=1, sort_keys=True))
        return 0
    if args.p3_0a:
        res = run_p3_0a_freeze(args.root, workers=min(args.workers, 2))
        print(json.dumps({"frozen": True, "protocol_sha256": res["protocol_sha256"], "preflight": res["preflight_summary"]}, indent=1))
        return 0
    if args.p3_0b_canary:
        res = run_p3_0b_canary(args.root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
        print(json.dumps(res, indent=1))
        return 0
    if args.p3_1_train:
        res = run_p3_1_train(args.root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
        print(json.dumps({"manifest_sha256": res["manifest_sha256"], "dose_summary": res["dose_summary"]}, indent=1))
        return 0
    if args.p3_2_eval_a:
        res = run_p3_2_eval_a(args.root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
        print(json.dumps(res, indent=1))
        return 0
    if args.p3_3_eval_b:
        res = run_p3_3_eval_b(args.root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
        print(json.dumps(res, indent=1))
        return 0
    if args.p3_4_report:
        res = run_p3_4_report(args.root, attempt=args.attempt)
        print(json.dumps(res, indent=1))
        return 0
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
