"""Phase 2 Plan v3 orchestrator, authorization, audited runner, validator, and P2-0..P2-4 CLI.

Zero frozen files are modified. Reuses ``train_rl.py``, ``tools/multimap_runner.py::_execute``,
``tools/multimap_provenance.py::_validate_run``, ``tools/qualify_multimap.py``, and
``tools/phase2_stats.py`` strictly by import/subprocess.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import multimap_protocol as mprot  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools import multimap_runner as mr  # noqa: E402
from tools import multimap_stats as ms  # noqa: E402
from tools import phase2_stats as p2s  # noqa: E402
from tools import qualify_multimap as qm  # noqa: E402
from tools import stats_protocol as sp  # noqa: E402

# --------------------------------------------------------------------------
# Locked Plan v3 Constants, Allowlists, and Pinned Hashes
# --------------------------------------------------------------------------
PHASE2_VERSION = "v3"
PHASE2_PARENT_ROOT = REPO / "runs_multimap" / "phase2"
DEFAULT_PHASE2_ROOT = PHASE2_PARENT_ROOT / PHASE2_VERSION
ALLOWED_RETRY_REASONS: Tuple[str, ...] = ("os_crash", "io_error", "worker_timeout", "memory_pause")
PHASE1_FREEZE_PATH = REPO / "configurations" / "multimap" / "protocol_frozen.json"
PHASE1_NYC_GATE_LIMITS_PATH = REPO / "configurations" / "multimap" / "nyc_gate_limits.json"
PHASE1_ORIG_INVENTORY_PATH = REPO / "runs_multimap" / "protected_inventory.json.gz"
FIXED_NYC_SUMOCFG = "configurations/fixed/myconfig_fixed.sumocfg"

MIN_FREE_DISK_BYTES = 100 * 1024 ** 3
HOST_RAM_RESERVE_GIB = 8.0
MIN_PARENT_RAM_GIB = 3.0
MAX_WORKERS = 4
CONSERVATIVE_COMPRESSED_BYTES = 6 * 1024 * 1024
CONSERVATIVE_RAW_BYTES = 12 * 1024 * 1024

EXPECTED_EXECUTE_SHA256 = "c28828a9927004d8bb89929882fcac1bc309e0a87cfe221bb0a5993ca085d78c"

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

EXPECTED_INTERFACE_HASHES: Dict[Tuple[str, bool], str] = {
    ("fixed_nyc", False): "a37228654d997d4d62f7649085ebdf1267b45ea5fadaaaf0d269bd5753c831fb",
    ("fixed_nyc", True): "fe8073dbf31f302e116a3e6033c1319269500a00c82aa981d134b53284945f10",
    ("map_a_v1", False): "fc76f39c31d4c39c95293d10529b2f264e1ebcf5387675e320d73096bea2d3cf",
    ("map_a_v1", True): "a3cff7a9893d815586d956cf740cb5033d02af3c9dec319137afa162b559438e",
    ("map_b_v1", False): "f41d69d8a04f049246828c8ea53739c409435ad0802c9d592d30f0d51051ab52",
    ("map_b_v1", True): "518d5e3b6a21d4b868b8617243b3628a1ffabce2a4560d69ff883c4c09960443",
}

SMOKE_INIT_SEED = 110000
SMOKE_VAL_SEEDS: Tuple[int, ...] = (31500, 31501, 31502)
SMOKE_VAL_STRATA: Dict[int, str] = {31500: "L_1f", 31501: "M", 31502: "L_2f"}
PROD_TRAIN_SEEDS: Tuple[int, ...] = (110001, 110002, 110003, 110004, 110005)
PROD_RECIPES: Tuple[str, ...] = ("P2_F1F2_sd", "P2_F1F2_off")

SMOKE_EVAL_SEEDS: Dict[str, Tuple[int, ...]] = {
    "fixed_nyc": (119000, 119002, 119019),
    "map_a_v1": (129000, 129011, 129014),
    "map_b_v1": (139000, 139001, 139002),
}
SMOKE_REPEAT_M_SEED: Dict[str, int] = {
    "fixed_nyc": 119002,
    "map_a_v1": 129000,
    "map_b_v1": 139001,
}

EXPECTED_PROD_SCENARIO_LIST_SHA256: Dict[str, str] = {
    "fixed_nyc": "f326f25b177744abbd43f6894f30a4f22032b0cdc31c2cc7025f5127e070d699",
    "map_a_v1": "f6491928a37f4f1a097af7cd996e2cf99afda34fb0c12a27c6ea0a0a1de3d4de",
    "map_b_v1": "4b49a45cae967fd88dacfcd9360f3cff29c3a5158d4f843bda36941a9400650c",
}

# Explicit Phase 1 directories inside runs_multimap/ (excludes runs_multimap/tmp & phase2 per R2-M5).
EXPLICIT_PHASE1_DIRS: Tuple[str, ...] = (
    "mm05_prototypes", "mm05_prototypes_v2", "mm05_prototypes_v3", "mm05_prototypes_v4",
    "mm0_toy_roundtrip", "mm0_toy_roundtrip_v2",
    "mm3_qualify_map_a_v1", "mm3_qualify_map_b_v1",
    "mm5_l1_map_a", "mm5_l1_map_b",
    "mm5_l2_map_a_p2_R0", "mm5_l2_map_a_p3_I3", "mm5_l2_map_a_p3_S1",
    "mm5_l2_map_b_p2_R0", "mm5_l2_map_b_p3_I3",
    "mm5_pilot_probe",
    "mm6_main_q1_map_a_R0", "mm6_main_q1_map_b_R0",
    "mm6_main_q2_map_a_I3", "mm6_main_q2_map_a_S1", "mm6_main_q2_map_b_I3",
    "mm7_e2_offline_replay", "mm7_e3_map_a_Q1", "mm7_e3_map_b_Q1",
    "mm7_e3_probe_map_a", "mm7_e3_probe_map_b", "mm7_shadow_audit",
    "nyc_gate_ref",
)


class Phase2SeedBlock(NamedTuple):
    purpose: str
    map_key: str
    first: int
    last: int  # Inclusive


PHASE2_SEED_BLOCKS: Dict[Tuple[str, str], Phase2SeedBlock] = {
    (b.purpose, b.map_key): b for b in (
        Phase2SeedBlock("p2_nyc_smoke", "fixed_nyc", 119000, 119199),
        Phase2SeedBlock("p2_nyc_retention", "fixed_nyc", 120000, 122499),
        Phase2SeedBlock("p2_map_a_smoke", "map_a_v1", 129000, 129199),
        Phase2SeedBlock("p2_map_a_transfer", "map_a_v1", 130000, 132499),
        Phase2SeedBlock("p2_map_b_smoke", "map_b_v1", 139000, 139199),
        Phase2SeedBlock("p2_map_b_transfer", "map_b_v1", 140000, 142499),
    )
}
PHASE2_INIT_SEED_RANGE = (110000, 110005)


class Phase2Error(ValueError):
    """Raised when Phase 2 authorization, validation, containment, or gates fail."""


def require_phase2_root(root: Path) -> Path:
    """Enforce that any Phase 2 output root is DEFAULT_PHASE2_ROOT (v3) or strictly inside it."""
    target = Path(root)
    real_v3 = os.path.realpath(DEFAULT_PHASE2_ROOT)
    real_target = os.path.realpath(target)
    if real_target == real_v3:
        # Still verify no symlink component via parent containment.
        return mp.require_inside_multimap_root(target, PHASE2_PARENT_ROOT)
    return mp.require_inside_multimap_root(target, DEFAULT_PHASE2_ROOT)


def require_retry_reason(attempt: int, retry_reason: Optional[str]) -> Optional[str]:
    """Require an explicit allowed infrastructure reason whenever attempt > 1."""
    if int(attempt) < 1:
        raise Phase2Error("attempt must be >= 1, got {}".format(attempt))
    if int(attempt) == 1:
        return None
    if retry_reason not in ALLOWED_RETRY_REASONS:
        raise Phase2Error("attempt={} requires --retry-reason in {}, got {!r}".format(
            attempt, ALLOWED_RETRY_REASONS, retry_reason))
    return str(retry_reason)


def extract_incident_records(run_dirs: Sequence[Path], phase2_root: Path) -> List[Dict[str, Any]]:
    """Parse every collision and emergency-stop record from raw XML/logs across all arms."""
    import xml.etree.ElementTree as ET
    incidents: List[Dict[str, Any]] = []
    for rdir in run_dirs:
        rel = os.path.relpath(rdir, phase2_root)
        res = json.loads((rdir / mp.RESULT).read_text(encoding="utf-8"))
        col_path = rdir / mp.COLLISIONS
        if col_path.is_file():
            try:
                root_el = ET.parse(col_path).getroot()
                for el in root_el.findall("collision"):
                    incidents.append({
                        "kind": "collision",
                        "run_dir": rel,
                        "run_id": res.get("run_id"),
                        "arm": res.get("arm"),
                        "scenario_seed": res.get("scenario_seed"),
                        "train_seed": res.get("train_seed"),
                        "time": el.attrib.get("time"),
                        "collider": el.attrib.get("collider"),
                        "victim": el.attrib.get("victim"),
                        "lane": el.attrib.get("lane"),
                        "type": el.attrib.get("type"),
                        "source_file": mp.COLLISIONS,
                    })
            except ET.ParseError as error:
                raise Phase2Error("Malformed collisions.xml in {}: {}".format(rdir, error)) from error
        for log_name in ("sumo.error.log", "sumo.message.log"):
            lp = rdir / log_name
            if lp.is_file():
                for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                    low = line.lower()
                    if "emergency stop" in low:
                        incidents.append({
                            "kind": "emergency_stop",
                            "run_dir": rel,
                            "run_id": res.get("run_id"),
                            "arm": res.get("arm"),
                            "scenario_seed": res.get("scenario_seed"),
                            "train_seed": res.get("train_seed"),
                            "raw_line": line.strip(),
                            "source_file": log_name,
                        })
    return incidents


# --------------------------------------------------------------------------
# Seed Registry & Strict Guard
# --------------------------------------------------------------------------
def validate_phase2_seed_registry() -> None:
    """Verify every Phase 2 seed block is strictly disjoint from all existing project/Phase 1 blocks."""
    existing = list(mprot.validate_multimap_seed_registry())
    p2_ranges = [
        mprot.SeedRange("phase2/{}".format(b.purpose), b.first, b.last, "PHASE2", "phase2")
        for b in PHASE2_SEED_BLOCKS.values()
    ]
    p2_ranges.append(mprot.SeedRange("phase2/init_seeds", PHASE2_INIT_SEED_RANGE[0], PHASE2_INIT_SEED_RANGE[1], "PHASE2", "phase2"))
    problems = mprot._overlap_problems(p2_ranges)
    for new in p2_ranges:
        for old in existing:
            if new.first <= old.last and old.first <= new.last:
                problems.append("{} ({}-{}) overlaps {} ({}-{})".format(
                    new.name, new.first, new.last, old.name, old.first, old.last))
    if problems:
        raise Phase2Error("Phase 2 seed registry overlap: " + "; ".join(problems))


def guard_phase2_seeds(seeds: Iterable[int], purpose: str, map_key: str) -> Tuple[int, ...]:
    """Positive allowlist seed guard for all Phase 2 evaluation purposes."""
    key = (purpose, map_key)
    if key not in PHASE2_SEED_BLOCKS:
        raise Phase2Error("Unauthorized Phase 2 (purpose, map_key)={!r}".format(key))
    block = PHASE2_SEED_BLOCKS[key]
    raw = tuple(seeds)
    if not raw:
        raise Phase2Error("No seeds supplied for {}".format(key))
    bad = [s for s in raw if isinstance(s, bool) or not hasattr(s, "__index__")]
    if bad:
        raise Phase2Error("Seeds must be integers, got {!r}".format(bad[:5]))
    out = tuple(int(s.__index__()) for s in raw)
    if any(s < 0 for s in out):
        raise Phase2Error("Negative seeds forbidden for {}".format(key))
    if len(set(out)) != len(out):
        raise Phase2Error("Duplicate seeds for {}".format(key))
    sp.refuse_test_seeds(out, "phase2:{}".format(purpose))
    if any(mprot.MULTIMAP_FIRST <= s <= mprot.MULTIMAP_LAST for s in out):
        raise Phase2Error("Phase 1 seeds ({}-{}) forbidden in Phase 2 {}".format(
            mprot.MULTIMAP_FIRST, mprot.MULTIMAP_LAST, key))
    outside = [s for s in out if not (block.first <= s <= block.last)]
    if outside:
        raise Phase2Error("Seeds {} outside Phase 2 block {}-{} for {}".format(
            outside[:5], block.first, block.last, key))
    return out


def select_production_scenarios(map_key: str) -> Tuple[Tuple[int, ...], Dict[int, Tuple[str, str]], str]:
    """Deterministically select and verify the frozen N=150 stratified scenario roster."""
    if map_key not in ALLOWED_NETWORKS:
        raise Phase2Error("Unknown map_key {!r}".format(map_key))
    purpose = {
        "fixed_nyc": "p2_nyc_retention",
        "map_a_v1": "p2_map_a_transfer",
        "map_b_v1": "p2_map_b_transfer",
    }[map_key]
    block = PHASE2_SEED_BLOCKS[(purpose, map_key)]
    net_path = mr.repo_path(ALLOWED_NETWORKS[map_key]["path"])
    seeds = mprot.select_stratified_p2_seeds(net_path, range(block.first, block.last + 1), p2s.P2_QUOTAS_150)
    guard_phase2_seeds(seeds, purpose, map_key)
    digest = mprot.canonical_sha256(list(seeds))
    expected_digest = EXPECTED_PROD_SCENARIO_LIST_SHA256[map_key]
    if digest != expected_digest:
        raise Phase2Error("Production scenario list SHA mismatch on {}: got {}, expected {}".format(
            map_key, digest, expected_digest))
    clf = sp.pattern2_classifier(net_path)
    meta = {int(s): (clf(s).stratum, clf(s).destination) for s in seeds}
    return seeds, meta, digest


def map_population_weights(map_key: str) -> Dict[str, float]:
    net_path = mr.repo_path(ALLOWED_NETWORKS[map_key]["path"])
    return mprot.map_stratum_weights(net_path, require_no_x=(map_key != "fixed_nyc"))


# --------------------------------------------------------------------------
# Protected Inventory, Disk/RAM/Lock Guards & Runner Pinning
# --------------------------------------------------------------------------
def verify_execute_source_pin() -> str:
    """Verify frozen tools/multimap_runner.py::_execute source bytes have not changed."""
    src = inspect.getsource(mr._execute).encode("utf-8")
    digest = hashlib.sha256(src).hexdigest()
    if digest != EXPECTED_EXECUTE_SHA256:
        raise Phase2Error("multimap_runner._execute SHA mismatch: got {}, expected {}".format(
            digest, EXPECTED_EXECUTE_SHA256))
    return digest


def extended_protected_paths() -> List[str]:
    """Every existing tools/*.py, test/*.py (excluding the 3 Phase 2 files), train_rl.py, configs, and Phase 1 dirs."""
    new_phase2 = {"tools/phase2.py", "tools/phase2_stats.py", "test/test_phase2.py"}
    paths: List[str] = ["train_rl.py", "configurations/multimap"]
    for folder in ("tools", "test"):
        for py in sorted((REPO / folder).glob("*.py")):
            rel = "{}/{}".format(folder, py.name)
            if rel not in new_phase2:
                paths.append(rel)
    rm = REPO / "runs_multimap"
    for d in EXPLICIT_PHASE1_DIRS:
        if (rm / d).exists():
            paths.append("runs_multimap/" + d)
    if rm.is_dir():
        for entry in sorted(rm.iterdir()):
            if entry.is_file():
                paths.append("runs_multimap/" + entry.name)
    return paths


def verify_all_protected_state(
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    *,
    capture_if_missing: bool = False,
    full_sha256: bool = False,
) -> Dict[str, Any]:
    """Verify Phase 1 freeze (with raw L2 recompute), 76/76 archives, original & extended inventories."""
    execute_sha = verify_execute_source_pin()
    freeze = ms.verify_protocol_freeze(
        PHASE1_FREEZE_PATH,
        check_code_sha=True,
        require_l2_recompute=True,
        output_root=REPO / "runs_multimap",
    )
    archive = mp.verify_archive_manifest()
    orig_baseline = mp.load_protected_inventory(PHASE1_ORIG_INVENTORY_PATH)
    orig_violations = mp.verify_protected_inventory(orig_baseline, full_sha256=full_sha256)

    ext_path = phase2_root / "protocol" / "protected_inventory.json.gz"
    ext_violations: List[Dict[str, Any]] = []
    ext_entries = 0
    if ext_path.exists():
        ext_baseline = mp.load_protected_inventory(ext_path)
        ext_entries = len(ext_baseline["entries"])
        ext_violations = mp.verify_protected_inventory(ext_baseline, full_sha256=full_sha256)
    elif capture_if_missing:
        ext_inv = mp.capture_protected_inventory(paths=extended_protected_paths(), full_sha256=full_sha256)
        ext_entries = len(ext_inv["entries"])
        ext_path.parent.mkdir(parents=True, exist_ok=True)
        mp.save_protected_inventory(ext_inv, ext_path, root=phase2_root)
    else:
        ext_violations = [{"path": str(ext_path), "reason": "extended inventory not captured yet"}]

    ok = bool(archive["ok"] and not orig_violations and not ext_violations)
    report = {
        "ok": ok,
        "execute_source_sha256": execute_sha,
        "phase1_freeze_sha256": freeze["freeze_sha256"],
        "archive_verified": archive["verified"],
        "archive_total": archive["total"],
        "orig_inventory_entries": len(orig_baseline["entries"]),
        "orig_inventory_violations": len(orig_violations),
        "ext_inventory_entries": ext_entries,
        "ext_inventory_violations": len(ext_violations),
        "ext_inventory_path": str(ext_path),
    }
    if not ok:
        raise Phase2Error("Protected state check failed: {}".format(json.dumps(report)))
    return report


def check_disk_headroom(
    projected_additional_bytes: int,
    path: Path = DEFAULT_PHASE2_ROOT,
    *,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
) -> Dict[str, int]:
    """Fail closed if actual or projected free disk falls below 100 GiB."""
    check_path = path if path.exists() else REPO
    free_bytes = int(shutil.disk_usage(check_path).free)
    projected_free = free_bytes - int(projected_additional_bytes)
    if free_bytes < min_free_bytes or projected_free < min_free_bytes:
        raise Phase2Error(
            "Disk guard failed: free={} B, projected_add={} B, projected_free={} B < floor={} B".format(
                free_bytes, projected_additional_bytes, projected_free, min_free_bytes))
    return {"free_bytes": free_bytes, "projected_additional_bytes": int(projected_additional_bytes),
            "projected_free_bytes": projected_free, "floor_bytes": int(min_free_bytes)}


def available_ram_gib() -> float:
    """Read MemAvailable in GiB from /proc/meminfo."""
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            kb = int(line.split()[1])
            return kb / (1024.0 * 1024.0)
    raise Phase2Error("Could not read MemAvailable from /proc/meminfo")


def process_tree_rss_gib(root_pid: int) -> float:
    """Current RSS (GiB) of root_pid plus all descendant processes via /proc."""
    children: Dict[int, List[int]] = defaultdict(list)
    rss_kb: Dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            text = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ppid = None
        rss = 0
        for line in text.splitlines():
            if line.startswith("PPid:"):
                ppid = int(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss = int(line.split()[1])
        if ppid is not None:
            children[ppid].append(pid)
        rss_kb[pid] = rss
    total_kb = 0
    stack = [int(root_pid)]
    visited = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return total_kb / (1024.0 * 1024.0)


def check_ram_headroom(
    workers: int,
    measured_worker_peak_gib: float,
    *,
    parent_ram_gib: float = MIN_PARENT_RAM_GIB,
    avail_gib: Optional[float] = None,
) -> Dict[str, Any]:
    """Enforce Plan v3 §7 RAM formula: P + 1.25 * w * R <= A - 8 GiB, w <= 4."""
    if not (1 <= int(workers) <= MAX_WORKERS):
        raise Phase2Error("workers must be in 1..{}, got {}".format(MAX_WORKERS, workers))
    avail = available_ram_gib() if avail_gib is None else float(avail_gib)
    p_gib = max(MIN_PARENT_RAM_GIB, float(parent_ram_gib))
    budget = avail - HOST_RAM_RESERVE_GIB
    required = p_gib + 1.25 * float(workers) * float(measured_worker_peak_gib)
    ok = bool(avail >= HOST_RAM_RESERVE_GIB and required <= budget)
    info = {
        "ok": ok, "workers": int(workers), "available_gib": round(avail, 3),
        "parent_gib": round(p_gib, 3), "measured_worker_peak_gib": round(float(measured_worker_peak_gib), 3),
        "required_gib": round(required, 3), "budget_gib": round(budget, 3),
    }
    if not ok:
        raise Phase2Error("RAM guard failed: {}".format(json.dumps(info)))
    return info


@contextlib.contextmanager
def campaign_lock(phase2_root: Path = DEFAULT_PHASE2_ROOT):
    """Exclusive non-blocking flock preventing overlapping Phase 2 campaigns."""
    lock_path = mp.require_inside_multimap_root(phase2_root / "protocol" / "campaign.lock", phase2_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        handle.close()
        raise Phase2Error("Another Phase 2 campaign holds {}".format(lock_path)) from error
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        handle.flush()
        yield lock_path
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def append_stage_decision(record: Mapping[str, Any], phase2_root: Path = DEFAULT_PHASE2_ROOT) -> Path:
    path = mp.require_inside_multimap_root(phase2_root / "protocol" / "stage_decisions.jsonl", phase2_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record, recorded_utc=datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------
# Training Orchestration, Fail-Fast Monitor & Checkpoint Manifest (P2-1A)
# --------------------------------------------------------------------------
def build_training_command(
    *,
    runs_root: Path,
    run_name: str,
    seed: int,
    include_signal_delay: bool,
    episodes: int = 150,
    eval_every: int = 50,
    eval_seeds: Optional[Sequence[int]] = None,
    eval_stochastic_samples: int = 0,
) -> List[str]:
    """Construct exact Plan v3 §4.1 train_rl.py command (prohibiting forbidden flags)."""
    cmd = [
        sys.executable, "-B", str(REPO / "train_rl.py"),
        "--sumocfg", FIXED_NYC_SUMOCFG,
        "--runs-root", str(runs_root),
        "--run-name", str(run_name),
        "--seed", str(int(seed)),
        "--torch-seed", str(int(seed)),
        "--backend", "libsumo",
        "--reward-mode", "legacy",
        "--route-executor", "matched",
        "--target-pattern", "2",
        "--num-target-vehicles", "450",
        "--num-random-vehicles", "150",
        "--spawn-interval", "0.5",
        "--eval-spawn-interval", "0.5",
        "--episodes", str(int(episodes)),
        "--eval-every", str(int(eval_every)),
        "--eval-policy", "greedy",
        "--eval-stochastic-samples", str(int(eval_stochastic_samples)),
        "--schema-version", "v2",
        "--generator-mode", "G2",
        "--enable-live-eta",
        "--first-meaningful-branch",
        "--disable-route-reservations",
        "--disable-detour-throttle",
        "--actor-arch", "mlp",
        "--gamma", "0.995",
        "--popart",
        "--min-policy-decisions", "800",
        "--max-episodes-per-update", "4",
    ]
    if eval_seeds:
        cmd.extend(["--eval-seeds", ",".join(str(int(s)) for s in eval_seeds)])
    if include_signal_delay:
        cmd.append("--include-signal-delay")
    forbidden = {"--overwrite", "--no-strict-protocol", "--allow-backend-fallback", "--mixture", "--p3-pilot"}
    if forbidden & set(cmd):
        raise Phase2Error("Forbidden flag in training command")
    return cmd


def launch_training_run(
    *,
    phase2_root: Path,
    subdir: str,
    attempt: int,
    run_name: str,
    seed: int,
    include_signal_delay: bool,
    episodes: int = 150,
    eval_every: int = 50,
    eval_seeds: Optional[Sequence[int]] = None,
    eval_stochastic_samples: int = 0,
    poll_interval_s: float = 1.0,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run train_rl.py in a numbered attempt root with fail-fast discarded-episode termination and RSS tracking."""
    phase2_root = require_phase2_root(phase2_root)
    validated_reason = require_retry_reason(attempt, retry_reason)
    runs_root = mp.require_inside_multimap_root(phase2_root / subdir / "attempt{}".format(attempt), phase2_root)
    net_short = ALLOWED_NETWORKS["fixed_nyc"]["sha256"][:8]
    run_dir = mp.require_inside_multimap_root(runs_root / net_short / run_name / "seed{}".format(int(seed)), phase2_root)
    if os.path.lexists(run_dir):
        raise Phase2Error("Training attempt directory already exists (use next attempt number): {}".format(run_dir))
    runs_root.mkdir(parents=True, exist_ok=True)

    cmd = build_training_command(
        runs_root=runs_root, run_name=run_name, seed=seed, include_signal_delay=include_signal_delay,
        episodes=episodes, eval_every=eval_every, eval_seeds=eval_seeds,
        eval_stochastic_samples=eval_stochastic_samples,
    )
    (phase2_root / "tmp").mkdir(parents=True, exist_ok=True)
    env = mp.multimap_worker_env(phase2_root)
    log_path = mp.require_inside_multimap_root(
        runs_root / "{}_seed{}_train.log".format(run_name, int(seed)), phase2_root)
    episodes_csv = run_dir / "policy.clean_episodes.csv"

    started = time.perf_counter()
    peak_rss_gib = 0.0
    aborted_reason: Optional[str] = None
    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak_rss_gib = max(peak_rss_gib, process_tree_rss_gib(proc.pid))
            # Fail-fast on first discarded/fatal episode (R2-M6).
            if episodes_csv.is_file():
                try:
                    with episodes_csv.open("r", encoding="utf-8", newline="") as ep_f:
                        for row in csv.DictReader(ep_f):
                            status = (row.get("status") or "").strip()
                            if status and status != "ok":
                                aborted_reason = "Early stop on episode {} status={!r}".format(row.get("episode"), status)
                                break
                except OSError:
                    pass
            if aborted_reason is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            time.sleep(poll_interval_s)
        returncode = proc.returncode

    wall_s = round(time.perf_counter() - started, 2)
    meta = {
        "run_name": run_name, "seed": int(seed), "include_signal_delay": bool(include_signal_delay),
        "attempt": int(attempt), "retry_reason": validated_reason,
        "episodes": int(episodes), "eval_every": int(eval_every),
        "eval_seeds": list(eval_seeds) if eval_seeds else None,
        "eval_stochastic_samples": int(eval_stochastic_samples),
        "command": cmd, "run_dir": str(run_dir), "log_path": str(log_path),
        "returncode": int(returncode), "aborted_reason": aborted_reason,
        "peak_rss_gib": round(peak_rss_gib, 4), "wall_seconds": wall_s,
    }
    if run_dir.is_dir():
        mp.write_atomic(run_dir / "phase2_launch.json", json.dumps(meta, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    if aborted_reason is not None or returncode != 0:
        raise Phase2Error("Training failed for {} seed {} (attempt {}): rc={}, reason={}".format(
            run_name, seed, attempt, returncode, aborted_reason))
    return meta


def verify_raw_checkpoint_signal_delay(ckpt_path: Path, expected_sd: bool) -> Dict[str, Any]:
    """Inspect raw checkpoint dict BEFORE deserialization to require explicit Boolean include_signal_delay."""
    import torch
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    iface = (raw.get("run_config") or {}).get("interface")
    if not isinstance(iface, Mapping) or "include_signal_delay" not in iface:
        raise Phase2Error("{} missing explicit run_config.interface.include_signal_delay".format(ckpt_path))
    val = iface["include_signal_delay"]
    if not isinstance(val, bool) or val != bool(expected_sd):
        raise Phase2Error("{} has include_signal_delay={!r}, expected {!r}".format(ckpt_path, val, bool(expected_sd)))
    return raw


def verify_training_run(
    run_dir: Path,
    *,
    expected_recipe: str,
    expected_seed: int,
    expected_sd: bool,
    production: bool = True,
    expected_episodes: int = 150,
    expected_eval_count: int = 3,
) -> Dict[str, Any]:
    """Verify completed training directory and reject smoke/incomplete/tampered checkpoints for production."""
    if production:
        if expected_seed == SMOKE_INIT_SEED or expected_seed not in PROD_TRAIN_SEEDS:
            raise Phase2Error("Production checkpoint rejects training seed {}".format(expected_seed))
        if expected_recipe not in PROD_RECIPES:
            raise Phase2Error("Production checkpoint rejects recipe {!r}".format(expected_recipe))
        if expected_episodes != 150:
            raise Phase2Error("Production checkpoint requires 150 episodes, got {}".format(expected_episodes))

    ckpt_best = run_dir / "policy.best.pt"
    ckpt_best_meta = run_dir / "policy.best.pt.meta.json"
    ckpt_last = run_dir / "policy.pt"
    ep_csv = run_dir / "policy.clean_episodes.csv"
    eval_csv = run_dir / "policy.clean_frozen_eval.csv"
    prov_jsonl = run_dir / "policy.clean_provenance.jsonl"
    failed_runs = run_dir / "policy.clean_runs"

    for req in (ckpt_best, ckpt_best_meta, ckpt_last, ep_csv, eval_csv, prov_jsonl):
        if not req.is_file():
            raise Phase2Error("Missing required training artifact {}".format(req))
    if failed_runs.exists() and any(failed_runs.iterdir()):
        raise Phase2Error("Training failed_runs dir is non-empty: {}".format(failed_runs))

    # Validate policy.clean_provenance.jsonl exact record counts (310 for production: 150 train + 120 eval + 40 baseline).
    prov_counts: Counter = Counter()
    for line_no, line in enumerate(prov_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") != "ok":
            raise Phase2Error("{} line {} has non-ok status {!r}".format(prov_jsonl, line_no, rec.get("status")))
        prov_counts[str(rec.get("purpose"))] += 1
    expected_val_n = 40 if production else len(SMOKE_VAL_SEEDS)
    expected_prov = {
        "train": int(expected_episodes),
        "frozen_eval": int(expected_eval_count) * expected_val_n,
        "baseline": expected_val_n,
    }
    if dict(prov_counts) != expected_prov:
        raise Phase2Error("{} provenance counts {} != exact expected {}".format(
            prov_jsonl, dict(prov_counts), expected_prov))

    best_meta_obj = json.loads(ckpt_best_meta.read_text(encoding="utf-8"))
    if not isinstance(best_meta_obj, Mapping):
        raise Phase2Error("Malformed {}".format(ckpt_best_meta))
    for req_k in ("episode", "score_key", "aggregate", "per_seed"):
        if req_k not in best_meta_obj:
            raise Phase2Error("{} missing required key {!r}".format(ckpt_best_meta, req_k))

    with ep_csv.open("r", encoding="utf-8", newline="") as handle:
        ep_rows = list(csv.DictReader(handle))
    if len(ep_rows) != expected_episodes:
        raise Phase2Error("{} has {} episode rows, expected {}".format(ep_csv, len(ep_rows), expected_episodes))
    bad_eps = [r["episode"] for r in ep_rows if (r.get("status") or "").strip() != "ok"]
    if bad_eps:
        raise Phase2Error("{} has non-ok episodes: {}".format(ep_csv, bad_eps[:5]))

    with eval_csv.open("r", encoding="utf-8", newline="") as handle:
        eval_rows = list(csv.DictReader(handle))
    if len(eval_rows) != expected_eval_count:
        raise Phase2Error("{} has {} eval rows, expected {}".format(eval_csv, len(eval_rows), expected_eval_count))
    if production:
        for row in eval_rows:
            a0t = float(row["baseline_mean_cost"])
            if abs(a0t - p2s.VAL_SELECT_A0T_EXPECTED) > 1e-6:
                raise Phase2Error("{} VAL-select baseline_mean_cost={} != {}".format(
                    eval_csv, a0t, p2s.VAL_SELECT_A0T_EXPECTED))

    raw = verify_raw_checkpoint_signal_delay(ckpt_best, expected_sd)
    tprov = raw.get("training_provenance") or {}
    if tprov.get("promotable") is False:
        raise Phase2Error("{} marked promotable=False".format(ckpt_best))
    if int(tprov.get("train_seed", -1)) != int(expected_seed):
        raise Phase2Error("{} train_seed={!r}, expected {}".format(ckpt_best, tprov.get("train_seed"), expected_seed))
    if tprov.get("run_name") != expected_recipe:
        raise Phase2Error("{} run_name={!r}, expected {!r}".format(ckpt_best, tprov.get("run_name"), expected_recipe))

    runtime_by_map: Dict[str, Dict[str, str]] = {}
    saved_iface_hash = None
    ckpt_sha = None
    for mk, info in ALLOWED_NETWORKS.items():
        pol = mp.describe_multimap_checkpoint(ckpt_best, mr.repo_path(info["path"]))
        probs = mp.promotion_problems(pol)
        if probs:
            raise Phase2Error("promotion_problems on {}: {}".format(ckpt_best, probs))
        if pol["include_signal_delay"] != bool(expected_sd):
            raise Phase2Error("describe_multimap_checkpoint signal_delay mismatch")
        if pol["saved_interface_hash"] != EXPECTED_INTERFACE_HASHES[("fixed_nyc", bool(expected_sd))]:
            raise Phase2Error("Saved interface hash mismatch: {}".format(pol["saved_interface_hash"]))
        if pol["expected_runtime_interface_hash"] != EXPECTED_INTERFACE_HASHES[(mk, bool(expected_sd))]:
            raise Phase2Error("Runtime interface hash mismatch on {}: {}".format(mk, pol["expected_runtime_interface_hash"]))
        saved_iface_hash = pol["saved_interface_hash"]
        ckpt_sha = pol["checkpoint_sha256"]
        runtime_by_map[mk] = {
            "expected_runtime_interface_hash": pol["expected_runtime_interface_hash"],
            "expected_edge_embeddings_sha256": pol["expected_edge_embeddings_sha256"],
        }

    train_manifests = [r["manifest_sha256"] for r in ep_rows]
    train_scenarios = [int(r["scenario_seed"]) for r in ep_rows]
    selected = [r for r in eval_rows if int(r.get("best_checkpoint_updated", 0)) == 1]
    best_row = selected[-1] if selected else eval_rows[0]
    if int(best_meta_obj["episode"]) != int(best_row["episode"]):
        raise Phase2Error("{} episode {} != eval CSV selected episode {}".format(
            ckpt_best_meta, best_meta_obj["episode"], best_row["episode"]))
    if list(best_meta_obj["score_key"]) != json.loads(best_row["score_key"]):
        raise Phase2Error("{} score_key mismatch vs eval CSV".format(ckpt_best_meta))
    if not math.isclose(float(best_meta_obj["aggregate"]["mean_cost"]), float(best_row["mean_cost"]), rel_tol=0.0, abs_tol=1e-9):
        raise Phase2Error("{} aggregate.mean_cost mismatch vs eval CSV".format(ckpt_best_meta))
    if len(best_meta_obj["per_seed"]) != expected_val_n:
        raise Phase2Error("{} per_seed count {} != {}".format(ckpt_best_meta, len(best_meta_obj["per_seed"]), expected_val_n))
    raw_meta_seeds = [item.get("seed") for item in best_meta_obj["per_seed"]]
    if any(isinstance(s, bool) or not isinstance(s, int) for s in raw_meta_seeds):
        raise Phase2Error("{} has non-integer per_seed entry".format(ckpt_best_meta))
    if len(set(raw_meta_seeds)) != expected_val_n:
        raise Phase2Error("{} has duplicate per_seed entries".format(ckpt_best_meta))
    agg_seed = best_meta_obj["aggregate"].get("train_seed")
    if isinstance(agg_seed, bool) or not isinstance(agg_seed, int) or agg_seed != int(expected_seed):
        raise Phase2Error("{} aggregate.train_seed {!r} != {}".format(
            ckpt_best_meta, agg_seed, expected_seed))
    return {
        "recipe": expected_recipe,
        "train_seed": int(expected_seed),
        "include_signal_delay": bool(expected_sd),
        "checkpoint_path": os.path.relpath(ckpt_best, REPO),
        "checkpoint_sha256": ckpt_sha,
        "training_net_sha256": ALLOWED_NETWORKS["fixed_nyc"]["sha256"],
        "saved_interface_hash": saved_iface_hash,
        "runtime_by_map": runtime_by_map,
        "schedule_sha256": tprov.get("schedule_sha256"),
        "train_scenarios_sha256": mprot.canonical_sha256(train_scenarios),
        "train_manifests_sha256": mprot.canonical_sha256(train_manifests),
        "selected_episode": int(best_row["episode"]),
        "best_val_select_mean_cost": float(best_row["mean_cost"]),
        "eval_csv_path": os.path.relpath(eval_csv, REPO),
        "episodes": len(ep_rows),
    }


def seal_checkpoint_manifest(
    run_dirs_by_key: Mapping[Tuple[str, int], Path],
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
) -> Dict[str, Any]:
    """Verify all 10 production fits, paired training demand, VAL-select gate, and seal manifest."""
    expected_keys = {(rec, s) for rec in PROD_RECIPES for s in PROD_TRAIN_SEEDS}
    if set(run_dirs_by_key) != expected_keys:
        raise Phase2Error("Expected exact 10 (recipe, seed) keys, missing={}, extra={}".format(
            sorted(expected_keys - set(run_dirs_by_key)), sorted(set(run_dirs_by_key) - expected_keys)))

    entries: Dict[str, Dict[str, Any]] = {}
    by_seed: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    off_eval_csvs: Dict[int, Path] = {}
    for rec in PROD_RECIPES:
        want_sd = rec == "P2_F1F2_sd"
        for s in PROD_TRAIN_SEEDS:
            info = verify_training_run(
                run_dirs_by_key[(rec, s)],
                expected_recipe=rec, expected_seed=s, expected_sd=want_sd, production=True,
            )
            gkey = p2s.learned_group_key(rec, s, info["checkpoint_sha256"])
            entries[gkey] = info
            by_seed[s][rec] = info
            if rec == "P2_F1F2_off":
                off_eval_csvs[s] = REPO / info["eval_csv_path"]

    # Require identical paired training schedule & demand manifests within every seed pair.
    for s in PROD_TRAIN_SEEDS:
        sd_i, off_i = by_seed[s]["P2_F1F2_sd"], by_seed[s]["P2_F1F2_off"]
        for field in ("schedule_sha256", "train_scenarios_sha256", "train_manifests_sha256"):
            if sd_i[field] != off_i[field]:
                raise Phase2Error("Paired training {} mismatch on seed {}: sd={} vs off={}".format(
                    field, s, sd_i[field], off_i[field]))

    val_gate = p2s.evaluate_val_select_gate(off_eval_csvs)
    manifest = {
        "schema_version": 1,
        "phase2_version": PHASE2_VERSION,
        "entries": entries,
        "val_select_gate": val_gate,
    }
    manifest["manifest_sha256"] = mprot.canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    phase2_root = require_phase2_root(phase2_root)
    out_path = mp.require_inside_multimap_root(phase2_root / "protocol" / "checkpoint_manifest.json", phase2_root)
    if out_path.exists():
        raise Phase2Error("Checkpoint manifest already sealed (immutable): {}".format(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out_path, json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    append_stage_decision({
        "stage": "P2-1A-SEAL", "manifest_sha256": manifest["manifest_sha256"],
        "val_select_ok": val_gate["ok"], "val_select_off_mean": val_gate["off_mean_val_select_s"],
    }, phase2_root)
    return manifest


def seal_checkpoint_manifest_from_disk(
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    attempt_overrides: Optional[Mapping[Tuple[str, int], int]] = None,
) -> Dict[str, Any]:
    """Discover the latest verified attempt per (recipe, seed) on disk and seal checkpoint_manifest.json."""
    phase2_root = require_phase2_root(phase2_root)
    load_frozen_protocol(phase2_root)
    net_short = ALLOWED_NETWORKS["fixed_nyc"]["sha256"][:8]
    run_dirs: Dict[Tuple[str, int], Path] = {}
    for rec in PROD_RECIPES:
        for s in PROD_TRAIN_SEEDS:
            if attempt_overrides and (rec, s) in attempt_overrides:
                att = int(attempt_overrides[(rec, s)])
                rdir = phase2_root / "train" / "attempt{}".format(att) / net_short / rec / "seed{}".format(s)
            else:
                matches = sorted((phase2_root / "train").glob("attempt*/{}/{}/seed{}".format(net_short, rec, s)))
                if not matches:
                    raise Phase2Error("No training directory found for ({}, seed={})".format(rec, s))
                rdir = matches[-1]
            run_dirs[(rec, s)] = rdir
    manifest = seal_checkpoint_manifest(run_dirs, phase2_root=phase2_root)
    verify_all_protected_state(phase2_root, capture_if_missing=False)
    return manifest


# --------------------------------------------------------------------------
# Audited Evaluation Wrapper & DRY Validator (Plan v3 §4.2 / R2-M4)
# --------------------------------------------------------------------------
def _check_phase2_net_purpose(spec: mr.MultimapRunSpec, net_sha256: str) -> None:
    if spec.map_key not in ALLOWED_NETWORKS:
        raise Phase2Error("Unauthorized map_key {!r}".format(spec.map_key))
    info = ALLOWED_NETWORKS[spec.map_key]
    if net_sha256 != info["sha256"]:
        raise Phase2Error("Network SHA mismatch for {}: got {}, expected {}".format(
            spec.map_key, net_sha256, info["sha256"]))
    if (spec.purpose, spec.map_key) not in PHASE2_SEED_BLOCKS:
        raise Phase2Error("Unauthorized (purpose, map_key)=({!r}, {!r})".format(spec.purpose, spec.map_key))
    if (spec.load_cell, spec.controlled, spec.background, float(spec.spawn_interval)) != (
        info["load_cell"], info["controlled"], info["background"], float(info["spawn_interval"])
    ):
        raise Phase2Error("Load mismatch for {}: spec=({},{},{},{})".format(
            spec.map_key, spec.load_cell, spec.controlled, spec.background, spec.spawn_interval))
    if spec.map_key == "fixed_nyc" and spec.allow_net_mismatch:
        raise Phase2Error("allow_net_mismatch must be False on Fixed NYC")
    if spec.map_key != "fixed_nyc" and spec.arm in mp.LEARNED_ARMS and not spec.allow_net_mismatch:
        raise Phase2Error("allow_net_mismatch must be True for zero-shot learned runs on {}".format(spec.map_key))


def execute_phase2_run(
    spec: mr.MultimapRunSpec,
    run_dir: Path,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
) -> Dict[str, Any]:
    """Reproduce every execute_multimap_run() protection, then invoke pinned multimap_runner._execute()."""
    verify_execute_source_pin()
    guard_phase2_seeds([spec.scenario_seed], spec.purpose, str(spec.map_key))
    run_dir = mp.require_inside_multimap_root(run_dir, phase2_root)
    if os.path.lexists(run_dir):
        raise FileExistsError("{} already exists (use next numbered attempt root)".format(run_dir))
    from core.provenance import sha256_file
    net_path = mr.repo_path(spec.net)
    net_sha256 = sha256_file(net_path)
    _check_phase2_net_purpose(spec, net_sha256)
    if spec.arm in mp.LEARNED_ARMS:
        verify_raw_checkpoint_signal_delay(Path(mr.repo_path(spec.checkpoint)), spec.include_signal_delay)
    with mr._environment(mp.multimap_worker_env(phase2_root)), contextlib.chdir(REPO):
        return mr._execute(spec, run_dir, Path(phase2_root), net_path, net_sha256)


def validate_phase2_run(
    run_dir: Path,
    spec: mr.MultimapRunSpec,
    *,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    manifest_entry: Optional[Mapping[str, Any]] = None,
    reconcile_demand: bool = True,
) -> Dict[str, Any]:
    """DRY validator (R2-M4): reuses frozen _validate_run with single named Phase 1 seed-guard swap."""
    run_dir = mp.require_inside_multimap_root(run_dir, phase2_root)
    expected = spec.expected()
    net_path = mr.repo_path(spec.net)
    _check_phase2_net_purpose(spec, expected["net_sha256"])
    guard_phase2_seeds([spec.scenario_seed], spec.purpose, str(spec.map_key))

    policy: Optional[Dict[str, Any]] = None
    if spec.arm in mp.LEARNED_ARMS:
        verify_raw_checkpoint_signal_delay(Path(mr.repo_path(spec.checkpoint)), spec.include_signal_delay)
        policy = mp.describe_multimap_checkpoint(mr.repo_path(spec.checkpoint), net_path)
        probs = mp.promotion_problems(policy)
        if probs:
            raise Phase2Error("Checkpoint promotion_problems: {}".format(probs))
        if manifest_entry is not None:
            if policy["checkpoint_sha256"] != manifest_entry["checkpoint_sha256"]:
                raise Phase2Error("Checkpoint SHA does not match sealed manifest")
            if int(policy["train_seed"]) != int(manifest_entry["train_seed"]):
                raise Phase2Error("train_seed does not match sealed manifest")
            if bool(policy["include_signal_delay"]) != bool(manifest_entry["include_signal_delay"]):
                raise Phase2Error("include_signal_delay does not match sealed manifest")
            rm = manifest_entry["runtime_by_map"][str(spec.map_key)]
            if policy["expected_runtime_interface_hash"] != rm["expected_runtime_interface_hash"]:
                raise Phase2Error("Runtime interface hash does not match sealed manifest")

    # Call frozen _validate_run and replace ONLY the single predictable Phase 1 seed-guard error.
    problems = mp._validate_run(run_dir, expected, policy)
    expected_p1_prefix = "scenario seed: Unknown purpose {!r}".format(spec.purpose)
    remaining = [p for p in problems if not p.startswith(expected_p1_prefix)]
    if remaining:
        raise Phase2Error("Validation failed on {}: {}".format(run_dir, "; ".join(remaining)))
    if len(problems) - len(remaining) != 1:
        raise Phase2Error("Expected exactly 1 Phase 1 purpose-guard message on {}, got {}".format(run_dir, problems))

    result = json.loads((run_dir / mp.RESULT).read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "demand_manifest.json").read_text(encoding="utf-8"))
    ctrl_dests = {t["destination_edge"] for t in manifest["trips"] if t["vehicle_class"] == "controlled"}
    if len(ctrl_dests) != 1:
        raise Phase2Error("{} has {} controlled destinations, expected 1".format(run_dir, len(ctrl_dests)))
    dest = next(iter(ctrl_dests))
    clf_info = sp.pattern2_classifier(net_path)(spec.scenario_seed)
    if dest != clf_info.destination or result.get("stratum") != clf_info.stratum or clf_info.stratum == "X":
        raise Phase2Error("{} destination/stratum ({},{}) != classifier ({},{})".format(
            run_dir, dest, result.get("stratum"), clf_info.destination, clf_info.stratum))

    safety = ms.extract_safety_event_counts(run_dir, result)
    demand_rec = None
    if reconcile_demand:
        is_nyc = expected["net_sha256"] == ALLOWED_NETWORKS["fixed_nyc"]["sha256"]
        demand_rec = qm.reconcile_demand_for_qualification(
            run_dir, net_path, spec.controlled, spec.background,
            allow_nyc_unreachable_bg=is_nyc, root=phase2_root,
        )

    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    rec_spec = (prov.get("extra") or {}).get("spec") or {}
    prov_mm = rec_spec.get("allow_net_mismatch")
    res_mm = (result.get("spec") or {}).get("allow_net_mismatch")
    if not isinstance(prov_mm, bool) or prov_mm != bool(spec.allow_net_mismatch):
        raise Phase2Error("{} recorded allow_net_mismatch={!r} != expected {!r}".format(
            run_dir, prov_mm, spec.allow_net_mismatch))
    if not isinstance(res_mm, bool) or res_mm != bool(spec.allow_net_mismatch):
        raise Phase2Error("{} result.spec.allow_net_mismatch={!r} != expected {!r}".format(
            run_dir, res_mm, spec.allow_net_mismatch))
    row = dict(
        result,
        destination=dest,
        recipe=manifest_entry["recipe"] if manifest_entry else None,
        include_signal_delay=bool(spec.include_signal_delay),
        sumo_seed=(prov.get("seeds") or {}).get("sumo"),
        unrouted_bg_pairs=sorted(
            (t["vehicle_id"], t["origin_edge"], t["destination_edge"])
            for t in manifest["trips"] if t["vehicle_class"] == "background" and not t.get("routed", True)
        ),
        run_dir=os.path.relpath(run_dir, phase2_root),
    )
    return {"row": row, "safety": safety, "demand": demand_rec}


def verify_cross_group_demand_strict(rows_by_group: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, int]:
    """Require exact equality of all demand, route-order, deadline, and SUMO-seed hashes across groups (R2-M3)."""
    fields = (
        "manifest_sha256", "background_routes_sha256", "controlled_init_routes_sha256",
        "controlled_deadlines_sha256", "route_file_order_sha256", "depart_defaults_sha256",
        "sumo_seed", "unrouted_bg_pairs",
    )
    seen: Dict[Tuple[int, int], Tuple[str, Dict[str, Any]]] = {}
    for gname, rows in sorted(rows_by_group.items()):
        for r in rows:
            key = (int(r["scenario_seed"]), int(r["sumo_replicate"]))
            sig = {}
            for f in fields:
                if f not in r or r[f] is None:
                    raise Phase2Error("Group {} key {} missing demand field {!r}".format(gname, key, f))
                sig[f] = r[f]
            if key not in seen:
                seen[key] = (gname, sig)
            elif seen[key][1] != sig:
                ref_g, ref_sig = seen[key]
                diffs = [f for f in fields if ref_sig[f] != sig[f]]
                raise Phase2Error("Cross-group demand mismatch on {} between {} and {}: {}".format(
                    key, ref_g, gname, diffs))
    return {"checked_keys": len(seen), "groups": len(rows_by_group)}


def run_phase2_worker_subprocess(
    spec: mr.MultimapRunSpec,
    run_dir: Path,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute one audited run in a fresh CPU subprocess, validate, archive, and re-validate."""
    guard_phase2_seeds([spec.scenario_seed], spec.purpose, str(spec.map_key))
    run_dir = mp.require_inside_multimap_root(run_dir, phase2_root)
    if os.path.lexists(run_dir):
        raise FileExistsError("{} already exists".format(run_dir))
    log = mp.require_inside_multimap_root(str(run_dir) + ".worker.log", phase2_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    (phase2_root / "tmp").mkdir(parents=True, exist_ok=True)
    env = mp.multimap_worker_env(phase2_root)
    cmd = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--worker", json.dumps(spec.to_dict()), str(run_dir), str(phase2_root),
    ]
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.run(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout).returncode
    if code != 0:
        raise RuntimeError("Phase 2 worker {} failed (rc={}):\n{}".format(
            run_dir.name, code, log.read_text(encoding="utf-8", errors="replace")[-2000:]))
    return json.loads((run_dir / mp.RESULT).read_text(encoding="utf-8"))


def run_and_seal_group(
    specs: Sequence[mr.MultimapRunSpec],
    group_dir: Path,
    *,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    workers: int = 2,
    attempt: int = 1,
    manifest_entry: Optional[Mapping[str, Any]] = None,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one group of specs, validate raw, reconcile demand, archive events.jsonl.gz, and re-validate."""
    phase2_root = require_phase2_root(phase2_root)
    validated_reason = require_retry_reason(attempt, retry_reason)
    if not (1 <= int(workers) <= MAX_WORKERS):
        raise Phase2Error("workers must be 1..{}, got {}".format(MAX_WORKERS, workers))
    projected = len(specs) * CONSERVATIVE_RAW_BYTES
    check_disk_headroom(projected, phase2_root)

    attempt_dir = mp.require_inside_multimap_root(group_dir / "attempt{}".format(attempt), phase2_root)
    run_dirs = [attempt_dir / s.run_key().run_id() for s in specs]
    if len(set(run_dirs)) != len(run_dirs):
        raise Phase2Error("Duplicate run keys in group {}".format(group_dir))

    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        list(pool.map(lambda job: run_phase2_worker_subprocess(job[0], job[1], phase2_root), zip(specs, run_dirs)))

    rows: List[Dict[str, Any]] = []
    safety_rows: List[Dict[str, Any]] = []
    for spec, rdir in zip(specs, run_dirs):
        before = validate_phase2_run(rdir, spec, phase2_root=phase2_root, manifest_entry=manifest_entry, reconcile_demand=True)
        packed = mp.archive_events_jsonl(rdir, root=phase2_root)
        if mp.verify_events_archive(rdir) != packed:
            raise Phase2Error("Archive verification mismatch on {}".format(rdir))
        after = validate_phase2_run(rdir, spec, phase2_root=phase2_root, manifest_entry=manifest_entry, reconcile_demand=False)
        if after["row"] != before["row"] or after["safety"] != before["safety"]:
            raise Phase2Error("Validation differed before vs after archival on {}".format(rdir))
        rows.append(after["row"])
        safety_rows.append(after["safety"])

    incidents = extract_incident_records(run_dirs, phase2_root)
    summary = {
        "schema_version": 1,
        "group_dir": os.path.relpath(attempt_dir, phase2_root),
        "attempt": int(attempt),
        "retry_reason": validated_reason,
        "count": len(rows),
        "incidents": incidents,
        "rows": rows,
        "safety_records": safety_rows,
    }
    mp.write_atomic(attempt_dir / "group_manifest.json", json.dumps(summary, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    return summary


# --------------------------------------------------------------------------
# Stage P2-0: Smoke, Parity Fixture, Mechanism Audit, Preflight & Freeze
# --------------------------------------------------------------------------
def _build_arm_spec(
    *,
    arm_label: str,
    map_key: str,
    purpose: str,
    stage: str,
    scenario_seed: int,
    sumo_replicate: int = 0,
    checkpoint: Optional[str] = None,
    include_signal_delay: Optional[bool] = None,
) -> mr.MultimapRunSpec:
    info = ALLOWED_NETWORKS[map_key]
    allow_mismatch = map_key != "fixed_nyc"
    if checkpoint is not None:
        return mr.MultimapRunSpec(
            arm="L*", finalist="F1F2", checkpoint=checkpoint,
            include_signal_delay=bool(include_signal_delay),
            scenario_seed=int(scenario_seed), sumo_replicate=int(sumo_replicate),
            net=info["path"], pattern=2, controlled=info["controlled"], background=info["background"],
            spawn_interval=info["spawn_interval"], purpose=purpose, map_key=map_key,
            stage=stage, load_cell=info["load_cell"], allow_net_mismatch=allow_mismatch,
        )
    sd = arm_label.endswith("-sd")
    base = arm_label[:-3] if sd else arm_label
    return mr.MultimapRunSpec(
        arm=base, include_signal_delay=sd,
        scenario_seed=int(scenario_seed), sumo_replicate=int(sumo_replicate),
        net=info["path"], pattern=2, controlled=info["controlled"], background=info["background"],
        spawn_interval=info["spawn_interval"], purpose=purpose, map_key=map_key,
        stage=stage, load_cell=info["load_cell"], allow_net_mismatch=allow_mismatch,
    )


def run_p2_0_stochastic_parity(phase2_root: Path = DEFAULT_PHASE2_ROOT, attempt: int = 1) -> Dict[str, Any]:
    """Verify --eval-stochastic-samples 0 vs 3 produces identical post-eval training & checkpoint selection (M2)."""
    import torch
    root_a = mp.require_inside_multimap_root(phase2_root / "smoke" / "parity_s0", phase2_root)
    root_b = mp.require_inside_multimap_root(phase2_root / "smoke" / "parity_s3", phase2_root)
    res_a = launch_training_run(
        phase2_root=phase2_root, subdir="smoke/parity_s0", attempt=attempt,
        run_name="P2_F1F2_sd", seed=SMOKE_INIT_SEED, include_signal_delay=True,
        episodes=2, eval_every=1, eval_seeds=SMOKE_VAL_SEEDS, eval_stochastic_samples=0,
    )
    res_b = launch_training_run(
        phase2_root=phase2_root, subdir="smoke/parity_s3", attempt=attempt,
        run_name="P2_F1F2_sd", seed=SMOKE_INIT_SEED, include_signal_delay=True,
        episodes=2, eval_every=1, eval_seeds=SMOKE_VAL_SEEDS, eval_stochastic_samples=3,
    )
    dir_a, dir_b = Path(res_a["run_dir"]), Path(res_b["run_dir"])
    with (dir_a / "policy.clean_episodes.csv").open() as fa, (dir_b / "policy.clean_episodes.csv").open() as fb:
        eps_a, eps_b = list(csv.DictReader(fa)), list(csv.DictReader(fb))
    with (dir_a / "policy.clean_frozen_eval.csv").open() as fa, (dir_b / "policy.clean_frozen_eval.csv").open() as fb:
        ev_a, ev_b = list(csv.DictReader(fa)), list(csv.DictReader(fb))

    compare_ep_cols = ("episode", "scenario_seed", "manifest_sha256", "status", "mean_cost", "decisions", "updated", "transitions_used")
    for ra, rb in zip(eps_a, eps_b):
        for c in compare_ep_cols:
            if ra[c] != rb[c]:
                raise Phase2Error("Stochastic parity episode mismatch on {}: {} vs {}".format(c, ra[c], rb[c]))
    compare_ev_cols = ("episode", "mean_cost", "p90", "baseline_mean_cost", "best_checkpoint_updated", "score_key")
    for ra, rb in zip(ev_a, ev_b):
        for c in compare_ev_cols:
            if ra[c] != rb[c]:
                raise Phase2Error("Stochastic parity eval mismatch on {}: {} vs {}".format(c, ra[c], rb[c]))

    max_diff = 0.0
    for fname in ("policy.pt", "policy.best.pt"):
        ca = torch.load(str(dir_a / fname), map_location="cpu", weights_only=False)
        cb = torch.load(str(dir_b / fname), map_location="cpu", weights_only=False)
        for section in ("actor_state_dict", "critic_state_dict"):
            for k in ca[section]:
                diff = float((ca[section][k] - cb[section][k]).abs().max().item())
                max_diff = max(max_diff, diff)
    if max_diff > 0.0:
        raise Phase2Error("Stochastic parity tensor diff={} > 0.0".format(max_diff))

    report = {
        "ok": True,
        "max_abs_tensor_diff": max_diff,
        "episodes_matched": len(eps_a),
        "evals_matched": len(ev_a),
        "peak_rss_s0_gib": res_a["peak_rss_gib"],
        "peak_rss_s3_gib": res_b["peak_rss_gib"],
        "wall_s0": res_a["wall_seconds"],
        "wall_s3": res_b["wall_seconds"],
    }
    mp.write_atomic(phase2_root / "smoke" / "parity_report.json", json.dumps(report, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    return report


def run_p2_0_smoke(phase2_root: Path = DEFAULT_PHASE2_ROOT, workers: int = 2, attempt: int = 1) -> Dict[str, Any]:
    """Run P2-0 smoke training pair (seed 110000), stochastic parity, and 93-run audited smoke matrix."""
    validate_phase2_seed_registry()
    verify_all_protected_state(phase2_root, capture_if_missing=True)

    # Verify smoke VAL-select strata directly against classifier.
    nyc_clf = sp.pattern2_classifier(mr.repo_path(ALLOWED_NETWORKS["fixed_nyc"]["path"]))
    for s, want_h in SMOKE_VAL_STRATA.items():
        if nyc_clf(s).stratum != want_h:
            raise Phase2Error("Smoke VAL-select seed {} stratum mismatch".format(s))

    parity = run_p2_0_stochastic_parity(phase2_root, attempt=attempt)

    smoke_train: Dict[str, Dict[str, Any]] = {}
    smoke_ckpts: Dict[str, str] = {}
    for rec, want_sd in (("P2_F1F2_sd", True), ("P2_F1F2_off", False)):
        res = launch_training_run(
            phase2_root=phase2_root, subdir="smoke/train", attempt=attempt,
            run_name=rec, seed=SMOKE_INIT_SEED, include_signal_delay=want_sd,
            episodes=2, eval_every=2, eval_seeds=SMOKE_VAL_SEEDS, eval_stochastic_samples=0,
        )
        vinfo = verify_training_run(
            Path(res["run_dir"]), expected_recipe=rec, expected_seed=SMOKE_INIT_SEED,
            expected_sd=want_sd, production=False, expected_episodes=2, expected_eval_count=1,
        )
        smoke_train[rec] = {**res, "verified": vinfo}
        smoke_ckpts[rec] = vinfo["checkpoint_path"]

    heuristic_arms = ("A0t", *p2s.ELIGIBLE_REPLANNERS, p2s.DESCRIPTIVE_MATCHED_SD)
    smoke_eval_summary: Dict[str, Any] = {}
    total_audited = 0
    for mk, purpose in (("fixed_nyc", "p2_nyc_smoke"), ("map_a_v1", "p2_map_a_smoke"), ("map_b_v1", "p2_map_b_smoke")):
        seeds = SMOKE_EVAL_SEEDS[mk]
        guard_phase2_seeds(seeds, purpose, mk)
        rows_by_group: Dict[str, List[Dict[str, Any]]] = {}
        for rec, want_sd in (("P2_F1F2_sd", True), ("P2_F1F2_off", False)):
            specs = [_build_arm_spec(
                arm_label=rec, map_key=mk, purpose=purpose, stage="p2_0_smoke",
                scenario_seed=s, checkpoint=smoke_ckpts[rec], include_signal_delay=want_sd,
            ) for s in seeds]
            g = run_and_seal_group(
                specs, phase2_root / "smoke" / "eval" / mk / rec,
                phase2_root=phase2_root, workers=workers, attempt=attempt,
                manifest_entry=smoke_train[rec]["verified"],
            )
            rows_by_group[rec] = g["rows"]
            total_audited += g["count"]

        for arm in heuristic_arms:
            specs = [_build_arm_spec(
                arm_label=arm, map_key=mk, purpose=purpose, stage="p2_0_smoke", scenario_seed=s,
            ) for s in seeds]
            g = run_and_seal_group(
                specs, phase2_root / "smoke" / "eval" / mk / arm.replace("*", "star"),
                phase2_root=phase2_root, workers=workers, attempt=attempt,
            )
            rows_by_group[arm] = g["rows"]
            total_audited += g["count"]

        demand_check = verify_cross_group_demand_strict(rows_by_group)

        # Determinism repeat on M scenario for P2_F1F2_sd
        rep_seed = SMOKE_REPEAT_M_SEED[mk]
        rep_spec = _build_arm_spec(
            arm_label="P2_F1F2_sd", map_key=mk, purpose=purpose, stage="p2_0_smoke",
            scenario_seed=rep_seed, checkpoint=smoke_ckpts["P2_F1F2_sd"], include_signal_delay=True,
        )
        rep_g = run_and_seal_group(
            [rep_spec], phase2_root / "smoke" / "eval" / mk / "repeat_sd_M",
            phase2_root=phase2_root, workers=1, attempt=attempt,
            manifest_entry=smoke_train["P2_F1F2_sd"]["verified"],
        )
        total_audited += rep_g["count"]
        orig_row = next(r for r in rows_by_group["P2_F1F2_sd"] if int(r["scenario_seed"]) == rep_seed)
        rep_row = rep_g["rows"][0]
        for k in ("trajectory_hash", "event_hash", "mean_cost", "p90", "collision_count", "manifest_sha256", "route_file_order_sha256"):
            if orig_row[k] != rep_row[k]:
                raise Phase2Error("Smoke determinism mismatch on {} field {}: {} != {}".format(mk, k, orig_row[k], rep_row[k]))
        smoke_eval_summary[mk] = {"groups": len(rows_by_group), "demand_check": demand_check, "determinism_ok": True}

    report = {
        "ok": True,
        "parity": parity,
        "smoke_train": {k: {"peak_rss_gib": v["peak_rss_gib"], "wall_seconds": v["wall_seconds"]} for k, v in smoke_train.items()},
        "audited_runs": total_audited,
        "eval_summary": smoke_eval_summary,
    }
    mp.write_atomic(phase2_root / "smoke" / "smoke_report.json", json.dumps(report, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    return report


def _score_actor_choice_sensitivity(
    ckpt_path: Path,
    states_off: np.ndarray,
    states_sd: np.ndarray,
    masks: np.ndarray,
) -> Dict[str, Any]:
    """Audit C: hold one actor fixed, toggle only ETA inputs on identical ordered candidates."""
    import numpy as np
    import torch
    from core.mappo import MAPPOConfig, MAPPOTrainer
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = MAPPOConfig.from_dict(raw["config"]) if hasattr(MAPPOConfig, "from_dict") else MAPPOConfig(**raw["config"])
    trainer = MAPPOTrainer(
        int(raw["state_size"]), int(raw["central_observation_size"]), int(raw["action_size"]),
        cfg, device=torch.device("cpu"),
    )
    trainer.actor.load_state_dict(raw["actor_state_dict"])
    trainer.actor.eval()
    flips = 0
    choice_decisions = 0
    l2_shifts: List[float] = []
    with torch.no_grad():
        s_off = torch.as_tensor(states_off, dtype=torch.float32)
        s_sd = torch.as_tensor(states_sd, dtype=torch.float32)
        m_t = torch.as_tensor(masks, dtype=torch.bool)
        log_off = trainer.actor(s_off).masked_fill(~m_t, -1e9)
        log_sd = trainer.actor(s_sd).masked_fill(~m_t, -1e9)
        act_off = log_off.argmax(dim=-1).numpy()
        act_sd = log_sd.argmax(dim=-1).numpy()
        valid_counts = masks.sum(axis=-1)
        for i in range(len(masks)):
            if int(valid_counts[i]) < 2:
                continue
            choice_decisions += 1
            if int(act_off[i]) != int(act_sd[i]):
                flips += 1
            v_idx = masks[i]
            diff = (log_sd[i][v_idx] - log_off[i][v_idx]).numpy()
            l2_shifts.append(float(np.linalg.norm(diff)))
    return {
        "choice_decisions": choice_decisions,
        "action_flips": flips,
        "flip_rate": float(flips / choice_decisions) if choice_decisions else 0.0,
        "mean_logit_l2_shift": float(np.mean(l2_shifts)) if l2_shifts else 0.0,
    }


def run_p2_0_mechanism_audit(
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    attempt: int = 1,
    checkpoints_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Offline mechanism (Audits A, B, C, D) on the 9 smoke demands (zero extra SUMO runs)."""
    import numpy as np
    from core.Util import ConnectionInfo
    from core.candidate_metrics import FEATURE_NAMES_V2, serialize_candidate_v2
    from core.demand_manifest import load_net
    from core.live_eta import LiveETAConfig, LiveETAEstimator
    from core.route_candidate_generator import RouteCandidateGenerator
    from tools import multimap_diag as md

    phase2_root = require_phase2_root(phase2_root)
    per_map: Dict[str, Any] = {}
    states_by_map_sd: Dict[Tuple[str, bool], Tuple[np.ndarray, np.ndarray, List[Tuple[int, str]]]] = {}
    # Identical-candidate states for Audit C (same ordered paths_off, only ETA features toggled).
    ident_states_by_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for mk in ("fixed_nyc", "map_a_v1", "map_b_v1"):
        net_path = mr.repo_path(ALLOWED_NETWORKS[mk]["path"])
        net = load_net(net_path)
        ci = ConnectionInfo(net_path)
        est_off = LiveETAEstimator(ci, net, LiveETAConfig(include_signal_delay=False))
        est_sd = LiveETAEstimator(ci, net, LiveETAConfig(include_signal_delay=True))
        gen_off = RouteCandidateGenerator(ci, net, generator_mode="G2", schema_version="v2", live_eta_estimator=est_off)
        gen_sd = RouteCandidateGenerator(ci, net, generator_mode="G2", schema_version="v2", live_eta_estimator=est_sd)

        a0t_dir = phase2_root / "smoke" / "eval" / mk / "A0t" / "attempt{}".format(attempt)
        manifest_paths = sorted(a0t_dir.glob("*/demand_manifest.json"))
        if len(manifest_paths) != 3:
            raise Phase2Error("Expected 3 smoke A0t demand manifests in {}, found {}".format(a0t_dir, len(manifest_paths)))

        od_pairs: List[Tuple[int, str, str, str]] = []
        for mp_path in manifest_paths:
            mdata = json.loads(mp_path.read_text(encoding="utf-8"))
            sc_seed = int(mdata["scenario_seed"])
            ctrl = sorted((t for t in mdata["trips"] if t["vehicle_class"] == "controlled"), key=lambda t: str(t["vehicle_id"]))
            for t in ctrl[:100]:
                od_pairs.append((sc_seed, str(t["vehicle_id"]), str(t["origin_edge"]), str(t["destination_edge"])))

        eta_changed = live_changed = member_changed = order_changed = count_changed = total_valid = 0
        eta_deltas: List[float] = []
        feat_buf = {False: [], True: []}
        mask_buf = {False: [], True: []}
        ident_off_buf: List[np.ndarray] = []
        ident_sd_buf: List[np.ndarray] = []
        ident_mask_buf: List[np.ndarray] = []
        vid_buf: List[Tuple[int, str]] = []

        for sc_seed, vid, orig, dest in od_pairs:
            adj_first = sorted(gen_off._adjacency.get(orig, ()))
            if not adj_first:
                continue
            live_off = gen_off._dijkstra(orig, dest, set(), first_edges=adj_first, arc_cost_fn=est_off.arc_cost)
            live_sd = gen_sd._dijkstra(orig, dest, set(), first_edges=adj_first, arc_cost_fn=est_sd.arc_cost)
            paths_off = gen_off._feasible_paths(orig, dest, lambda _: 0.0, None)[0]
            paths_sd = gen_sd._feasible_paths(orig, dest, lambda _: 0.0, None)[0]
            if not paths_off or not paths_sd:
                continue
            total_valid += 1
            if live_off != live_sd:
                live_changed += 1
            set_off, set_sd = set(map(tuple, paths_off)), set(map(tuple, paths_sd))
            if set_off != set_sd:
                member_changed += 1
            elif [tuple(p) for p in paths_off] != [tuple(p) for p in paths_sd]:
                order_changed += 1
            if len(paths_off) != len(paths_sd):
                count_changed += 1

            e_off = [est_off.path_eta(p)[0] for p in paths_off]
            e_sd = [est_sd.path_eta(p)[0] for p in paths_off]
            eta_deltas.extend(b - a for a, b in zip(e_off, e_sd))
            d_off = [x - e_off[0] for x in e_off]
            d_sd = [x - e_sd[0] for x in e_sd]
            if any(abs(b - a) > 1e-6 for a, b in zip(d_off, d_sd)):
                eta_changed += 1

            k_max = md.ROUTE_K
            cands_off = gen_off.get_candidates(orig, dest, lambda _: 0.0, current_route_edges=paths_off[0])
            cands_sd = gen_sd.get_candidates(orig, dest, lambda _: 0.0, current_route_edges=paths_off[0])
            for sd_flag, cands in ((False, cands_off), (True, cands_sd)):
                mat = np.zeros((k_max, len(FEATURE_NAMES_V2)), dtype=np.float32)
                msk = np.zeros(k_max, dtype=bool)
                for idx, cand in enumerate(cands[:k_max]):
                    mat[idx] = serialize_candidate_v2(cand.metrics)
                    msk[idx] = True
                feat_buf[sd_flag].append(mat)
                mask_buf[sd_flag].append(msk)

            # Audit C identical-candidate pairs: freeze cands_off order, overwrite only eta_live_s & eta_live_delta_s with est_sd.
            mat_i_off = np.zeros((k_max, len(FEATURE_NAMES_V2)), dtype=np.float32)
            mat_i_sd = np.zeros((k_max, len(FEATURE_NAMES_V2)), dtype=np.float32)
            msk_i = np.zeros(k_max, dtype=bool)
            if cands_off:
                base_sd_eta = est_sd.path_eta(cands_off[0].route_edges)[0]
                for idx, cand in enumerate(cands_off[:k_max]):
                    mat_i_off[idx] = serialize_candidate_v2(cand.metrics)
                    cand_sd_eta = est_sd.path_eta(cand.route_edges)[0]
                    m_sd = replace(cand.metrics, eta_live_s=float(cand_sd_eta), eta_live_delta_s=float(cand_sd_eta - base_sd_eta))
                    mat_i_sd[idx] = serialize_candidate_v2(m_sd)
                    msk_i[idx] = True
            ident_off_buf.append(mat_i_off)
            ident_sd_buf.append(mat_i_sd)
            ident_mask_buf.append(msk_i)
            vid_buf.append((sc_seed, vid))

        def _pad201(f_arr: np.ndarray) -> np.ndarray:
            n = f_arr.shape[0]
            out = np.zeros((n, md.FULL_OBS_DIM), dtype=np.float32)
            out[:, md.BASE_OBS_DIM:] = f_arr.reshape(n, -1)
            return out

        for sd_flag in (False, True):
            states_by_map_sd[(mk, sd_flag)] = (
                np.stack(feat_buf[sd_flag], axis=0),
                np.stack(mask_buf[sd_flag], axis=0),
                list(vid_buf),
            )
        ident_states_by_map[mk] = (
            _pad201(np.stack(ident_off_buf, axis=0)),
            _pad201(np.stack(ident_sd_buf, axis=0)),
            np.stack(ident_mask_buf, axis=0),
        )
        arr = np.asarray(eta_deltas, dtype=np.float64)
        per_map[mk] = {
            "od_pairs_evaluated": total_valid,
            "audit_a_fixed_route_eta_delta_changed": eta_changed,
            "audit_a_eta_diff_mean_s": float(arr.mean()) if len(arr) else 0.0,
            "audit_a_eta_diff_p50_s": float(np.median(arr)) if len(arr) else 0.0,
            "audit_a_eta_diff_p90_s": float(np.percentile(arr, 90)) if len(arr) else 0.0,
            "audit_a_eta_diff_max_s": float(arr.max()) if len(arr) else 0.0,
            "audit_b_live_shortest_changed": live_changed,
            "audit_b_candidate_membership_changed": member_changed,
            "audit_b_candidate_order_only_changed": order_changed,
            "audit_b_candidate_count_changed": count_changed,
        }

    # Audit C: offline actor-choice sensitivity on smoke or sealed production checkpoints.
    actor_ckpts: Dict[str, Path] = {}
    bound_manifest_sha: Optional[str] = None
    if checkpoints_manifest_path is not None:
        mobj = json.loads(Path(checkpoints_manifest_path).read_text(encoding="utf-8"))
        bound_manifest_sha = mobj.get("manifest_sha256")
        for gkey, entry in sorted(mobj["entries"].items()):
            actor_ckpts[gkey] = REPO / entry["checkpoint_path"]
    else:
        net_short = ALLOWED_NETWORKS["fixed_nyc"]["sha256"][:8]
        for rec in PROD_RECIPES:
            cand_p = phase2_root / "smoke" / "train" / "attempt{}".format(attempt) / net_short / rec / "seed{}".format(SMOKE_INIT_SEED) / "policy.best.pt"
            if cand_p.is_file():
                actor_ckpts["smoke_" + rec] = cand_p
    audit_c: Dict[str, Dict[str, Any]] = {}
    for mk in ("fixed_nyc", "map_a_v1", "map_b_v1"):
        s_off_201, s_sd_201, m_i = ident_states_by_map[mk]
        audit_c[mk] = {
            label: _score_actor_choice_sensitivity(cpath, s_off_201, s_sd_201, m_i)
            for label, cpath in sorted(actor_ckpts.items())
        }

    # Audit D: compare input distributions (target vs Fixed NYC) for both off and sd
    shift_reports: Dict[str, Any] = {}
    for sd_flag, tag in ((False, "off"), (True, "sd")):
        nyc_f, nyc_m, nyc_v = states_by_map_sd[("fixed_nyc", sd_flag)]
        def _pad201_d(f_arr: np.ndarray) -> np.ndarray:
            n = f_arr.shape[0]
            out = np.zeros((n, md.FULL_OBS_DIM), dtype=np.float32)
            out[:, md.BASE_OBS_DIM:] = f_arr.reshape(n, -1)
            return out
        nyc_s201 = _pad201_d(nyc_f)
        for mk in ("map_a_v1", "map_b_v1"):
            t_f, t_m, t_v = states_by_map_sd[(mk, sd_flag)]
            comp = md.compare_input_distributions(nyc_s201, nyc_m, nyc_v, _pad201_d(t_f), t_m, t_v)
            flagged = list(comp.get("flagged_features", []))
            per_feat = {f["feature"]: {
                "flagged": f["flagged"],
                "oor": f["per_decision"].get("out_of_range_share"),
                "std_w1": f["per_decision"].get("standardized_wasserstein"),
            } for f in comp.get("features", []) if f["feature"] in ("eta_live_log", "eta_live_delta_log", "eta_ff_delta_log", "green_share", "length_norm")}
            shift_reports["{}_{}".format(mk, tag)] = {
                "flagged_count": len(flagged),
                "flagged_features": flagged,
                "severe_length_baseline_shift": comp.get("severe_length_baseline_shift"),
                "key_features": per_feat,
            }

    report = {
        "schema_version": 1,
        "ok": True,
        "checkpoint_source": str(checkpoints_manifest_path) if checkpoints_manifest_path else "smoke",
        "checkpoint_manifest_sha256": bound_manifest_sha,
        "per_map": per_map,
        "audit_c_actor_sensitivity": audit_c,
        "input_shift": shift_reports,
    }
    out_name = "mechanism_audit_prod.json" if checkpoints_manifest_path else "mechanism_audit.json"
    out = phase2_root / "reports" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(report, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    return report


def run_p2_0_preflight(
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    *,
    trials: int = p2s.PREFLIGHT_TRIALS,
    draws: int = p2s.PREFLIGHT_DRAWS,
) -> Dict[str, Any]:
    """Run lean vectorized Monte Carlo preflight using exact frozen destination multiplicities."""
    phase2_root = require_phase2_root(phase2_root)
    cluster_mults: Dict[str, Dict[str, List[int]]] = {}
    weights_by_pop: Dict[str, Dict[str, float]] = {}
    for pop, mk in (("nyc", "fixed_nyc"), ("map_a", "map_a_v1"), ("map_b", "map_b_v1")):
        _, meta, _ = select_production_scenarios(mk)
        weights_by_pop[pop] = map_population_weights(mk)
        by_h: Dict[str, List[int]] = {}
        for h in sorted(weights_by_pop[pop]):
            counts = Counter(dest for (st, dest) in meta.values() if st == h)
            by_h[h] = sorted(counts.values(), reverse=True)
        cluster_mults[pop] = by_h

    res = p2s.run_preflight_simulation(cluster_mults, weights_by_pop, trials=trials, draws=draws)
    out = phase2_root / "reports" / "preflight.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(res, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    return res


def freeze_phase2_protocol(phase2_root: Path = DEFAULT_PHASE2_ROOT) -> Dict[str, Any]:
    """Verify all P2-0 gates (smoke, parity, mechanism, full-size preflight, protected state) and freeze protocol."""
    phase2_root = require_phase2_root(phase2_root)
    validate_phase2_seed_registry()
    prot = verify_all_protected_state(phase2_root, capture_if_missing=False)
    for req_name in ("smoke/smoke_report.json", "smoke/parity_report.json", "reports/mechanism_audit.json", "reports/preflight.json"):
        p = phase2_root / req_name
        if not p.is_file():
            raise Phase2Error("Cannot freeze protocol: missing {}".format(p))
    smoke = json.loads((phase2_root / "smoke" / "smoke_report.json").read_text(encoding="utf-8"))
    parity = json.loads((phase2_root / "smoke" / "parity_report.json").read_text(encoding="utf-8"))
    mech = json.loads((phase2_root / "reports" / "mechanism_audit.json").read_text(encoding="utf-8"))
    pre = json.loads((phase2_root / "reports" / "preflight.json").read_text(encoding="utf-8"))
    if not (smoke.get("ok") and parity.get("ok") and mech.get("ok") and pre.get("passed")):
        raise Phase2Error("P2-0 gate not passed: smoke={}, parity={}, mech={}, preflight={}".format(
            smoke.get("ok"), parity.get("ok"), mech.get("ok"), pre.get("passed")))
    if int(pre.get("trials", 0)) < p2s.PREFLIGHT_TRIALS or int(pre.get("draws", 0)) < p2s.PREFLIGHT_DRAWS:
        raise Phase2Error("Preflight size ({}x{}) below required {}x{}".format(
            pre.get("trials"), pre.get("draws"), p2s.PREFLIGHT_TRIALS, p2s.PREFLIGHT_DRAWS))
    if not mech.get("audit_c_actor_sensitivity"):
        raise Phase2Error("Mechanism audit missing Audit C actor-choice sensitivity")
    smoke_run_dirs = sorted(p.parent for p in (phase2_root / "smoke" / "eval").glob("*/*/*/*/result.json"))
    smoke_incidents = extract_incident_records(smoke_run_dirs, phase2_root)

    rosters = {}
    for mk in ("fixed_nyc", "map_a_v1", "map_b_v1"):
        seeds, meta, sha = select_production_scenarios(mk)
        rosters[mk] = {
            "seeds": list(seeds),
            "list_sha256": sha,
            "weights": map_population_weights(mk),
            "scenarios_meta": {str(k): {"stratum": v[0], "destination": v[1]} for k, v in sorted(meta.items())},
        }

    from core.provenance import sha256_file
    protocol = {
        "schema_version": 1,
        "phase2_version": PHASE2_VERSION,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "code_hashes": {
            "phase2_py": sha256_file(REPO / "tools" / "phase2.py"),
            "phase2_stats_py": sha256_file(REPO / "tools" / "phase2_stats.py"),
            "execute_source_sha256": verify_execute_source_pin(),
        },
        "protected_state": prot,
        "networks": ALLOWED_NETWORKS,
        "expected_interface_hashes": {"{}_{}".format(k[0], "sd" if k[1] else "off"): v for k, v in EXPECTED_INTERFACE_HASHES.items()},
        "prod_train_seeds": list(PROD_TRAIN_SEEDS),
        "prod_recipes": list(PROD_RECIPES),
        "alpha_policy": {
            "mode": "per_question_5pct_fwer",
            "h1_alpha": p2s.H1_ALPHA,
            "h2_alpha": p2s.H2_ALPHA,
            "retention_alpha": p2s.RETENTION_ALPHA,
            "guardrail_alpha": p2s.GUARDRAIL_ALPHA,
            "transfer_margin_s": p2s.TRANSFER_MARGIN_S,
            "retention_margin_s": p2s.RETENTION_MARGIN_S,
        },
        "rosters": rosters,
        "preflight_summary": {
            "passed": pre["passed"],
            "max_h1_fwer": pre["max_h1_fwer"],
            "max_h2_fwer": pre["max_h2_fwer"],
            "trials": pre["trials"],
            "draws": pre["draws"],
            "wall_seconds": pre["wall_seconds"],
        },
        "smoke_summary": {
            "audited_runs": smoke["audited_runs"],
            "parity_max_diff": parity["max_abs_tensor_diff"],
            "smoke_incidents_count": len(smoke_incidents),
            "smoke_incidents": smoke_incidents,
        },
    }
    protocol["protocol_sha256"] = mprot.canonical_sha256({k: v for k, v in protocol.items() if k != "protocol_sha256"})
    out = mp.require_inside_multimap_root(phase2_root / "protocol" / "phase2_protocol.json", phase2_root)
    if out.exists():
        raise Phase2Error("Protocol freeze file already exists (immutable): {}".format(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(protocol, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    append_stage_decision({"stage": "P2-0", "decision": "FROZEN", "protocol_sha256": protocol["protocol_sha256"]}, phase2_root)
    return protocol


# --------------------------------------------------------------------------
# Stage P2-1A, P2-1B, P2-2 & P2-4 Production Orchestrators
# --------------------------------------------------------------------------
def load_frozen_protocol(phase2_root: Path = DEFAULT_PHASE2_ROOT, *, verify_code: bool = True) -> Dict[str, Any]:
    phase2_root = require_phase2_root(phase2_root)
    path = phase2_root / "protocol" / "phase2_protocol.json"
    if not path.is_file():
        raise Phase2Error("Missing frozen Phase 2 protocol: {}".format(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    calc = mprot.canonical_sha256({k: v for k, v in data.items() if k != "protocol_sha256"})
    if calc != data.get("protocol_sha256"):
        raise Phase2Error("Phase 2 protocol SHA mismatch")
    if verify_code:
        from core.provenance import sha256_file
        ch = data.get("code_hashes") or {}
        if ch.get("execute_source_sha256") != verify_execute_source_pin():
            raise Phase2Error("Frozen execute_source_sha256 mismatch")
        if ch.get("phase2_py") != sha256_file(REPO / "tools" / "phase2.py"):
            raise Phase2Error("tools/phase2.py changed after protocol freeze")
        if ch.get("phase2_stats_py") != sha256_file(REPO / "tools" / "phase2_stats.py"):
            raise Phase2Error("tools/phase2_stats.py changed after protocol freeze")
    return data


def _canary_decision(phase2_root: Path) -> Optional[Dict[str, Any]]:
    path = phase2_root / "protocol" / "stage_decisions.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("stage") == "P2-1A" and int(rec.get("seed", -1)) == PROD_TRAIN_SEEDS[0]:
            return rec
    return None


def load_checkpoint_manifest(phase2_root: Path = DEFAULT_PHASE2_ROOT) -> Dict[str, Any]:
    phase2_root = require_phase2_root(phase2_root)
    path = phase2_root / "protocol" / "checkpoint_manifest.json"
    if not path.is_file():
        raise Phase2Error("Missing checkpoint manifest: {}".format(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    calc = mprot.canonical_sha256({k: v for k, v in data.items() if k != "manifest_sha256"})
    if calc != data.get("manifest_sha256"):
        raise Phase2Error("Checkpoint manifest SHA mismatch")
    entries = data.get("entries")
    if not isinstance(entries, Mapping) or len(entries) != len(PROD_RECIPES) * len(PROD_TRAIN_SEEDS):
        raise Phase2Error("Checkpoint manifest must contain exactly {} entries".format(
            len(PROD_RECIPES) * len(PROD_TRAIN_SEEDS)))
    got_pairs = set()
    for e in entries.values():
        ts = e.get("train_seed") if isinstance(e, Mapping) else None
        if isinstance(ts, bool) or not isinstance(ts, int):
            raise Phase2Error("Checkpoint manifest has non-integer train_seed: {!r}".format(ts))
        got_pairs.add((e.get("recipe"), ts))
    want_pairs = {(r, s) for r in PROD_RECIPES for s in PROD_TRAIN_SEEDS}
    if got_pairs != want_pairs:
        raise Phase2Error("Checkpoint manifest recipe/seed roster mismatch")
    return data


def _verify_prod_audit_c(prod_audit: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if prod_audit.get("ok") is not True:
        raise Phase2Error("Production Audit C has ok={!r}".format(prod_audit.get("ok")))
    if prod_audit.get("checkpoint_manifest_sha256") != manifest["manifest_sha256"]:
        raise Phase2Error("Production Audit C manifest SHA mismatch")
    audit_c = prod_audit.get("audit_c_actor_sensitivity")
    want_keys = set(manifest["entries"].keys())
    if not isinstance(audit_c, Mapping) or set(audit_c.keys()) != set(ALLOWED_NETWORKS.keys()):
        raise Phase2Error("Production Audit C missing required network keys")
    for mk in ALLOWED_NETWORKS:
        if not isinstance(audit_c.get(mk), Mapping) or set(audit_c[mk].keys()) != want_keys:
            raise Phase2Error("Production Audit C missing actor entries on {}".format(mk))


def _roster_meta_from_protocol(protocol: Mapping[str, Any], map_key: str) -> Tuple[Tuple[int, ...], Dict[int, Tuple[str, str]], Dict[str, float]]:
    r = protocol["rosters"][map_key]
    seeds = tuple(int(s) for s in r["seeds"])
    meta = {int(k): (v["stratum"], v["destination"]) for k, v in r["scenarios_meta"].items()}
    weights = {k: float(v) for k, v in r["weights"].items()}
    return seeds, meta, weights


def _specs_for_production_group(
    *,
    arm_label: str,
    map_key: str,
    purpose: str,
    stage: str,
    seeds: Sequence[int],
    meta: Mapping[int, Tuple[str, str]],
    checkpoint: Optional[str] = None,
    include_signal_delay: Optional[bool] = None,
) -> List[mr.MultimapRunSpec]:
    specs: List[mr.MultimapRunSpec] = []
    for s in seeds:
        stratum = meta[int(s)][0]
        for rep in p2s.P2_REPLICATES_BY_STRATUM[stratum]:
            specs.append(_build_arm_spec(
                arm_label=arm_label, map_key=map_key, purpose=purpose, stage=stage,
                scenario_seed=s, sumo_replicate=rep, checkpoint=checkpoint,
                include_signal_delay=include_signal_delay,
            ))
    return specs


def run_p2_1a_train_pair(
    seed: int,
    *,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    attempt: int = 1,
    workers: int = 2,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Train one matched CPU pair (P2_F1F2_sd and P2_F1F2_off) enforcing canary-first order & RAM guard."""
    phase2_root = require_phase2_root(phase2_root)
    load_frozen_protocol(phase2_root)
    require_retry_reason(attempt, retry_reason)
    if int(seed) not in PROD_TRAIN_SEEDS:
        raise Phase2Error("Training seed {} not in {}".format(seed, PROD_TRAIN_SEEDS))
    if not (1 <= int(workers) <= 2):
        raise Phase2Error("Pair launcher uses 1 or 2 workers (2 runs sd and off concurrently)")
    if int(seed) != PROD_TRAIN_SEEDS[0]:
        canary = _canary_decision(phase2_root)
        if canary is None:
            raise Phase2Error("Canary seed {} must complete and be logged before launching seed {}".format(
                PROD_TRAIN_SEEDS[0], seed))
        check_ram_headroom(workers, float(canary["peak_rss_gib"]))
    else:
        smoke_rep = json.loads((phase2_root / "smoke" / "smoke_report.json").read_text(encoding="utf-8"))
        smoke_rss = max(float(v["peak_rss_gib"]) for v in smoke_rep["smoke_train"].values())
        check_ram_headroom(workers, max(smoke_rss, 1.5))
    check_disk_headroom(2 * 1024 ** 3, phase2_root)

    def _run_one(rec: str) -> Dict[str, Any]:
        want_sd = rec == "P2_F1F2_sd"
        res = launch_training_run(
            phase2_root=phase2_root, subdir="train", attempt=attempt,
            run_name=rec, seed=seed, include_signal_delay=want_sd,
            episodes=150, eval_every=50, eval_seeds=None, eval_stochastic_samples=0,
            retry_reason=retry_reason,
        )
        ver = verify_training_run(
            Path(res["run_dir"]), expected_recipe=rec, expected_seed=seed,
            expected_sd=want_sd, production=True, expected_episodes=150, expected_eval_count=3,
        )
        return {**res, "verified": ver}

    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        results = dict(zip(PROD_RECIPES, pool.map(_run_one, PROD_RECIPES)))
    sd_v, off_v = results["P2_F1F2_sd"]["verified"], results["P2_F1F2_off"]["verified"]
    for field in ("schedule_sha256", "train_scenarios_sha256", "train_manifests_sha256"):
        if sd_v[field] != off_v[field]:
            raise Phase2Error("Seed {} paired training {} mismatch".format(seed, field))
    peak = max(results["P2_F1F2_sd"]["peak_rss_gib"], results["P2_F1F2_off"]["peak_rss_gib"])
    verify_all_protected_state(phase2_root, capture_if_missing=False)
    append_stage_decision({
        "stage": "P2-1A", "seed": int(seed), "attempt": int(attempt),
        "peak_rss_gib": peak,
        "sd_val_select": sd_v["best_val_select_mean_cost"],
        "off_val_select": off_v["best_val_select_mean_cost"],
    }, phase2_root)
    return results


def _revalidate_sealed_group(
    specs: Sequence[mr.MultimapRunSpec],
    attempt_dir: Path,
    *,
    phase2_root: Path,
    manifest_entry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Re-validate every archived run directory directly from disk (never blindly trusting cached JSON)."""
    run_dirs = [attempt_dir / s.run_key().run_id() for s in specs]
    rows: List[Dict[str, Any]] = []
    safety_rows: List[Dict[str, Any]] = []
    for spec, rdir in zip(specs, run_dirs):
        if not rdir.is_dir():
            raise Phase2Error("Missing run directory during revalidation: {}".format(rdir))
        mp.verify_events_archive(rdir)
        val = validate_phase2_run(rdir, spec, phase2_root=phase2_root, manifest_entry=manifest_entry, reconcile_demand=False)
        rows.append(val["row"])
        safety_rows.append(val["safety"])
    incidents = extract_incident_records(run_dirs, phase2_root)
    return {"rows": rows, "safety_records": safety_rows, "incidents": incidents, "count": len(rows)}


def _load_or_run_group(
    specs: Sequence[mr.MultimapRunSpec],
    group_dir: Path,
    *,
    phase2_root: Path,
    workers: int,
    attempt: int,
    manifest_entry: Optional[Mapping[str, Any]] = None,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    attempt_dir = mp.require_inside_multimap_root(group_dir / "attempt{}".format(attempt), phase2_root)
    gm = attempt_dir / "group_manifest.json"
    if gm.is_file():
        return _revalidate_sealed_group(specs, attempt_dir, phase2_root=phase2_root, manifest_entry=manifest_entry)
    return run_and_seal_group(
        specs, group_dir, phase2_root=phase2_root, workers=workers, attempt=attempt,
        manifest_entry=manifest_entry, retry_reason=retry_reason,
    )


def run_p2_1b_retention(
    *,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    workers: int = 4,
    attempt: int = 1,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run P2-1B paired Fixed NYC R2 retention (10 checkpoints x 276 = 2,760 runs) and evaluate gate."""
    phase2_root = require_phase2_root(phase2_root)
    require_retry_reason(attempt, retry_reason)
    protocol = load_frozen_protocol(phase2_root)
    manifest = load_checkpoint_manifest(phase2_root)
    if not manifest["val_select_gate"]["ok"]:
        raise Phase2Error("VAL-select shared-regression gate HALTED before retention: {}".format(manifest["val_select_gate"]))

    seeds, meta, weights = _roster_meta_from_protocol(protocol, "fixed_nyc")
    rows_by_group: Dict[str, List[Dict[str, Any]]] = {}
    sd_rows_by_seed: Dict[int, List[Dict[str, Any]]] = {}
    off_rows_by_seed: Dict[int, List[Dict[str, Any]]] = {}
    safety_sd_by_seed: Dict[int, List[Dict[str, Any]]] = {}
    safety_off_by_seed: Dict[int, List[Dict[str, Any]]] = {}
    expected_sd_ckpts: Dict[int, str] = {}
    expected_off_ckpts: Dict[int, str] = {}

    all_incidents: List[Dict[str, Any]] = []
    for gkey, entry in sorted(manifest["entries"].items()):
        specs = _specs_for_production_group(
            arm_label=entry["recipe"], map_key="fixed_nyc", purpose="p2_nyc_retention", stage="p2_1b_retention",
            seeds=seeds, meta=meta, checkpoint=entry["checkpoint_path"], include_signal_delay=entry["include_signal_delay"],
        )
        g = _load_or_run_group(
            specs, phase2_root / "retention" / "fixed_nyc_R2" / gkey,
            phase2_root=phase2_root, workers=workers, attempt=attempt, manifest_entry=entry, retry_reason=retry_reason,
        )
        all_incidents.extend(g.get("incidents", []))
        rows_by_group[gkey] = g["rows"]
        tseed = int(entry["train_seed"])
        if entry["include_signal_delay"]:
            sd_rows_by_seed[tseed] = g["rows"]
            safety_sd_by_seed[tseed] = g["safety_records"]
            expected_sd_ckpts[tseed] = entry["checkpoint_sha256"]
        else:
            off_rows_by_seed[tseed] = g["rows"]
            safety_off_by_seed[tseed] = g["safety_records"]
            expected_off_ckpts[tseed] = entry["checkpoint_sha256"]

    p2s.validate_phase2_matrix(rows_by_group, meta, expected_groups=sorted(manifest["entries"]))
    demand_eq = verify_cross_group_demand_strict(rows_by_group)
    nyc_limits = json.loads(PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))
    res = p2s.evaluate_nyc_retention(
        sd_rows_by_seed, off_rows_by_seed, safety_sd_by_seed, safety_off_by_seed,
        nyc_limits, weights, PROD_TRAIN_SEEDS, meta,
        expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
    )
    res["cross_group_demand"] = demand_eq
    res["incidents"] = all_incidents
    out = phase2_root / "reports" / "nyc_retention.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(res, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    verify_all_protected_state(phase2_root, capture_if_missing=False)
    append_stage_decision({
        "stage": "P2-1B", "classification": res["classification"],
        "proceed_to_transfer": res["proceed_to_transfer"], "reasons": res["reasons"],
        "incidents_count": len(all_incidents),
    }, phase2_root)
    return res


def run_p2_2_transfer(
    *,
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    workers: int = 4,
    attempt: int = 1,
    retry_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run P2-2 Stage 1 (both maps), Joint Holm Screen, Conditional Heuristics, H1 & H2."""
    phase2_root = require_phase2_root(phase2_root)
    require_retry_reason(attempt, retry_reason)
    protocol = load_frozen_protocol(phase2_root)
    manifest = load_checkpoint_manifest(phase2_root)
    ret_path = phase2_root / "reports" / "nyc_retention.json"
    if not ret_path.is_file():
        raise Phase2Error("Cannot run P2-2 before P2-1B retention completes")
    ret = json.loads(ret_path.read_text(encoding="utf-8"))
    if not ret.get("proceed_to_transfer"):
        raise Phase2Error("P2-1B halted transfer ({}): {}".format(ret.get("classification"), ret.get("reasons")))

    # Enforce production Audit C rescoring bound to the sealed checkpoint manifest before opening target transfer.
    prod_audit_path = phase2_root / "reports" / "mechanism_audit_prod.json"
    manifest_path = phase2_root / "protocol" / "checkpoint_manifest.json"
    if not prod_audit_path.is_file():
        run_p2_0_mechanism_audit(phase2_root, attempt=1, checkpoints_manifest_path=manifest_path)
    prod_audit = json.loads(prod_audit_path.read_text(encoding="utf-8"))
    _verify_prod_audit_c(prod_audit, manifest)

    nyc_limits = json.loads(PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))
    map_specs = (("map_a_v1", "p2_map_a_transfer", "map_a_R0"), ("map_b_v1", "p2_map_b_transfer", "map_b_R0"))

    per_map_data: Dict[str, Dict[str, Any]] = {}
    weights_by_map: Dict[str, Dict[str, float]] = {}
    meta_by_map: Dict[str, Dict[int, Tuple[str, str]]] = {}
    h1_records_by_map: Dict[str, List[sp.PairedDifference]] = {}
    h1_ts1_by_map: Dict[str, List[sp.PairedDifference]] = {}
    h1_ts2_by_map: Dict[str, List[sp.PairedDifference]] = {}
    incidents_by_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    stage1_screen_inputs: Dict[str, Dict[str, Any]] = {}

    for mk, purpose, folder in map_specs:
        seeds, meta, weights = _roster_meta_from_protocol(protocol, mk)
        weights_by_map[mk] = weights
        meta_by_map[mk] = meta
        rows_by_group: Dict[str, List[Dict[str, Any]]] = {}
        sd_rows_by_seed: Dict[int, List[Dict[str, Any]]] = {}
        off_rows_by_seed: Dict[int, List[Dict[str, Any]]] = {}
        safety_sd_by_seed: Dict[int, List[Dict[str, Any]]] = {}
        safety_off_by_seed: Dict[int, List[Dict[str, Any]]] = {}
        heuristic_rows: Dict[str, List[Dict[str, Any]]] = {}
        expected_sd_ckpts: Dict[int, str] = {}
        expected_off_ckpts: Dict[int, str] = {}

        for gkey, entry in sorted(manifest["entries"].items()):
            specs = _specs_for_production_group(
                arm_label=entry["recipe"], map_key=mk, purpose=purpose, stage="p2_2_transfer",
                seeds=seeds, meta=meta, checkpoint=entry["checkpoint_path"], include_signal_delay=entry["include_signal_delay"],
            )
            g = _load_or_run_group(
                specs, phase2_root / "transfer" / folder / gkey,
                phase2_root=phase2_root, workers=workers, attempt=attempt, manifest_entry=entry, retry_reason=retry_reason,
            )
            incidents_by_map[mk].extend(g.get("incidents", []))
            rows_by_group[gkey] = g["rows"]
            tseed = int(entry["train_seed"])
            if entry["include_signal_delay"]:
                sd_rows_by_seed[tseed] = g["rows"]
                safety_sd_by_seed[tseed] = g["safety_records"]
                expected_sd_ckpts[tseed] = entry["checkpoint_sha256"]
            else:
                off_rows_by_seed[tseed] = g["rows"]
                safety_off_by_seed[tseed] = g["safety_records"]
                expected_off_ckpts[tseed] = entry["checkpoint_sha256"]

        for arm in p2s.STAGE1_HEURISTICS:
            specs = _specs_for_production_group(
                arm_label=arm, map_key=mk, purpose=purpose, stage="p2_2_transfer", seeds=seeds, meta=meta,
            )
            g = _load_or_run_group(
                specs, phase2_root / "transfer" / folder / arm.replace("*", "star"),
                phase2_root=phase2_root, workers=workers, attempt=attempt, retry_reason=retry_reason,
            )
            incidents_by_map[mk].extend(g.get("incidents", []))
            rows_by_group[arm] = g["rows"]
            heuristic_rows[arm] = g["rows"]

        p2s.validate_phase2_matrix(rows_by_group, meta, expected_groups=sorted(rows_by_group))
        verify_cross_group_demand_strict(rows_by_group)

        h1_records_by_map[mk] = p2s.build_seed_paired_differences(
            sd_rows_by_seed, off_rows_by_seed, "mean_cost",
            expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
            expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
        )
        h1_ts1_by_map[mk] = p2s.build_seed_paired_differences(
            sd_rows_by_seed, off_rows_by_seed, "mean_cost_ts1",
            expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
            expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
        )
        h1_ts2_by_map[mk] = p2s.build_seed_paired_differences(
            sd_rows_by_seed, off_rows_by_seed, "mean_cost_ts2",
            expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
            expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
        )
        per_map_data[mk] = {
            "sd_rows_by_seed": sd_rows_by_seed, "off_rows_by_seed": off_rows_by_seed,
            "heuristic_rows": heuristic_rows, "safety_sd_by_seed": safety_sd_by_seed,
            "safety_off_by_seed": safety_off_by_seed, "rows_by_group": rows_by_group,
            "purpose": purpose, "folder": folder, "seeds": seeds, "controlled": 225,
        }

    # Joint Holm Screen across both maps (Plan v3 §5.4 / R2-M1).
    pre_h2 = p2s.evaluate_transfer_h2(
        per_map_data, nyc_limits, weights_by_map, PROD_TRAIN_SEEDS, meta_by_map,
    )
    for mk in sorted(per_map_data):
        stage1_screen_inputs[mk] = pre_h2["maps"][mk]["stage1_screen_input"]
    screen = p2s.screen_transfer_maps(stage1_screen_inputs)

    # Run conditional 5 heuristic replanners ONLY on maps opened by the Joint Holm Screen.
    for mk, opened in sorted(screen["open_conditional"].items()):
        if not opened:
            continue
        md = per_map_data[mk]
        for arm in p2s.CONDITIONAL_HEURISTICS:
            specs = _specs_for_production_group(
                arm_label=arm, map_key=mk, purpose=md["purpose"], stage="p2_2_transfer",
                seeds=md["seeds"], meta=meta_by_map[mk],
            )
            g = _load_or_run_group(
                specs, phase2_root / "transfer" / md["folder"] / arm.replace("*", "star"),
                phase2_root=phase2_root, workers=workers, attempt=attempt, retry_reason=retry_reason,
            )
            incidents_by_map[mk].extend(g.get("incidents", []))
            md["rows_by_group"][arm] = g["rows"]
            md["heuristic_rows"][arm] = g["rows"]
        p2s.validate_phase2_matrix(md["rows_by_group"], meta_by_map[mk], expected_groups=sorted(md["rows_by_group"]))
        verify_cross_group_demand_strict(md["rows_by_group"])

    h1 = p2s.evaluate_two_sided_h1(
        h1_records_by_map, weights_by_map, ts1_records_by_map=h1_ts1_by_map, ts2_records_by_map=h1_ts2_by_map,
    )
    h2 = p2s.evaluate_transfer_h2(per_map_data, nyc_limits, weights_by_map, PROD_TRAIN_SEEDS, meta_by_map)
    report = {"schema_version": 1, "screen": screen, "h1": h1, "h2": h2, "incidents": dict(incidents_by_map)}
    out = phase2_root / "reports" / "transfer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(out, json.dumps(report, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    verify_all_protected_state(phase2_root, capture_if_missing=False)
    append_stage_decision({
        "stage": "P2-2",
        "open_conditional": screen["open_conditional"],
        "h1": {mk: h1["maps"][mk]["classification"] for mk in sorted(h1["maps"])},
        "h2": {mk: {"cost": h2["maps"][mk]["cost_outcome"], "safety": h2["maps"][mk]["safety_outcome"],
                    "transfers": h2["maps"][mk]["transfers"]} for mk in sorted(h2["maps"])},
    }, phase2_root)
    return report


def run_p2_4_report(
    phase2_root: Path = DEFAULT_PHASE2_ROOT,
    attempt: int = 1,
    *,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Stage P2-4: Independently rebuild all completed results from raw runs, verify completeness & integrity."""
    phase2_root = require_phase2_root(phase2_root)
    protocol = load_frozen_protocol(phase2_root, verify_code=True)
    prot_state = verify_all_protected_state(phase2_root, capture_if_missing=False)
    manifest = load_checkpoint_manifest(phase2_root) if (phase2_root / "protocol" / "checkpoint_manifest.json").is_file() else None
    nyc_limits = json.loads(PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))

    rebuilt_retention = None
    retention_match: Optional[bool] = None
    if manifest is not None and (phase2_root / "retention" / "fixed_nyc_R2").is_dir():
        seeds, meta, weights = _roster_meta_from_protocol(protocol, "fixed_nyc")
        rows_by_group, sd_r, off_r, saf_sd, saf_off = {}, {}, {}, {}, {}
        sd_ck, off_ck = {}, {}
        incidents: List[Dict[str, Any]] = []
        for gkey, entry in sorted(manifest["entries"].items()):
            specs = _specs_for_production_group(
                arm_label=entry["recipe"], map_key="fixed_nyc", purpose="p2_nyc_retention", stage="p2_1b_retention",
                seeds=seeds, meta=meta, checkpoint=entry["checkpoint_path"], include_signal_delay=entry["include_signal_delay"],
            )
            g = _revalidate_sealed_group(
                specs, phase2_root / "retention" / "fixed_nyc_R2" / gkey / "attempt{}".format(attempt),
                phase2_root=phase2_root, manifest_entry=entry,
            )
            rows_by_group[gkey] = g["rows"]
            incidents.extend(g["incidents"])
            ts = int(entry["train_seed"])
            if entry["include_signal_delay"]:
                sd_r[ts], saf_sd[ts], sd_ck[ts] = g["rows"], g["safety_records"], entry["checkpoint_sha256"]
            else:
                off_r[ts], saf_off[ts], off_ck[ts] = g["rows"], g["safety_records"], entry["checkpoint_sha256"]
        p2s.validate_phase2_matrix(rows_by_group, meta, expected_groups=sorted(manifest["entries"]))
        demand_eq = verify_cross_group_demand_strict(rows_by_group)
        rebuilt_retention = p2s.evaluate_nyc_retention(
            sd_r, off_r, saf_sd, saf_off, nyc_limits, weights, PROD_TRAIN_SEEDS, meta,
            expected_sd_ckpts=sd_ck, expected_off_ckpts=off_ck,
        )
        rebuilt_retention["cross_group_demand"] = demand_eq
        rebuilt_retention["incidents"] = incidents
        prev_ret = phase2_root / "reports" / "nyc_retention.json"
        if prev_ret.is_file():
            old = json.loads(prev_ret.read_text(encoding="utf-8"))
            retention_match = (
                old.get("classification") == rebuilt_retention["classification"]
                and abs(float(old["cost"]["estimate"]) - float(rebuilt_retention["cost"]["estimate"])) < 1e-12
            )
        else:
            retention_match = False

    rebuilt_transfer = None
    transfer_match: Optional[bool] = None
    conditional_completeness_ok: Optional[bool] = None
    if manifest is not None and (phase2_root / "transfer").is_dir() and rebuilt_retention and rebuilt_retention["proceed_to_transfer"]:
        prod_audit_path = phase2_root / "reports" / "mechanism_audit_prod.json"
        if not prod_audit_path.is_file():
            raise Phase2Error("P2-4: missing production Audit C report {}".format(prod_audit_path))
        prod_audit = json.loads(prod_audit_path.read_text(encoding="utf-8"))
        _verify_prod_audit_c(prod_audit, manifest)

        map_specs = (("map_a_v1", "p2_map_a_transfer", "map_a_R0"), ("map_b_v1", "p2_map_b_transfer", "map_b_R0"))
        stage1_data, per_map_data, w_map, m_map = {}, {}, {}, {}
        h1_c, h1_t1, h1_t2 = {}, {}, {}
        inc_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        all_stage1_present = True
        for mk, purpose, folder in map_specs:
            if not (phase2_root / "transfer" / folder).is_dir():
                all_stage1_present = False
                break
            seeds, meta, weights = _roster_meta_from_protocol(protocol, mk)
            w_map[mk], m_map[mk] = weights, meta
            rbg, sd_r, off_r, saf_sd, saf_off, s1_rows = {}, {}, {}, {}, {}, {}
            sd_ck, off_ck = {}, {}
            for gkey, entry in sorted(manifest["entries"].items()):
                specs = _specs_for_production_group(
                    arm_label=entry["recipe"], map_key=mk, purpose=purpose, stage="p2_2_transfer",
                    seeds=seeds, meta=meta, checkpoint=entry["checkpoint_path"], include_signal_delay=entry["include_signal_delay"],
                )
                g = _revalidate_sealed_group(
                    specs, phase2_root / "transfer" / folder / gkey / "attempt{}".format(attempt),
                    phase2_root=phase2_root, manifest_entry=entry,
                )
                rbg[gkey] = g["rows"]
                inc_map[mk].extend(g["incidents"])
                ts = int(entry["train_seed"])
                if entry["include_signal_delay"]:
                    sd_r[ts], saf_sd[ts], sd_ck[ts] = g["rows"], g["safety_records"], entry["checkpoint_sha256"]
                else:
                    off_r[ts], saf_off[ts], off_ck[ts] = g["rows"], g["safety_records"], entry["checkpoint_sha256"]
            for arm in p2s.STAGE1_HEURISTICS:
                adir = phase2_root / "transfer" / folder / arm.replace("*", "star") / "attempt{}".format(attempt)
                if not adir.is_dir():
                    raise Phase2Error("Missing Stage 1 heuristic dir {}".format(adir))
                specs = _specs_for_production_group(
                    arm_label=arm, map_key=mk, purpose=purpose, stage="p2_2_transfer", seeds=seeds, meta=meta,
                )
                g = _revalidate_sealed_group(specs, adir, phase2_root=phase2_root)
                rbg[arm] = g["rows"]
                s1_rows[arm] = g["rows"]
                inc_map[mk].extend(g["incidents"])
            p2s.validate_phase2_matrix(rbg, meta, expected_groups=sorted(rbg))
            verify_cross_group_demand_strict(rbg)
            stage1_data[mk] = {
                "sd_rows_by_seed": sd_r, "off_rows_by_seed": off_r, "heuristic_rows": dict(s1_rows),
                "safety_sd_by_seed": saf_sd, "safety_off_by_seed": saf_off, "controlled": 225,
                "rbg": rbg, "purpose": purpose, "folder": folder, "seeds": seeds,
            }
            h1_c[mk] = p2s.build_seed_paired_differences(
                sd_r, off_r, "mean_cost", expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
                expected_sd_ckpts=sd_ck, expected_off_ckpts=off_ck)
            h1_t1[mk] = p2s.build_seed_paired_differences(
                sd_r, off_r, "mean_cost_ts1", expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
                expected_sd_ckpts=sd_ck, expected_off_ckpts=off_ck)
            h1_t2[mk] = p2s.build_seed_paired_differences(
                sd_r, off_r, "mean_cost_ts2", expected_train_seeds=PROD_TRAIN_SEEDS, expected_scenarios_meta=meta,
                expected_sd_ckpts=sd_ck, expected_off_ckpts=off_ck)

        if all_stage1_present:
            # Independently reconstruct the Joint Holm Screen and enforce exact conditional heuristic completeness.
            pre_h2 = p2s.evaluate_transfer_h2(stage1_data, nyc_limits, w_map, PROD_TRAIN_SEEDS, m_map)
            rebuilt_screen = p2s.screen_transfer_maps({mk: pre_h2["maps"][mk]["stage1_screen_input"] for mk in sorted(stage1_data)})
            conditional_completeness_ok = True
            for mk, sd in sorted(stage1_data.items()):
                h_rows = dict(sd["heuristic_rows"])
                rbg = dict(sd["rbg"])
                opened = rebuilt_screen["open_conditional"][mk]
                for arm in p2s.CONDITIONAL_HEURISTICS:
                    adir = phase2_root / "transfer" / sd["folder"] / arm.replace("*", "star") / "attempt{}".format(attempt)
                    if opened:
                        if not adir.is_dir():
                            conditional_completeness_ok = False
                            raise Phase2Error("P2-4: map {} opened by Holm screen but missing conditional arm {}".format(mk, arm))
                        specs = _specs_for_production_group(
                            arm_label=arm, map_key=mk, purpose=sd["purpose"], stage="p2_2_transfer",
                            seeds=sd["seeds"], meta=m_map[mk],
                        )
                        g = _revalidate_sealed_group(specs, adir, phase2_root=phase2_root)
                        rbg[arm] = g["rows"]
                        h_rows[arm] = g["rows"]
                        inc_map[mk].extend(g["incidents"])
                    elif adir.is_dir():
                        conditional_completeness_ok = False
                        raise Phase2Error("P2-4: map {} was NOT opened by Holm screen but conditional arm {} exists".format(mk, arm))
                p2s.validate_phase2_matrix(rbg, m_map[mk], expected_groups=sorted(rbg))
                verify_cross_group_demand_strict(rbg)
                per_map_data[mk] = {
                    "sd_rows_by_seed": sd["sd_rows_by_seed"], "off_rows_by_seed": sd["off_rows_by_seed"],
                    "heuristic_rows": h_rows, "safety_sd_by_seed": sd["safety_sd_by_seed"],
                    "safety_off_by_seed": sd["safety_off_by_seed"], "controlled": 225,
                }
            h1 = p2s.evaluate_two_sided_h1(h1_c, w_map, ts1_records_by_map=h1_t1, ts2_records_by_map=h1_t2)
            h2 = p2s.evaluate_transfer_h2(per_map_data, nyc_limits, w_map, PROD_TRAIN_SEEDS, m_map)
            rebuilt_transfer = {"screen": rebuilt_screen, "h1": h1, "h2": h2, "incidents": dict(inc_map)}
            prev_tr = phase2_root / "reports" / "transfer.json"
            if prev_tr.is_file():
                old = json.loads(prev_tr.read_text(encoding="utf-8"))
                transfer_match = bool(
                    old.get("screen", {}).get("open_conditional") == rebuilt_screen["open_conditional"]
                    and all(
                        old["h1"]["maps"][mk]["classification"] == h1["maps"][mk]["classification"]
                        and old["h2"]["maps"][mk]["cost_outcome"] == h2["maps"][mk]["cost_outcome"]
                        and old["h2"]["maps"][mk]["transfers"] == h2["maps"][mk]["transfers"]
                        for mk in sorted(w_map)
                    )
                )
            else:
                transfer_match = False

    # Explicit stage-aware completeness (never certify ok=True with missing production results!).
    terminal_complete = False
    stage_reached = "P2-0"
    if manifest is not None:
        stage_reached = "P2-1A"
        if not manifest["val_select_gate"]["ok"]:
            terminal_complete = True  # Valid early halt at VAL-select gate.
        elif rebuilt_retention is not None:
            stage_reached = "P2-1B"
            if not rebuilt_retention["proceed_to_transfer"]:
                terminal_complete = bool(retention_match is True)  # Valid early halt at NYC retention.
            elif rebuilt_transfer is not None:
                stage_reached = "P2-2"
                terminal_complete = bool(
                    retention_match is True and transfer_match is True and conditional_completeness_ok is True
                )

    if not terminal_complete and not allow_partial:
        raise Phase2Error(
            "P2-4 verification refused incomplete campaign (stage_reached={}, terminal_complete=False). "
            "Pass --allow-partial for an interim pre-production check.".format(stage_reached)
        )

    verification = {
        "schema_version": 1,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol["protocol_sha256"],
        "manifest_sha256": manifest["manifest_sha256"] if manifest else None,
        "stage_reached": stage_reached,
        "terminal_complete": terminal_complete,
        "complete_for_claims": bool(terminal_complete and prot_state["ok"]),
        "protected_state": prot_state,
        "retention_rebuilt_matches_saved": retention_match,
        "transfer_rebuilt_matches_saved": transfer_match,
        "conditional_completeness_ok": conditional_completeness_ok,
        "ok": bool(prot_state["ok"] and terminal_complete),
    }
    phase2_report = {
        "schema_version": 1,
        "protocol_sha256": protocol["protocol_sha256"],
        "checkpoint_manifest_sha256": manifest["manifest_sha256"] if manifest else None,
        "val_select_gate": manifest["val_select_gate"] if manifest else None,
        "nyc_retention": rebuilt_retention,
        "transfer": rebuilt_transfer,
        "verification": verification,
    }
    lines = [
        "# Phase 2 Plan v3 — Final Verified Report",
        "",
        "- **Protocol SHA-256:** `{}`".format(protocol["protocol_sha256"]),
        "- **Checkpoint Manifest SHA-256:** `{}`".format(manifest["manifest_sha256"] if manifest else "not_sealed"),
        "- **Protected State:** `ok={}` (`{}/{}` archives, `0` inventory violations)".format(
            prot_state["ok"], prot_state["archive_verified"], prot_state["archive_total"]),
    ]
    if rebuilt_retention:
        lines.append("- **NYC Retention (P2-1B):** `{}` (`Δ = {:.2f} s`, `p = {:.4f}`, proceed=`{}`)".format(
            rebuilt_retention["classification"], rebuilt_retention["cost"]["estimate"],
            rebuilt_retention["cost"]["p_value"], rebuilt_retention["proceed_to_transfer"]))
    if rebuilt_transfer:
        for mk in sorted(rebuilt_transfer["h1"]["maps"]):
            h1m = rebuilt_transfer["h1"]["maps"][mk]
            h2m = rebuilt_transfer["h2"]["maps"][mk]
            lines.append("- **{}:** H1=`{}` (`Δ_sd-off = {:.2f} s`, `p2 = {:.4f}`), H2=`{}` / safety=`{}` / transfers=`{}`".format(
                mk, h1m["classification"], h1m["estimate"], h1m["p_two_sided"],
                h2m["cost_outcome"], h2m["safety_outcome"], h2m["transfers"]))

    rep_dir = phase2_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(rep_dir / "verification.json", json.dumps(verification, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    mp.write_atomic(rep_dir / "phase2.json", json.dumps(phase2_report, indent=1, sort_keys=True).encode("utf-8"), phase2_root)
    mp.write_atomic(rep_dir / "phase2.md", ("\n".join(lines) + "\n").encode("utf-8"), phase2_root)
    append_stage_decision({"stage": "P2-4", "ok": verification["ok"]}, phase2_root)
    return phase2_report


# --------------------------------------------------------------------------
# CLI Entry Point
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2 Plan v3 orchestrator (Option 1 — Signal-Delay Probe).")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", nargs=3, metavar=("SPEC", "RUN_DIR", "ROOT"), help=argparse.SUPPRESS)
    mode.add_argument("--verify-protected", action="store_true", help="Verify Phase 1 freeze, archives, and inventories.")
    mode.add_argument("--p2-0-smoke", action="store_true", help="Run P2-0 smoke training, stochastic parity, and 93-run matrix.")
    mode.add_argument("--p2-0-mechanism-audit", action="store_true", help="Run offline mechanism (Audits A-D) and sd feature-shift audit.")
    mode.add_argument("--p2-0-preflight", action="store_true", help="Run lean vectorized Monte Carlo preflight.")
    mode.add_argument("--p2-0-freeze", action="store_true", help="Verify all P2-0 gates and freeze protocol JSON.")
    mode.add_argument("--p2-1a-train-pair", type=int, metavar="SEED", help="Train one paired CPU seed (110001..110005).")
    mode.add_argument("--p2-1a-seal-manifest", action="store_true", help="Verify all 10 production fits and seal checkpoint_manifest.json.")
    mode.add_argument("--p2-1b-retention", action="store_true", help="Run paired Fixed NYC R2 retention evaluation.")
    mode.add_argument("--p2-2-transfer", action="store_true", help="Run staged zero-shot transfer on Map A and Map B.")
    mode.add_argument("--p2-4-report", action="store_true", help="Independently rebuild all results and write P2-4 reports.")
    p.add_argument("--phase2-root", default=str(DEFAULT_PHASE2_ROOT))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--retry-reason", choices=list(ALLOWED_RETRY_REASONS), default=None)
    p.add_argument("--checkpoints-manifest", default=None, help="Optional checkpoint_manifest.json for production Audit C rescoring.")
    p.add_argument("--trials", type=int, default=p2s.PREFLIGHT_TRIALS)
    p.add_argument("--draws", type=int, default=p2s.PREFLIGHT_DRAWS)
    p.add_argument("--capture-inventory", action="store_true")
    p.add_argument("--allow-partial", action="store_true", help="Allow interim P2-4 report before terminal stage completes (complete_for_claims stays False).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        spec = mr.MultimapRunSpec.from_dict(json.loads(args.worker[0]))
        execute_phase2_run(spec, Path(args.worker[1]), require_phase2_root(Path(args.worker[2])))
        return 0
    root = require_phase2_root(Path(args.phase2_root).resolve())
    if args.verify_protected:
        rep = verify_all_protected_state(root, capture_if_missing=args.capture_inventory)
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0
    with campaign_lock(root):
        if args.p2_0_smoke:
            rep = run_p2_0_smoke(root, workers=args.workers, attempt=args.attempt)
            print(json.dumps(rep, indent=1, sort_keys=True))
        elif args.p2_0_mechanism_audit:
            cpath = Path(args.checkpoints_manifest) if args.checkpoints_manifest else None
            rep = run_p2_0_mechanism_audit(root, attempt=args.attempt, checkpoints_manifest_path=cpath)
            print(json.dumps(rep, indent=1, sort_keys=True))
        elif args.p2_0_preflight:
            rep = run_p2_0_preflight(root, trials=args.trials, draws=args.draws)
            print(json.dumps(rep, indent=1, sort_keys=True))
        elif args.p2_0_freeze:
            rep = freeze_phase2_protocol(root)
            print(json.dumps({"frozen": True, "protocol_sha256": rep["protocol_sha256"]}, indent=1))
        elif args.p2_1a_train_pair is not None:
            rep = run_p2_1a_train_pair(
                args.p2_1a_train_pair, phase2_root=root, attempt=args.attempt,
                workers=args.workers, retry_reason=args.retry_reason,
            )
            print(json.dumps({k: {"wall": v["wall_seconds"], "rss": v["peak_rss_gib"],
                                  "val_select": v["verified"]["best_val_select_mean_cost"]} for k, v in rep.items()}, indent=1))
        elif args.p2_1a_seal_manifest:
            rep = seal_checkpoint_manifest_from_disk(root)
            print(json.dumps({"manifest_sha256": rep["manifest_sha256"], "val_select_gate": rep["val_select_gate"]}, indent=1))
        elif args.p2_1b_retention:
            rep = run_p2_1b_retention(phase2_root=root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
            print(json.dumps({"classification": rep["classification"], "proceed": rep["proceed_to_transfer"]}, indent=1))
        elif args.p2_2_transfer:
            rep = run_p2_2_transfer(phase2_root=root, workers=args.workers, attempt=args.attempt, retry_reason=args.retry_reason)
            print(json.dumps({"open_conditional": rep["screen"]["open_conditional"]}, indent=1))
        elif args.p2_4_report:
            rep = run_p2_4_report(root, attempt=args.attempt, allow_partial=args.allow_partial)
            print(json.dumps(rep["verification"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
