"""Campaign orchestrator for Phase 1 Multi-Map Zero-Shot Transfer (Plan v3, Stage MM-4).

Executes pilot probes, blind L1/L2 calibration, and frozen Main Q1/Q2 zero-shot campaigns strictly
through ``tools/multimap_runner.py`` (unified collision-checked SUMO 1.27.0 physics, isolated
campaign groups, two-chain demand reconciliation, cross-group demand verification, verified lossless
``events.jsonl.gz`` archival, and hard >= 100 GiB disk headroom guards).

Refuses ANY production campaign unless Stage-2 ``configurations/multimap/map_manifest.json``
verifies cleanly, and refuses ANY learned arm (L* / P2_F1F2 / T3_MIX_V1) at the common execution
boundary unless ``configurations/multimap/protocol_frozen.json`` passes full verification AND
explicitly authorizes every learned run's (map_key, load_cell, scenario_seed, checkpoint).
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.demand_manifest import DemandManifest  # noqa: E402
from core.provenance import run_artifact_paths, sha256_file  # noqa: E402
from tools import build_multimap_nets as bmn  # noqa: E402
from tools import multimap_protocol as proto  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools import multimap_runner as mr  # noqa: E402
from tools import multimap_stats as ms  # noqa: E402
from tools import qualify_multimap as qm  # noqa: E402

# --------------------------------------------------------------------------
# Constants & Disk Headroom Policy (Plan v3 Sections 7.2, 11.2)
# --------------------------------------------------------------------------
MIN_FREE_DISK_BYTES = 100 * (1024 ** 3)  # Hard 100 GiB headroom floor inside repository.
DEFAULT_P95_RAW_RUN_BYTES = 15 * (1024 ** 2)  # Conservative 15 MB/run before pilot measurement.
GROUP_MANIFEST_NAME = "group_manifest.json"
PILOT_REPORT_REL = "mm5_pilot_probe/pilot_report.json"

MAP_SPECS: Dict[str, Dict[str, Any]] = {
    "A": {
        "map_key": "map_a_v1",
        "name": "arterial_grid",
        "stem": "map_a_arterial_grid",
        "net": "configurations/multimap/map_a_arterial_grid.net.xml",
    },
    "B": {
        "map_key": "map_b_v1",
        "name": "river_bridges",
        "stem": "map_b_river_bridges",
        "net": "configurations/multimap/map_b_river_bridges.net.xml",
    },
}

ARM_GROUP_MAP: Dict[str, str] = {
    "FR-len": "fr-ctrl",
    "FR-time": "fr-ctrl",
    "A0t": "base",
    "A3": "base",
    "A4-G2": "base",
    "A3-sd": "base-sd",
    "A4-G2-sd": "base-sd",
    "A4*-F1F2": "a4-f1f2",
    "A4*-F1F2-sd": "a4-f1f2-sd",
    "A4*-F1F2F3": "a4-f1f2f3",
    "A4*-F1F2F3-sd": "a4-f1f2f3-sd",
}


class MultimapEvalError(RuntimeError):
    """Campaign execution, disk-guard, manifest, or freeze enforcement error."""


def _is_inside_repo(path: Path) -> bool:
    real_repo = os.path.realpath(REPO)
    real_p = os.path.realpath(path)
    return os.path.commonpath([real_repo, real_p]) == real_repo


# --------------------------------------------------------------------------
# 1. Disk Headroom Guard & Storage Forecast (Plan v3 §11.2, B12)
# --------------------------------------------------------------------------
MIN_PLAUSIBLE_RAW_RUN_BYTES = 1024 * 1024  # 1 MiB minimum plausible uncompressed SUMO run inside REPO (B12)
FIXED_NYC_NET_REL = "configurations/maps/simple_nyc_fixed.net.xml"


def check_disk_headroom(
    output_root: Path,
    pending_runs: int,
    *,
    p95_raw_run_bytes: int = DEFAULT_P95_RAW_RUN_BYTES,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
) -> Dict[str, Any]:
    """Hard launch guard: free_disk_bytes - projected_group_P95_raw_bytes >= min_free_bytes (100 GiB)."""
    if not proto.is_integer(pending_runs) or pending_runs < 0:
        raise MultimapEvalError("pending_runs must be a non-negative integer, got {!r}".format(pending_runs))
    if not proto.is_integer(p95_raw_run_bytes) or p95_raw_run_bytes <= 0:
        raise MultimapEvalError("p95_raw_run_bytes must be a positive integer, got {!r}".format(p95_raw_run_bytes))
    probe_path = Path(output_root)
    probe_path.mkdir(parents=True, exist_ok=True)
    # B12: Production roots inside the repository NEVER permit lowering the 100 GiB floor or zeroing run-size!
    if _is_inside_repo(probe_path):
        if int(min_free_bytes) < MIN_FREE_DISK_BYTES:
            raise MultimapEvalError(
                "Refusing to lower disk headroom floor below 100 GiB inside repository (got {:.2f} GiB)".format(
                    int(min_free_bytes) / (1024.0 ** 3)))
        measured_floor = max(MIN_PLAUSIBLE_RAW_RUN_BYTES, load_pilot_p95_raw_bytes(probe_path) if (
            probe_path / PILOT_REPORT_REL).is_file() else MIN_PLAUSIBLE_RAW_RUN_BYTES)
        if int(p95_raw_run_bytes) < measured_floor:
            raise MultimapEvalError(
                "Refusing implausibly small p95_raw_run_bytes={} inside repository (minimum {} bytes)".format(
                    p95_raw_run_bytes, measured_floor))

    free_bytes = int(shutil.disk_usage(probe_path).free)
    projected_raw = int(pending_runs) * int(p95_raw_run_bytes)
    post_group_free = free_bytes - projected_raw
    info = {
        "free_bytes": free_bytes,
        "free_gb": round(free_bytes / (1024.0 ** 3), 2),
        "pending_runs": int(pending_runs),
        "p95_raw_run_bytes": int(p95_raw_run_bytes),
        "projected_raw_bytes": projected_raw,
        "projected_post_group_free_gb": round(post_group_free / (1024.0 ** 3), 2),
        "min_free_gb": round(min_free_bytes / (1024.0 ** 3), 2),
        "ok": post_group_free >= int(min_free_bytes),
    }
    if not info["ok"]:
        raise MultimapEvalError(
            "Disk headroom guard blocked launch: free={:.2f} GB, projected group raw={:.2f} GB, "
            "post-group free={:.2f} GB < {:.2f} GB floor".format(
                info["free_gb"], projected_raw / (1024.0 ** 3),
                info["projected_post_group_free_gb"], info["min_free_gb"]))
    return info


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root_dir, _, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root_dir, fname)
            if not os.path.islink(fpath):
                total += os.path.getsize(fpath)
    return total


def true_raw_dir_bytes(run_dir: Path) -> int:
    """True uncompressed run size even when ``events.jsonl`` was already archived on an earlier run (B12)."""
    cur_bytes = dir_size_bytes(run_dir)
    arch_man = run_dir / mp.EVENTS_ARCHIVE_MANIFEST
    if not (run_dir / "events.jsonl").exists() and arch_man.is_file():
        meta = json.loads(arch_man.read_text(encoding="utf-8"))
        return int(cur_bytes - int(meta["gz_bytes"]) - arch_man.stat().st_size + int(meta["raw_bytes"]))
    return int(cur_bytes)


def load_pilot_p95_raw_bytes(output_root: Path = proto.MULTIMAP_ROOT) -> int:
    """Read measured pilot P95 raw run size when present; fall back conservatively to max(measured, default)."""
    p = Path(output_root) / PILOT_REPORT_REL
    if p.is_file():
        rep = json.loads(p.read_text(encoding="utf-8"))
        val = rep.get("p95_raw_run_bytes")
        if proto.is_integer(val) and val > 0:
            return int(val)
    return DEFAULT_P95_RAW_RUN_BYTES


def compute_planned_remaining_run_counts(
    *,
    q1_n_per_map: int = 400,
    q2_cells_per_map: int = 3,
    include_l1_l2: bool = True,
    include_e3: bool = True,
) -> Dict[str, int]:
    """Programmatically derive exact remaining run count and largest single group size from Plan v3 matrices (B12)."""
    if q1_n_per_map not in ms.Q1_P2_QUOTAS_BY_N:
        raise MultimapEvalError("q1_n_per_map must be in {}, got {!r}".format(ms.Q1_CANDIDATE_NS, q1_n_per_map))
    q1_q = ms.Q1_P2_QUOTAS_BY_N[q1_n_per_map]
    q1_runs_per_arm = sum(q1_q[st] * ms.P2_REPLICATES_BY_STRATUM[st] for st in ms.WEIGHTED_STRATA)
    # Per map Q1: 3 static + up to 8 replanners + 5 P2 checkpoints = 16 arm-streams; largest single group is p2 (5*q1_runs_per_arm).
    q1_total = 2 * 16 * q1_runs_per_arm
    p2_group_runs = 5 * q1_runs_per_arm

    # Per map Q2: up to 3 cells x 60 scenarios x (3 static + up to 8 replanners + 3 T3 checkpoints = 14)
    q2_total = 2 * int(q2_cells_per_map) * ms.Q2_P3_SCENARIOS * 14
    t3_group_runs = 3 * ms.Q2_P3_SCENARIOS

    # L1 + L2 (incl. 1 retry per map):
    l1_p2 = 2 * len(ms.P2_RUNG_ORDER) * sum(ms.L1_P2_QUOTAS.values()) * len(ms.L1_ARMS)
    l1_p3 = 2 * len(ms.P3_ALL_ORDER) * ms.L1_P3_SCENARIOS * len(ms.L1_ARMS)
    l2_p2_runs_per_arm = sum(ms.L2_P2_QUOTAS[st] * ms.P2_REPLICATES_BY_STRATUM[st] for st in ms.WEIGHTED_STRATA)
    l2_p2 = 2 * 2 * l2_p2_runs_per_arm * len(ms.L2_ARMS)  # primary + up to 1 retry
    l2_p3 = 2 * 4 * ms.L2_P3_SCENARIOS * len(ms.L2_ARMS)  # up to 3 shortlisted cells + 1 retry rung (B12)
    l1_l2_total = (l1_p2 + l1_p3 + l2_p2 + l2_p3) if include_l1_l2 else 0

    # E3 worst case: 2 cells x 30 scenarios x 5 checkpoints x (6 variants + 3 noise reps = 9)
    e3_total = (2 * 30 * 5 * 9) if include_e3 else 0
    total = q1_total + q2_total + l1_l2_total + e3_total
    return {
        "q1_runs_per_arm": int(q1_runs_per_arm),
        "q1_total": int(q1_total),
        "q2_total": int(q2_total),
        "l1_l2_total": int(l1_l2_total),
        "e3_total": int(e3_total),
        "total_remaining_runs": int(total),
        "max_single_group_runs": int(max(p2_group_runs, t3_group_runs)),
    }


def build_storage_forecast(
    output_root: Path,
    *,
    pilot_p95_raw_run_bytes: int,
    pilot_p95_compressed_run_bytes: int,
    max_single_group_runs: int,
    total_remaining_runs: int,
) -> Dict[str, Any]:
    """Plan v3 Section 11.2 MM-5 exit gate: prove >= 100 GiB headroom throughout MM-6/MM-7."""
    free_bytes = int(shutil.disk_usage(output_root).free)
    compressed_total = int(total_remaining_runs) * int(pilot_p95_compressed_run_bytes)
    working_peak_delta = int(max_single_group_runs) * max(
        0, int(pilot_p95_raw_run_bytes) - int(pilot_p95_compressed_run_bytes))
    peak_needed = compressed_total + working_peak_delta
    min_free = free_bytes - peak_needed
    return {
        "current_free_bytes": int(free_bytes),
        "current_free_gb": round(free_bytes / (1024.0 ** 3), 2),
        "pilot_p95_raw_run_bytes": int(pilot_p95_raw_run_bytes),
        "pilot_p95_raw_run_mb": round(pilot_p95_raw_run_bytes / (1024.0 ** 2), 3),
        "pilot_p95_compressed_run_bytes": int(pilot_p95_compressed_run_bytes),
        "pilot_p95_compressed_run_mb": round(pilot_p95_compressed_run_bytes / (1024.0 ** 2), 3),
        "total_remaining_runs": int(total_remaining_runs),
        "max_single_group_runs": int(max_single_group_runs),
        "projected_compressed_bytes": int(compressed_total),
        "projected_compressed_gb": round(compressed_total / (1024.0 ** 3), 2),
        "projected_working_delta_bytes": int(working_peak_delta),
        "projected_working_delta_gb": round(working_peak_delta / (1024.0 ** 3), 2),
        "projected_peak_consumption_bytes": int(peak_needed),
        "projected_peak_consumption_gb": round(peak_needed / (1024.0 ** 3), 2),
        "projected_min_free_bytes": int(min_free),
        "projected_min_free_gb": round(min_free / (1024.0 ** 3), 2),
        "passes_100gb_gate": bool(min_free >= MIN_FREE_DISK_BYTES),
    }


# --------------------------------------------------------------------------
# 2. Isolated Campaign Group Specification Builders (Plan v3 §§6.2, 7.2)
# --------------------------------------------------------------------------
def group_name_for_spec(spec: mr.MultimapRunSpec, learned_family: Optional[str] = None) -> str:
    """Isolated group subdirectory name per Plan v3 Section 7.2."""
    if spec.arm == "L*":
        if learned_family in ("p2", "t3"):
            return learned_family
        if spec.variant_id and spec.variant_id != "primary":
            return "diag-{}".format(spec.variant_id)
        ckpt = str(spec.checkpoint or "")
        return "t3" if "T3_MIX" in ckpt else "p2"
    label = ms.arm_label_of(spec.arm, spec.finalist, spec.include_signal_delay)
    if label not in ARM_GROUP_MAP:
        raise MultimapEvalError("No canonical group mapping for arm label {!r}".format(label))
    return ARM_GROUP_MAP[label]


def spec_from_arm_label(
    arm_label: str,
    *,
    scenario_seed: int,
    net: str,
    load_cfg: Mapping[str, Any],
    sumo_replicate: int,
    purpose: str,
    map_key: str,
    stage: str,
    load_cell: str,
    checkpoint: Optional[str] = None,
    variant_id: str = "primary",
) -> mr.MultimapRunSpec:
    """Construct a MultimapRunSpec from a canonical arm label (e.g. A4*-F1F2-sd, A3, L*)."""
    sd = ms.is_sd_label(arm_label)
    base = ms.base_arm_of_label(arm_label)
    finalist = "F1F2"
    arm = base
    if base.startswith("A4*-"):
        arm = "A4*"
        finalist = base[len("A4*-"):]
    return mr.MultimapRunSpec(
        arm=arm,
        scenario_seed=int(scenario_seed),
        net=net,
        pattern=int(load_cfg["pattern"]),
        controlled=int(load_cfg["controlled"]),
        background=int(load_cfg["background"]),
        spawn_interval=float(load_cfg["spawn_interval"]),
        horizon=int(load_cfg.get("horizon", 4000)),
        sumo_replicate=int(sumo_replicate),
        finalist=finalist,
        checkpoint=checkpoint,
        include_signal_delay=bool(sd),
        time_to_teleport=300,
        purpose=purpose,
        map_key=map_key,
        stage=stage,
        load_cell=load_cell,
        variant_id=variant_id,
    )


def select_l1_seeds(map_letter: str, pattern: int, net_abs: Optional[str] = None) -> Tuple[int, ...]:
    info = MAP_SPECS[map_letter]
    mkey = info["map_key"]
    if pattern == 2:
        pool = list(proto.allowed_seeds("l1_p2", mkey))
        net_p = net_abs or mr.repo_path(info["net"])
        seeds = proto.select_stratified_p2_seeds(net_p, pool, ms.L1_P2_QUOTAS)
        return proto.guard_seeds(seeds, "l1_p2", mkey)
    if pattern == 3:
        pool = list(proto.allowed_seeds("l1_p3", mkey))
        return proto.guard_seeds(pool[:ms.L1_P3_SCENARIOS], "l1_p3", mkey)
    raise MultimapEvalError("Unsupported pattern {!r}".format(pattern))


def select_l2_seeds(
    map_letter: str,
    pattern: int,
    *,
    retry: bool = False,
    net_abs: Optional[str] = None,
) -> Tuple[int, ...]:
    info = MAP_SPECS[map_letter]
    mkey = info["map_key"]
    purpose = "l2_retry" if retry else ("l2_p2" if pattern == 2 else "l2_p3")
    pool = list(proto.allowed_seeds(purpose, mkey))
    if pattern == 2:
        net_p = net_abs or mr.repo_path(info["net"])
        seeds = proto.select_stratified_p2_seeds(net_p, pool, ms.L2_P2_QUOTAS)
        return proto.guard_seeds(seeds, purpose, mkey)
    if pattern == 3:
        return proto.guard_seeds(pool[:ms.L2_P3_SCENARIOS], purpose, mkey)
    raise MultimapEvalError("Unsupported pattern {!r}".format(pattern))


def select_main_q1_seeds(map_letter: str, n_scenarios: int, net_abs: Optional[str] = None) -> Tuple[int, ...]:
    if n_scenarios not in ms.Q1_P2_QUOTAS_BY_N:
        raise MultimapEvalError("Q1 N must be one of {}, got {!r}".format(ms.Q1_CANDIDATE_NS, n_scenarios))
    info = MAP_SPECS[map_letter]
    mkey = info["map_key"]
    pool = list(proto.allowed_seeds("main_p2", mkey))
    net_p = net_abs or mr.repo_path(info["net"])
    seeds = proto.select_stratified_p2_seeds(net_p, pool, ms.Q1_P2_QUOTAS_BY_N[n_scenarios])
    return proto.guard_seeds(seeds, "main_p2", mkey)


def select_main_q2_seeds(map_letter: str, cell_slot: int) -> Tuple[int, ...]:
    if cell_slot not in (0, 1, 2):
        raise MultimapEvalError("Q2 cell_slot must be 0, 1, or 2, got {!r}".format(cell_slot))
    mkey = MAP_SPECS[map_letter]["map_key"]
    pool = list(proto.allowed_seeds("main_p3", mkey))
    start = cell_slot * 200
    return proto.guard_seeds(pool[start:start + ms.Q2_P3_SCENARIOS], "main_p3", mkey)


def replicates_for_seeds(
    seeds: Sequence[int],
    pattern: int,
    net_abs: str,
    *,
    use_stratum_replicates: bool,
) -> Dict[int, int]:
    if not use_stratum_replicates or pattern == 3:
        return {int(s): 1 for s in seeds}
    classify = ms.sp.pattern2_classifier(net_abs)
    reps: Dict[int, int] = {}
    for s in seeds:
        st = classify(int(s)).stratum
        if st not in ms.P2_REPLICATES_BY_STRATUM:
            raise MultimapEvalError("Seed {} landed in forbidden stratum {!r}".format(s, st))
        reps[int(s)] = int(ms.P2_REPLICATES_BY_STRATUM[st])
    return reps


def build_group_specs(
    *,
    map_letter: str,
    load_cell: str,
    pattern: int,
    seeds: Sequence[int],
    replicates_by_seed: Mapping[int, int],
    arms: Sequence[str],
    purpose: str,
    stage: str,
    checkpoints: Sequence[str] = (),
    learned_family: Optional[str] = None,
    net_rel: Optional[str] = None,
    variant_id: str = "primary",
) -> Dict[str, List[mr.MultimapRunSpec]]:
    info = MAP_SPECS[map_letter]
    mkey = info["map_key"]
    net_use = net_rel or info["net"]
    load_cfg = ms.P2_RUNGS[load_cell] if pattern == 2 else ms.P3_CELLS[load_cell]
    proto.guard_seeds(seeds, purpose, mkey)

    grouped: Dict[str, List[mr.MultimapRunSpec]] = defaultdict(list)
    for seed in seeds:
        n_rep = int(replicates_by_seed[int(seed)])
        for rep_idx in range(n_rep):
            for arm_label in arms:
                if arm_label == "L*":
                    if not checkpoints:
                        raise MultimapEvalError("Arm L* requires explicit frozen checkpoints")
                    for ckpt in checkpoints:
                        spec = spec_from_arm_label(
                            "L*", scenario_seed=seed, net=net_use, load_cfg=load_cfg,
                            sumo_replicate=rep_idx, purpose=purpose, map_key=mkey,
                            stage=stage, load_cell=load_cell, checkpoint=ckpt, variant_id=variant_id)
                        grouped[group_name_for_spec(spec, learned_family=learned_family)].append(spec)
                else:
                    spec = spec_from_arm_label(
                        arm_label, scenario_seed=seed, net=net_use, load_cfg=load_cfg,
                        sumo_replicate=rep_idx, purpose=purpose, map_key=mkey,
                        stage=stage, load_cell=load_cell, variant_id=variant_id)
                    grouped[group_name_for_spec(spec)].append(spec)
    return dict(grouped)


# --------------------------------------------------------------------------
# 3. Common Execution Boundary Authorization, Archival & Cross-Group Demand (B1, B3, B8, B11, B12)
# --------------------------------------------------------------------------
def require_stage2_manifest(manifest_path: Path = ms.DEFAULT_MANIFEST_PATH, repo_root: Path = REPO) -> Dict[str, Any]:
    """Refuse any MM-5/MM-6 campaign unless Stage-2 map_manifest.json verifies cleanly."""
    return qm.verify_map_manifest(manifest_path, repo_root=repo_root)


def require_verified_freeze_for_learned(
    freeze_path: Path = ms.DEFAULT_PROTOCOL_FREEZE_PATH,
    *,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
    nyc_limits_path: Path = ms.DEFAULT_NYC_LIMITS_PATH,
    output_root: Path = proto.MULTIMAP_ROOT,
    recompute_l2_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Hard gate (Plan v3 §6.5, B2): learned arms may NEVER run without a verified protocol_frozen.json.

    Independent raw-ledger L2 recomputation is ALWAYS MANDATORY (independent of output_root location)
    so a re-signed freeze with fabricated L2/b_star/rung fields can NEVER authorize learned runs!
    """
    return ms.verify_protocol_freeze(
        freeze_path, map_manifest_path=manifest_path, nyc_gate_limits_path=nyc_limits_path,
        recompute_l2_fn=recompute_l2_fn,
        require_l2_recompute=True,
        output_root=Path(output_root))


def _check_demand_matches_cell(spec: mr.MultimapRunSpec) -> None:
    """Verify spec pattern & demand parameters exactly match its declared P2 rung or P3 cell (B3)."""
    lc = spec.load_cell
    if spec.pattern == 2:
        if lc not in ms.P2_RUNGS:
            raise MultimapEvalError("Pattern 2 spec load_cell {!r} not in P2_RUNGS".format(lc))
        cfg = ms.P2_RUNGS[lc]
    elif spec.pattern == 3:
        if lc not in ms.P3_CELLS:
            raise MultimapEvalError("Pattern 3 spec load_cell {!r} not in P3_CELLS".format(lc))
        cfg = ms.P3_CELLS[lc]
    else:
        raise MultimapEvalError("Unsupported pattern {!r}".format(spec.pattern))
    if (int(spec.controlled) != int(cfg["controlled"])
            or int(spec.background) != int(cfg["background"])
            or abs(float(spec.spawn_interval) - float(cfg["spawn_interval"])) > 1e-9
            or int(spec.horizon) != int(cfg["horizon"])):
        raise MultimapEvalError(
            "Spec demand (ctrl={}, bg={}, interval={}, horizon={}) != frozen cell {} ({})".format(
                spec.controlled, spec.background, spec.spawn_interval, spec.horizon, lc, cfg))


def authorize_learned_specs_against_freeze(
    specs: Sequence[mr.MultimapRunSpec],
    freeze: Mapping[str, Any],
) -> None:
    """Verify every learned spec's net SHA, checkpoint family + runtime hash, demand, seed & replicate
    against ``protocol_frozen.json`` (B3 & B14).
    """
    if not specs:
        raise MultimapEvalError("Cannot authorize empty spec list")
    p2_by_path = {c["path"]: c for c in freeze["checkpoints"]["P2_F1F2"]}
    t3_by_path = {c["path"]: c for c in freeze["checkpoints"]["T3_MIX_V1"]}
    classifiers: Dict[str, Any] = {}

    for s in specs:
        if s.arm != "L*":
            continue
        _check_demand_matches_cell(s)
        net_abs = mr.repo_path(s.net)
        actual_net_sha = sha256_file(net_abs)

        # Pattern determines the ONLY permitted frozen checkpoint family (B3).
        family_by_path = p2_by_path if s.pattern == 2 else t3_by_path
        family_name = "P2_F1F2" if s.pattern == 2 else "T3_MIX_V1"
        if s.checkpoint not in family_by_path:
            raise MultimapEvalError("Checkpoint {!r} not in pattern-matched frozen {} roster".format(
                s.checkpoint, family_name))
        ckpt_entry = family_by_path[s.checkpoint]
        live_pol = mp.describe_multimap_checkpoint(mr.repo_path(s.checkpoint), net_abs)
        if live_pol["checkpoint_sha256"] != ckpt_entry["checkpoint_sha256"]:
            raise MultimapEvalError("Checkpoint {!r} SHA mismatch vs protocol_frozen.json".format(s.checkpoint))

        mkey = s.map_key
        if mkey is None:
            # B14: Permit Fixed NYC home-map diagnostic recording (purpose='nyc_gate_ref', map_key=None, Fixed NYC net).
            if s.purpose != "nyc_gate_ref":
                raise MultimapEvalError(
                    "map_key=None is only permitted for Fixed NYC home-map recording (purpose='nyc_gate_ref')")
            fixed_nyc_abs = mr.repo_path(FIXED_NYC_NET_REL)
            if os.path.realpath(net_abs) != os.path.realpath(fixed_nyc_abs) or actual_net_sha != sha256_file(fixed_nyc_abs):
                raise MultimapEvalError("map_key=None spec must use frozen Fixed NYC net {}".format(
                    FIXED_NYC_NET_REL))
            proto.guard_seeds([s.scenario_seed], "nyc_gate_ref", None)
            if not (proto.is_integer(s.sumo_replicate) and 0 <= s.sumo_replicate <= 3):
                raise MultimapEvalError("Invalid Fixed NYC diagnostic sumo_replicate {!r}".format(s.sumo_replicate))
            continue

        if mkey not in freeze["maps"]:
            raise MultimapEvalError("Learned spec map_key {!r} not in protocol_frozen.json".format(mkey))
        mcfg = freeze["maps"][mkey]
        # Bind actual executed network SHA & runtime interface hash to frozen map!
        if actual_net_sha != mcfg["net_sha256"]:
            raise MultimapEvalError("{}: spec net {!r} SHA {} != frozen net_sha256 {}".format(
                mkey, s.net, actual_net_sha, mcfg["net_sha256"]))
        want_rt = ckpt_entry["runtime_by_map"][mkey]["expected_runtime_interface_hash"]
        if live_pol["expected_runtime_interface_hash"] != want_rt:
            raise MultimapEvalError("{}: checkpoint {!r} runtime interface hash mismatch vs freeze".format(
                mkey, s.checkpoint))

        if s.purpose == "main_p2":
            if s.pattern != 2:
                raise MultimapEvalError("{}: purpose='main_p2' requires pattern=2, got {}".format(mkey, s.pattern))
            q1 = mcfg.get("q1") or {}
            if q1.get("status") != ms.REGIME_QUALIFIED:
                raise MultimapEvalError("{}: Q1 is not QUALIFIED in protocol_frozen.json".format(mkey))
            if s.load_cell != q1.get("load_cell"):
                raise MultimapEvalError("{}: learned Q1 load_cell {!r} != frozen {!r}".format(
                    mkey, s.load_cell, q1.get("load_cell")))
            if s.scenario_seed not in set(q1.get("seeds") or ()):
                raise MultimapEvalError("{}: seed {} not in frozen Q1 seeds".format(mkey, s.scenario_seed))
            if net_abs not in classifiers:
                classifiers[net_abs] = ms.sp.pattern2_classifier(net_abs)
            st = classifiers[net_abs](int(s.scenario_seed)).stratum
            max_rep = ms.P2_REPLICATES_BY_STRATUM[st]
            if not (proto.is_integer(s.sumo_replicate) and 0 <= s.sumo_replicate < max_rep):
                raise MultimapEvalError("{}: Q1 seed {} ({}) invalid sumo_replicate {} (expected 0..{})".format(
                    mkey, s.scenario_seed, st, s.sumo_replicate, max_rep - 1))
        elif s.purpose == "main_p3":
            if s.pattern != 3:
                raise MultimapEvalError("{}: purpose='main_p3' requires pattern=3, got {}".format(mkey, s.pattern))
            q2_cells = (mcfg.get("q2") or {}).get("cells") or {}
            if s.load_cell not in q2_cells:
                raise MultimapEvalError("{}: Q2 cell {!r} not in protocol_frozen.json".format(mkey, s.load_cell))
            if s.scenario_seed not in set(q2_cells[s.load_cell].get("seeds") or ()):
                raise MultimapEvalError("{}/{}: seed {} not in frozen Q2 seeds".format(mkey, s.load_cell, s.scenario_seed))
            if not (proto.is_integer(s.sumo_replicate) and s.sumo_replicate == 0):
                raise MultimapEvalError("{}/{}: Q2 requires sumo_replicate=0, got {!r}".format(
                    mkey, s.load_cell, s.sumo_replicate))
        elif s.purpose == "diag":
            proto.guard_seeds([s.scenario_seed], "diag", mkey)
            if not (proto.is_integer(s.sumo_replicate) and 0 <= s.sumo_replicate <= 3):
                raise MultimapEvalError("{}: diagnostic sumo_replicate {!r} out of range 0..3".format(
                    mkey, s.sumo_replicate))
            if s.pattern == 2:
                q1 = mcfg.get("q1") or {}
                if q1.get("status") != ms.REGIME_QUALIFIED or s.load_cell != q1.get("load_cell"):
                    raise MultimapEvalError(
                        "{}: Pattern 2 learned diagnostic requires QUALIFIED Q1 matching load_cell {!r}".format(
                            mkey, q1.get("load_cell")))
            else:
                q2_cells = (mcfg.get("q2") or {}).get("cells") or {}
                if s.load_cell not in q2_cells:
                    raise MultimapEvalError(
                        "{}: Pattern 3 learned diagnostic requires frozen Q2 cell, got {!r}".format(mkey, s.load_cell))
        else:
            raise MultimapEvalError("Learned arm L* is forbidden for purpose {!r}".format(s.purpose))


def verify_cross_group_demand(group_summaries: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify identical non-empty (scenario_seed, sumo_replicate) coverage and demand hashes across ALL groups (B11)."""
    if not group_summaries:
        raise MultimapEvalError("Cannot verify cross-group demand on empty group_summaries")
    by_sc_rep: Dict[Tuple[int, int], set] = defaultdict(set)
    keys_by_group: Dict[str, set] = {}
    for gname, gsum in sorted(group_summaries.items()):
        rows = gsum.get("rows") or ()
        if not rows:
            raise mp.MultimapValidationError("Cross-group demand check refused empty campaign group {!r}".format(gname))
        gkeys = set()
        for row in rows:
            key = (int(row["scenario_seed"]), int(row["sumo_replicate"]))
            gkeys.add(key)
            by_sc_rep[key].add((row["manifest_sha256"], row["background_routes_sha256"]))
        keys_by_group[gname] = gkeys

    ref_gname = next(iter(sorted(keys_by_group)))
    ref_keys = keys_by_group[ref_gname]
    if not ref_keys:
        raise mp.MultimapValidationError("Cross-group demand check refused zero scenario/replicates")
    for gname, gkeys in sorted(keys_by_group.items()):
        if gkeys != ref_keys:
            raise mp.MultimapValidationError(
                "Cross-group scenario/replicate coverage mismatch between {!r} ({}) and {!r} ({})".format(
                    ref_gname, len(ref_keys), gname, len(gkeys)))
    bad = [k for k, hashes in sorted(by_sc_rep.items()) if len(hashes) != 1]
    if bad:
        raise mp.MultimapValidationError(
            "Cross-group demand hash mismatch on (scenario_seed, replicate)={}".format(bad[:5]))
    return {"groups_checked": len(group_summaries), "scenario_replicates_checked": len(ref_keys), "ok": True}


def _deterministic_row_projection(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip volatile timing/disk fields so group_digest_sha256 is strictly immutable across resumes (B12)."""
    volatile = {"wall_seconds", "raw_dir_bytes", "compressed_dir_bytes"}
    return {k: v for k, v in row.items() if k not in volatile}


def execute_campaign_group(
    specs: Sequence[mr.MultimapRunSpec],
    group_dir: Path,
    *,
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
    archive_events: bool = True,
    p95_raw_run_bytes: Optional[int] = None,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
    run_strict_duarouter: bool = True,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
    freeze_path: Path = ms.DEFAULT_PROTOCOL_FREEZE_PATH,
    nyc_limits_path: Path = ms.DEFAULT_NYC_LIMITS_PATH,
    allow_unfrozen_test_fixture: bool = False,
) -> Dict[str, Any]:
    """Execute or resume one isolated campaign group with mandatory manifest/freeze/disk/demand/archive gates."""
    if not (proto.is_integer(workers) and 1 <= workers <= proto.MAX_WORKERS):
        raise MultimapEvalError("workers must be between 1 and {}, got {!r}".format(proto.MAX_WORKERS, workers))
    if not specs:
        raise MultimapEvalError("Cannot execute empty campaign group")

    output_root = Path(output_root)
    if _is_inside_repo(output_root):
        if allow_unfrozen_test_fixture:
            raise MultimapEvalError("allow_unfrozen_test_fixture=True is forbidden for roots inside the repository")
        if not archive_events:
            raise MultimapEvalError("archive_events=False is forbidden for roots inside the repository")
        if not run_strict_duarouter:
            raise MultimapEvalError("run_strict_duarouter=False is forbidden for roots inside the repository")

    nets_in_group = {os.path.realpath(mr.repo_path(s.net)) for s in specs}
    if len(nets_in_group) != 1:
        raise MultimapEvalError("Campaign group mixes multiple networks: {}".format(sorted(nets_in_group)))

    # B3: Enforce Stage-2 manifest AND verified protocol_frozen.json (+ mandatory raw-L2 recompute inside REPO)!
    if not allow_unfrozen_test_fixture:
        require_stage2_manifest(manifest_path)
        if any(s.arm == "L*" for s in specs):
            freeze = require_verified_freeze_for_learned(
                freeze_path, manifest_path=manifest_path, nyc_limits_path=nyc_limits_path,
                output_root=output_root)
            authorize_learned_specs_against_freeze(specs, freeze)

    group_dir = mp.require_inside_multimap_root(group_dir, output_root)
    group_dir.mkdir(parents=True, exist_ok=True)

    run_ids = [s.run_key().run_id() for s in specs]
    if len(set(run_ids)) != len(run_ids):
        raise MultimapEvalError("Duplicate MultimapRunKey inside campaign group {}".format(group_dir))

    net_abs = mr.repo_path(specs[0].net)
    policies_by_ckpt: Dict[str, Dict[str, Any]] = {}
    for s in specs:
        if s.checkpoint and s.checkpoint not in policies_by_ckpt:
            policies_by_ckpt[s.checkpoint] = mp.describe_multimap_checkpoint(mr.repo_path(s.checkpoint), net_abs)
    if policies_by_ckpt:
        mp.validate_checkpoint_group(list(policies_by_ckpt.values()))

    expected_list = [s.expected() for s in specs]
    run_dirs = [group_dir / rid for rid in run_ids]
    pending: List[Tuple[mr.MultimapRunSpec, Path]] = []
    for s, rd in zip(specs, run_dirs):
        if not (rd / mp.RESULT).is_file():
            if rd.exists():
                shutil.rmtree(rd)
            pending.append((s, rd))

    eff_p95_raw = (
        int(p95_raw_run_bytes)
        if p95_raw_run_bytes is not None else load_pilot_p95_raw_bytes(output_root)
    )
    disk_check = check_disk_headroom(
        output_root, len(pending), p95_raw_run_bytes=eff_p95_raw, min_free_bytes=min_free_bytes)

    t0 = time.perf_counter()
    if pending:
        with ThreadPoolExecutor(min(workers, len(pending))) as pool:
            list(pool.map(lambda job: mr.run_in_subprocess(job[0], job[1], output_root=output_root), pending))
    wall_run_s = time.perf_counter() - t0

    # Prepare Pattern 2 classifier once if any spec is Pattern 2 (B1).
    p2_classify = ms.sp.pattern2_classifier(net_abs) if any(s.pattern == 2 for s in specs) else None

    def _finalize_one(item):
        s, want, rd = item
        pol = policies_by_ckpt.get(s.checkpoint) if s.checkpoint else None
        result = mp.validate_multimap_run(rd, want, pol)
        demand_rep = mp.reconcile_two_chain_demand(
            rd, mr.repo_path(s.net), s.controlled, s.background,
            run_strict_duarouter=run_strict_duarouter, root=output_root)
        if demand_rep.get("strict_duarouter_warnings"):
            raise mp.MultimapValidationError("{}: strict duarouter warnings: {}".format(
                rd.name, demand_rep["strict_duarouter_warnings"][:3]))
        if demand_rep.get("repeated_edge_routes", 0) != 0:
            raise mp.MultimapValidationError("{}: repeated edges in initial routes ({})".format(
                rd.name, demand_rep["repeated_edge_routes"]))

        # B1 & B8: Extract verified destination & normalized stratum from demand_manifest.json!
        manifest = DemandManifest.load(run_artifact_paths(rd)["manifest"])
        if s.pattern == 2:
            info = p2_classify(int(s.scenario_seed))
            ctrl_dests = {t.destination_edge for t in manifest.controlled}
            scen_dest = next(iter(ctrl_dests)) if len(ctrl_dests) == 1 else None
            if manifest.scenario_stratum != info.stratum or scen_dest != info.destination:
                raise mp.MultimapValidationError(
                    "{}: demand manifest ({!r}, {!r}) != classifier ({!r}, {!r})".format(
                        rd.name, manifest.scenario_stratum, scen_dest,
                        info.stratum, info.destination))
            norm_stratum = str(manifest.scenario_stratum)
            norm_dest = str(scen_dest)
        else:
            if manifest.scenario_stratum is not None:
                raise mp.MultimapValidationError(
                    "{}: Pattern 3 demand manifest has unexpected stratum {!r}".format(
                        rd.name, manifest.scenario_stratum))
            norm_stratum = ms.MULTI_STRATUM
            norm_dest = "scenario:{}".format(int(s.scenario_seed))

        raw_bytes = true_raw_dir_bytes(rd)
        archive_manifest = None
        if archive_events:
            archive_manifest = mp.archive_events_jsonl(rd, root=output_root)
            if mp.verify_events_archive(rd) != archive_manifest:
                raise mp.MultimapValidationError("{}: events archive verification mismatch".format(rd.name))
            if mp.validate_multimap_run(rd, want, pol) != result:
                raise mp.MultimapValidationError("{}: result changed after events.jsonl.gz archival".format(rd.name))
        comp_bytes = dir_size_bytes(rd)
        safety = ms.extract_safety_event_counts(rd, result)
        return {
            "run_id": result["run_id"],
            "run_dir": os.path.relpath(rd, group_dir),
            "pattern": int(s.pattern),
            "load_cell": str(s.load_cell),
            "arm": result["arm"],
            "arm_label": ms.arm_label_of(s.arm, s.finalist, s.include_signal_delay),
            "scenario_seed": int(result["scenario_seed"]),
            "sumo_replicate": int(result["sumo_replicate"]),
            "train_seed": result.get("train_seed"),
            "stratum": norm_stratum,
            "destination": norm_dest,
            "manifest_sha256": result["manifest_sha256"],
            "background_routes_sha256": result["background_routes_sha256"],
            "trajectory_hash": result["trajectory_hash"],
            "event_hash": result["event_hash"],
            "mean_cost": float(result["mean_cost"]),
            "mean_cost_ts1": float(result["mean_cost_ts1"]),
            "mean_cost_ts2": float(result["mean_cost_ts2"]),
            "stalled_veh_s": float(result["stalled_veh_s"]),
            "p90": float(result["p90"]),
            "bg_delay": float(result["bg_delay"]),
            "teleports": float(result["teleports"]),
            "unfinished": float(result["unfinished"]),
            "wall_seconds": float(result.get("wall_seconds", 0.0)),
            "raw_dir_bytes": int(raw_bytes),
            "compressed_dir_bytes": int(comp_bytes),
            "safety": safety,
            "events_archive": archive_manifest,
        }

    with ThreadPoolExecutor(min(workers, 6)) as pool:
        rows = list(pool.map(_finalize_one, zip(specs, expected_list, run_dirs)))

    by_sc_rep: Dict[Tuple[int, int], set] = defaultdict(set)
    for row in rows:
        by_sc_rep[(row["scenario_seed"], row["sumo_replicate"])].add(
            (row["manifest_sha256"], row["background_routes_sha256"]))
    bad_demand = [k for k, vals in by_sc_rep.items() if len(vals) != 1]
    if bad_demand:
        raise mp.MultimapValidationError("Demand hash mismatch across arms in {} on {}".format(group_dir, bad_demand[:3]))

    import numpy as np
    # B12: Deterministic group digest over immutable run results ONLY (identical across resumes!).
    deterministic_payload = {
        "schema_version": ms.SCHEMA_VERSION,
        "runs_count": len(rows),
        "archived_events": bool(archive_events),
        "rows": [_deterministic_row_projection(r) for r in rows],
    }
    group_digest = proto.canonical_sha256(deterministic_payload)

    summary = {
        "schema_version": ms.SCHEMA_VERSION,
        "group_dir": str(group_dir),
        "runs_count": len(rows),
        "newly_executed_count": len(pending),
        "wall_run_seconds": round(wall_run_s, 2),
        "archived_events": bool(archive_events),
        "disk_check": disk_check,
        "p95_raw_dir_bytes": int(math.ceil(float(np.percentile([r["raw_dir_bytes"] for r in rows], 95)))),
        "p95_compressed_dir_bytes": int(math.ceil(float(np.percentile([r["compressed_dir_bytes"] for r in rows], 95)))),
        "group_digest_sha256": group_digest,
        "rows": rows,
    }
    mp.write_atomic(
        group_dir / GROUP_MANIFEST_NAME,
        (ms.json_dumps_strict(summary) + "\n").encode("utf-8"),
        output_root,
    )
    return summary


# --------------------------------------------------------------------------
# 4. High-Level Campaign Entry Points (Pilot, L1, L2, Main Q1, Main Q2)
# --------------------------------------------------------------------------
def run_pilot_probe(
    *,
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Timing & raw/compressed disk probe on BOTH Pattern 2 (R2) AND heavy Pattern 3 (S1) across Map A & B (B12)."""
    require_stage2_manifest(manifest_path)
    out_dir = mp.require_inside_multimap_root(output_root / "mm5_pilot_probe", output_root)
    pilot_rows = []
    for letter in ("A", "B"):
        p2_seeds = select_l1_seeds(letter, 2)[:2]
        p3_seeds = select_l1_seeds(letter, 3)[:1]
        for cell, pat, seeds, purp in (("R2", 2, p2_seeds, "l1_p2"), ("S1", 3, p3_seeds, "l1_p3")):
            grouped = build_group_specs(
                map_letter=letter, load_cell=cell, pattern=pat, seeds=seeds,
                replicates_by_seed={s: 1 for s in seeds}, arms=("A0t", "A3", "A4*-F1F2"),
                purpose=purp, stage="mm5_pilot")
            for gname, gspecs in sorted(grouped.items()):
                res = execute_campaign_group(
                    gspecs, out_dir / "map_{}".format(letter.lower()) / cell / gname,
                    output_root=output_root, workers=workers, archive_events=True, manifest_path=manifest_path)
                pilot_rows.extend(res["rows"])

    import numpy as np
    p95_raw = int(math.ceil(float(np.percentile([r["raw_dir_bytes"] for r in pilot_rows], 95))))
    p95_comp = int(math.ceil(float(np.percentile([r["compressed_dir_bytes"] for r in pilot_rows], 95))))
    mean_wall = float(np.mean([r["wall_seconds"] for r in pilot_rows]))
    counts = compute_planned_remaining_run_counts(q1_n_per_map=400, q2_cells_per_map=3, include_l1_l2=True, include_e3=True)
    forecast = build_storage_forecast(
        output_root,
        pilot_p95_raw_run_bytes=p95_raw,
        pilot_p95_compressed_run_bytes=p95_comp,
        max_single_group_runs=counts["max_single_group_runs"],
        total_remaining_runs=counts["total_remaining_runs"],
    )
    report = {
        "schema_version": ms.SCHEMA_VERSION,
        "runs_measured": len(pilot_rows),
        "probed_cells": ["R2", "S1"],
        "mean_wall_seconds": round(mean_wall, 3),
        "p95_raw_run_bytes": p95_raw,
        "p95_compressed_run_bytes": p95_comp,
        "planned_run_counts": counts,
        "storage_forecast": forecast,
    }
    mp.write_atomic(out_dir / "pilot_report.json", (ms.json_dumps_strict(report) + "\n").encode("utf-8"), output_root)
    return report


def run_blind_l1(
    map_letter: str,
    *,
    patterns: Sequence[int] = (2, 3),
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    require_stage2_manifest(manifest_path)
    out_dir = mp.require_inside_multimap_root(output_root / "mm5_l1_map_{}".format(map_letter.lower()), output_root)
    p95_raw = load_pilot_p95_raw_bytes(output_root)
    results: Dict[str, Any] = {}
    for pattern in patterns:
        seeds = select_l1_seeds(map_letter, pattern)
        rungs = ms.P2_RUNG_ORDER if pattern == 2 else ms.P3_ALL_ORDER
        for rung in rungs:
            grouped = build_group_specs(
                map_letter=map_letter, load_cell=rung, pattern=pattern, seeds=seeds,
                replicates_by_seed={s: 1 for s in seeds}, arms=ms.L1_ARMS,
                purpose="l1_p2" if pattern == 2 else "l1_p3", stage="mm5_l1")
            rung_groups = {}
            for gname, gspecs in sorted(grouped.items()):
                rung_groups[gname] = execute_campaign_group(
                    gspecs, out_dir / "p{}".format(pattern) / rung / gname,
                    output_root=output_root, workers=workers, archive_events=True,
                    p95_raw_run_bytes=p95_raw, manifest_path=manifest_path)
            verify_cross_group_demand(rung_groups)
            results["p{}_{}".format(pattern, rung)] = rung_groups
    return results


def run_blind_l2(
    map_letter: str,
    pattern: int,
    load_cell: str,
    *,
    retry: bool = False,
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    require_stage2_manifest(manifest_path)
    seeds = select_l2_seeds(map_letter, pattern, retry=retry)
    net_abs = mr.repo_path(MAP_SPECS[map_letter]["net"])
    reps = replicates_for_seeds(seeds, pattern, net_abs, use_stratum_replicates=(pattern == 2))
    purpose = "l2_retry" if retry else ("l2_p2" if pattern == 2 else "l2_p3")
    stage = "mm5_l2_retry" if retry else "mm5_l2"
    p95_raw = load_pilot_p95_raw_bytes(output_root)
    out_dir = mp.require_inside_multimap_root(
        output_root / "{}_map_{}_p{}_{}".format(stage, map_letter.lower(), pattern, load_cell), output_root)
    grouped = build_group_specs(
        map_letter=map_letter, load_cell=load_cell, pattern=pattern, seeds=seeds,
        replicates_by_seed=reps, arms=ms.L2_ARMS, purpose=purpose, stage=stage)
    out = {}
    for gname, gspecs in sorted(grouped.items()):
        out[gname] = execute_campaign_group(
            gspecs, out_dir / gname, output_root=output_root, workers=workers, archive_events=True,
            p95_raw_run_bytes=p95_raw, manifest_path=manifest_path)
    verify_cross_group_demand(out)
    return out


def run_main_q1(
    map_letter: str,
    *,
    freeze_path: Path = ms.DEFAULT_PROTOCOL_FREEZE_PATH,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
    nyc_limits_path: Path = ms.DEFAULT_NYC_LIMITS_PATH,
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
) -> Dict[str, Any]:
    require_stage2_manifest(manifest_path)
    freeze = require_verified_freeze_for_learned(
        freeze_path, manifest_path=manifest_path, nyc_limits_path=nyc_limits_path,
        output_root=output_root)
    mkey = MAP_SPECS[map_letter]["map_key"]
    q1_cfg = freeze["maps"][mkey]["q1"]
    if q1_cfg.get("status") != ms.REGIME_QUALIFIED:
        raise MultimapEvalError("{}: Q1 status is {!r}, refusing main Q1 campaign".format(mkey, q1_cfg.get("status")))

    seeds = tuple(int(s) for s in q1_cfg["seeds"])
    load_cell = str(q1_cfg["load_cell"])
    net_abs = mr.repo_path(MAP_SPECS[map_letter]["net"])
    reps = replicates_for_seeds(seeds, 2, net_abs, use_stratum_replicates=True)
    arms = list(dict.fromkeys(["FR-len", "FR-time", "A0t", *q1_cfg["eligible_replanners"], "A4*-F1F2", "L*"]))
    checkpoints = [c["path"] for c in freeze["checkpoints"]["P2_F1F2"]]
    p95_raw = load_pilot_p95_raw_bytes(output_root)
    out_dir = mp.require_inside_multimap_root(
        output_root / "mm6_main_q1_map_{}_{}".format(map_letter.lower(), load_cell), output_root)
    grouped = build_group_specs(
        map_letter=map_letter, load_cell=load_cell, pattern=2, seeds=seeds,
        replicates_by_seed=reps, arms=arms, purpose="main_p2", stage="mm6_q1",
        checkpoints=checkpoints, learned_family="p2")
    out = {}
    for gname, gspecs in sorted(grouped.items()):
        out[gname] = execute_campaign_group(
            gspecs, out_dir / gname, output_root=output_root, workers=workers, archive_events=True,
            p95_raw_run_bytes=p95_raw, manifest_path=manifest_path, freeze_path=freeze_path,
            nyc_limits_path=nyc_limits_path)
    verify_cross_group_demand(out)
    return out


def run_main_q2(
    map_letter: str,
    *,
    freeze_path: Path = ms.DEFAULT_PROTOCOL_FREEZE_PATH,
    manifest_path: Path = ms.DEFAULT_MANIFEST_PATH,
    nyc_limits_path: Path = ms.DEFAULT_NYC_LIMITS_PATH,
    output_root: Path = proto.MULTIMAP_ROOT,
    workers: int = 4,
) -> Dict[str, Any]:
    require_stage2_manifest(manifest_path)
    freeze = require_verified_freeze_for_learned(
        freeze_path, manifest_path=manifest_path, nyc_limits_path=nyc_limits_path,
        output_root=output_root)
    mkey = MAP_SPECS[map_letter]["map_key"]
    q2_cells = (freeze["maps"][mkey].get("q2") or {}).get("cells") or {}
    if not q2_cells:
        raise MultimapEvalError("{}: no frozen Q2 cells in protocol_frozen.json".format(mkey))
    checkpoints = [c["path"] for c in freeze["checkpoints"]["T3_MIX_V1"]]
    p95_raw = load_pilot_p95_raw_bytes(output_root)
    out: Dict[str, Any] = {}
    for cell_name, ccfg in sorted(q2_cells.items()):
        seeds = tuple(int(s) for s in ccfg["seeds"])
        arms = list(dict.fromkeys(["FR-len", "FR-time", "A0t", *ccfg["eligible_replanners"], "A4*-F1F2", "L*"]))
        out_dir = mp.require_inside_multimap_root(
            output_root / "mm6_main_q2_map_{}_{}".format(map_letter.lower(), cell_name), output_root)
        grouped = build_group_specs(
            map_letter=map_letter, load_cell=cell_name, pattern=3, seeds=seeds,
            replicates_by_seed={s: 1 for s in seeds}, arms=arms, purpose="main_p3", stage="mm6_q2",
            checkpoints=checkpoints, learned_family="t3")
        cell_out = {}
        for gname, gspecs in sorted(grouped.items()):
            cell_out[gname] = execute_campaign_group(
                gspecs, out_dir / gname, output_root=output_root, workers=workers, archive_events=True,
                p95_raw_run_bytes=p95_raw, manifest_path=manifest_path, freeze_path=freeze_path,
                nyc_limits_path=nyc_limits_path)
        verify_cross_group_demand(cell_out)
        out[cell_name] = cell_out
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage MM-4/5/6 multi-map campaign orchestrator.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Run pilot timing and raw/compressed disk probe")
    mode.add_argument("--l1", action="store_true", help="Run blind L1 screening (no learned arms)")
    mode.add_argument("--l2", action="store_true", help="Run blind L2 selection (all L1 + -sd arms)")
    mode.add_argument("--main-q1", action="store_true", help="Run frozen Q1 (P2_F1F2) main campaign")
    mode.add_argument("--main-q2", action="store_true", help="Run frozen Q2 (T3_MIX_V1) descriptive campaign")
    parser.add_argument("--map", choices=("A", "B", "all"), default="all")
    parser.add_argument("--pattern", type=int, choices=(2, 3), default=2)
    parser.add_argument("--rung", help="Load cell (R0-R4 or I1-I4/S1) for --l2")
    parser.add_argument("--retry", action="store_true", help="Use L2 retry seed block (+3500..3999) for --l2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze", default=str(ms.DEFAULT_PROTOCOL_FREEZE_PATH))
    parser.add_argument("--output-root", default=str(proto.MULTIMAP_ROOT))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not (proto.is_integer(args.workers) and 1 <= args.workers <= proto.MAX_WORKERS):
        print("ERROR: --workers must be between 1 and {}".format(proto.MAX_WORKERS), file=sys.stderr)
        return 2
    output_root = Path(args.output_root)
    maps = ("A", "B") if args.map == "all" else (args.map,)

    try:
        with bmn.protected_inventory():
            if args.pilot:
                rep = run_pilot_probe(output_root=output_root, workers=args.workers)
                print("Pilot complete: {} runs, p95_raw={:.2f} MB, p95_comp={:.2f} MB, forecast_ok={}".format(
                    rep["runs_measured"], rep["p95_raw_run_bytes"] / (1024 ** 2),
                    rep["p95_compressed_run_bytes"] / (1024 ** 2), rep["storage_forecast"]["passes_100gb_gate"]))
                return 0
            if args.l1:
                for m in maps:
                    run_blind_l1(m, output_root=output_root, workers=args.workers)
                return 0
            if args.l2:
                if not args.rung:
                    print("ERROR: --l2 requires --rung", file=sys.stderr)
                    return 2
                for m in maps:
                    run_blind_l2(m, args.pattern, args.rung, retry=args.retry,
                                 output_root=output_root, workers=args.workers)
                return 0
            if args.main_q1:
                for m in maps:
                    run_main_q1(m, freeze_path=Path(args.freeze), output_root=output_root, workers=args.workers)
                return 0
            if args.main_q2:
                for m in maps:
                    run_main_q2(m, freeze_path=Path(args.freeze), output_root=output_root, workers=args.workers)
                return 0
    except (MultimapEvalError, ms.MultimapStatsError, qm.QualificationError,
            mp.MultimapContainmentError, mp.MultimapValidationError, proto.SeedGuardError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
