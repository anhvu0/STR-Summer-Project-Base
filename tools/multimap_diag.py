"""Diagnostics E1, E2, E3, and Shadow Matched-F1F2 Input-Shift Audit (Plan v3 Section 9, Stage MM-4).

All diagnostics run without editing ``core/`` or ``controller/``.
- E1: First-layer RMS weight ratios of the 16 edge-ID columns [0:16] vs remaining 119 scorer inputs.
- E2: Full 201-dim actor tensor recording + TRUE bit-exact baseline logit/action replay (max_abs_diff == 0.0)
      + perturbation across 64 hash salts, 64 balanced NYC resamplings with replacement (with collision counts),
      and 1 zero baseline.
- E3: Conditional exploratory full simulation (max 2 deficit cells in priority order) using an isolated
      observation-boundary wrapper applied AFTER standard multimap_provenance checkpoint validation, with full
      unified provenance/monitoring/demand reconciliation and statistical significance gating.
- Shadow Matched-F1F2 Observation Recorder: Read-only 201-dim observation recorder on A4*-F1F2 verified
      against BOTH bare A4*-F1F2 (identical trajectory_hash) AND an independent real MatchedMAPPOController run
      (non-vacuous elementwise equivalence <= 1e-6 on every single decision).
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from scipy import stats as scipy_stats  # noqa: E402

from core.candidate_metrics import FEATURE_NAMES_V2, JAM_FRACTION_CAP, pack_candidate_metrics  # noqa: E402
from core.provenance import sha256_file  # noqa: E402
from core.run_config import deterministic_edge_embedding  # noqa: E402
from tools import multimap_eval as me  # noqa: E402
from tools import multimap_protocol as proto  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools import multimap_runner as mr  # noqa: E402
from tools import multimap_stats as ms  # noqa: E402

EDGE_EMB_DIM = 8
EDGE_EMB_COLS = 2 * EDGE_EMB_DIM  # [0:8] current edge, [8:16] destination edge
BASE_OBS_DIM = 113
ROUTE_K = 4
ROUTE_FEAT_DIM_V2 = 22
FULL_OBS_DIM = BASE_OBS_DIM + ROUTE_K * ROUTE_FEAT_DIM_V2  # 201

E3_PRIORITY_ORDER: Tuple[Tuple[str, str], ...] = (
    ("map_a", "Q1"),
    ("map_b", "Q1"),
    ("map_a", "Q2"),
    ("map_b", "Q2"),
)
E3_MAX_CELLS = 2
E3_SCENARIOS = 30
E3_NOISE_FLOOR_EXTRA_REPS = 3
E3_REQUIRED_VARIANTS = ("zero", "nyc_resample", "salt_0", "salt_1", "salt_2", "salt_3")
E3_TRIGGER_OUTCOMES = (ms.COST_MATERIAL_DEFICIT, ms.COST_SLOWER_SIZE_UNCLEAR)

# Priority order for reporting candidate features in Input-Shift Audit (Plan v3 §9.4: eta_ff_delta_log first!).
PRIORITY_CANDIDATE_FEATURES: Tuple[str, ...] = (
    "eta_ff_delta_log",
    "length_norm",
    "eta_live_log",
    "eta_live_delta_log",
    *(f for f in FEATURE_NAMES_V2 if f not in ("eta_ff_delta_log", "length_norm", "eta_live_log", "eta_live_delta_log")),
)
MASK_AND_BINARY_CANDIDATE_FEATURES = frozenset({"is_baseline", "contains_uturn"})
MISSING_OR_QUALITY_FEATURES = frozenset({"eta_quality_problem"})
CLIP_BOUNDS_BY_FEATURE: Dict[str, Tuple[float, float]] = {
    "length_norm": (0.0, 1.0),
    "jam_fraction_mean": (0.0, JAM_FRACTION_CAP),
    "jam_fraction_max": (0.0, JAM_FRACTION_CAP),
    "jam_fraction_first": (0.0, JAM_FRACTION_CAP),
    "movement_queue_ratio": (0.0, JAM_FRACTION_CAP),
    "mean_jam_relief": (-JAM_FRACTION_CAP, JAM_FRACTION_CAP),
    "first_edge_jam_relief": (-JAM_FRACTION_CAP, JAM_FRACTION_CAP),
    "overlap_with_current": (0.0, 1.0),
    "lane_shifts_norm": (0.0, 1.0),
    "lane_shift_margin_norm": (-1.0, 1.0),
    "time_to_next_green_norm": (0.0, 1.0),
    "green_share": (0.0, 1.0),
    "reserved_load_next2": (0.0, JAM_FRACTION_CAP),
    "reserved_load_max": (0.0, JAM_FRACTION_CAP),
    "serving_lane_count_norm": (0.0, 1.0),
    "time_to_cap": (0.0, 1.0),
}
SHIFT_OOR_THRESHOLD = 0.05
SHIFT_WASSERSTEIN_THRESHOLD = 0.30
_WORKER_FLAG = "--_diag-worker"


class MultimapDiagError(RuntimeError):
    """Diagnostic execution, replay verification, or precondition error."""


def validate_e3_variant_against_freeze(
    freeze: Mapping[str, Any],
    variant_kind: str,
    variant_param: Any,
) -> None:
    """B3: Verify an E3 perturbation variant & parameter against frozen ``diagnostic_salts``."""
    salts = freeze["diagnostic_salts"]
    if variant_kind in ("zero", "unperturbed"):
        if variant_param is not None:
            raise MultimapDiagError("E3 variant {!r} expects variant_param=None".format(variant_kind))
    elif variant_kind == "salt":
        if variant_param not in set(salts["e3_hash_salts"]):
            raise MultimapDiagError("E3 salt {!r} is not in frozen diagnostic_salts.e3_hash_salts".format(
                variant_param))
    elif variant_kind == "nyc_resample":
        if not (proto.is_integer(variant_param) and int(variant_param) == int(salts["e3_resample_seed"])):
            raise MultimapDiagError("E3 nyc_resample seed {!r} != frozen e3_resample_seed {!r}".format(
                variant_param, salts["e3_resample_seed"]))
    else:
        raise MultimapDiagError("Unknown E3 variant_kind {!r}".format(variant_kind))


def _enforce_diag_authorization(
    spec: mr.MultimapRunSpec,
    output_root: Path,
    payload: Mapping[str, Any],
    *,
    e3_variant_kind: Optional[str] = None,
    e3_variant_param: Any = None,
) -> Optional[Dict[str, Any]]:
    """B3 & B14: Enforce Stage-2 manifest + verified protocol_frozen.json (+ frozen E3 salts) inside REPO."""
    allow_test = bool(payload.get("allow_unfrozen_test_fixture", False))
    if allow_test:
        if me._is_inside_repo(output_root):
            raise MultimapDiagError("allow_unfrozen_test_fixture=True is forbidden for roots inside the repository")
        return None
    manifest_p = Path(payload.get("manifest_path") or ms.DEFAULT_MANIFEST_PATH)
    freeze_p = Path(payload.get("freeze_path") or ms.DEFAULT_PROTOCOL_FREEZE_PATH)
    nyc_p = Path(payload.get("nyc_limits_path") or ms.DEFAULT_NYC_LIMITS_PATH)
    me.require_stage2_manifest(manifest_p)
    freeze = None
    if spec.arm == "L*":
        freeze = me.require_verified_freeze_for_learned(
            freeze_p, manifest_path=manifest_p, nyc_limits_path=nyc_p, output_root=output_root)
        me.authorize_learned_specs_against_freeze([spec], freeze)
        if e3_variant_kind is not None:
            validate_e3_variant_against_freeze(freeze, e3_variant_kind, e3_variant_param)
    return freeze


# --------------------------------------------------------------------------
# 1. E1: First-Layer Edge-Embedding Weight Ratio Audit (Plan v3 §9.1)
# --------------------------------------------------------------------------
def compute_e1_weight_ratios(
    checkpoints_by_family: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Recompute first-layer RMS weight ratio of edge-ID columns [0:16] vs remaining 119 scorer columns."""
    import torch
    from core.mappo import load_mappo_checkpoint

    if checkpoints_by_family is None:
        checkpoints_by_family = {
            "P2_F1F2": ms.P2_CHECKPOINTS,
            "T3_MIX_V1": ms.T3_CHECKPOINTS,
        }

    report: Dict[str, Any] = {"schema_version": ms.SCHEMA_VERSION, "families": {}}
    for family, paths in sorted(checkpoints_by_family.items()):
        rows = []
        for rel_p in paths:
            abs_p = mr.repo_path(rel_p)
            actor, _, _ = load_mappo_checkpoint(abs_p, device=torch.device("cpu"))
            scorer = getattr(actor, "candidate_scorer", None)
            if scorer is None:
                raise MultimapDiagError("Checkpoint {} has no candidate_scorer module".format(rel_p))
            w = scorer[0].weight.detach().cpu().numpy().astype(np.float64)
            if w.ndim != 2 or w.shape[1] <= EDGE_EMB_COLS:
                raise MultimapDiagError("Unexpected candidate_scorer.0.weight shape {} in {}".format(w.shape, rel_p))
            w_emb = w[:, :EDGE_EMB_COLS]
            w_other = w[:, EDGE_EMB_COLS:]
            rms_emb = float(np.sqrt(np.mean(w_emb ** 2)))
            rms_other = float(np.sqrt(np.mean(w_other ** 2)))
            ratio = (rms_emb / rms_other) if rms_other > 0 else math.nan
            rows.append({
                "checkpoint": str(rel_p),
                "checkpoint_sha256": sha256_file(abs_p),
                "weight_shape": list(w.shape),
                "edge_cols": EDGE_EMB_COLS,
                "other_cols": int(w.shape[1] - EDGE_EMB_COLS),
                "rms_edge_embedding_cols": round(rms_emb, 6),
                "rms_other_cols": round(rms_other, 6),
                "rms_ratio": round(ratio, 6),
            })
        ratios = [r["rms_ratio"] for r in rows]
        report["families"][family] = {
            "count": len(rows),
            "min_ratio": round(min(ratios), 6) if ratios else None,
            "max_ratio": round(max(ratios), 6) if ratios else None,
            "mean_ratio": round(float(np.mean(ratios)), 6) if ratios else None,
            "checkpoints": rows,
        }
    return report


# --------------------------------------------------------------------------
# 2. Embedding Perturbation Tables (Shared by E2 & E3, Plan v3 §§9.2-9.3)
# --------------------------------------------------------------------------
def build_zero_embedding_table(edge_ids: Sequence[str], dim: int = EDGE_EMB_DIM) -> Dict[str, Tuple[float, ...]]:
    zeros = tuple(0.0 for _ in range(int(dim)))
    return {str(eid): zeros for eid in sorted(set(edge_ids))}


def build_salted_embedding_table(
    edge_ids: Sequence[str],
    salt: str,
    dim: int = EDGE_EMB_DIM,
    scale: float = 0.1,
) -> Dict[str, Tuple[float, ...]]:
    return {
        str(eid): deterministic_edge_embedding("{}\x1f{}".format(salt, eid), dim=dim, scale=scale)
        for eid in sorted(set(edge_ids))
    }


def build_balanced_nyc_resampling_table(
    target_edge_ids: Sequence[str],
    nyc_edge_embeddings: Mapping[str, Sequence[float]],
    seed: int,
) -> Tuple[Dict[str, Tuple[float, ...]], Dict[str, Any]]:
    """Plan v3 Section 9.2: balanced resampling with replacement of the 132 NYC vectors onto target edges."""
    targets = sorted(set(str(e) for e in target_edge_ids))
    nyc_keys = sorted(nyc_edge_embeddings.keys())
    if not targets or not nyc_keys:
        raise MultimapDiagError("Target edges and NYC embeddings must be non-empty")

    rng = np.random.default_rng(int(seed))
    n_nyc = len(nyc_keys)
    n_tgt = len(targets)
    full_copies, remainder = divmod(n_tgt, n_nyc)
    pool_keys: List[str] = []
    for _ in range(full_copies):
        perm = [nyc_keys[i] for i in rng.permutation(n_nyc)]
        pool_keys.extend(perm)
    if remainder > 0:
        extra = [nyc_keys[i] for i in rng.permutation(n_nyc)[:remainder]]
        pool_keys.extend(extra)
    assigned_keys = [pool_keys[i] for i in rng.permutation(len(pool_keys))]

    table: Dict[str, Tuple[float, ...]] = {}
    usage: Counter = Counter()
    for tgt_e, src_k in zip(targets, assigned_keys):
        table[tgt_e] = tuple(float(v) for v in nyc_edge_embeddings[src_k])
        usage[src_k] += 1

    unique_used = len(usage)
    collision_count = n_tgt - unique_used
    max_multiplicity = max(usage.values()) if usage else 0
    meta = {
        "seed": int(seed),
        "target_edges": n_tgt,
        "nyc_source_vectors": n_nyc,
        "unique_vectors_used": unique_used,
        "vector_collision_count": int(collision_count),
        "max_vector_multiplicity": int(max_multiplicity),
        "table_sha256": proto.canonical_sha256({k: list(v) for k, v in sorted(table.items())}),
    }
    return table, meta


def substitute_edge_embeddings_in_states(
    states: np.ndarray,
    current_edges: Sequence[str],
    destination_edges: Sequence[str],
    embedding_table: Mapping[str, Sequence[float]],
    dim: int = EDGE_EMB_DIM,
) -> np.ndarray:
    """Return a copy of ``states`` (N, 201) with ONLY columns [0:2*dim] replaced by ``embedding_table``."""
    out = np.array(states, dtype=np.float32, copy=True)
    if out.ndim != 2 or out.shape[1] < 2 * dim:
        raise MultimapDiagError("Expected 2D state array with >= {} columns, got {}".format(2 * dim, out.shape))
    zeros = np.zeros(dim, dtype=np.float32)
    for i, (ce, de) in enumerate(zip(current_edges, destination_edges)):
        out[i, 0:dim] = np.asarray(embedding_table.get(ce, zeros), dtype=np.float32)
        out[i, dim:2 * dim] = np.asarray(embedding_table.get(de, zeros), dtype=np.float32)
    return out


# --------------------------------------------------------------------------
# 3. E2: Full-Tensor Recording & TRUE Bit-Exact Offline Replay (Plan v3 §9.2, B14)
# --------------------------------------------------------------------------
def _run_e2_record_worker(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one policy episode with unified SUMO options and record full 201-dim tensors read-only."""
    spec = mr.MultimapRunSpec.from_dict(payload["spec"])
    output_root = Path(payload["output_root"])
    out_npz = Path(payload["out_npz"])
    out_meta = Path(payload["out_meta"])
    proto.guard_seeds([spec.scenario_seed], spec.purpose, spec.map_key)
    mp.require_inside_multimap_root(out_npz, output_root)
    mp.require_inside_multimap_root(out_meta, output_root)
    _enforce_diag_authorization(spec, output_root, payload)

    with mr._environment(mp.multimap_worker_env(output_root)), contextlib.chdir(REPO):
        from core.provenance import (
            TrajectoryHasher, derive_stream_seed, resolve_traci_backend, run_artifact_paths, seed_all_rngs,
            sha256_file,
        )
        traci = resolve_traci_backend(spec.backend, install=True)
        import eval_suite
        from core.STR_SUMO import StrSumo, build_runtime_sumocfg
        from core.Util import ConnectionInfo
        from core.demand_manifest import build_stratum_map, load_net
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        from core.trip_ledger import TripLedger, sumo_output_args

        net_path = mr.repo_path(spec.net)
        net = load_net(net_path)
        policy_info = mr._describe_policy(spec, net_path)
        env_tmp = mp.multimap_worker_env(output_root)["TMPDIR"]

        with tempfile.TemporaryDirectory(prefix="e2_rec_", dir=env_tmp) as tmpd:
            run_dir = Path(tmpd)
            paths = run_artifact_paths(run_dir)
            generated = target_vehicles_generator(net_path).generate_vehicles(
                spec.controlled, spec.background, spec.pattern, None, net_path,
                spawn_interval=spec.spawn_interval, seed=spec.scenario_seed, run_dir=str(run_dir),
                full_initial_route=True, exclude_same_edge=True, avoid_double_sampling=True,
                return_manifest=True, stratum_map=build_stratum_map(net))
            vehicle_list, manifest = generated
            vehicles = {str(v.vehicle_id): v for v in vehicle_list}
            sumo_seed = derive_stream_seed(spec.scenario_seed, "sumo:{}".format(spec.sumo_replicate))
            policy_seed = derive_stream_seed(spec.policy_seed, "policy:{}".format(spec.scenario_seed))
            seed_all_rngs(policy_seed)

            conn = ConnectionInfo(net_path)
            arm = eval_suite.get_arm(spec.arm)
            controller = eval_suite.build_controller(
                arm, conn, net, vehicles, net_path, None, policy_seed, spec.finalist,
                mr.repo_path(spec.checkpoint), spec.include_signal_delay)
            mr._check_embeddings(controller, policy_info)

            executor = controller._executor
            orig_act = executor.act
            rec_states: List[np.ndarray] = []
            rec_masks: List[np.ndarray] = []
            rec_etas: List[np.ndarray] = []
            rec_logits: List[np.ndarray] = []
            rec_actions: List[int] = []
            rec_context: List[Dict[str, Any]] = []

            def recording_act(decision, state, etas_s):
                idx = orig_act(decision, state, etas_s)
                n_cand = len(decision.candidates)
                mask = np.zeros(ROUTE_K, dtype=np.float32)
                mask[:n_cand] = 1.0
                eta_arr = np.zeros(ROUTE_K, dtype=np.float32)
                eta_arr[:n_cand] = np.asarray(etas_s[:ROUTE_K], dtype=np.float32)
                rec_states.append(np.asarray(state, dtype=np.float32).reshape(FULL_OBS_DIM).copy())
                rec_masks.append(mask)
                rec_etas.append(eta_arr)
                rec_logits.append(np.asarray(executor._logits, dtype=np.float32).reshape(ROUTE_K).copy())
                rec_actions.append(int(idx))
                rec_context.append({
                    "scenario_seed": int(spec.scenario_seed),
                    "step": float(decision.step),
                    "vehicle_id": str(decision.vehicle.vehicle_id),
                    "current_edge": str(decision.vehicle.current_edge),
                    "destination_edge": str(decision.vehicle.destination),
                    "num_candidates": int(n_cand),
                    "candidate_ids": [
                        hashlib.sha256(" ".join(c.route_edges).encode("utf-8")).hexdigest()[:12]
                        for c in decision.candidates
                    ],
                })
                return idx

            executor.act = recording_act
            cmd = [
                __import__("sumolib").checkBinary("sumo"),
                "-c", build_runtime_sumocfg(eval_suite.SUMOCFG, True, paths["sumocfg"], paths["routes"]),
                "--net-file", net_path, *mp.unified_sumo_options(run_dir),
                "--seed", str(sumo_seed), "--time-to-teleport", str(spec.time_to_teleport),
                *sumo_output_args(run_dir),
            ]
            ledger, hasher = TripLedger(manifest, spec.horizon), TrajectoryHasher()
            sim = StrSumo(
                controller, conn, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
                max_steps=spec.horizon, trajectory_hasher=hasher, explicit_route_only=True)
            traci.start(cmd)
            try:
                sim.run(verbose=False, print_runtime_summary=False)
            finally:
                traci.close()

            out_npz.parent.mkdir(parents=True, exist_ok=True)
            states_arr = np.stack(rec_states, axis=0) if rec_states else np.zeros((0, FULL_OBS_DIM), dtype=np.float32)
            masks_arr = np.stack(rec_masks, axis=0) if rec_masks else np.zeros((0, ROUTE_K), dtype=np.float32)
            etas_arr = np.stack(rec_etas, axis=0) if rec_etas else np.zeros((0, ROUTE_K), dtype=np.float32)
            logits_arr = np.stack(rec_logits, axis=0) if rec_logits else np.zeros((0, ROUTE_K), dtype=np.float32)
            actions_arr = np.asarray(rec_actions, dtype=np.int32)
            np.savez_compressed(
                out_npz, states=states_arr, masks=masks_arr, etas=etas_arr,
                recorded_logits=logits_arr, recorded_actions=actions_arr)

            meta = {
                "scenario_seed": int(spec.scenario_seed),
                "net": spec.net,
                "net_sha256": sha256_file(net_path),
                "checkpoint": spec.checkpoint,
                "checkpoint_sha256": policy_info["checkpoint_sha256"],
                "trajectory_hash": hasher.trajectory_hash(),
                "decisions_count": len(rec_actions),
                "contexts": rec_context,
            }
            mp.write_atomic(out_meta, (ms.json_dumps_strict(meta, indent=None) + "\n").encode("utf-8"), output_root)
            return {
                "decisions_count": len(rec_actions),
                "trajectory_hash": hasher.trajectory_hash(),
                "out_npz": str(out_npz),
                "out_meta": str(out_meta),
            }


def _clustered_bootstrap_ci(
    values: np.ndarray,
    cluster_ids: Sequence[Any],
    *,
    draws: int = 2000,
    seed: int = 20260501,
) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_95": [0.0, 0.0], "clusters": 0}
    uniq = sorted(set(cluster_ids), key=str)
    idx_map = {c: i for i, c in enumerate(uniq)}
    c_idx = np.asarray([idx_map[c] for c in cluster_ids], dtype=np.int64)
    n_c = len(uniq)
    c_sums = np.bincount(c_idx, weights=arr, minlength=n_c)
    c_cnts = np.bincount(c_idx, minlength=n_c).astype(np.float64)
    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=draws)
    boot_means = (counts @ c_sums) / np.maximum(counts @ c_cnts, 1.0)
    lo, hi = (float(x) for x in np.quantile(boot_means, [0.025, 0.975]))
    return {"mean": float(arr.mean()), "ci_95": [lo, hi], "clusters": int(n_c)}


def run_e2_offline_replay(
    checkpoint_path: str,
    states: np.ndarray,
    masks: np.ndarray,
    etas: np.ndarray,
    recorded_logits: np.ndarray,
    recorded_actions: np.ndarray,
    contexts: Sequence[Mapping[str, Any]],
    *,
    map_edge_ids: Sequence[str],
    hash_salts: Optional[Sequence[str]] = None,
    resample_seeds: Optional[Sequence[int]] = None,
    freeze: Optional[Mapping[str, Any]] = None,
    allow_unfrozen_test_fixture: bool = False,
    ci_draws: int = 2000,
    batch_size: int = 1024,
) -> Dict[str, Any]:
    """Plan v3 Section 9.2 executable E2 offline replay study (B14).

    Enforces TRUE bit-exact baseline logit & action replay (max_abs_logit_diff == 0.0 and all valid logits
    finite and bit-identical) BEFORE perturbing ONLY columns [0:16].
    Production runs require a verified ``freeze`` providing all 64 hash salts and 64 resampling seeds.
    """
    import torch
    from core.mappo import MAPPOConfig, load_mappo_checkpoint, residual_prior_logits
    from core.run_config import RUN_CONFIG_KEY

    if freeze is not None:
        # B14: Strictly verify supplied freeze through canonical protocol_frozen.json validator (reject forged dicts)!
        if isinstance(freeze, (str, Path)):
            freeze_obj = ms.verify_protocol_freeze(Path(freeze))
        elif isinstance(freeze, Mapping):
            ms._validate_protocol_freeze_object(
                freeze,
                map_manifest_path=ms.DEFAULT_MANIFEST_PATH,
                nyc_gate_limits_path=ms.DEFAULT_NYC_LIMITS_PATH,
                check_code_sha=True,
            )
            freeze_obj = freeze
        else:
            raise MultimapDiagError("Invalid freeze argument type {!r}".format(type(freeze)))
        allowed_ckpts = {
            c["path"] for fam in ("P2_F1F2", "T3_MIX_V1") for c in freeze_obj["checkpoints"][fam]
        }
        if str(checkpoint_path) not in allowed_ckpts:
            raise MultimapDiagError("E2 checkpoint {!r} is not in verified freeze checkpoints roster".format(
                checkpoint_path))
        fsalts = freeze_obj["diagnostic_salts"]
        hash_salts = list(fsalts["e2_hash_salts"])
        resample_seeds = list(fsalts["e2_resample_seeds"])
    elif not allow_unfrozen_test_fixture:
        raise MultimapDiagError(
            "run_e2_offline_replay requires verified protocol_frozen.json (`freeze=...`) in production "
            "(pass allow_unfrozen_test_fixture=True only in isolated unit tests)")

    abs_ckpt = mr.repo_path(checkpoint_path)
    actor, _, ckpt_dict = load_mappo_checkpoint(abs_ckpt, device=torch.device("cpu"))
    actor.eval()
    model_cfg = MAPPOConfig.from_checkpoint(ckpt_dict.get("config"))
    nyc_embeddings = ckpt_dict[RUN_CONFIG_KEY]["interface"]["edge_embeddings"]

    n = len(recorded_actions)
    if n == 0:
        raise MultimapDiagError("Cannot run E2 offline replay on 0 recorded decisions")
    if len(states) != n or len(masks) != n or len(etas) != n or len(recorded_logits) != n or len(contexts) != n:
        raise MultimapDiagError("E2 input array lengths do not match")

    def _infer_masked_logits_and_actions(x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        out_logits = np.empty((n, ROUTE_K), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                st_t = torch.as_tensor(x_arr[start:end], dtype=torch.float32)
                mk_t = torch.as_tensor(masks[start:end] > 0.5, dtype=torch.bool)
                raw = actor(st_t, mk_t).detach().cpu().numpy()
                for j in range(end - start):
                    row_idx = start + j
                    n_valid = int(np.sum(masks[row_idx] > 0.5))
                    prior = residual_prior_logits(etas[row_idx, :n_valid], ROUTE_K, model_cfg)
                    if prior is not None:
                        raw[j] = raw[j] + prior
                out_logits[start:end] = np.where(masks[start:end] > 0.5, raw, -1.0e9)
        actions = np.argmax(out_logits, axis=1).astype(np.int32)
        return out_logits, actions

    # B14: Strict bit-exact baseline replay verification (zero tolerance, explicit nonfinite rejection!).
    base_logits, base_actions = _infer_masked_logits_and_actions(states)
    valid_bool = masks > 0.5
    if not np.all(np.isfinite(base_logits[valid_bool])) or not np.all(np.isfinite(recorded_logits[valid_bool])):
        raise MultimapDiagError("E2 baseline replay encountered non-finite logits")
    diffs_valid = np.abs(base_logits[valid_bool] - recorded_logits[valid_bool])
    max_logit_diff = float(np.max(diffs_valid))
    bit_exact = bool(np.array_equal(base_logits[valid_bool], recorded_logits[valid_bool]))
    action_mismatches = int(np.sum(base_actions != recorded_actions))
    if not bit_exact or max_logit_diff != 0.0 or action_mismatches != 0:
        raise MultimapDiagError(
            "E2 baseline replay failed bit-exact check: max_logit_diff={:.2e}, action_mismatches={}/{}".format(
                max_logit_diff, action_mismatches, n))

    current_edges = [str(c["current_edge"]) for c in contexts]
    dest_edges = [str(c["destination_edge"]) for c in contexts]
    scen_ids = [c["scenario_seed"] for c in contexts]
    veh_ids = ["{}:{}".format(c["scenario_seed"], c["vehicle_id"]) for c in contexts]
    choice_mask = np.sum(valid_bool, axis=1) >= 2

    def _score_table(table: Mapping[str, Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
        x_pert = substitute_edge_embeddings_in_states(states, current_edges, dest_edges, table)
        p_logits, p_actions = _infer_masked_logits_and_actions(x_pert)
        flips = (p_actions != base_actions).astype(np.float64)
        diff = np.where(valid_bool, p_logits - base_logits, 0.0)
        l2_shift = np.sqrt(np.sum(diff ** 2, axis=1))
        return flips, l2_shift

    salts = list(hash_salts) if hash_salts is not None else ["mm_e2_salt_{:02d}".format(i) for i in range(64)]
    rseeds = list(resample_seeds) if resample_seeds is not None else [20260500 + i for i in range(64)]

    zero_flips, zero_l2 = _score_table(build_zero_embedding_table(map_edge_ids))

    salt_flips_all = np.zeros((len(salts), n), dtype=np.float64)
    salt_l2_all = np.zeros((len(salts), n), dtype=np.float64)
    for idx_s, salt in enumerate(salts):
        fl, l2 = _score_table(build_salted_embedding_table(map_edge_ids, salt))
        salt_flips_all[idx_s] = fl
        salt_l2_all[idx_s] = l2

    nyc_flips_all = np.zeros((len(rseeds), n), dtype=np.float64)
    nyc_l2_all = np.zeros((len(rseeds), n), dtype=np.float64)
    collision_counts: List[int] = []
    for idx_r, rseed in enumerate(rseeds):
        tbl, rmeta = build_balanced_nyc_resampling_table(map_edge_ids, nyc_embeddings, seed=rseed)
        collision_counts.append(rmeta["vector_collision_count"])
        fl, l2 = _score_table(tbl)
        nyc_flips_all[idx_r] = fl
        nyc_l2_all[idx_r] = l2

    def _summarize_condition(per_dec_flips: np.ndarray, per_dec_l2: np.ndarray, seed_ci: int) -> Dict[str, Any]:
        out = {
            "flip_rate_all_decisions": {
                "scenario_clustered": _clustered_bootstrap_ci(per_dec_flips, scen_ids, draws=ci_draws, seed=seed_ci),
                "vehicle_clustered": _clustered_bootstrap_ci(per_dec_flips, veh_ids, draws=ci_draws, seed=seed_ci + 1),
            },
            "logit_l2_shift_all_decisions": {
                "scenario_clustered": _clustered_bootstrap_ci(per_dec_l2, scen_ids, draws=ci_draws, seed=seed_ci + 2),
                "vehicle_clustered": _clustered_bootstrap_ci(per_dec_l2, veh_ids, draws=ci_draws, seed=seed_ci + 3),
            },
        }
        if np.any(choice_mask):
            sc_ch = [s for s, m in zip(scen_ids, choice_mask) if m]
            vh_ch = [v for v, m in zip(veh_ids, choice_mask) if m]
            out["flip_rate_choice_decisions"] = {
                "scenario_clustered": _clustered_bootstrap_ci(per_dec_flips[choice_mask], sc_ch, draws=ci_draws, seed=seed_ci + 4),
                "vehicle_clustered": _clustered_bootstrap_ci(per_dec_flips[choice_mask], vh_ch, draws=ci_draws, seed=seed_ci + 5),
            }
        return out

    return {
        "schema_version": ms.SCHEMA_VERSION,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(abs_ckpt),
        "decisions_total": int(n),
        "choice_decisions": int(np.sum(choice_mask)),
        "baseline_replay_verification": {
            "bit_exact_ok": True,
            "max_abs_logit_diff": 0.0,
            "action_mismatches": 0,
        },
        "zero_baseline": _summarize_condition(zero_flips, zero_l2, seed_ci=20260700),
        "hash_salts": {
            "num_salts": len(salts),
            "per_salt_flip_rate_range": [
                round(float(salt_flips_all.mean(axis=1).min()), 6),
                round(float(salt_flips_all.mean(axis=1).max()), 6),
            ] if salts else None,
            **_summarize_condition(salt_flips_all.mean(axis=0), salt_l2_all.mean(axis=0), seed_ci=20260710),
        },
        "nyc_balanced_resamplings": {
            "num_resamplings": len(rseeds),
            "nyc_source_vectors": len(nyc_embeddings),
            "target_map_edges": len(set(map_edge_ids)),
            "vector_collision_count_min": min(collision_counts) if collision_counts else 0,
            "vector_collision_count_max": max(collision_counts) if collision_counts else 0,
            "per_resample_flip_rate_range": [
                round(float(nyc_flips_all.mean(axis=1).min()), 6),
                round(float(nyc_flips_all.mean(axis=1).max()), 6),
            ] if rseeds else None,
            **_summarize_condition(nyc_flips_all.mean(axis=0), nyc_l2_all.mean(axis=0), seed_ci=20260720),
        },
        "caveat": "Offline replay measures actor choice sensitivity on fixed trajectories, not counterfactual trip cost.",
    }


# --------------------------------------------------------------------------
# 4. E3: Conditional Exploratory Simulation Wrapper (Plan v3 §9.3, B3 & B15)
# --------------------------------------------------------------------------
def select_e3_trigger_cells(cell_outcomes: Mapping[Tuple[str, str], str]) -> List[Tuple[str, str]]:
    """Plan v3 Section 9.3: select up to 2 cells in MATERIAL_DEFICIT or SLOWER_SIZE_UNCLEAR by strict priority."""
    triggered = []
    for key in E3_PRIORITY_ORDER:
        if cell_outcomes.get(key) in E3_TRIGGER_OUTCOMES:
            triggered.append(key)
            if len(triggered) >= E3_MAX_CELLS:
                break
    return triggered


def _run_e3_variant_worker(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one E3 exploratory simulation using an observation-boundary wrapper AFTER standard load & full provenance (B15)."""
    spec = mr.MultimapRunSpec.from_dict(payload["spec"])
    run_dir = Path(payload["run_dir"])
    output_root = Path(payload["output_root"])
    variant_kind = str(payload["variant_kind"])  # "zero", "nyc_resample", "salt", "unperturbed"
    variant_param = payload.get("variant_param")

    proto.guard_seeds([spec.scenario_seed], "diag", spec.map_key)
    mp.require_inside_multimap_root(run_dir, output_root)
    if os.path.lexists(run_dir):
        raise FileExistsError("{} already exists".format(run_dir))
    _enforce_diag_authorization(
        spec, output_root, payload, e3_variant_kind=variant_kind, e3_variant_param=variant_param)

    with mr._environment(mp.multimap_worker_env(output_root)), contextlib.chdir(REPO):
        from core.provenance import (
            DEFAULT_EFFECTIVE_OPTIONS, RunProvenance, TrajectoryHasher, create_isolated_run_dir,
            derive_stream_seed, query_effective_options, resolve_traci_backend, run_artifact_paths,
            seed_all_rngs, sha256_file, sumo_version, trip_ledger_sha256,
        )
        traci = resolve_traci_backend(spec.backend, install=True)
        import sumolib
        import eval_suite
        from core.STR_SUMO import StrSumo, build_runtime_sumocfg
        from core.Util import ConnectionInfo
        from core.demand_manifest import build_stratum_map, depart_defaults_hash, load_net, route_hashes
        from core.run_config import EvalProtocolConfig
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        from core.trip_ledger import TripLedger, sumo_output_args

        net_path = mr.repo_path(spec.net)
        net_sha256 = sha256_file(net_path)
        net = load_net(net_path)
        ledger_sha256 = trip_ledger_sha256()
        binary = sumolib.checkBinary("sumo")
        version = sumo_version(binary)
        # Step 1: Standard multimap_provenance checkpoint validation BEFORE applying observation wrapper!
        policy_info = mr._describe_policy(spec, net_path)

        create_isolated_run_dir(run_dir.parent, run_dir.name)
        paths = run_artifact_paths(run_dir)
        generated = target_vehicles_generator(net_path).generate_vehicles(
            spec.controlled, spec.background, spec.pattern, None, net_path,
            spawn_interval=spec.spawn_interval, seed=spec.scenario_seed, run_dir=str(run_dir),
            full_initial_route=True, exclude_same_edge=True, avoid_double_sampling=True,
            return_manifest=True, stratum_map=build_stratum_map(net))
        vehicle_list, manifest = generated
        vehicles = {str(v.vehicle_id): v for v in vehicle_list}
        demand_hashes = route_hashes(paths["routes"], {vid: v.deadline for vid, v in vehicles.items()})
        sumo_seed = derive_stream_seed(spec.scenario_seed, "sumo:{}".format(spec.sumo_replicate))
        policy_seed = derive_stream_seed(spec.policy_seed, "policy:{}".format(spec.scenario_seed))
        seeds = dict(seed_all_rngs(policy_seed), scenario=spec.scenario_seed, sumo=sumo_seed, policy=spec.policy_seed)

        conn = ConnectionInfo(net_path)
        arm = eval_suite.get_arm(spec.arm)
        controller = eval_suite.build_controller(
            arm, conn, net, vehicles, net_path, None, policy_seed, spec.finalist,
            mr.repo_path(spec.checkpoint), spec.include_signal_delay)
        mr._check_embeddings(controller, policy_info)

        layers = controller.effective_run_config().protocol
        protocol = EvalProtocolConfig(
            horizon=spec.horizon, detour_throttle=bool(layers.detour_throttle),
            route_reservations=bool(layers.route_reservations), time_to_teleport=spec.time_to_teleport,
            backend=spec.backend, net_sha256=net_sha256)
        config = eval_suite.effective_run_config(arm, spec, controller, protocol)

        # Step 2: Apply isolated observation-boundary perturbation wrapper AFTER standard load & check!
        pert_table: Optional[Dict[str, Tuple[float, ...]]] = None
        pert_meta: Dict[str, Any] = {"variant_kind": variant_kind, "variant_param": variant_param}
        if variant_kind == "zero":
            pert_table = build_zero_embedding_table(conn.edge_list)
        elif variant_kind == "salt":
            pert_table = build_salted_embedding_table(conn.edge_list, str(variant_param))
        elif variant_kind == "nyc_resample":
            pert_table, rmeta = build_balanced_nyc_resampling_table(
                conn.edge_list, policy_info["saved_edge_embeddings"], seed=int(variant_param))
            pert_meta["resampling"] = rmeta
        elif variant_kind != "unperturbed":
            raise MultimapDiagError("Unknown E3 variant_kind {!r}".format(variant_kind))

        pert_sha = (
            proto.canonical_sha256({k: list(v) for k, v in sorted(pert_table.items())})
            if pert_table is not None else None
        )
        if pert_table is not None:
            executor = controller._executor
            orig_act = executor.act
            zeros = np.zeros(EDGE_EMB_DIM, dtype=np.float32)

            def wrapped_act(decision, state, etas_s):
                st = np.array(state, dtype=np.float32, copy=True)
                ce = str(decision.vehicle.current_edge)
                de = str(decision.vehicle.destination)
                st[0, 0:EDGE_EMB_DIM] = np.asarray(pert_table.get(ce, zeros), dtype=np.float32)
                st[0, EDGE_EMB_DIM:EDGE_EMB_COLS] = np.asarray(pert_table.get(de, zeros), dtype=np.float32)
                return orig_act(decision, st, etas_s)

            executor.act = wrapped_act

        # Step 3: Full unified runner monitoring, SUMO option verification, provenance, demand reconciliation & archival (B15)!
        monitor = mr.MonitoredController(controller, traci, mr.tls_conflict_pairs(net))
        cmd = [
            binary, "-c", build_runtime_sumocfg(eval_suite.SUMOCFG, True, paths["sumocfg"], paths["routes"]),
            "--net-file", net_path, *mp.unified_sumo_options(run_dir),
            "--seed", str(sumo_seed), *protocol.sumo_args(), *sumo_output_args(run_dir),
        ]
        ledger, hasher = TripLedger(manifest, spec.horizon), TrajectoryHasher()
        sim = StrSumo(
            monitor, conn, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
            max_steps=spec.horizon, trajectory_hasher=hasher, explicit_route_only=True)
        traci.start(cmd)
        try:
            options = query_effective_options(
                traci, (*DEFAULT_EFFECTIVE_OPTIONS, *mp.AUDITED_EFFECTIVE_OPTIONS, "emergencydecel.warning-threshold"))
            for opt_k, opt_want in mp.AUDITED_EFFECTIVE_OPTIONS.items():
                if options.get(opt_k) != opt_want:
                    raise MultimapDiagError("E3 SUMO option {}={!r}, expected {!r}".format(
                        opt_k, options.get(opt_k), opt_want))
            demand_hashes["depart_defaults_sha256"] = depart_defaults_hash(options)
            monitor.install()
            sim.run(verbose=False, print_runtime_summary=False)
        finally:
            traci.close()

        ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
        ledger.require_integrity()
        ledger.save(paths["ledger"])
        ledger.journal.save(paths["journal"])
        observed = monitor.to_dict()
        (run_dir / mp.MONITOR).write_text(json.dumps(observed), encoding="utf-8")

        files = {"net": net_path, "routes": paths["routes"], "sumocfg": paths["sumocfg"],
                 "checkpoint": mr.repo_path(spec.checkpoint), "replay": None}
        provenance = RunProvenance.build(
            traci, version, cmd, options, files=files, run_config=config, seeds=seeds,
            device=str(getattr(controller, "device", "cpu")), trajectory_hasher=hasher,
            ledger_sha256=ledger_sha256,
            extra={
                "exploratory": True,
                "diagnostic": "E3_observation_boundary_wrapper",
                "spec": spec.to_dict(),
                "perturbation_table_sha256": pert_sha,
                "perturbation_meta": pert_meta,
                "collision_count": mp.count_collisions(run_dir / mp.COLLISIONS),
                "hard_braking_count": len(observed["step_hard_braking_events"]),
                "live_conflicting_greens": observed["live_conflicting_greens"]["count"],
                **demand_hashes,
            })
        provenance.save(paths["provenance"])
        demand_rep = mp.reconcile_two_chain_demand(
            run_dir, net_path, spec.controlled, spec.background, run_strict_duarouter=True, root=output_root)
        archive_man = mp.archive_events_jsonl(run_dir, root=output_root)
        endpoints = ledger.endpoints()

        prov = {
            "schema_version": ms.SCHEMA_VERSION,
            "exploratory": True,
            "diagnostic": "E3_observation_boundary_wrapper",
            "spec": spec.to_dict(),
            "net_sha256": net_sha256,
            "checkpoint_sha256": policy_info["checkpoint_sha256"],
            "saved_interface_hash": policy_info["saved_interface_hash"],
            "expected_runtime_interface_hash": policy_info["expected_runtime_interface_hash"],
            "perturbation_table_sha256": pert_sha,
            "perturbation_meta": pert_meta,
            "effective_options": options,
            "collision_count": mp.count_collisions(run_dir / mp.COLLISIONS),
            "live_conflicting_greens": observed["live_conflicting_greens"]["count"],
            "demand_reconciliation": demand_rep,
            "events_archive": archive_man,
            "trajectory_hash": hasher.trajectory_hash(),
            "endpoints": endpoints,
        }
        mp.write_atomic(run_dir / "e3_variant_provenance.json",
                        (ms.json_dumps_strict(prov) + "\n").encode("utf-8"), output_root)
        return prov


def evaluate_e3_code_dependence(
    *,
    deficit_s: float,
    m_diag_s: float,
    unperturbed_costs: Sequence[float],
    variant_costs_by_name: Mapping[str, Sequence[float]],
    noise_floor_rep_costs: Sequence[Sequence[float]],
    scenario_ids: Optional[Sequence[int]] = None,
    alpha: float = 0.05,
    boot_draws: int = 2000,
    seed: int = 20260601,
) -> Dict[str, Any]:
    """Plan v3 Section 9.3 & Section 10 Step 3 E3 exploratory verdict: CODE_DEPENDENT or UNKNOWN (B15).

    Enforces IMMUTABLE complete E3 design (>=30 paired scenarios, all 6 required variants, >=3 noise-floor reps)
    AND applies the full significance criterion (one-sided paired t-test p <= alpha AND paired bootstrap
    p <= alpha AND 95% bootstrap CI lower bound > 0) to BOTH verdict paths (half-deficit AND salt-spread).
    Otherwise reads as UNKNOWN (never 'proven independent').
    """
    base = np.asarray(unperturbed_costs, dtype=np.float64)
    if len(base) < E3_SCENARIOS:
        raise MultimapDiagError("E3 requires >= {} paired scenarios, got {}".format(E3_SCENARIOS, len(base)))
    if not np.all(np.isfinite(base)):
        raise MultimapDiagError("E3 unperturbed_costs contains non-finite values")
    if scenario_ids is not None:
        if len(scenario_ids) != len(base) or len(set(int(s) for s in scenario_ids)) != len(base):
            raise MultimapDiagError("E3 scenario_ids must have {} unique scenario IDs".format(len(base)))
    missing_vars = [v for v in E3_REQUIRED_VARIANTS if v not in variant_costs_by_name]
    if missing_vars:
        raise MultimapDiagError("E3 missing required perturbation variants: {}".format(missing_vars))
    if len(noise_floor_rep_costs) < E3_NOISE_FLOOR_EXTRA_REPS:
        raise MultimapDiagError("E3 requires >= {} extra unperturbed noise-floor replicates, got {}".format(
            E3_NOISE_FLOOR_EXTRA_REPS, len(noise_floor_rep_costs)))
    for idx_r, r_arr in enumerate(noise_floor_rep_costs):
        ra = np.asarray(r_arr, dtype=np.float64)
        if len(ra) != len(base) or not np.all(np.isfinite(ra)):
            raise MultimapDiagError("E3 noise-floor replicate {} invalid length or non-finite".format(idx_r))

    base_mean = float(base.mean())
    rep_means = [base_mean, *(float(np.mean(r)) for r in noise_floor_rep_costs)]
    noise_floor = float(max(rep_means) - min(rep_means))

    rng = np.random.default_rng(int(seed))
    n = len(base)

    def _paired_positive_sig(diff_arr: np.ndarray) -> Tuple[float, float, float, float, bool]:
        mean_d = float(diff_arr.mean())
        se_d = float(diff_arr.std(ddof=1) / math.sqrt(n))
        p_t = (0.0 if mean_d > 0.0 else 1.0) if se_d == 0.0 else float(scipy_stats.t.sf(mean_d / se_d, df=n - 1))
        idx_b = rng.integers(0, n, size=(boot_draws, n))
        b_means = diff_arr[idx_b].mean(axis=1)
        p_b = float((1 + np.sum(b_means <= 0.0)) / (1 + boot_draws))
        c_lo, c_hi = (float(x) for x in np.quantile(b_means, [0.025, 0.975]))
        sig = bool(p_t <= alpha and p_b <= alpha and c_lo > 0.0)
        return p_t, p_b, c_lo, c_hi, sig

    variant_effects: Dict[str, Any] = {}
    salt_means: List[float] = []
    salt_arrays: List[np.ndarray] = []
    any_sig_half_deficit = False
    max_paired_improvement = 0.0

    for vname in E3_REQUIRED_VARIANTS:
        arr = np.asarray(variant_costs_by_name[vname], dtype=np.float64)
        if len(arr) != n or not np.all(np.isfinite(arr)):
            raise MultimapDiagError("E3 variant {!r} scenario length mismatch or non-finite".format(vname))
        imp = base - arr
        mean_imp = float(imp.mean())
        p_t, p_boot, ci_lo, ci_hi, sig_positive = _paired_positive_sig(imp)
        meets_half = bool(float(deficit_s) > 0.0 and mean_imp >= 0.5 * float(deficit_s) and sig_positive)
        if meets_half:
            any_sig_half_deficit = True
        max_paired_improvement = max(max_paired_improvement, mean_imp)
        if vname.startswith("salt_"):
            salt_means.append(float(arr.mean()))
            salt_arrays.append(arr)
        variant_effects[vname] = {
            "mean_cost_s": round(float(arr.mean()), 4),
            "paired_improvement_s": round(mean_imp, 4),
            "paired_ci_95_s": [round(ci_lo, 4), round(ci_hi, 4)],
            "p_t_one_sided": round(p_t, 6),
            "p_boot_one_sided": round(p_boot, 6),
            "statistically_significant": sig_positive,
            "meets_half_deficit_criterion": meets_half,
        }

    salt_spread = float(max(salt_means) - min(salt_means))
    i_max = int(np.argmax(salt_means))
    i_min = int(np.argmin(salt_means))
    salt_diff = salt_arrays[i_max] - salt_arrays[i_min]
    # B15: Apply the EXACT same full significance criterion (t-test + bootstrap + strictly positive 95% CI) to salt spread!
    p_salt_t, p_salt_boot, salt_ci_lo, salt_ci_hi, salt_sig = _paired_positive_sig(salt_diff)
    spread_threshold = max(noise_floor, float(m_diag_s) / 2.0)
    exceeds_salt_spread = bool(salt_spread > spread_threshold and salt_sig)
    verdict = "CODE_DEPENDENT" if (any_sig_half_deficit or exceeds_salt_spread) else "UNKNOWN"

    return {
        "schema_version": ms.SCHEMA_VERSION,
        "exploratory": True,
        "verdict": verdict,
        "scenarios": int(n),
        "noise_floor_replicates": int(len(noise_floor_rep_costs)),
        "deficit_s": float(deficit_s),
        "m_diag_s": float(m_diag_s),
        "unperturbed_mean_cost_s": round(base_mean, 4),
        "noise_floor_spread_s": round(noise_floor, 4),
        "salt_spread_s": round(salt_spread, 4),
        "salt_spread_p_t": round(p_salt_t, 6),
        "salt_spread_p_boot": round(p_salt_boot, 6),
        "salt_spread_ci_95_s": [round(salt_ci_lo, 4), round(salt_ci_hi, 4)],
        "salt_spread_statistically_significant": salt_sig,
        "salt_spread_threshold_s": round(spread_threshold, 4),
        "max_paired_improvement_s": round(max_paired_improvement, 4),
        "triggered_by_half_deficit": bool(any_sig_half_deficit),
        "triggered_by_salt_spread": bool(exceeds_salt_spread),
        "variants": variant_effects,
        "note": "Non-significant E3 reads as UNKNOWN (never proven independent) due to 30-scenario power limits.",
    }


# --------------------------------------------------------------------------
# 5. Shadow Matched-F1F2 Recorder & Independent Real-Controller Verification (§9.4, B16)
# --------------------------------------------------------------------------
def _run_shadow_f1f2_worker(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Attach a strictly read-only shadow 201-dim observation recorder to A4*-F1F2 (zero decision changes)."""
    spec = mr.MultimapRunSpec.from_dict(payload["spec"])
    ref_checkpoint = str(payload["ref_checkpoint"])
    output_root = Path(payload["output_root"])
    out_npz = Path(payload["out_npz"])
    out_meta = Path(payload["out_meta"])

    proto.guard_seeds([spec.scenario_seed], spec.purpose, spec.map_key)
    mp.require_inside_multimap_root(out_npz, output_root)
    mp.require_inside_multimap_root(out_meta, output_root)

    with mr._environment(mp.multimap_worker_env(output_root)), contextlib.chdir(REPO):
        from core.provenance import (
            TrajectoryHasher, derive_stream_seed, resolve_traci_backend, run_artifact_paths, seed_all_rngs,
            sha256_file,
        )
        traci = resolve_traci_backend(spec.backend, install=True)
        import eval_suite
        from controller.MAPPOController import MAPPOPolicy
        from core.STR_SUMO import StrSumo, build_runtime_sumocfg
        from core.Util import ConnectionInfo
        from core.demand_manifest import build_stratum_map, load_net
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        from core.trip_ledger import TripLedger, sumo_output_args

        net_path = mr.repo_path(spec.net)
        net = load_net(net_path)
        env_tmp = mp.multimap_worker_env(output_root)["TMPDIR"]

        with tempfile.TemporaryDirectory(prefix="shadow_f1f2_", dir=env_tmp) as tmpd:
            run_dir = Path(tmpd)
            paths = run_artifact_paths(run_dir)
            generated = target_vehicles_generator(net_path).generate_vehicles(
                spec.controlled, spec.background, spec.pattern, None, net_path,
                spawn_interval=spec.spawn_interval, seed=spec.scenario_seed, run_dir=str(run_dir),
                full_initial_route=True, exclude_same_edge=True, avoid_double_sampling=True,
                return_manifest=True, stratum_map=build_stratum_map(net))
            vehicle_list, manifest = generated
            vehicles = {str(v.vehicle_id): v for v in vehicle_list}
            sumo_seed = derive_stream_seed(spec.scenario_seed, "sumo:{}".format(spec.sumo_replicate))
            policy_seed = derive_stream_seed(spec.policy_seed, "policy:{}".format(spec.scenario_seed))
            seed_all_rngs(policy_seed)

            conn = ConnectionInfo(net_path)
            arm = eval_suite.get_arm("A4*")
            controller = eval_suite.build_controller(
                arm, conn, net, vehicles, net_path, None, policy_seed, "F1F2",
                None, spec.include_signal_delay)

            shadow_policy = MAPPOPolicy(vehicles, conn, mr.repo_path(ref_checkpoint), net_xml_file=net_path, net=net)
            shadow_coord = [None]
            rec_states: List[np.ndarray] = []
            rec_masks: List[np.ndarray] = []
            rec_meta_rows: List[Dict[str, Any]] = []

            orig_begin_step = controller.begin_step
            orig_should_control = controller.should_control_vehicle
            orig_cleanup = controller.cleanup_vehicle_state
            orig_selector = controller.selector

            def shadow_begin_step(step):
                orig_begin_step(step)
                if shadow_policy.live_eta_estimator is not None:
                    shadow_policy.live_eta_estimator.update(step, traci)
                shadow_policy._prepare_step_cache(int(step))
                shadow_policy._refresh_density_stats(int(step), shadow_policy.density_refresh_every)
                shadow_policy._reservation_field.decay()
                shadow_coord[0] = shadow_policy.shared_policy.empty_coordination_state()

            def shadow_should_control(vehicle_id, vehicle, step):
                shadow_policy._ensure_vehicle_subscription(vehicle_id)
                shadow_policy.insertion_time.setdefault(str(vehicle_id), float(traci.simulation.getTime()))
                return orig_should_control(vehicle_id, vehicle, step)

            def shadow_cleanup(vehicle_id):
                orig_cleanup(vehicle_id)
                shadow_policy.forget_vehicle(vehicle_id)

            def shadow_selector(decision):
                vid = decision.vehicle.vehicle_id
                cands = decision.candidates
                shadow_policy._vehicle_route_obs[vid] = pack_candidate_metrics(
                    cands, shadow_policy.route_k, schema_version="v2")
                st = shadow_policy.getState(
                    vid, decision.vehicle.current_edge, decision.vehicle.destination,
                    context=decision.junction, coordination_state=shadow_coord[0])
                st_flat = np.asarray(st, dtype=np.float32).reshape(FULL_OBS_DIM)
                mask = np.zeros(ROUTE_K, dtype=np.float32)
                mask[:len(cands)] = 1.0
                rec_states.append(st_flat.copy())
                rec_masks.append(mask)
                rec_meta_rows.append({
                    "scenario_seed": int(spec.scenario_seed),
                    "step": float(decision.step),
                    "vehicle_id": str(vid),
                    "num_candidates": int(len(cands)),
                })
                return orig_selector(decision)

            controller.begin_step = shadow_begin_step
            controller.should_control_vehicle = shadow_should_control
            controller.cleanup_vehicle_state = shadow_cleanup
            controller.selector = shadow_selector

            cmd = [
                __import__("sumolib").checkBinary("sumo"),
                "-c", build_runtime_sumocfg(eval_suite.SUMOCFG, True, paths["sumocfg"], paths["routes"]),
                "--net-file", net_path, *mp.unified_sumo_options(run_dir),
                "--seed", str(sumo_seed), "--time-to-teleport", str(spec.time_to_teleport),
                *sumo_output_args(run_dir),
            ]
            ledger, hasher = TripLedger(manifest, spec.horizon), TrajectoryHasher()
            sim = StrSumo(
                controller, conn, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
                max_steps=spec.horizon, trajectory_hasher=hasher, explicit_route_only=True)
            traci.start(cmd)
            try:
                sim.run(verbose=False, print_runtime_summary=False)
            finally:
                traci.close()

            out_npz.parent.mkdir(parents=True, exist_ok=True)
            states_arr = np.stack(rec_states, axis=0) if rec_states else np.zeros((0, FULL_OBS_DIM), dtype=np.float32)
            masks_arr = np.stack(rec_masks, axis=0) if rec_masks else np.zeros((0, ROUTE_K), dtype=np.float32)
            np.savez_compressed(out_npz, states=states_arr, masks=masks_arr)

            meta = {
                "scenario_seed": int(spec.scenario_seed),
                "net": spec.net,
                "net_sha256": sha256_file(net_path),
                "ref_checkpoint": ref_checkpoint,
                "trajectory_hash": hasher.trajectory_hash(),
                "decisions_count": len(rec_meta_rows),
                "contexts": rec_meta_rows,
            }
            mp.write_atomic(out_meta, (ms.json_dumps_strict(meta, indent=None) + "\n").encode("utf-8"), output_root)
            return {
                "decisions_count": len(rec_meta_rows),
                "trajectory_hash": hasher.trajectory_hash(),
                "out_npz": str(out_npz),
                "out_meta": str(out_meta),
            }


def _run_real_mappo_spy_worker(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """B16: Run an INDEPENDENT real MatchedMAPPOController in its own SUMO process, recording its actual
    ``_select()`` input states while following ``select_live_eta`` so every decision aligns with A4*-F1F2!
    """
    spec = mr.MultimapRunSpec.from_dict(payload["spec"])
    output_root = Path(payload["output_root"])
    out_npz = Path(payload["out_npz"])
    out_meta = Path(payload["out_meta"])

    proto.guard_seeds([spec.scenario_seed], spec.purpose, spec.map_key)
    mp.require_inside_multimap_root(out_npz, output_root)
    mp.require_inside_multimap_root(out_meta, output_root)

    with mr._environment(mp.multimap_worker_env(output_root)), contextlib.chdir(REPO):
        from core.provenance import (
            TrajectoryHasher, derive_stream_seed, resolve_traci_backend, run_artifact_paths, seed_all_rngs,
        )
        traci = resolve_traci_backend(spec.backend, install=True)
        import eval_suite
        from controller.MatchedControllers import select_live_eta
        from core.STR_SUMO import StrSumo, build_runtime_sumocfg
        from core.Util import ConnectionInfo
        from core.demand_manifest import build_stratum_map, load_net
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        from core.trip_ledger import TripLedger, sumo_output_args

        net_path = mr.repo_path(spec.net)
        net = load_net(net_path)
        env_tmp = mp.multimap_worker_env(output_root)["TMPDIR"]

        with tempfile.TemporaryDirectory(prefix="real_mappo_spy_", dir=env_tmp) as tmpd:
            run_dir = Path(tmpd)
            paths = run_artifact_paths(run_dir)
            generated = target_vehicles_generator(net_path).generate_vehicles(
                spec.controlled, spec.background, spec.pattern, None, net_path,
                spawn_interval=spec.spawn_interval, seed=spec.scenario_seed, run_dir=str(run_dir),
                full_initial_route=True, exclude_same_edge=True, avoid_double_sampling=True,
                return_manifest=True, stratum_map=build_stratum_map(net))
            vehicle_list, manifest = generated
            vehicles = {str(v.vehicle_id): v for v in vehicle_list}
            sumo_seed = derive_stream_seed(spec.scenario_seed, "sumo:{}".format(spec.sumo_replicate))
            policy_seed = derive_stream_seed(spec.policy_seed, "policy:{}".format(spec.scenario_seed))
            seed_all_rngs(policy_seed)

            conn = ConnectionInfo(net_path)
            arm = eval_suite.get_arm("L*")
            controller = eval_suite.build_controller(
                arm, conn, net, vehicles, net_path, None, policy_seed, "F1F2",
                mr.repo_path(spec.checkpoint), False)

            executor = controller._executor
            rec_states: List[np.ndarray] = []
            rec_meta: List[Dict[str, Any]] = []

            def spy_act(decision, state, etas_s):
                rec_states.append(np.asarray(state, dtype=np.float32).reshape(FULL_OBS_DIM).copy())
                rec_meta.append({
                    "scenario_seed": int(spec.scenario_seed),
                    "step": float(decision.step),
                    "vehicle_id": str(decision.vehicle.vehicle_id),
                    "num_candidates": int(len(decision.candidates)),
                })
                executor._logits = np.zeros(ROUTE_K, dtype=np.float32)
                return select_live_eta(decision)

            executor.act = spy_act

            cmd = [
                __import__("sumolib").checkBinary("sumo"),
                "-c", build_runtime_sumocfg(eval_suite.SUMOCFG, True, paths["sumocfg"], paths["routes"]),
                "--net-file", net_path, *mp.unified_sumo_options(run_dir),
                "--seed", str(sumo_seed), "--time-to-teleport", str(spec.time_to_teleport),
                *sumo_output_args(run_dir),
            ]
            ledger, hasher = TripLedger(manifest, spec.horizon), TrajectoryHasher()
            sim = StrSumo(
                controller, conn, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
                max_steps=spec.horizon, trajectory_hasher=hasher, explicit_route_only=True)
            traci.start(cmd)
            try:
                sim.run(verbose=False, print_runtime_summary=False)
            finally:
                traci.close()

            out_npz.parent.mkdir(parents=True, exist_ok=True)
            states_arr = np.stack(rec_states, axis=0) if rec_states else np.zeros((0, FULL_OBS_DIM), dtype=np.float32)
            np.savez_compressed(out_npz, states=states_arr)
            meta = {
                "trajectory_hash": hasher.trajectory_hash(),
                "decisions_count": len(rec_meta),
                "contexts": rec_meta,
            }
            mp.write_atomic(out_meta, (ms.json_dumps_strict(meta, indent=None) + "\n").encode("utf-8"), output_root)
            return {"decisions_count": len(rec_meta), "trajectory_hash": hasher.trajectory_hash()}


def verify_shadow_against_real_mappo(
    *,
    spec_a4: mr.MultimapRunSpec,
    ref_checkpoint: str,
    work_dir: Path,
    output_root: Path,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """B16: Non-vacuous 3-run verification of Shadow Matched-F1F2 Recorder:
      1. Bare A4*-F1F2 -> traj_bare
      2. Shadow-wrapped A4*-F1F2 -> traj_shadow == traj_bare + shadow states
      3. Independent real MatchedMAPPOController (guided by select_live_eta) -> traj_real == traj_bare + real states
    Requires positive decision count, 100% decision alignment, and max_abs_diff <= atol on EVERY decision!
    """
    work_dir = mp.require_inside_multimap_root(work_dir, output_root)
    work_dir.mkdir(parents=True, exist_ok=True)

    bare_res = mr.run_in_subprocess(spec_a4, work_dir / "bare_a4", output_root=output_root)
    sh_npz, sh_meta = work_dir / "shadow.npz", work_dir / "shadow_meta.json"
    sh_res = run_diag_worker_subprocess("shadow_f1f2", {
        "spec": spec_a4.to_dict(), "ref_checkpoint": ref_checkpoint,
        "output_root": str(output_root), "out_npz": str(sh_npz), "out_meta": str(sh_meta),
    }, output_root=output_root)

    spec_l = mr.MultimapRunSpec(
        arm="L*", scenario_seed=spec_a4.scenario_seed, net=spec_a4.net,
        pattern=spec_a4.pattern, controlled=spec_a4.controlled, background=spec_a4.background,
        spawn_interval=spec_a4.spawn_interval, horizon=spec_a4.horizon,
        sumo_replicate=spec_a4.sumo_replicate, finalist="F1F2", checkpoint=ref_checkpoint,
        include_signal_delay=False, time_to_teleport=spec_a4.time_to_teleport,
        purpose=spec_a4.purpose, map_key=spec_a4.map_key, stage=spec_a4.stage, load_cell=spec_a4.load_cell,
    )
    spy_npz, spy_meta = work_dir / "real_mappo_spy.npz", work_dir / "real_mappo_spy_meta.json"
    spy_res = run_diag_worker_subprocess("real_mappo_spy", {
        "spec": spec_l.to_dict(), "output_root": str(output_root),
        "out_npz": str(spy_npz), "out_meta": str(spy_meta),
    }, output_root=output_root)

    sh_states = np.load(sh_npz)["states"]
    spy_states = np.load(spy_npz)["states"]
    sh_ctx = json.loads(sh_meta.read_text(encoding="utf-8"))["contexts"]
    spy_ctx = json.loads(spy_meta.read_text(encoding="utf-8"))["contexts"]

    if sh_res["trajectory_hash"] != bare_res["trajectory_hash"]:
        raise MultimapDiagError("Shadow recorder altered A4*-F1F2 trajectory_hash")
    if spy_res["trajectory_hash"] != bare_res["trajectory_hash"]:
        raise MultimapDiagError("Independent real MatchedMAPPOController spy diverged from A4*-F1F2 trajectory")
    if len(sh_states) == 0 or len(sh_states) != len(spy_states):
        raise MultimapDiagError("Shadow ({}) vs real MatchedMAPPOController ({}) decision count mismatch or zero".format(
            len(sh_states), len(spy_states)))
    if [(c["step"], c["vehicle_id"], c["num_candidates"]) for c in sh_ctx] != [
        (c["step"], c["vehicle_id"], c["num_candidates"]) for c in spy_ctx
    ]:
        raise MultimapDiagError("Shadow vs real MatchedMAPPOController decision contexts do not align 1-to-1")

    max_diff = float(np.max(np.abs(sh_states - spy_states)))
    if not math.isfinite(max_diff) or max_diff > float(atol):
        raise MultimapDiagError("Shadow vs real MatchedMAPPOController max_abs_diff={:.2e} > atol={:.2e}".format(
            max_diff, atol))

    return {
        "trajectory_hash": bare_res["trajectory_hash"],
        "trajectory_identical": True,
        "compared_decisions": int(len(sh_states)),
        "skipped_decisions": 0,
        "max_abs_diff": max_diff,
        "atol": float(atol),
        "ok": True,
    }


def compare_input_distributions(
    nyc_states: np.ndarray,
    nyc_masks: np.ndarray,
    nyc_vehicle_ids: Sequence[Any],
    target_states: np.ndarray,
    target_masks: np.ndarray,
    target_vehicle_ids: Sequence[Any],
    *,
    nyc_scenario_seeds: Optional[Sequence[int]] = None,
    target_scenario_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Plan v3 Section 9.4 input-shift audit comparing target map vs Fixed NYC on A4*-F1F2 observations (B16).

    - Lists ``eta_ff_delta_log`` and length-baseline features FIRST.
    - Namespaces vehicle identity as ``(scenario_seed, vehicle_id)`` (matching E2) so consecutive scenarios
      that reuse raw SUMO vehicle IDs (e.g. '150', '151') NEVER collapse distinct vehicles together!
    - Separates per-decision (1 sample = 1 decision), per-vehicle, and per-valid-candidate-slot distributions.
    - Separately reports binary/mask rates, lower/upper clip saturation rates, and missing/quality-flag rates.
    """
    if nyc_states.ndim != 2 or target_states.ndim != 2 or nyc_states.shape[1] != FULL_OBS_DIM or target_states.shape[1] != FULL_OBS_DIM:
        raise MultimapDiagError("Expected (N, 201) state arrays for input-shift comparison")

    def _normalize_vehicle_keys(v_ids: Sequence[Any], sc_seeds: Optional[Sequence[int]], label: str) -> List[Tuple[int, str]]:
        n_v = len(v_ids)
        if sc_seeds is not None:
            if len(sc_seeds) != n_v:
                raise MultimapDiagError("{} scenario_seeds length ({}) != vehicle_ids length ({})".format(
                    label, len(sc_seeds), n_v))
            return [(int(sc_seeds[i]), str(v_ids[i])) for i in range(n_v)]
        out_k: List[Tuple[int, str]] = []
        for idx_i, item in enumerate(v_ids):
            if isinstance(item, tuple) and len(item) == 2:
                out_k.append((int(item[0]), str(item[1])))
            else:
                raise MultimapDiagError(
                    "{}: vehicle IDs must be (scenario_seed, vehicle_id) tuples or accompanied by {}_scenario_seeds "
                    "to prevent cross-scenario vehicle ID collapse (got {!r} at index {})".format(
                        label, label, item, idx_i))
        return out_k

    nyc_vkeys = _normalize_vehicle_keys(nyc_vehicle_ids, nyc_scenario_seeds, "nyc")
    tgt_vkeys = _normalize_vehicle_keys(target_vehicle_ids, target_scenario_seeds, "target")
    feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES_V2)}

    def _extract_feature_levels(states: np.ndarray, masks: np.ndarray, v_keys: Sequence[Tuple[int, str]], f_name: str):
        f_col = feat_idx[f_name]
        slot_vals: List[float] = []
        dec_vals: List[float] = []
        by_veh: Dict[Tuple[int, str], List[float]] = defaultdict(list)
        for i in range(len(states)):
            vkey = v_keys[i]
            row_valid = [
                float(states[i, BASE_OBS_DIM + slot * ROUTE_FEAT_DIM_V2 + f_col])
                for slot in range(ROUTE_K) if masks[i, slot] > 0.5
            ]
            if not row_valid:
                continue
            slot_vals.extend(row_valid)
            dec_v = float(np.mean(row_valid))
            dec_vals.append(dec_v)
            by_veh[vkey].append(dec_v)
        veh_vals = [float(np.mean(vs)) for vs in by_veh.values() if vs]
        return (
            np.asarray(dec_vals, dtype=np.float64),
            np.asarray(veh_vals, dtype=np.float64),
            np.asarray(slot_vals, dtype=np.float64),
        )

    def _shift_metrics(ref: np.ndarray, tgt: np.ndarray, fname: str) -> Dict[str, Any]:
        if len(ref) == 0 or len(tgt) == 0:
            return {"ref_n": len(ref), "target_n": len(tgt), "flagged": False, "empty": True}
        if fname in MASK_AND_BINARY_CANDIDATE_FEATURES:
            ref_rate, tgt_rate = float(ref.mean()), float(tgt.mean())
            delta = tgt_rate - ref_rate
            return {
                "kind": "binary_or_mask",
                "ref_n": int(len(ref)), "target_n": int(len(tgt)),
                "ref_positive_rate": round(ref_rate, 6), "target_positive_rate": round(tgt_rate, 6),
                "rate_diff": round(delta, 6), "flagged": bool(abs(delta) > SHIFT_OOR_THRESHOLD),
            }
        if fname in MISSING_OR_QUALITY_FEATURES:
            ref_nz, tgt_nz = float(np.mean(ref > 0.0)), float(np.mean(tgt > 0.0))
            delta = tgt_nz - ref_nz
            return {
                "kind": "missing_or_quality_flag",
                "ref_n": int(len(ref)), "target_n": int(len(tgt)),
                "ref_nonzero_rate": round(ref_nz, 6), "target_nonzero_rate": round(tgt_nz, 6),
                "nonzero_rate_diff": round(delta, 6), "flagged": bool(abs(delta) > SHIFT_OOR_THRESHOLD),
            }
        q_lo, q_hi = (float(x) for x in np.quantile(ref, [0.005, 0.995]))
        oor = float(np.mean((tgt < q_lo) | (tgt > q_hi)))
        ref_std = float(np.std(ref))
        w1 = float(scipy_stats.wasserstein_distance(ref, tgt))
        std_w1 = (w1 / ref_std) if ref_std > 1e-9 else (0.0 if w1 <= 1e-9 else math.inf)
        flagged = bool(oor > SHIFT_OOR_THRESHOLD or std_w1 > SHIFT_WASSERSTEIN_THRESHOLD)
        res = {
            "kind": "clipped_continuous" if fname in CLIP_BOUNDS_BY_FEATURE else "continuous",
            "ref_n": int(len(ref)), "target_n": int(len(tgt)),
            "ref_mean": round(float(ref.mean()), 6), "target_mean": round(float(tgt.mean()), 6),
            "ref_q005_q995": [round(q_lo, 6), round(q_hi, 6)],
            "out_of_range_share": round(oor, 6),
            "wasserstein_1d": round(w1, 6),
            "standardized_wasserstein": round(std_w1, 6) if math.isfinite(std_w1) else None,
            "flagged": flagged,
        }
        if fname in CLIP_BOUNDS_BY_FEATURE:
            c_lo, c_hi = CLIP_BOUNDS_BY_FEATURE[fname]
            res["ref_at_lower_clip_share"] = round(float(np.mean(ref <= c_lo + 1e-6)), 6)
            res["target_at_lower_clip_share"] = round(float(np.mean(tgt <= c_lo + 1e-6)), 6)
            res["ref_at_upper_clip_share"] = round(float(np.mean(ref >= c_hi - 1e-6)), 6)
            res["target_at_upper_clip_share"] = round(float(np.mean(tgt >= c_hi - 1e-6)), 6)
        return res

    features_ordered: List[Dict[str, Any]] = []
    flagged_features: List[str] = []
    for fname in PRIORITY_CANDIDATE_FEATURES:
        r_dec, r_veh, r_slot = _extract_feature_levels(nyc_states, nyc_masks, nyc_vkeys, fname)
        t_dec, t_veh, t_slot = _extract_feature_levels(target_states, target_masks, tgt_vkeys, fname)
        dec_m = _shift_metrics(r_dec, t_dec, fname)
        veh_m = _shift_metrics(r_veh, t_veh, fname)
        slot_m = _shift_metrics(r_slot, t_slot, fname)
        is_flagged = bool(dec_m.get("flagged") or veh_m.get("flagged"))
        if is_flagged:
            flagged_features.append(fname)
        features_ordered.append({
            "feature": fname,
            "category": (
                "mask_or_binary" if fname in MASK_AND_BINARY_CANDIDATE_FEATURES else
                "missing_or_quality_flag" if fname in MISSING_OR_QUALITY_FEATURES else
                "clipped_continuous" if fname in CLIP_BOUNDS_BY_FEATURE else
                "continuous"
            ),
            "per_decision": dec_m,
            "per_vehicle": veh_m,
            "per_valid_candidate_slot": slot_m,
            "flagged": is_flagged,
        })

    nyc_k = nyc_masks.sum(axis=1)
    tgt_k = target_masks.sum(axis=1)
    eta_ff_entry = next(f for f in features_ordered if f["feature"] == "eta_ff_delta_log")
    return {
        "schema_version": ms.SCHEMA_VERSION,
        "priority_feature_order": list(PRIORITY_CANDIDATE_FEATURES),
        "severe_length_baseline_shift": bool(eta_ff_entry["flagged"]),
        "flagged_features": flagged_features,
        "valid_candidate_count": {
            "nyc_mean": round(float(nyc_k.mean()), 4) if len(nyc_k) else 0.0,
            "target_mean": round(float(tgt_k.mean()), 4) if len(tgt_k) else 0.0,
            "nyc_padding_rate": round(float(1.0 - nyc_k.mean() / ROUTE_K), 4) if len(nyc_k) else 0.0,
            "target_padding_rate": round(float(1.0 - tgt_k.mean() / ROUTE_K), 4) if len(tgt_k) else 0.0,
        },
        "features": features_ordered,
    }


# --------------------------------------------------------------------------
# Subprocess Dispatcher (Keeps libsumo Isolated in Fresh Worker Processes)
# --------------------------------------------------------------------------
def run_diag_worker_subprocess(
    mode: str,
    payload: Mapping[str, Any],
    *,
    output_root: Path = proto.MULTIMAP_ROOT,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    env = mp.multimap_worker_env(output_root)
    with tempfile.TemporaryDirectory(prefix="diag_w_", dir=env["TMPDIR"]) as tmpd:
        in_p = os.path.join(tmpd, "in.json")
        out_p = os.path.join(tmpd, "out.json")
        Path(in_p).write_text(ms.json_dumps_strict(payload, indent=None), encoding="utf-8")
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), _WORKER_FLAG, mode, in_p, out_p]
        proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise MultimapDiagError("Diag worker '{}' failed (code {}):\n{}".format(
                mode, proc.returncode, (proc.stderr or proc.stdout)[-2500:]))
        return json.loads(Path(out_p).read_text(encoding="utf-8"))


def _dispatch_internal_worker(mode: str, in_path: str, out_path: str) -> int:
    payload = json.loads(Path(in_path).read_text(encoding="utf-8"))
    handlers = {
        "e2_record": _run_e2_record_worker,
        "e3_variant": _run_e3_variant_worker,
        "shadow_f1f2": _run_shadow_f1f2_worker,
        "real_mappo_spy": _run_real_mappo_spy_worker,
    }
    if mode not in handlers:
        raise ValueError("Unknown diag worker mode {!r}".format(mode))
    res = handlers[mode](payload)
    Path(out_path).write_text(ms.json_dumps_strict(res, indent=None), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage MM-4/7 diagnostics (E1, E2, E3, Shadow Input-Shift).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--e1", action="store_true", help="Compute E1 first-layer edge-embedding RMS weight ratios")
    parser.add_argument("--output", help="Output JSON path inside runs_multimap/")
    parser.add_argument("--output-root", default=str(proto.MULTIMAP_ROOT))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [_WORKER_FLAG]:
        return _dispatch_internal_worker(argv[1], argv[2], argv[3])
    args = build_parser().parse_args(argv)
    try:
        if args.e1:
            rep = compute_e1_weight_ratios()
            if args.output:
                out_p = mp.require_inside_multimap_root(args.output, args.output_root)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                mp.write_atomic(out_p, (ms.json_dumps_strict(rep) + "\n").encode("utf-8"), args.output_root)
            for fam, fdata in sorted(rep["families"].items()):
                print("E1 {:10s}: n={}, ratio range [{:.4f}, {:.4f}], mean={:.4f}".format(
                    fam, fdata["count"], fdata["min_ratio"], fdata["max_ratio"], fdata["mean_ratio"]))
            return 0
    except (MultimapDiagError, mp.MultimapContainmentError, proto.SeedGuardError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
