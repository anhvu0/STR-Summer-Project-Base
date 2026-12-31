"""Statistical engine, paired builders, decision gates, and preflight for Phase 2 Plan v3.

Reuses frozen statistical and safety primitives from ``tools/multimap_stats.py`` and
``tools/stats_protocol.py`` without modifying any frozen module.
"""

from __future__ import annotations

import csv
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats

from tools import multimap_stats as ms
from tools import stats_protocol as sp

# --------------------------------------------------------------------------
# Locked Plan v3 Statistical Constants
# --------------------------------------------------------------------------
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20260401
PREFLIGHT_SEED = 20261230
PREFLIGHT_TRIALS = 2000
PREFLIGHT_DRAWS = 2000

H1_ALPHA = 0.025  # Per-question 5% FWER target (two-map Holm: 0.0125 / 0.025).
H2_ALPHA = 0.025  # Per-question 5% FWER target (two-map Holm: 0.0125 / 0.025).
RETENTION_ALPHA = 0.025
GUARDRAIL_ALPHA = 0.05

TRANSFER_MARGIN_S = 15.0
RETENTION_MARGIN_S = 10.0

ELIGIBLE_REPLANNERS: Tuple[str, ...] = (
    "A3", "A4-G2", "A4*-F1F2", "A4*-F1F2F3", "A3-sd", "A4*-F1F2F3-sd",
)
PRIMARY_REFERENCE = "A3-sd"
STAGE1_HEURISTICS: Tuple[str, ...] = ("A0t", "A3-sd", "A4*-F1F2-sd")
CONDITIONAL_HEURISTICS: Tuple[str, ...] = (
    "A3", "A4-G2", "A4*-F1F2", "A4*-F1F2F3", "A4*-F1F2F3-sd",
)
DESCRIPTIVE_MATCHED_SD = "A4*-F1F2-sd"

P2_QUOTAS_150: Dict[str, int] = {"M": 87, "L_2f": 42, "L_1f": 21}
P2_REPLICATES_BY_STRATUM: Dict[str, Tuple[int, ...]] = {
    "M": (0,),
    "L_2f": (0, 1, 2),
    "L_1f": (0, 1, 2),
}

VAL_SELECT_A0T_EXPECTED = 755.4828003613369
VAL_SELECT_HALT_MEAN_S = 562.0
VAL_SELECT_FLAG_MEAN_S = 530.0

# Outcome labels
TREATMENT_BENEFIT = "TREATMENT_BENEFIT"
TREATMENT_HARM = "TREATMENT_HARM"
TREATMENT_UNRESOLVED = "TREATMENT_UNRESOLVED"
RETENTION_RETAINED = "RETAINED"
RETENTION_INCONCLUSIVE = "INCONCLUSIVE_RETENTION"
RETENTION_MATERIAL_LOSS = "MATERIAL_RETENTION_LOSS"
RETENTION_SAFETY_FAILED = "SAFETY_FAILED"
RETENTION_INVALID = "INVALID"
STATUS_SKIPPED_PROTOCOL = "SKIPPED_PROTOCOL"


class Phase2StatsError(ValueError):
    """Raised when Phase 2 matrices, pairing, or statistical preconditions fail."""


# --------------------------------------------------------------------------
# Group Identity & Complete Matrix Validation
# --------------------------------------------------------------------------
def learned_group_key(recipe: str, train_seed: int, checkpoint_sha256: str) -> str:
    """Unique arm-group key separating sd/off recipes and individual checkpoints."""
    if recipe not in ("P2_F1F2_sd", "P2_F1F2_off"):
        raise Phase2StatsError("Unknown learned recipe {!r}".format(recipe))
    if isinstance(train_seed, bool) or not isinstance(train_seed, int):
        raise Phase2StatsError("train_seed must be an int, got {!r}".format(train_seed))
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) < 12:
        raise Phase2StatsError("Invalid checkpoint_sha256 {!r}".format(checkpoint_sha256))
    return "{}_s{}_{}".format(recipe, train_seed, checkpoint_sha256[:12])


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Phase2StatsError("{} must be numeric, got {!r}".format(label, value))
    val = float(value)
    if not math.isfinite(val):
        raise Phase2StatsError("{} is not finite: {!r}".format(label, value))
    return val


def validate_phase2_matrix(
    rows_by_group: Mapping[str, Sequence[Mapping[str, Any]]],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    *,
    expected_groups: Sequence[str],
    require_p2_replicates: bool = True,
    expected_group_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Validate every arm/checkpoint group independently against the frozen scenario roster.

    Rejects missing/extra groups, duplicate (scenario, replicate) keys, missing replicates,
    wrong stratum/destination, non-finite endpoints, and mixed recipe/signal-delay/checkpoint
    identities inside a single group.
    """
    missing_groups = sorted(set(expected_groups) - set(rows_by_group))
    extra_groups = sorted(set(rows_by_group) - set(expected_groups))
    if missing_groups or extra_groups:
        raise Phase2StatsError("Group set mismatch: missing={}, extra={}".format(missing_groups, extra_groups))
    if not expected_scenarios_meta:
        raise Phase2StatsError("expected_scenarios_meta must not be empty")

    expected_keys = set()
    for scen, (stratum, _dest) in expected_scenarios_meta.items():
        reps = P2_REPLICATES_BY_STRATUM[stratum] if require_p2_replicates else (0,)
        for rep in reps:
            expected_keys.add((int(scen), int(rep)))

    validated: Dict[str, List[Dict[str, Any]]] = {}
    for group in expected_groups:
        rows = list(rows_by_group[group])
        seen: set = set()
        identities: set = set()
        clean_rows: List[Dict[str, Any]] = []
        meta_req = (expected_group_metadata or {}).get(group, {})
        for idx, row in enumerate(rows):
            if row.get("problems"):
                raise Phase2StatsError("Group {} row {} has ledger problems: {}".format(group, idx, row["problems"]))
            scen = int(row["scenario_seed"])
            rep = int(row["sumo_replicate"])
            key = (scen, rep)
            if key in seen:
                raise Phase2StatsError("Group {} has duplicate (scenario, replicate)={}".format(group, key))
            if key not in expected_keys:
                raise Phase2StatsError("Group {} has unexpected (scenario, replicate)={}".format(group, key))
            seen.add(key)

            exp_stratum, exp_dest = expected_scenarios_meta[scen]
            if row.get("stratum") != exp_stratum:
                raise Phase2StatsError(
                    "Group {} scenario {} stratum={!r}, expected {!r}".format(group, scen, row.get("stratum"), exp_stratum))
            if row.get("destination") != exp_dest:
                raise Phase2StatsError(
                    "Group {} scenario {} destination={!r}, expected {!r}".format(group, scen, row.get("destination"), exp_dest))

            # Guard against mixing sd/off or different checkpoints inside one group (R2 Minor #6).
            row_id = (
                row.get("arm"),
                row.get("recipe"),
                bool(row.get("include_signal_delay", False)),
                row.get("train_seed"),
                row.get("checkpoint_sha256"),
            )
            identities.add(row_id)
            if len(identities) > 1:
                raise Phase2StatsError("Group {} mixes distinct arm/recipe/checkpoint identities: {}".format(group, identities))

            for k_req, v_req in meta_req.items():
                if row.get(k_req) != v_req:
                    raise Phase2StatsError(
                        "Group {} row {} has {}={!r}, expected {!r}".format(group, idx, k_req, row.get(k_req), v_req))

            for col in ("mean_cost", "mean_cost_ts1", "mean_cost_ts2", *ms.GUARDRAIL_NAMES):
                if col in row and row[col] is not None:
                    _require_finite(row[col], "{}.{}[{}]".format(group, col, key))
            _require_finite(row["mean_cost"], "{}.mean_cost[{}]".format(group, key))
            clean_rows.append(dict(row))

        if seen != expected_keys:
            missing_k = sorted(expected_keys - seen)[:5]
            raise Phase2StatsError("Group {} is missing {} (scenario, replicate) entries, e.g. {}".format(
                group, len(expected_keys - seen), missing_k))
        validated[group] = clean_rows
    return validated


# --------------------------------------------------------------------------
# Seed-Paired & Heuristic-Paired Record Builders
# --------------------------------------------------------------------------
def _replicate_average(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    require_p2_replicates: bool = True,
) -> Dict[int, float]:
    """Average metric across exact expected SUMO replicates within each scenario."""
    by_scen: Dict[int, Dict[int, float]] = defaultdict(dict)
    for row in rows:
        scen = int(row["scenario_seed"])
        rep = int(row["sumo_replicate"])
        if rep in by_scen[scen]:
            raise Phase2StatsError("Duplicate replicate {} for scenario {}".format(rep, scen))
        by_scen[scen][rep] = _require_finite(row[metric], "{}[s={},r={}]".format(metric, scen, rep))

    out: Dict[int, float] = {}
    for scen, (stratum, _dest) in sorted(expected_scenarios_meta.items()):
        want_reps = P2_REPLICATES_BY_STRATUM[stratum] if require_p2_replicates else (0,)
        got_reps = tuple(sorted(by_scen.get(scen, ())))
        if got_reps != want_reps:
            raise Phase2StatsError(
                "Scenario {} ({}) has replicates {}, expected {}".format(scen, stratum, got_reps, want_reps))
        out[scen] = float(math.fsum(by_scen[scen][r] for r in want_reps) / len(want_reps))
    return out


def build_seed_paired_differences(
    sd_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    off_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    metric: str,
    *,
    expected_train_seeds: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    expected_sd_ckpts: Optional[Mapping[int, str]] = None,
    expected_off_ckpts: Optional[Mapping[int, str]] = None,
    ref_factor: float = 1.0,
    require_p2_replicates: bool = True,
) -> List[sp.PairedDifference]:
    """Construct exact seed-paired differences D_{k,s} = Y_sd,k,s - ref_factor * Y_off,k,s.

    Strictly preserves training-seed pairing (never averages references across seeds) and
    rejects permuted, missing, or cross-contaminated seed/checkpoint rosters.
    """
    seeds = tuple(int(s) for s in expected_train_seeds)
    if len(set(seeds)) != len(seeds) or not seeds:
        raise Phase2StatsError("expected_train_seeds must be non-empty unique integers")
    if set(int(k) for k in sd_rows_by_seed) != set(seeds):
        raise Phase2StatsError("sd train seeds {} != expected {}".format(sorted(sd_rows_by_seed), sorted(seeds)))
    if set(int(k) for k in off_rows_by_seed) != set(seeds):
        raise Phase2StatsError("off train seeds {} != expected {}".format(sorted(off_rows_by_seed), sorted(seeds)))

    records: List[sp.PairedDifference] = []
    for tseed in seeds:
        sd_rows = list(sd_rows_by_seed[tseed])
        off_rows = list(off_rows_by_seed[tseed])
        for label, rows, want_sd, exp_ckpts in (
            ("sd", sd_rows, True, expected_sd_ckpts),
            ("off", off_rows, False, expected_off_ckpts),
        ):
            for r in rows:
                if int(r["train_seed"]) != tseed:
                    raise Phase2StatsError(
                        "{} seed bucket {} contains row with train_seed={}".format(label, tseed, r["train_seed"]))
                if bool(r.get("include_signal_delay")) != want_sd:
                    raise Phase2StatsError(
                        "{} seed {} has include_signal_delay={!r}, expected {!r}".format(
                            label, tseed, r.get("include_signal_delay"), want_sd))
                if exp_ckpts is not None and r.get("checkpoint_sha256") != exp_ckpts[tseed]:
                    raise Phase2StatsError(
                        "{} seed {} checkpoint_sha256={!r}, expected {!r}".format(
                            label, tseed, r.get("checkpoint_sha256"), exp_ckpts[tseed]))

        sd_means = _replicate_average(sd_rows, metric, expected_scenarios_meta, require_p2_replicates)
        off_means = _replicate_average(off_rows, metric, expected_scenarios_meta, require_p2_replicates)
        for scen in sorted(expected_scenarios_meta):
            stratum, dest = expected_scenarios_meta[scen]
            records.append(sp.PairedDifference(
                difference=float(sd_means[scen] - float(ref_factor) * off_means[scen]),
                stratum=stratum,
                destination=dest,
                scenario=int(scen),
                train_seed=int(tseed),
                sumo_seed=None,
            ))
    return records


def build_heuristic_paired_differences(
    cand_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    ref_rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    expected_train_seeds: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    ref_factor: float = 1.0,
    require_p2_replicates: bool = True,
) -> List[sp.PairedDifference]:
    """Construct candidate-minus-heuristic paired differences D_{k,s} = Y_k,s - ref_factor * B_s."""
    seeds = tuple(int(s) for s in expected_train_seeds)
    if set(int(k) for k in cand_rows_by_seed) != set(seeds):
        raise Phase2StatsError("candidate train seeds {} != expected {}".format(sorted(cand_rows_by_seed), sorted(seeds)))
    ref_means = _replicate_average(ref_rows, metric, expected_scenarios_meta, require_p2_replicates)
    records: List[sp.PairedDifference] = []
    for tseed in seeds:
        cand_rows = list(cand_rows_by_seed[tseed])
        for r in cand_rows:
            if int(r["train_seed"]) != tseed:
                raise Phase2StatsError("candidate bucket {} contains train_seed={}".format(tseed, r["train_seed"]))
        cand_means = _replicate_average(cand_rows, metric, expected_scenarios_meta, require_p2_replicates)
        for scen in sorted(expected_scenarios_meta):
            stratum, dest = expected_scenarios_meta[scen]
            records.append(sp.PairedDifference(
                difference=float(cand_means[scen] - float(ref_factor) * ref_means[scen]),
                stratum=stratum,
                destination=dest,
                scenario=int(scen),
                train_seed=int(tseed),
                sumo_seed=None,
            ))
    return records


# --------------------------------------------------------------------------
# Sensitivity & Cluster Concentration Diagnostics
# --------------------------------------------------------------------------
def _weighted_estimate_from_records(
    records: Sequence[sp.PairedDifference],
    weights: Mapping[str, float],
) -> Tuple[float, Dict[int, float]]:
    by_seed_stratum: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_seed_stratum[int(r.train_seed)][str(r.stratum)].append(float(r.difference))
    seed_means: Dict[int, float] = {}
    for tseed in sorted(by_seed_stratum):
        total = 0.0
        for h, w in weights.items():
            vals = by_seed_stratum[tseed].get(h, [])
            if not vals:
                raise Phase2StatsError("Missing stratum {} for train_seed {}".format(h, tseed))
            total += float(w) * (math.fsum(vals) / len(vals))
        seed_means[tseed] = total
    overall = math.fsum(seed_means.values()) / len(seed_means)
    return float(overall), seed_means


def compute_sensitivity_report(
    records: Sequence[sp.PairedDifference],
    weights: Mapping[str, float],
) -> Dict[str, Any]:
    """Per-seed means, leave-one-pair-out, destination multiplicities, N_eff, and LODO."""
    overall, seed_means = _weighted_estimate_from_records(records, weights)
    seeds = sorted(seed_means)
    vals = [seed_means[s] for s in seeds]
    between_sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0

    lopo: Dict[str, float] = {}
    if len(seeds) >= 2:
        for drop in seeds:
            kept = [seed_means[s] for s in seeds if s != drop]
            lopo[str(drop)] = float(math.fsum(kept) / len(kept))

    # Destination multiplicities and N_eff per stratum (deduplicated across training seeds).
    first_seed = seeds[0]
    first_rows = [r for r in records if int(r.train_seed) == first_seed]
    mult_by_stratum: Dict[str, Dict[str, int]] = {}
    n_eff_by_stratum: Dict[str, float] = {}
    for h in sorted(weights):
        counts = Counter(str(r.destination) for r in first_rows if str(r.stratum) == h)
        mult_by_stratum[h] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        n_sum = sum(counts.values())
        sq_sum = sum(c * c for c in counts.values())
        n_eff_by_stratum[h] = float((n_sum * n_sum) / sq_sum) if sq_sum > 0 else 0.0

    # Leave-one-destination-out (remove whole destination cluster, preserve weights).
    dests = sorted({str(r.destination) for r in first_rows})
    lodo: Dict[str, Optional[float]] = {}
    for dest in dests:
        kept_rows = [r for r in records if str(r.destination) != dest]
        try:
            est_drop, _ = _weighted_estimate_from_records(kept_rows, weights)
            lodo[dest] = est_drop
        except Phase2StatsError:
            lodo[dest] = None
    finite_lodo = [v for v in lodo.values() if v is not None]
    return {
        "overall_estimate": overall,
        "per_seed_means": {str(k): v for k, v in seed_means.items()},
        "between_seed_sd": between_sd,
        "leave_one_pair_out": lopo,
        "destination_multiplicities": mult_by_stratum,
        "effective_cluster_counts": n_eff_by_stratum,
        "leave_one_destination_out_range": (
            [float(min(finite_lodo)), float(max(finite_lodo))] if finite_lodo else None
        ),
        "leave_one_destination_out": lodo,
    }


# --------------------------------------------------------------------------
# Two-Sided H1 Inference (Paired sd - off)
# --------------------------------------------------------------------------
def _negate_estimate(est: ms.MultimapEstimate) -> ms.MultimapEstimate:
    """Exact negation of a MultimapEstimate on the exact same bootstrap draws."""
    return ms.MultimapEstimate(
        estimate=-float(est.estimate),
        recipe_ci_95=(-float(est.recipe_ci_95[1]), -float(est.recipe_ci_95[0])),
        recipe_boot_ci_95=(-float(est.recipe_boot_ci_95[1]), -float(est.recipe_boot_ci_95[0])),
        recipe_seed_t_ci_95=(
            (-float(est.recipe_seed_t_ci_95[1]), -float(est.recipe_seed_t_ci_95[0]))
            if est.recipe_seed_t_ci_95 is not None else None
        ),
        fixed_checkpoint_ci_95=(-float(est.fixed_checkpoint_ci_95[1]), -float(est.fixed_checkpoint_ci_95[0])),
        one_sided_upper_95_recipe=None,
        one_sided_upper_95_fixed=None,
        recipe_draws=-np.asarray(est.recipe_draws, dtype=np.float64),
        fixed_draws=-np.asarray(est.fixed_draws, dtype=np.float64),
        seed_means={k: -float(v) for k, v in est.seed_means.items()},
        strata_means={k: -float(v) for k, v in est.strata_means.items()},
        scenarios=est.scenarios,
        clusters=dict(est.clusters),
        training_seeds=est.training_seeds,
    )


def evaluate_two_sided_h1(
    records_by_map: Mapping[str, Optional[Sequence[sp.PairedDifference]]],
    weights_by_map: Mapping[str, Mapping[str, float]],
    *,
    ts1_records_by_map: Optional[Mapping[str, Sequence[sp.PairedDifference]]] = None,
    ts2_records_by_map: Optional[Mapping[str, Sequence[sp.PairedDifference]]] = None,
    alpha: float = H1_ALPHA,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Two-sided paired sd - off test across Map A and Map B with two-map Holm (+ optional TS1/TS2)."""
    map_keys = sorted(weights_by_map)
    if not map_keys:
        raise Phase2StatsError("weights_by_map must not be empty")
    raw_p: Dict[str, float] = {}
    per_map: Dict[str, Dict[str, Any]] = {}
    for mk in map_keys:
        recs = records_by_map.get(mk)
        if not recs:
            raw_p[mk] = 1.0
            per_map[mk] = {"valid": False, "p_two_sided": 1.0, "classification": RETENTION_INVALID}
            continue
        est = ms.estimate_paired_differences(
            recs, weights_by_map[mk], draws=draws, seed=seed, rng_tag="h1:{}:mean_cost".format(mk))
        bt_neg = ms.one_sided_boundary_test(est, 0.0)  # H0: Delta >= 0 (benefit tail)
        bt_pos = ms.one_sided_boundary_test(_negate_estimate(est), 0.0)  # H0: Delta <= 0 (harm tail)
        p_two = float(min(1.0, 2.0 * min(bt_neg.p_value, bt_pos.p_value)))
        raw_p[mk] = p_two
        entry: Dict[str, Any] = {
            "valid": True,
            **est.to_dict(),
            "p_benefit_tail": bt_neg.p_value,
            "p_benefit_boot": bt_neg.p_boot,
            "p_benefit_t": bt_neg.p_t,
            "p_harm_tail": bt_pos.p_value,
            "p_harm_boot": bt_pos.p_boot,
            "p_harm_t": bt_pos.p_t,
            "p_two_sided": p_two,
            "sensitivity": compute_sensitivity_report(recs, weights_by_map[mk]),
        }
        if ts1_records_by_map and mk in ts1_records_by_map:
            entry["ts1"] = ms.estimate_paired_differences(
                ts1_records_by_map[mk], weights_by_map[mk], draws=draws, seed=seed,
                rng_tag="h1:{}:ts1".format(mk),
            ).to_dict()
        if ts2_records_by_map and mk in ts2_records_by_map:
            entry["ts2"] = ms.estimate_paired_differences(
                ts2_records_by_map[mk], weights_by_map[mk], draws=draws, seed=seed,
                rng_tag="h1:{}:ts2".format(mk),
            ).to_dict()
        per_map[mk] = entry

    holm = ms.one_sided_holm_stepdown(raw_p, alpha=alpha)
    for mk in map_keys:
        info = per_map[mk]
        info["holm"] = holm[mk]
        if not info["valid"]:
            info["classification"] = RETENTION_INVALID
        elif holm[mk]["reject"] and info["estimate"] < 0.0:
            info["classification"] = TREATMENT_BENEFIT
        elif holm[mk]["reject"] and info["estimate"] > 0.0:
            info["classification"] = TREATMENT_HARM
        else:
            info["classification"] = TREATMENT_UNRESOLVED
    return {
        "alpha": float(alpha),
        "maps": per_map,
        "holm": holm,
    }


# --------------------------------------------------------------------------
# Free VAL-select Shared-Regression Gate (R2-H1)
# --------------------------------------------------------------------------
def evaluate_val_select_gate(
    off_eval_csv_paths: Mapping[int, Path],
    *,
    expected_a0t: float = VAL_SELECT_A0T_EXPECTED,
    halt_mean_s: float = VAL_SELECT_HALT_MEAN_S,
    flag_mean_s: float = VAL_SELECT_FLAG_MEAN_S,
    a0t_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify A0t baseline exactness and guard against shared CPU training collapse."""
    if not off_eval_csv_paths:
        raise Phase2StatsError("off_eval_csv_paths must not be empty")
    per_seed: Dict[str, Dict[str, Any]] = {}
    best_costs: List[float] = []
    problems: List[str] = []
    for tseed in sorted(off_eval_csv_paths):
        path = Path(off_eval_csv_paths[tseed])
        if not path.is_file():
            raise Phase2StatsError("Missing VAL-select CSV: {}".format(path))
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise Phase2StatsError("Empty VAL-select CSV: {}".format(path))
        a0ts = [_require_finite(float(r["baseline_mean_cost"]), "baseline_mean_cost") for r in rows]
        for val in a0ts:
            if abs(val - expected_a0t) > a0t_tol:
                problems.append("seed {} VAL-select A0t={} != {}".format(tseed, val, expected_a0t))
        # Best checkpoint row: last row where best_checkpoint_updated == 1, else min mean_cost.
        selected = [r for r in rows if int(r.get("best_checkpoint_updated", 0)) == 1]
        best_row = selected[-1] if selected else min(rows, key=lambda r: float(r["mean_cost"]))
        best_cost = _require_finite(float(best_row["mean_cost"]), "mean_cost")
        best_costs.append(best_cost)
        per_seed[str(tseed)] = {
            "selected_episode": int(best_row["episode"]),
            "best_mean_cost": best_cost,
            "baseline_mean_cost": a0ts[0],
            "eval_count": len(rows),
        }

    mean_off = float(math.fsum(best_costs) / len(best_costs))
    halt = bool(problems or mean_off > halt_mean_s)
    flagged = bool(mean_off > flag_mean_s)
    return {
        "ok": not halt,
        "halt": halt,
        "flagged": flagged,
        "off_mean_val_select_s": mean_off,
        "halt_threshold_s": float(halt_mean_s),
        "flag_threshold_s": float(flag_mean_s),
        "expected_a0t_s": float(expected_a0t),
        "problems": problems,
        "per_seed": per_seed,
    }


# --------------------------------------------------------------------------
# P2-1B Paired NYC Retention Gate
# --------------------------------------------------------------------------
def _evaluate_pooled_and_per_seed_safety(
    safety_records_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    nyc_gate_limits: Mapping[str, Any],
    load_cell: str,
    *,
    map_defects_count: int = 0,
    unexplained_events_count: int = 0,
    resolved_inspections: Sequence[str] = (),
) -> Dict[str, Any]:
    pooled_records: List[Mapping[str, Any]] = []
    per_seed: Dict[str, Dict[str, Any]] = {}
    for tseed in sorted(safety_records_by_seed):
        recs = list(safety_records_by_seed[tseed])
        pooled_records.extend(recs)
        per_seed[str(tseed)] = ms.evaluate_arm_safety(
            recs,
            nyc_gate_limits,
            load_cell,
            group_by_scenario=True,
            map_defects_count=map_defects_count,
            unexplained_events_count=unexplained_events_count,
            resolved_inspections=resolved_inspections,
        )
    pooled = ms.evaluate_arm_safety(
        pooled_records,
        nyc_gate_limits,
        load_cell,
        group_by_scenario=True,
        map_defects_count=map_defects_count,
        unexplained_events_count=unexplained_events_count,
        resolved_inspections=resolved_inspections,
    )
    return {"pooled": pooled, "per_seed": per_seed}


def evaluate_nyc_retention(
    sd_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    off_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    safety_sd_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    safety_off_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    nyc_gate_limits: Mapping[str, Any],
    weights: Mapping[str, float],
    expected_train_seeds: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    *,
    controlled: int = 450,
    margin_s: float = RETENTION_MARGIN_S,
    alpha: float = RETENTION_ALPHA,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    map_defects_count: int = 0,
    unexplained_events_count: int = 0,
    resolved_inspections: Sequence[str] = (),
    expected_sd_ckpts: Optional[Mapping[int, str]] = None,
    expected_off_ckpts: Optional[Mapping[int, str]] = None,
    require_p2_replicates: bool = True,
) -> Dict[str, Any]:
    """Paired Fixed NYC R2 retention gate following Plan v3 §5.3."""
    cost_recs = build_seed_paired_differences(
        sd_rows_by_seed, off_rows_by_seed, "mean_cost",
        expected_train_seeds=expected_train_seeds,
        expected_scenarios_meta=expected_scenarios_meta,
        expected_sd_ckpts=expected_sd_ckpts,
        expected_off_ckpts=expected_off_ckpts,
        require_p2_replicates=require_p2_replicates,
    )
    cost_est = ms.estimate_paired_differences(
        cost_recs, weights, draws=draws, seed=seed, rng_tag="nyc_retention:mean_cost")
    cost_bt = ms.one_sided_boundary_test(cost_est, margin_s)

    ts1_recs = build_seed_paired_differences(
        sd_rows_by_seed, off_rows_by_seed, "mean_cost_ts1",
        expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
        expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
        require_p2_replicates=require_p2_replicates,
    )
    ts2_recs = build_seed_paired_differences(
        sd_rows_by_seed, off_rows_by_seed, "mean_cost_ts2",
        expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
        expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
        require_p2_replicates=require_p2_replicates,
    )
    ts1_est = ms.estimate_paired_differences(ts1_recs, weights, draws=draws, seed=seed, rng_tag="nyc_retention:ts1")
    ts2_est = ms.estimate_paired_differences(ts2_recs, weights, draws=draws, seed=seed, rng_tag="nyc_retention:ts2")

    g_rules = ms.guardrail_rules(controlled)
    g_estimates: Dict[str, ms.MultimapEstimate] = {}
    g_margins: Dict[str, float] = {}
    for gname in ms.GUARDRAIL_NAMES:
        factor, margin = g_rules[gname]
        grecs = build_seed_paired_differences(
            sd_rows_by_seed, off_rows_by_seed, gname,
            expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
            expected_sd_ckpts=expected_sd_ckpts, expected_off_ckpts=expected_off_ckpts,
            ref_factor=factor, require_p2_replicates=require_p2_replicates,
        )
        g_estimates[gname] = ms.estimate_paired_differences(
            grecs, weights, draws=draws, seed=seed, rng_tag="nyc_retention:guardrail:{}".format(gname))
        g_margins[gname] = margin
    guardrails = ms.evaluate_guardrails_one_sided(g_estimates, g_margins, alpha=GUARDRAIL_ALPHA)

    safety_sd = _evaluate_pooled_and_per_seed_safety(
        safety_sd_by_seed, nyc_gate_limits, "R2",
        map_defects_count=map_defects_count, unexplained_events_count=unexplained_events_count,
        resolved_inspections=resolved_inspections,
    )
    safety_off = _evaluate_pooled_and_per_seed_safety(
        safety_off_by_seed, nyc_gate_limits, "R2",
        map_defects_count=map_defects_count, unexplained_events_count=unexplained_events_count,
        resolved_inspections=resolved_inspections,
    )

    sd_abs_ok = bool(safety_sd["pooled"]["ok"])
    off_abs_ok = bool(safety_off["pooled"]["ok"])
    g_status = guardrails["overall_guardrail_status"]
    lo_95 = float(cost_est.recipe_ci_95[0])
    hi_95 = float(cost_est.recipe_ci_95[1])

    reasons: List[str] = []
    if map_defects_count > 0 or unexplained_events_count > 0:
        reasons.append("map_or_unexplained_defect")
    if not sd_abs_ok:
        reasons.append("pooled_sd_absolute_r2_safety_failed")
    if lo_95 >= margin_s:
        reasons.append("cost_lower_95_ge_margin")
    if g_status == ms.SAFETY_FAILED:
        reasons.append("relative_guardrail_failed")

    if map_defects_count > 0 or unexplained_events_count > 0:
        classification, proceed = RETENTION_INVALID, False
    elif not sd_abs_ok:
        classification, proceed = RETENTION_SAFETY_FAILED, False
    elif lo_95 >= margin_s or g_status == ms.SAFETY_FAILED:
        classification, proceed = RETENTION_MATERIAL_LOSS, False
    elif (
        cost_est.estimate < margin_s
        and cost_bt.p_value <= alpha
        and g_status == ms.SAFETY_PASSED
        and sd_abs_ok
        and off_abs_ok
    ):
        classification, proceed = RETENTION_RETAINED, True
    else:
        classification, proceed = RETENTION_INCONCLUSIVE, True
        if not off_abs_ok:
            reasons.append("pooled_off_absolute_r2_safety_failed")
        if g_status != ms.SAFETY_PASSED:
            reasons.append("guardrails_not_established")
        if not (cost_est.estimate < margin_s and cost_bt.p_value <= alpha):
            reasons.append("cost_noninferiority_not_established")

    return {
        "classification": classification,
        "proceed_to_transfer": proceed,
        "reasons": reasons,
        "margin_s": float(margin_s),
        "alpha": float(alpha),
        "cost": {
            **cost_est.to_dict(),
            "p_boot": cost_bt.p_boot,
            "p_t": cost_bt.p_t,
            "p_value": cost_bt.p_value,
            "fixed_checkpoint_p_boot": cost_bt.fixed_checkpoint_p_boot,
        },
        "ts1": ts1_est.to_dict(),
        "ts2": ts2_est.to_dict(),
        "sensitivity": compute_sensitivity_report(cost_recs, weights),
        "guardrails": guardrails,
        "safety_sd": safety_sd,
        "safety_off": safety_off,
    }


# --------------------------------------------------------------------------
# P2-2 Staged Zero-Shot Transfer Screen & Full H2 IUT / Holm
# --------------------------------------------------------------------------
def screen_transfer_maps(
    stage1_by_map: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float = H2_ALPHA,
) -> Dict[str, Any]:
    """Joint Holm screen on q_m = max(p_A0t(0), p_A3-sd(15)) with q_m = 1 on safety failure (R2-M1)."""
    q_values: Dict[str, float] = {}
    blocking: Dict[str, List[str]] = {}
    for mk in sorted(stage1_by_map):
        info = stage1_by_map[mk]
        reasons: List[str] = []
        if not info.get("valid", True):
            reasons.append("invalid_stage1")
        if not info.get("absolute_safety_ok", False):
            reasons.append("pooled_absolute_safety_failed")
        if info.get("guardrails_status") != ms.SAFETY_PASSED:
            reasons.append("a3_sd_guardrails_{}".format(info.get("guardrails_status")))
        if not (float(info.get("delta_a0t", math.inf)) < 0.0):
            reasons.append("a0t_estimate_not_negative")
        if not (float(info.get("delta_a3_sd", math.inf)) < TRANSFER_MARGIN_S):
            reasons.append("a3_sd_estimate_ge_margin")

        if reasons:
            q_values[mk] = 1.0
        else:
            q_values[mk] = float(max(float(info["p_a0t"]), float(info["p_a3_sd"])))
        blocking[mk] = reasons

    holm = ms.one_sided_holm_stepdown(q_values, alpha=alpha)
    open_conditional = {mk: bool(holm[mk]["reject"] and not blocking[mk]) for mk in sorted(stage1_by_map)}
    for mk in sorted(stage1_by_map):
        if not open_conditional[mk] and not blocking[mk]:
            blocking[mk].append("holm_screen_not_rejected(q={:.5f},thr={:.5f})".format(
                q_values[mk], holm[mk]["threshold"]))
    return {
        "alpha": float(alpha),
        "q_values": q_values,
        "holm_screen": holm,
        "open_conditional": open_conditional,
        "blocking_reasons": blocking,
    }


def _evaluate_one_map_transfer(
    map_key: str,
    sd_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    off_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    heuristic_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    safety_sd_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    safety_off_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    nyc_gate_limits: Mapping[str, Any],
    weights: Mapping[str, float],
    expected_train_seeds: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    *,
    controlled: int = 225,
    margin_s: float = TRANSFER_MARGIN_S,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    map_defects_count: int = 0,
    unexplained_events_count: int = 0,
    resolved_inspections: Sequence[str] = (),
    require_p2_replicates: bool = True,
) -> Dict[str, Any]:
    """Compute all available transfer contrasts, guardrails, and safety for one target map."""
    comparisons: Dict[str, Dict[str, Any]] = {}
    for arm in sorted(heuristic_rows):
        recs = build_heuristic_paired_differences(
            sd_rows_by_seed, heuristic_rows[arm], "mean_cost",
            expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
            require_p2_replicates=require_p2_replicates,
        )
        est = ms.estimate_paired_differences(
            recs, weights, draws=draws, seed=seed, rng_tag="h2:{}:{}:mean_cost".format(map_key, arm))
        boundary = 0.0 if arm == "A0t" else margin_s
        bt = ms.one_sided_boundary_test(est, boundary)
        ts1_recs = build_heuristic_paired_differences(
            sd_rows_by_seed, heuristic_rows[arm], "mean_cost_ts1",
            expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
            require_p2_replicates=require_p2_replicates,
        )
        ts2_recs = build_heuristic_paired_differences(
            sd_rows_by_seed, heuristic_rows[arm], "mean_cost_ts2",
            expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
            require_p2_replicates=require_p2_replicates,
        )
        comparisons[arm] = {
            "primary": {
                **est.to_dict(),
                "boundary": boundary,
                "p_boot": bt.p_boot,
                "p_t": bt.p_t,
                "p_value": bt.p_value,
                "fixed_checkpoint_p_boot": bt.fixed_checkpoint_p_boot,
            },
            "ts1": ms.estimate_paired_differences(
                ts1_recs, weights, draws=draws, seed=seed, rng_tag="h2:{}:{}:ts1".format(map_key, arm)).to_dict(),
            "ts2": ms.estimate_paired_differences(
                ts2_recs, weights, draws=draws, seed=seed, rng_tag="h2:{}:{}:ts2".format(map_key, arm)).to_dict(),
            "sensitivity": compute_sensitivity_report(recs, weights),
        }

    # Primary relative guardrails against fixed b* = A3-sd.
    g_rules = ms.guardrail_rules(controlled)
    g_est: Dict[str, ms.MultimapEstimate] = {}
    g_margins: Dict[str, float] = {}
    for gname in ms.GUARDRAIL_NAMES:
        factor, margin = g_rules[gname]
        grecs = build_heuristic_paired_differences(
            sd_rows_by_seed, heuristic_rows[PRIMARY_REFERENCE], gname,
            expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
            ref_factor=factor, require_p2_replicates=require_p2_replicates,
        )
        g_est[gname] = ms.estimate_paired_differences(
            grecs, weights, draws=draws, seed=seed, rng_tag="h2:{}:guardrail:{}".format(map_key, gname))
        g_margins[gname] = margin
    guardrails_bstar = ms.evaluate_guardrails_one_sided(g_est, g_margins, alpha=GUARDRAIL_ALPHA)

    safety_sd = _evaluate_pooled_and_per_seed_safety(
        safety_sd_by_seed, nyc_gate_limits, "R0",
        map_defects_count=map_defects_count, unexplained_events_count=unexplained_events_count,
        resolved_inspections=resolved_inspections,
    )
    safety_off = _evaluate_pooled_and_per_seed_safety(
        safety_off_by_seed, nyc_gate_limits, "R0",
        map_defects_count=map_defects_count, unexplained_events_count=unexplained_events_count,
        resolved_inspections=resolved_inspections,
    )

    sd_abs_ok = bool(safety_sd["pooled"]["ok"])
    g_status = guardrails_bstar["overall_guardrail_status"]
    if not sd_abs_ok or g_status == ms.SAFETY_FAILED:
        safety_outcome = ms.SAFETY_FAILED
    elif g_status == ms.SAFETY_PASSED and sd_abs_ok:
        safety_outcome = ms.SAFETY_PASSED
    else:
        safety_outcome = ms.SAFETY_NOT_ESTABLISHED

    # Descriptive recovery relative to off - A3-sd gap.
    off_vs_bstar_recs = build_heuristic_paired_differences(
        off_rows_by_seed, heuristic_rows[PRIMARY_REFERENCE], "mean_cost",
        expected_train_seeds=expected_train_seeds, expected_scenarios_meta=expected_scenarios_meta,
        require_p2_replicates=require_p2_replicates,
    )
    off_vs_bstar_est = ms.estimate_paired_differences(
        off_vs_bstar_recs, weights, draws=draws, seed=seed, rng_tag="h2:{}:off_vs_bstar".format(map_key))
    sd_vs_bstar = comparisons[PRIMARY_REFERENCE]["primary"]["estimate"]
    off_gap = off_vs_bstar_est.estimate
    seconds_recovered = float(off_gap - sd_vs_bstar)
    recovery_fraction = float(seconds_recovered / off_gap) if off_gap > 0.0 else None

    has_full_eligible = all(arm in comparisons for arm in ELIGIBLE_REPLANNERS)
    if has_full_eligible:
        r_worst = max(ELIGIBLE_REPLANNERS, key=lambda a: (comparisons[a]["primary"]["estimate"], a))
        p_replanners = float(max(comparisons[a]["primary"]["p_value"] for a in ELIGIBLE_REPLANNERS))
        p_a0t = float(comparisons["A0t"]["primary"]["p_value"])
        p_iut = float(max(p_a0t, p_replanners))
    else:
        r_worst = None
        p_replanners = None
        p_a0t = float(comparisons["A0t"]["primary"]["p_value"])
        p_iut = 1.0  # Skipped conditional groups cannot reject H2.

    return {
        "map_key": map_key,
        "b_star": PRIMARY_REFERENCE,
        "r_worst": r_worst,
        "r_worst_exploratory": bool(r_worst is not None and r_worst != PRIMARY_REFERENCE),
        "has_full_eligible": has_full_eligible,
        "p_a0t_superiority": p_a0t,
        "p_replanners_noninferiority": p_replanners,
        "p_iut": p_iut,
        "comparisons": comparisons,
        "off_vs_b_star": off_vs_bstar_est.to_dict(),
        "descriptive_recovery": {
            "seconds_recovered": seconds_recovered,
            "recovery_fraction": recovery_fraction,
            "off_gap_vs_b_star_s": off_gap,
            "sd_gap_vs_b_star_s": sd_vs_bstar,
        },
        "guardrails_vs_b_star": guardrails_bstar,
        "safety_sd": safety_sd,
        "safety_off": safety_off,
        "safety_outcome": safety_outcome,
        "stage1_screen_input": {
            "valid": True,
            "absolute_safety_ok": sd_abs_ok,
            "guardrails_status": g_status,
            "delta_a0t": comparisons["A0t"]["primary"]["estimate"],
            "p_a0t": p_a0t,
            "delta_a3_sd": sd_vs_bstar,
            "p_a3_sd": comparisons[PRIMARY_REFERENCE]["primary"]["p_value"],
        },
    }


def evaluate_transfer_h2(
    per_map_data: Mapping[str, Mapping[str, Any]],
    nyc_gate_limits: Mapping[str, Any],
    weights_by_map: Mapping[str, Mapping[str, float]],
    expected_train_seeds: Sequence[int],
    expected_scenarios_meta_by_map: Mapping[str, Mapping[int, Tuple[str, str]]],
    *,
    alpha: float = H2_ALPHA,
    margin_s: float = TRANSFER_MARGIN_S,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    require_p2_replicates: bool = True,
) -> Dict[str, Any]:
    """Full H2 IUT + two-map Holm evaluation preserving exact Phase 1 precedence."""
    map_keys = sorted(weights_by_map)
    evals: Dict[str, Dict[str, Any]] = {}
    p_iut_map: Dict[str, float] = {}
    for mk in map_keys:
        md = per_map_data[mk]
        ev = _evaluate_one_map_transfer(
            mk,
            md["sd_rows_by_seed"],
            md["off_rows_by_seed"],
            md["heuristic_rows"],
            md["safety_sd_by_seed"],
            md["safety_off_by_seed"],
            nyc_gate_limits,
            weights_by_map[mk],
            expected_train_seeds,
            expected_scenarios_meta_by_map[mk],
            controlled=int(md.get("controlled", 225)),
            margin_s=margin_s,
            draws=draws,
            seed=seed,
            map_defects_count=int(md.get("map_defects_count", 0)),
            unexplained_events_count=int(md.get("unexplained_events_count", 0)),
            resolved_inspections=md.get("resolved_inspections", ()),
            require_p2_replicates=require_p2_replicates,
        )
        evals[mk] = ev
        p_iut_map[mk] = ev["p_iut"]

    holm = ms.one_sided_holm_stepdown(p_iut_map, alpha=alpha)
    final_maps: Dict[str, Dict[str, Any]] = {}
    for mk in map_keys:
        ev = evals[mk]
        h = holm[mk]
        ci_b = ev["comparisons"][PRIMARY_REFERENCE]["primary"]["recipe_ci_95"]
        lo_b = float(ci_b[0])
        if ev["has_full_eligible"] and h["reject"]:
            cost_outcome = ms.COST_NONINFERIOR
        elif (
            ev["has_full_eligible"]
            and ev["p_replanners_noninferiority"] is not None
            and float(ev["p_replanners_noninferiority"]) <= float(h["threshold"])
            and float(ev["p_a0t_superiority"]) > float(h["threshold"])
        ):
            # Exact Phase 1 precedence (tools/multimap_stats.py:1931-1934).
            cost_outcome = ms.COST_FAILED_STATIC_SUPERIORITY
        elif lo_b >= margin_s:
            cost_outcome = ms.COST_MATERIAL_DEFICIT
        elif 0.0 < lo_b < margin_s:
            cost_outcome = ms.COST_SLOWER_SIZE_UNCLEAR
        else:
            cost_outcome = ms.COST_UNRESOLVED

        transfers = bool(cost_outcome == ms.COST_NONINFERIOR and ev["safety_outcome"] == ms.SAFETY_PASSED)
        final_maps[mk] = {
            **ev,
            "holm_noninferiority": h,
            "cost_outcome": cost_outcome,
            "transfers": transfers,
            "conditional_status": "EXECUTED" if ev["has_full_eligible"] else STATUS_SKIPPED_PROTOCOL,
        }
    return {
        "alpha": float(alpha),
        "margin_s": float(margin_s),
        "holm": holm,
        "maps": final_maps,
    }


# --------------------------------------------------------------------------
# Lean Vectorized Monte Carlo Preflight (Plan v3 §6.5 / R2-C2)
# --------------------------------------------------------------------------
def _clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    alpha = 1.0 - confidence
    lo = 0.0 if k <= 0 else float(scipy_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(scipy_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _build_cluster_structure(
    multiplicities_by_stratum: Mapping[str, Sequence[int]],
    weights: Mapping[str, float],
) -> Tuple[List[Tuple[float, List[np.ndarray]]], np.ndarray, int]:
    """Map frozen destination multiplicities to contiguous scenario indices & cluster IDs."""
    struct: List[Tuple[float, List[np.ndarray]]] = []
    cluster_ids: List[int] = []
    idx = 0
    cid = 0
    for h in sorted(weights):
        clusters: List[np.ndarray] = []
        for mult in multiplicities_by_stratum[h]:
            arr = np.arange(idx, idx + int(mult), dtype=np.int64)
            clusters.append(arr)
            cluster_ids.extend([cid] * int(mult))
            idx += int(mult)
            cid += 1
        struct.append((float(weights[h]), clusters))
    return struct, np.asarray(cluster_ids, dtype=np.int64), cid


def _batched_crossed_bootstrap(
    diff_batch: np.ndarray,
    stratum_cluster_indices: Sequence[Tuple[float, Sequence[np.ndarray]]],
    *,
    draws: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized BLAS crossed-bootstrap over a batch of T trials: diff_batch shape (T, K, N).

    Returns (obs [T], seed_se [T], sampled [T, B]) matching estimate_paired_differences exactly.
    """
    t_trials, k_seeds, _ = diff_batch.shape
    stratum_seed_means = np.zeros((t_trials, k_seeds), dtype=np.float64)
    boot_seed_vals = np.zeros((draws, t_trials * k_seeds), dtype=np.float64)

    for weight, clusters in stratum_cluster_indices:
        n_c = len(clusters)
        n_h = sum(len(c) for c in clusters)
        c_lens = np.array([len(c) for c in clusters], dtype=np.float64)
        # c_sums: (T, K, C_h)
        c_sums = np.stack([diff_batch[:, :, c].sum(axis=2) for c in clusters], axis=2)
        stratum_seed_means += float(weight) * (c_sums.sum(axis=2) / float(n_h))

        # Exact multinomial cluster counts for B draws: (B, C_h)
        cnt = rng.multinomial(n_c, np.full(n_c, 1.0 / float(n_c)), size=draws).astype(np.float64)
        w_mat = (float(weight) * cnt) / (cnt @ c_lens)[:, None]  # (B, C_h)
        # (B, C_h) @ (C_h, T * K) -> (B, T * K)
        boot_seed_vals += w_mat @ c_sums.transpose(2, 0, 1).reshape(n_c, t_trials * k_seeds)

    obs = stratum_seed_means.mean(axis=1)  # (T,)
    seed_sd = np.std(stratum_seed_means, axis=1, ddof=1) if k_seeds >= 2 else np.zeros(t_trials)
    seed_se = seed_sd / math.sqrt(k_seeds) if k_seeds >= 2 else np.zeros(t_trials)

    # Seed resampling: (B, K) multinomial weights -> average over K resampled seeds
    seed_w = rng.multinomial(k_seeds, np.full(k_seeds, 1.0 / float(k_seeds)), size=draws).astype(np.float64) / float(k_seeds)
    # boot_seed_vals reshaped to (B, T, K) -> einsum('bk,btk->tb')
    sampled = np.einsum("bk,btk->tb", seed_w, boot_seed_vals.reshape(draws, t_trials, k_seeds))
    return obs, seed_se, sampled


def _boundary_p_from_batch(
    obs: np.ndarray,
    seed_se: np.ndarray,
    sampled: np.ndarray,
    boundary: float,
    k_seeds: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized (p_boot, p_t, p_max, ci_lo, ci_hi) for H0: Delta >= boundary."""
    draws = sampled.shape[1]
    shifted = sampled - obs[:, None]
    p_boot = (1.0 + np.sum(shifted <= (obs - boundary)[:, None] + 1e-12, axis=1)) / float(draws + 1)

    p_t = np.empty_like(obs)
    zero_mask = seed_se <= 1e-12
    if np.any(zero_mask):
        p_t[zero_mask] = np.where(
            obs[zero_mask] < boundary - 1e-12, 0.0,
            np.where(obs[zero_mask] > boundary + 1e-12, 1.0, 0.5),
        )
    if np.any(~zero_mask):
        t_stat = (obs[~zero_mask] - boundary) / seed_se[~zero_mask]
        p_t[~zero_mask] = scipy_stats.t.cdf(t_stat, df=k_seeds - 1)

    t_crit = float(scipy_stats.t.ppf(0.975, df=k_seeds - 1)) if k_seeds >= 2 else 0.0
    b_lo = np.quantile(sampled, 0.025, axis=1)
    b_hi = np.quantile(sampled, 0.975, axis=1)
    ci_lo = np.minimum(b_lo, obs - t_crit * seed_se)
    ci_hi = np.maximum(b_hi, obs + t_crit * seed_se)
    return p_boot, p_t, np.maximum(p_boot, p_t), ci_lo, ci_hi


def _vectorized_crossed_bootstrap_p(
    diff_matrix: np.ndarray,
    stratum_cluster_indices: Sequence[Tuple[float, Sequence[np.ndarray]]],
    boundary: float,
    *,
    draws: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float, Tuple[float, float]]:
    """Single-trial wrapper around _batched_crossed_bootstrap (tested against production estimator)."""
    obs, seed_se, sampled = _batched_crossed_bootstrap(
        diff_matrix[None, :, :], stratum_cluster_indices, draws=draws, rng=rng,
    )
    p_boot, p_t, p_max, ci_lo, ci_hi = _boundary_p_from_batch(obs, seed_se, sampled, boundary, diff_matrix.shape[0])
    return float(obs[0]), float(p_boot[0]), float(p_t[0]), float(p_max[0]), (float(ci_lo[0]), float(ci_hi[0]))


def _simulate_diff_batch(
    rng: np.random.Generator,
    t_trials: int,
    k_seeds: int,
    cluster_ids: np.ndarray,
    n_clusters: int,
    *,
    true_delta: float,
    seed_sd: float,
    cluster_sd: float,
    scen_sd: float,
    heavy_tail: bool = False,
) -> np.ndarray:
    n_scen = len(cluster_ids)
    if heavy_tail:
        s_eff = rng.standard_t(df=3, size=(t_trials, k_seeds, 1)) * (seed_sd / math.sqrt(3.0))
        c_eff = rng.standard_t(df=3, size=(t_trials, 1, n_clusters)) * (cluster_sd / math.sqrt(3.0))
        e_eff = rng.standard_t(df=3, size=(t_trials, k_seeds, n_scen)) * (scen_sd / math.sqrt(3.0))
    else:
        s_eff = rng.normal(0.0, seed_sd, size=(t_trials, k_seeds, 1))
        c_eff = rng.normal(0.0, cluster_sd, size=(t_trials, 1, n_clusters))
        e_eff = rng.normal(0.0, scen_sd, size=(t_trials, k_seeds, n_scen))
    return true_delta + s_eff + c_eff[:, :, cluster_ids] + e_eff


def _simulate_diff_matrix(
    rng: np.random.Generator,
    k_seeds: int,
    cluster_ids: np.ndarray,
    n_clusters: int,
    *,
    true_delta: float,
    seed_sd: float,
    cluster_sd: float,
    scen_sd: float,
    heavy_tail: bool = False,
) -> np.ndarray:
    return _simulate_diff_batch(
        rng, 1, k_seeds, cluster_ids, n_clusters,
        true_delta=true_delta, seed_sd=seed_sd, cluster_sd=cluster_sd, scen_sd=scen_sd, heavy_tail=heavy_tail,
    )[0]


def _two_map_holm_reject_vec(p_a: np.ndarray, p_b: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    a_first = p_a <= p_b
    r_a = np.where(a_first, p_a <= (alpha / 2.0), (p_b <= (alpha / 2.0)) & (p_a <= alpha))
    r_b = np.where(a_first, (p_a <= (alpha / 2.0)) & (p_b <= alpha), p_b <= (alpha / 2.0))
    return r_a, r_b


def run_preflight_simulation(
    cluster_mults: Mapping[str, Mapping[str, Sequence[int]]],
    weights_by_pop: Mapping[str, Mapping[str, float]],
    *,
    trials: int = PREFLIGHT_TRIALS,
    draws: int = PREFLIGHT_DRAWS,
    master_seed: int = PREFLIGHT_SEED,
    h1_alpha: float = H1_ALPHA,
    h2_alpha: float = H2_ALPHA,
    retention_alpha: float = RETENTION_ALPHA,
    k_seeds: int = 5,
    chunk_size: int = 100,
) -> Dict[str, Any]:
    """Lean batched-BLAS Monte Carlo preflight (Plan v3 §6.5 / R2-C2).

    Uses independent bootstrap resampling tables per chunk (e.g., 20 independent chunks
    of 100 trials) so 2,000 trials x 2,000 draws across all regimes finishes in seconds.
    """
    started = time.perf_counter()
    structs = {
        pop: _build_cluster_structure(cluster_mults[pop], weights_by_pop[pop])
        for pop in ("nyc", "map_a", "map_b")
    }

    def _chunks(total: int) -> List[int]:
        out, left = [], int(total)
        while left > 0:
            step = min(int(chunk_size), left)
            out.append(step)
            left -= step
        return out

    def _run_h1_chunk(rng, n_t, pop, d_true, ssd, csd, esd, ht):
        st, cids, nc = structs[pop]
        batch = _simulate_diff_batch(rng, n_t, k_seeds, cids, nc, true_delta=d_true, seed_sd=ssd, cluster_sd=csd, scen_sd=esd, heavy_tail=ht)
        obs, se, samp = _batched_crossed_bootstrap(batch, st, draws=draws, rng=rng)
        _, _, p_neg, _, _ = _boundary_p_from_batch(obs, se, samp, 0.0, k_seeds)
        _, _, p_pos, _, _ = _boundary_p_from_batch(-obs, se, -samp, 0.0, k_seeds)
        return np.minimum(1.0, 2.0 * np.minimum(p_neg, p_pos))

    def _run_h2_chunk(rng, n_t, pop, d_true, ssd, csd, esd, ht):
        st, cids, nc = structs[pop]
        batch = _simulate_diff_batch(rng, n_t, k_seeds, cids, nc, true_delta=d_true, seed_sd=ssd, cluster_sd=csd, scen_sd=esd, heavy_tail=ht)
        obs, se, samp = _batched_crossed_bootstrap(batch, st, draws=draws, rng=rng)
        _, _, p_ni, _, _ = _boundary_p_from_batch(obs, se, samp, TRANSFER_MARGIN_S, k_seeds)
        return np.where(obs < TRANSFER_MARGIN_S, p_ni, 1.0)

    null_specs = (
        ("global_null", dict(h1=(0.0, 0.0), h2=(15.0, 15.0), ssd=3.0, csd=18.0, esd=15.0, ht=False)),
        ("h1_partial_null", dict(h1=(0.0, -25.0), h2=(15.0, 15.0), ssd=3.0, csd=18.0, esd=15.0, ht=False)),
        ("h2_partial_null", dict(h1=(0.0, 0.0), h2=(15.0, -5.0), ssd=3.0, csd=18.0, esd=15.0, ht=False)),
        ("seed_dominated", dict(h1=(0.0, 0.0), h2=(15.0, 15.0), ssd=8.0, csd=6.0, esd=6.0, ht=False)),
        ("destination_dominated", dict(h1=(0.0, 0.0), h2=(15.0, 15.0), ssd=1.0, csd=35.0, esd=8.0, ht=False)),
        ("heavy_tailed_t3", dict(h1=(0.0, 0.0), h2=(15.0, 15.0), ssd=3.5, csd=18.0, esd=15.0, ht=True)),
    )

    null_results: Dict[str, Any] = {}
    max_h1_fwer = 0.0
    max_h2_fwer = 0.0
    for idx, (name, cfg) in enumerate(null_specs):
        rng = np.random.default_rng(master_seed + 1000 * (idx + 1))
        h1_false = h2_false = comb_false = 0
        for n_t in _chunks(trials):
            p1_a = _run_h1_chunk(rng, n_t, "map_a", cfg["h1"][0], cfg["ssd"], cfg["csd"], cfg["esd"], cfg["ht"])
            p1_b = _run_h1_chunk(rng, n_t, "map_b", cfg["h1"][1], cfg["ssd"], cfg["csd"], cfg["esd"], cfg["ht"])
            r1_a, r1_b = _two_map_holm_reject_vec(p1_a, p1_b, h1_alpha)
            f1 = (r1_a & (cfg["h1"][0] == 0.0)) | (r1_b & (cfg["h1"][1] == 0.0))

            p2_a = _run_h2_chunk(rng, n_t, "map_a", cfg["h2"][0], cfg["ssd"], cfg["csd"], cfg["esd"], cfg["ht"])
            p2_b = _run_h2_chunk(rng, n_t, "map_b", cfg["h2"][1], cfg["ssd"], cfg["csd"], cfg["esd"], cfg["ht"])
            r2_a, r2_b = _two_map_holm_reject_vec(p2_a, p2_b, h2_alpha)
            f2 = (r2_a & (cfg["h2"][0] >= TRANSFER_MARGIN_S)) | (r2_b & (cfg["h2"][1] >= TRANSFER_MARGIN_S))

            h1_false += int(np.sum(f1))
            h2_false += int(np.sum(f2))
            comb_false += int(np.sum(f1 | f2))

        r1, r2, rc = h1_false / float(trials), h2_false / float(trials), comb_false / float(trials)
        max_h1_fwer = max(max_h1_fwer, r1)
        max_h2_fwer = max(max_h2_fwer, r2)
        null_results[name] = {
            "trials": trials,
            "h1_fwer": r1, "h1_ci_95": list(_clopper_pearson_ci(h1_false, trials)),
            "h2_fwer": r2, "h2_ci_95": list(_clopper_pearson_ci(h2_false, trials)),
            "combined_fwer": rc, "combined_ci_95": list(_clopper_pearson_ci(comb_false, trials)),
        }

    power_specs = (
        ("h1_5s_h2_10s", dict(h1=(-5.0, -5.0), h2=(10.0, 10.0))),
        ("h1_10s_h2_5s", dict(h1=(-10.0, -10.0), h2=(5.0, 5.0))),
        ("h1_15s_h2_0s", dict(h1=(-15.0, -15.0), h2=(0.0, 0.0))),
    )
    power_results: Dict[str, Any] = {}
    for idx, (name, cfg) in enumerate(power_specs):
        rng = np.random.default_rng(master_seed + 20000 + 1000 * (idx + 1))
        h1_a = h1_b = h1_both = h2_a = h2_b = h2_both = 0
        for n_t in _chunks(trials):
            p1_a = _run_h1_chunk(rng, n_t, "map_a", cfg["h1"][0], 3.0, 18.0, 15.0, False)
            p1_b = _run_h1_chunk(rng, n_t, "map_b", cfg["h1"][1], 3.0, 18.0, 15.0, False)
            r1_a, r1_b = _two_map_holm_reject_vec(p1_a, p1_b, h1_alpha)
            h1_a += int(np.sum(r1_a))
            h1_b += int(np.sum(r1_b))
            h1_both += int(np.sum(r1_a & r1_b))

            p2_a = _run_h2_chunk(rng, n_t, "map_a", cfg["h2"][0], 3.0, 18.0, 15.0, False)
            p2_b = _run_h2_chunk(rng, n_t, "map_b", cfg["h2"][1], 3.0, 18.0, 15.0, False)
            r2_a, r2_b = _two_map_holm_reject_vec(p2_a, p2_b, h2_alpha)
            h2_a += int(np.sum(r2_a))
            h2_b += int(np.sum(r2_b))
            h2_both += int(np.sum(r2_a & r2_b))

        power_results[name] = {
            "trials": trials,
            "h1_effect_s": list(cfg["h1"]),
            "h1_power_map_a": h1_a / float(trials), "h1_power_map_b": h1_b / float(trials),
            "h1_power_both": h1_both / float(trials),
            "h2_gap_s": list(cfg["h2"]),
            "h2_power_map_a": h2_a / float(trials), "h2_power_map_b": h2_b / float(trials),
            "h2_power_both": h2_both / float(trials),
        }

    retention_results: Dict[str, Any] = {}
    st_nyc, cids_nyc, nc_nyc = structs["nyc"]
    for idx, (label, paired_ssd) in enumerate((("corr_0.5_sd7.89", 7.89), ("corr_0.0_sd11.16", 11.16))):
        rng = np.random.default_rng(master_seed + 40000 + 1000 * (idx + 1))
        retained = inconclusive = false_stop = 0
        for n_t in _chunks(trials):
            batch = _simulate_diff_batch(rng, n_t, k_seeds, cids_nyc, nc_nyc, true_delta=0.0, seed_sd=paired_ssd, cluster_sd=25.0, scen_sd=20.0)
            obs, se, samp = _batched_crossed_bootstrap(batch, st_nyc, draws=draws, rng=rng)
            _, _, p_val, ci_lo, ci_hi = _boundary_p_from_batch(obs, se, samp, RETENTION_MARGIN_S, k_seeds)
            fs = ci_lo >= RETENTION_MARGIN_S
            ret = (~fs) & (obs < RETENTION_MARGIN_S) & (p_val <= retention_alpha)
            inc = (~fs) & (~ret)
            false_stop += int(np.sum(fs))
            retained += int(np.sum(ret))
            inconclusive += int(np.sum(inc))
        retention_results[label] = {
            "trials": trials, "paired_seed_sd_s": paired_ssd,
            "retained_rate": retained / float(trials),
            "inconclusive_rate": inconclusive / float(trials),
            "false_stop_rate": false_stop / float(trials),
            "false_stop_ci_95": list(_clopper_pearson_ci(false_stop, trials)),
        }

    passed = bool(max_h1_fwer <= 0.05 and max_h2_fwer <= 0.05)
    return {
        "schema_version": 1,
        "passed": passed,
        "criterion": "Empirical point-estimate FWER <= 0.05 per confirmatory family (H1 and H2) across all 6 null regimes",
        "trials": int(trials),
        "draws": int(draws),
        "master_seed": int(master_seed),
        "h1_alpha": float(h1_alpha),
        "h2_alpha": float(h2_alpha),
        "retention_alpha": float(retention_alpha),
        "max_h1_fwer": max_h1_fwer,
        "max_h2_fwer": max_h2_fwer,
        "null_regimes": null_results,
        "power_regimes": power_results,
        "retention_parity": retention_results,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
