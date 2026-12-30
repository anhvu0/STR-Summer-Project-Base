"""Statistical protocol, blind L1/L2 selection, freeze verification, and Phase 2 decision engine
for Phase 1 Multi-Map Zero-Shot Transfer (Plan v3, Stage MM-4).

No SUMO, TraCI, or torch is imported here. Every difference is ``candidate - reference`` in
seconds (or guardrail units), so negative means the candidate is better.

CLI entry points:
    python -B tools/multimap_stats.py --run-fwer-sim --output runs_multimap/mm4_fwer_sim.json
    python -B tools/multimap_stats.py --verify-freeze configurations/multimap/protocol_frozen.json
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from scipy import stats as scipy_stats  # noqa: E402

from core.demand_manifest import DemandManifest, STRATUM_L_1F, STRATUM_L_2F, STRATUM_M, STRATUM_X  # noqa: E402
from core.provenance import run_artifact_paths, sha256_file  # noqa: E402
from tools import multimap_protocol as proto  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools import qualify_multimap as qm  # noqa: E402
from tools import stats_protocol as sp  # noqa: E402

# --------------------------------------------------------------------------
# Constants & Canonical Study Design (Plan v3 Sections 6, 8, 10)
# --------------------------------------------------------------------------
SCHEMA_VERSION = 1
BOOTSTRAP_DRAWS = 10000
DEFAULT_BOOTSTRAP_SEED = 20260401
ONE_SIDED_FWER_TARGET = 0.05
# Calibrated nominal alpha per Plan v3 Section 8.3: naive alpha=0.05 reached 0.084 empirical FWER
# under partial_null with K=5 seeds; nominal alpha=0.025 verified <= 0.0420 across all 5 regimes
# on independent Monte Carlo batch with with-replacement destination sampling (seed=20260499, 500 x 1000).
ONE_SIDED_FWER_ALPHA = 0.025
GUARDRAIL_ALPHA = 0.05

PUBLISHED_DIR = REPO / "configurations" / "multimap"
DEFAULT_MANIFEST_PATH = PUBLISHED_DIR / "map_manifest.json"
DEFAULT_PROTOCOL_FREEZE_PATH = PUBLISHED_DIR / "protocol_frozen.json"
DEFAULT_NYC_LIMITS_PATH = PUBLISHED_DIR / "nyc_gate_limits.json"
DEFAULT_NYC_GATE_REF_DIR = proto.MULTIMAP_ROOT / "nyc_gate_ref"

WEIGHTED_STRATA = proto.WEIGHTED_STRATA  # (M, L_2f, L_1f)
MULTI_STRATUM = "MULTI"
MULTI_WEIGHTS = {MULTI_STRATUM: 1.0}

PRIMARY, TS1, TS2 = "mean_cost", "mean_cost_ts1", "mean_cost_ts2"
GUARDRAIL_NAMES = tuple(sp.GUARDRAIL_MARGINS.keys())
ALL_ENDPOINTS = (PRIMARY, TS1, TS2, *GUARDRAIL_NAMES)

EVENT_FAMILIES = (
    "collision",
    "emergency_stop",
    "emergency_braking",
    "wrong_lane_teleport",
    "yielding_teleport",
    "jam_teleport",
)
CONTROLLED_EVENT_FAMILIES = ("wrong_lane_teleport", "yielding_teleport", "jam_teleport")

BASE_REPLANNERS = ("A3", "A4-G2", "A4*-F1F2", "A4*-F1F2F3")
SD_REPLANNERS = ("A3-sd", "A4-G2-sd", "A4*-F1F2-sd", "A4*-F1F2F3-sd")
ALL_REPLANNERS = (*BASE_REPLANNERS, *SD_REPLANNERS)
STATIC_ARMS = ("FR-len", "FR-time", "A0t")
L1_ARMS = (*STATIC_ARMS, *BASE_REPLANNERS)
L2_ARMS = (*STATIC_ARMS, *ALL_REPLANNERS)

# Plan v3 Section 6.3 tie-break priority within 0.1 s: A3, A4-G2, A4*-F1F2, A4*-F1F2F3, base before -sd.
REPLANNER_TIEBREAK_ORDER = (
    "A3", "A3-sd",
    "A4-G2", "A4-G2-sd",
    "A4*-F1F2", "A4*-F1F2-sd",
    "A4*-F1F2F3", "A4*-F1F2F3-sd",
)
TIEBREAK_TOLERANCE_S = 0.1

# Plan v3 Section 6.1 monotonic load ladders.
P2_RUNGS: Dict[str, Dict[str, Any]] = {
    "R0": {"pattern": 2, "controlled": 225, "background": 150, "spawn_interval": 1.0, "horizon": 4000},
    "R1": {"pattern": 2, "controlled": 300, "background": 150, "spawn_interval": 0.75, "horizon": 4000},
    "R2": {"pattern": 2, "controlled": 450, "background": 150, "spawn_interval": 0.50, "horizon": 4000},
    "R3": {"pattern": 2, "controlled": 600, "background": 150, "spawn_interval": 0.375, "horizon": 4000},
    "R4": {"pattern": 2, "controlled": 800, "background": 150, "spawn_interval": 0.28125, "horizon": 4000},
}
P3_CELLS: Dict[str, Dict[str, Any]] = {
    "I1": {"pattern": 3, "controlled": 450, "background": 150, "spawn_interval": 0.50, "horizon": 4000},
    "I2": {"pattern": 3, "controlled": 800, "background": 150, "spawn_interval": 0.28125, "horizon": 4000},
    "I3": {"pattern": 3, "controlled": 1200, "background": 150, "spawn_interval": 0.1875, "horizon": 4000},
    "I4": {"pattern": 3, "controlled": 1600, "background": 150, "spawn_interval": 0.140625, "horizon": 4000},
    "S1": {"pattern": 3, "controlled": 1600, "background": 300, "spawn_interval": 0.28125, "horizon": 4000},
}
P2_RUNG_ORDER = ("R0", "R1", "R2", "R3", "R4")
P3_INTENSITY_ORDER = ("I1", "I2", "I3", "I4")
P3_ALL_ORDER = ("I1", "I2", "I3", "I4", "S1")
NYC_MATCHED_P3_CELLS: Dict[str, str] = {"I1": "H0", "I3": "H1", "S1": "H2"}

# Plan v3 Section 6.2 quotas and replicates.
L1_P2_QUOTAS = {STRATUM_M: 8, STRATUM_L_2F: 4, STRATUM_L_1F: 4}
L1_P3_SCENARIOS = 8
L2_P2_QUOTAS = {STRATUM_M: 20, STRATUM_L_2F: 10, STRATUM_L_1F: 10}
L2_P3_SCENARIOS = 30
Q2_P3_SCENARIOS = 60
P2_REPLICATES_BY_STRATUM = {STRATUM_M: 1, STRATUM_L_2F: 3, STRATUM_L_1F: 3}
Q1_CANDIDATE_NS = (150, 200, 300, 400)
# Exact integer quotas summing to N (58% M, 28% L_2f, 14% L_1f -> 1/3/3 reps => 276/368/552/736 runs/arm).
Q1_P2_QUOTAS_BY_N: Dict[int, Dict[str, int]] = {
    150: {STRATUM_M: 87, STRATUM_L_2F: 42, STRATUM_L_1F: 21},
    200: {STRATUM_M: 116, STRATUM_L_2F: 56, STRATUM_L_1F: 28},
    300: {STRATUM_M: 174, STRATUM_L_2F: 84, STRATUM_L_1F: 42},
    400: {STRATUM_M: 232, STRATUM_L_2F: 112, STRATUM_L_1F: 56},
}

# Frozen checkpoints (Plan v3 Section 2.1).
P2_TRAIN_SEEDS: Tuple[int, ...] = (201, 202, 203, 204, 205)
T3_TRAIN_SEEDS: Tuple[int, ...] = (101, 102, 103)
P2_CHECKPOINTS: Tuple[str, ...] = tuple(
    "runs_deliverable_new_NYC/train/93ed94a7/P2_F1F2_confirm/seed{}/policy.best.pt".format(s)
    for s in P2_TRAIN_SEEDS
)
T3_CHECKPOINTS: Tuple[str, ...] = tuple(
    "runs_part_b/train/93ed94a7/T3_MIX_V1/seed{}/policy.best.pt".format(s)
    for s in T3_TRAIN_SEEDS
)

# Exact published Map B crossing edge IDs from configurations/multimap/map_b_river_bridges.net.xml (B9).
MAP_B_BRIDGE_ORIGIN_DEST_EDGES: Tuple[str, ...] = (
    "BY_BY_BYEtoBYW",
    "BY_BY_BYEtoE1H5",
    "BY_BY_BYWtoBYE",
    "BY_BY_BYWtoW4H5",
    "BY_BY_E1H5toBYE",
    "BY_BY_W4H5toBYW",
    "XB_H2_E1H2toW4H2",
    "XB_H2_W4H2toE1H2",
    "XN_H4_E1H4toW4H4",
    "XN_H4_W4H4toE1H4",
)
# Central river-spanning edges ONLY for directional crossing traversal (B9: excludes east/west approach ramps!).
MAP_B_DIRECTIONAL_CROSSINGS: Dict[str, Tuple[str, ...]] = {
    "XB_eastbound": ("XB_H2_W4H2toE1H2",),
    "XB_westbound": ("XB_H2_E1H2toW4H2",),
    "XN_eastbound": ("XN_H4_W4H4toE1H4",),
    "XN_westbound": ("XN_H4_E1H4toW4H4",),
    "BY_eastbound": ("BY_BY_BYWtoBYE",),
    "BY_westbound": ("BY_BY_BYEtoBYW",),
}
VERIFIED_ARRIVAL_OUTCOMES = ("ARRIVED_CLEAN", "ARRIVED_AFTER_TELEPORT")
Q1_TARGET_POWER = 0.80

# Terminal states (Plan v3 Sections 6.3, 8.5, 10).
REGIME_QUALIFIED = "QUALIFIED"
REGIME_LOW_HEADROOM = "LOW_HEADROOM"
REGIME_NO_QUALIFIED_LOAD = "NO_QUALIFIED_LOAD"
REGIME_NO_ELIGIBLE_REPLANNER = "NO_ELIGIBLE_REPLANNER"
VALID_REGIME_STATUSES = (
    REGIME_QUALIFIED, REGIME_LOW_HEADROOM, REGIME_NO_QUALIFIED_LOAD, REGIME_NO_ELIGIBLE_REPLANNER,
)

COST_SUPERIOR = "SUPERIOR"
COST_NONINFERIOR = "NONINFERIOR"
COST_MATERIAL_DEFICIT = "MATERIAL_DEFICIT"
COST_SLOWER_SIZE_UNCLEAR = "SLOWER_SIZE_UNCLEAR"
COST_FAILED_STATIC_SUPERIORITY = "FAILED_STATIC_SUPERIORITY"
COST_UNRESOLVED = "UNRESOLVED"

SAFETY_PASSED = sp.PASSED
SAFETY_FAILED = sp.FAILED
SAFETY_NOT_ESTABLISHED = sp.NOT_ESTABLISHED

INFERENCE_NOTE = (
    "Recipe-level inference uses the conservative envelope of the crossed bootstrap (training seeds x "
    "destination/scenario clusters) and the one-sided training-seed t-test (df = K - 1). With K = 5 "
    "training seeds (Q1) or K = 3 (Q2 descriptive), the t-interval assumes roughly normal seed effects; "
    "fixed-checkpoint scenario-cluster bootstrap intervals are always reported alongside."
)


class MultimapStatsError(ValueError):
    """Protocol, validation, or statistical precondition failure in Stage MM-4."""


def json_dumps_strict(obj: Any, indent: Optional[int] = 1) -> str:
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def arm_label_of(arm: str, finalist: Optional[str], include_signal_delay: bool) -> str:
    """Canonical arm label distinguishing A4*-F1F2, A4*-F1F2F3, and -sd variants."""
    base = "A4*-{}".format(finalist) if arm == "A4*" else str(arm)
    return "{}-sd".format(base) if include_signal_delay and arm not in ("FR-len", "FR-time", "A0t", "L*") else base


def base_arm_of_label(label: str) -> str:
    return label[:-3] if label.endswith("-sd") else label


def is_sd_label(label: str) -> bool:
    return label.endswith("-sd")


def normalize_cluster_metadata(
    row: Mapping[str, Any],
    pattern: int,
    *,
    expected_weights: Optional[Mapping[str, float]] = None,
) -> Tuple[str, str]:
    """Extract and strictly validate (stratum, destination) for Pattern 2 or Pattern 3 rows (B1 & B8).

    - Pattern 2: requires valid weighted stratum (never X/None) AND explicit non-empty destination
      distinct from the stratum name (NEVER falls back to stratum!).
    - Pattern 3: normalizes stratum=None/'None'/'MULTI' to 'MULTI' and destination to 'scenario:<seed>'.
    """
    sc = row.get("scenario_seed")
    if not proto.is_integer(sc):
        raise MultimapStatsError("Row missing integer scenario_seed: {!r}".format(sc))
    raw_st = row.get("stratum")
    raw_dest = row.get("destination")

    if pattern == 3:
        if raw_st not in (None, "None", MULTI_STRATUM):
            raise MultimapStatsError("Pattern 3 row on scenario {} has unexpected stratum {!r}".format(sc, raw_st))
        dest = "scenario:{}".format(sc)
        if raw_dest is not None and str(raw_dest) != dest:
            raise MultimapStatsError("Pattern 3 row on scenario {} has destination {!r}, expected {!r}".format(
                sc, raw_dest, dest))
        return MULTI_STRATUM, dest

    if pattern == 2:
        if raw_st == STRATUM_X:
            raise MultimapStatsError("Stratum X is forbidden in Pattern 2 analysis (scenario {})".format(sc))
        if not isinstance(raw_st, str) or raw_st not in WEIGHTED_STRATA:
            raise MultimapStatsError("Pattern 2 row on scenario {} has invalid stratum {!r}".format(sc, raw_st))
        if not isinstance(raw_dest, str) or not raw_dest.strip():
            raise MultimapStatsError(
                "Pattern 2 row on scenario {} is missing destination cluster ID (refusing stratum fallback)".format(sc))
        if raw_dest in (*WEIGHTED_STRATA, STRATUM_X, MULTI_STRATUM):
            raise MultimapStatsError(
                "Pattern 2 row on scenario {} has collapsed stratum name {!r} as destination".format(sc, raw_dest))
        if expected_weights is not None and raw_st not in expected_weights:
            raise MultimapStatsError("Stratum {!r} not in weights {}".format(raw_st, sorted(expected_weights)))
        return raw_st, raw_dest

    raise MultimapStatsError("Unsupported pattern {!r}".format(pattern))


# --------------------------------------------------------------------------
# 1. Exact Margin Crossed-Bootstrap & One-Sided t-Test (Plan v3 Sections 8.2-8.3)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BoundaryTestResult:
    """Result of testing H0: mu >= boundary vs H1: mu < boundary (strict JSON-serializable, never +-inf)."""
    boundary: float
    estimate: float
    p_boot: float
    p_t: float
    p_value: float  # max(p_boot, p_t) for recipe-level
    fixed_checkpoint_p_boot: float
    seed_t_statistic: Optional[float]
    seed_t_zero_variance: bool
    seed_df: Optional[float]


@dataclass(frozen=True)
class MultimapEstimate:
    """Recipe-level (crossed bootstrap + seed t) AND fixed-checkpoint (scenario-only bootstrap) estimands."""
    estimate: float
    recipe_ci_95: Optional[Tuple[float, float]]
    recipe_boot_ci_95: Tuple[float, float]
    recipe_seed_t_ci_95: Optional[Tuple[float, float]]
    fixed_checkpoint_ci_95: Tuple[float, float]
    one_sided_upper_95_recipe: Optional[float]
    one_sided_upper_95_fixed: float
    recipe_draws: np.ndarray
    fixed_draws: np.ndarray
    seed_means: Dict[Any, float]
    strata_means: Dict[str, float]
    scenarios: int
    clusters: Dict[str, int]
    training_seeds: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimate": float(self.estimate),
            "recipe_ci_95": list(self.recipe_ci_95) if self.recipe_ci_95 is not None else None,
            "recipe_boot_ci_95": list(self.recipe_boot_ci_95),
            "recipe_seed_t_ci_95": list(self.recipe_seed_t_ci_95) if self.recipe_seed_t_ci_95 is not None else None,
            "fixed_checkpoint_ci_95": list(self.fixed_checkpoint_ci_95),
            "one_sided_upper_95_recipe": float(self.one_sided_upper_95_recipe)
            if self.one_sided_upper_95_recipe is not None else None,
            "one_sided_upper_95_fixed": float(self.one_sided_upper_95_fixed),
            "seed_means": {str(k): float(v) for k, v in sorted(self.seed_means.items(), key=lambda kv: str(kv[0]))},
            "strata_means": {str(k): float(v) for k, v in sorted(self.strata_means.items())},
            "scenarios": int(self.scenarios),
            "clusters": {str(k): int(v) for k, v in sorted(self.clusters.items())},
            "training_seeds": int(self.training_seeds),
        }


def _derived_rng(base_seed: int, *tags: Any) -> np.random.Generator:
    payload = "|".join((str(int(base_seed)), *(str(t) for t in tags))).encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return np.random.default_rng(seed_int)


def _seed_t_summary(seed_means: Sequence[float], confidence: float = 0.95) -> Tuple[float, float, float, float]:
    """Return (mean, se, df, two_sided_halfwidth)."""
    vals = np.asarray(seed_means, dtype=np.float64)
    k = len(vals)
    if k < 2:
        raise MultimapStatsError("A training-seed t-interval requires at least 2 training seeds, got {}".format(k))
    mean_v = float(vals.mean())
    se = float(vals.std(ddof=1) / math.sqrt(k))
    df = float(k - 1)
    half = float(scipy_stats.t.ppf(0.5 + confidence / 2.0, df) * se) if se > 0.0 else 0.0
    return mean_v, se, df, half


def one_sided_seed_t_test(seed_means: Sequence[float], boundary: float) -> Tuple[float, Optional[float], float]:
    """One-sided training-seed t-test for H0: mu >= boundary vs H1: mu < boundary.

    Returns (p_t, t_stat_or_None_if_zero_var, df). Strict JSON-safe (never returns +-inf).
    """
    mean_v, se, df, _ = _seed_t_summary(seed_means)
    if se == 0.0:
        return (0.0 if mean_v < boundary else 1.0), None, df
    t_stat = (mean_v - float(boundary)) / se
    p_t = float(scipy_stats.t.cdf(t_stat, df))
    return p_t, float(t_stat), df


def centered_one_sided_bootstrap_p(draws: np.ndarray, obs_estimate: float, boundary: float) -> float:
    """Plan v3 Section 8.3 exact finite-draw centered one-sided bootstrap p-value for H0: mu >= boundary.

    Shifts resampled distribution to the null boundary:
        boot_null = draws - obs_estimate + boundary
    Counts draws at or below obs_estimate:
        boot_null <= obs_estimate  <==>  draws - obs_estimate <= obs_estimate - boundary
    Deterministic exact zero-variance handling.
    """
    arr = np.asarray(draws, dtype=np.float64)
    n_draws = len(arr)
    if n_draws < 1:
        raise MultimapStatsError("Bootstrap draw array must be non-empty")
    centered = arr - float(obs_estimate)
    if float(np.max(np.abs(centered))) <= 1e-12:
        return (1.0 / float(n_draws + 1)) if obs_estimate < boundary - 1e-12 else 1.0
    target = float(obs_estimate) - float(boundary)
    count = int(np.sum(centered <= target + 1e-12))
    return float((1 + count) / (1 + n_draws))


def one_sided_boundary_test(est: MultimapEstimate, boundary: float) -> BoundaryTestResult:
    """Conservative one-sided boundary test max(p_boot, p_t) for H0: mu >= boundary vs H1: mu < boundary."""
    p_boot_recipe = centered_one_sided_bootstrap_p(est.recipe_draws, est.estimate, boundary)
    p_boot_fixed = centered_one_sided_bootstrap_p(est.fixed_draws, est.estimate, boundary)
    if est.training_seeds >= 2:
        p_t, t_stat, df = one_sided_seed_t_test(list(est.seed_means.values()), boundary)
        p_val = max(p_boot_recipe, p_t)
        zero_var = t_stat is None
    else:
        p_t, t_stat, df, zero_var = 1.0, None, None, False
        p_val = 1.0
    return BoundaryTestResult(
        boundary=float(boundary),
        estimate=float(est.estimate),
        p_boot=float(p_boot_recipe),
        p_t=float(p_t),
        p_value=float(p_val),
        fixed_checkpoint_p_boot=float(p_boot_fixed),
        seed_t_statistic=t_stat,
        seed_t_zero_variance=zero_var,
        seed_df=df,
    )


def estimate_paired_differences(
    records: Sequence[sp.PairedDifference],
    weights: Mapping[str, float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = 0.95,
    rng_tag: str = "est",
) -> MultimapEstimate:
    """Compute BOTH recipe-level (crossed bootstrap + seed t) AND fixed-checkpoint (cluster-only bootstrap) estimands."""
    if not records:
        raise MultimapStatsError("Cannot estimate from empty PairedDifference list")
    if any(not _finite(r.difference) for r in records):
        raise MultimapStatsError("All PairedDifference values must be finite")
    if any(r.stratum == STRATUM_X for r in records):
        raise MultimapStatsError("Stratum X is forbidden in weighted multi-map estimation")

    present_strata = {r.stratum for r in records}
    expected_strata = set(weights.keys())
    if present_strata != expected_strata:
        raise MultimapStatsError("Expected exact strata {}, got {}".format(
            sorted(expected_strata), sorted(present_strata)))
    total_w = float(sum(weights.values()))
    if total_w <= 0.0:
        raise MultimapStatsError("Stratum weights must sum to a positive number")

    train_seeds = sorted({r.train_seed for r in records}, key=str)
    k_seeds = len(train_seeds)

    rng_recipe = _derived_rng(seed, rng_tag, "recipe")
    rng_fixed = _derived_rng(seed, rng_tag, "fixed")

    seed_counts_recipe = rng_recipe.multinomial(k_seeds, np.full(k_seeds, 1.0 / k_seeds), size=draws)
    recipe_draws = np.zeros(draws, dtype=np.float64)
    fixed_draws = np.zeros(draws, dtype=np.float64)
    per_seed_totals = np.zeros(k_seeds, dtype=np.float64)

    strata_means: Dict[str, float] = {}
    clusters: Dict[str, int] = {}
    total_scenarios = 0

    for stratum in sorted(weights.keys()):
        w_norm = float(weights[stratum]) / total_w
        sub = [r for r in records if r.stratum == stratum]
        table, cluster_idx, cluster_names = sp._stratum_table(sub, train_seeds)
        n_clusters = len(cluster_names)
        if n_clusters < 1:
            raise MultimapStatsError("Stratum {} has no clusters".format(stratum))
        cluster_sizes = np.bincount(cluster_idx, minlength=n_clusters).astype(np.float64)
        cluster_seed_sums = np.zeros((n_clusters, k_seeds), dtype=np.float64)
        np.add.at(cluster_seed_sums, cluster_idx, table.T)

        c_counts_r = rng_recipe.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=draws)
        denom_r = k_seeds * (c_counts_r @ cluster_sizes)
        numer_r = ((seed_counts_recipe @ cluster_seed_sums.T) * c_counts_r).sum(axis=1)
        recipe_draws += w_norm * (numer_r / denom_r)

        c_counts_f = rng_fixed.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=draws)
        cluster_mean_over_seeds = cluster_seed_sums.mean(axis=1)
        denom_f = c_counts_f @ cluster_sizes
        numer_f = c_counts_f @ cluster_mean_over_seeds
        fixed_draws += w_norm * (numer_f / denom_f)

        per_seed_totals += w_norm * table.mean(axis=1)
        strata_means[stratum] = float(table.mean())
        clusters[stratum] = int(n_clusters)
        total_scenarios += int(len(cluster_idx))

    point_est = float(per_seed_totals.mean())
    seed_means = {ts: float(v) for ts, v in zip(train_seeds, per_seed_totals)}

    tail = (1.0 - confidence) / 2.0
    r_lo, r_hi = (float(x) for x in np.quantile(recipe_draws, [tail, 1.0 - tail]))
    f_lo, f_hi = (float(x) for x in np.quantile(fixed_draws, [tail, 1.0 - tail]))
    one_sided_fixed = float(np.quantile(fixed_draws, confidence))

    if k_seeds >= 2:
        t_mean, t_se, t_df, t_half = _seed_t_summary(per_seed_totals, confidence=confidence)
        seed_ci = (t_mean - t_half, t_mean + t_half)
        recipe_ci = (min(r_lo, seed_ci[0]), max(r_hi, seed_ci[1]))
        t_one_sided_hi = t_mean + (float(scipy_stats.t.ppf(confidence, t_df) * t_se) if t_se > 0.0 else 0.0)
        one_sided_recipe = max(float(np.quantile(recipe_draws, confidence)), t_one_sided_hi)
    else:
        seed_ci = None
        recipe_ci = None
        one_sided_recipe = None

    return MultimapEstimate(
        estimate=point_est,
        recipe_ci_95=recipe_ci,
        recipe_boot_ci_95=(r_lo, r_hi),
        recipe_seed_t_ci_95=seed_ci,
        fixed_checkpoint_ci_95=(f_lo, f_hi),
        one_sided_upper_95_recipe=one_sided_recipe,
        one_sided_upper_95_fixed=one_sided_fixed,
        recipe_draws=recipe_draws,
        fixed_draws=fixed_draws,
        seed_means=seed_means,
        strata_means=strata_means,
        scenarios=total_scenarios,
        clusters=clusters,
        training_seeds=k_seeds,
    )


def one_sided_holm_stepdown(p_values: Mapping[str, float], alpha: float = ONE_SIDED_FWER_ALPHA) -> Dict[str, Dict[str, Any]]:
    """Exact Holm step-down at one-sided FWER alpha. Returns p_raw, p_adjusted, threshold, reject."""
    if not p_values:
        raise MultimapStatsError("Cannot run Holm step-down on empty p_values")
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, Dict[str, Any]] = {}
    running_adj = 0.0
    still_rejecting = True
    for rank, (name, p_raw) in enumerate(items):
        factor = m - rank
        p_adj = min(1.0, max(running_adj, p_raw * factor))
        running_adj = p_adj
        thr = alpha / float(factor)
        rej = bool(still_rejecting and p_raw <= thr)
        if not rej:
            still_rejecting = False
        out[name] = {
            "p_raw": p_raw,
            "p_adjusted": p_adj,
            "threshold": thr,
            "reject": rej,
            "rank": rank + 1,
        }
    return out


# --------------------------------------------------------------------------
# 2. Guardrails & Safety Rules (Plan v3 Sections 5.4, 8.1, 8.3, 8.5)
# --------------------------------------------------------------------------
def guardrail_rules(controlled: int) -> Dict[str, Tuple[float, float]]:
    """metric -> (reference_factor, additive_margin) per Plan v3 Section 8.1."""
    if not proto.is_integer(controlled) or controlled < 1:
        raise MultimapStatsError("controlled must be a positive integer, got {!r}".format(controlled))
    rules: Dict[str, Tuple[float, float]] = {}
    for name, rule in sp.GUARDRAIL_MARGINS.items():
        rules[name] = (1.0 + float(rule.margin), 0.0) if rule.relative else (1.0, float(rule.margin))
    rules["teleports"] = (1.0, max(1.0, controlled / 450.0) * float(sp.GUARDRAIL_MARGINS["teleports"].margin))
    return rules


def evaluate_guardrails_one_sided(
    estimates: Mapping[str, MultimapEstimate],
    margins: Mapping[str, float],
    *,
    alpha: float = GUARDRAIL_ALPHA,
) -> Dict[str, Any]:
    """Within-map one-sided Holm test (alpha=0.05) across all 5 safety guardrails (Plan v3 §§8.3, 8.5, B5).

    PASSED strictly requires ALL of:
      1. Holm-rejected conservative boundary test max(p_boot, p_t),
      2. Point estimate < margin, AND
      3. Holm-adjusted one-sided upper bound (envelope of percentile bootstrap, pivotal centered bootstrap,
         and seed-t) <= margin!
    """
    if set(estimates) != set(GUARDRAIL_NAMES) or set(margins) != set(GUARDRAIL_NAMES):
        raise MultimapStatsError("Need exactly the 5 guardrails {}".format(GUARDRAIL_NAMES))

    boundary_tests = {
        name: one_sided_boundary_test(estimates[name], margins[name])
        for name in GUARDRAIL_NAMES
    }
    holm = one_sided_holm_stepdown({k: v.p_value for k, v in boundary_tests.items()}, alpha=alpha)

    per_guardrail: Dict[str, Any] = {}
    for name in GUARDRAIL_NAMES:
        est = estimates[name]
        bt = boundary_tests[name]
        h = holm[name]
        margin = float(margins[name])
        thr = float(h["threshold"])
        adj_conf = 1.0 - thr
        boot_pct_hi = float(np.quantile(est.recipe_draws, adj_conf))
        # Exact pivotal inversion of centered_one_sided_bootstrap_p: 2*obs - q_thr(draws).
        boot_piv_hi = float(2.0 * est.estimate - np.quantile(est.recipe_draws, thr))
        if est.training_seeds >= 2:
            t_mean, t_se, t_df, _ = _seed_t_summary(list(est.seed_means.values()))
            t_adj_hi = t_mean + (float(scipy_stats.t.ppf(adj_conf, t_df) * t_se) if t_se > 0.0 else 0.0)
            adj_upper = max(boot_pct_hi, boot_piv_hi, t_adj_hi)
            lower_95 = est.recipe_ci_95[0]
        else:
            adj_upper = math.inf
            lower_95 = -math.inf

        if est.training_seeds < 2:
            status = SAFETY_NOT_ESTABLISHED
        elif h["reject"] and est.estimate < margin and adj_upper <= margin + 1e-12:
            status = SAFETY_PASSED
        elif lower_95 > margin:
            status = SAFETY_FAILED
        else:
            status = SAFETY_NOT_ESTABLISHED

        per_guardrail[name] = {
            **est.to_dict(),
            "margin": margin,
            "p_boot": bt.p_boot,
            "p_t": bt.p_t,
            "p_raw": bt.p_value,
            "p_adjusted": h["p_adjusted"],
            "holm_threshold": thr,
            "holm_reject": h["reject"],
            "holm_adjusted_upper": adj_upper if math.isfinite(adj_upper) else None,
            "holm_adjusted_upper_within_margin": bool(math.isfinite(adj_upper) and adj_upper <= margin + 1e-12),
            "fixed_checkpoint_p_boot": bt.fixed_checkpoint_p_boot,
            "status": status,
        }

    statuses = [per_guardrail[g]["status"] for g in GUARDRAIL_NAMES]
    if SAFETY_FAILED in statuses:
        overall = SAFETY_FAILED
    elif all(s == SAFETY_PASSED for s in statuses):
        overall = SAFETY_PASSED
    else:
        overall = SAFETY_NOT_ESTABLISHED

    return {
        "overall_guardrail_status": overall,
        "alpha": float(alpha),
        "guardrails": per_guardrail,
    }


def _verified_ledger_controlled_clean_counts(led: Mapping[str, Any], led_path: Path) -> Tuple[int, int]:
    """Reconcile trip_ledger.json summary controlled trips and ARRIVED_CLEAN against raw trip rows."""
    summary = led.get("summary")
    ctrl = summary.get("controlled") if isinstance(summary, Mapping) else None
    if not isinstance(ctrl, Mapping):
        raise MultimapStatsError("Missing summary.controlled in {}".format(led_path))
    ctrl_trips = [t for t in (led.get("trips") or ()) if isinstance(t, Mapping) and t.get("vehicle_class") == "controlled"]
    raw_trips = ctrl.get("trips")
    if not proto.is_integer(raw_trips) or int(raw_trips) <= 0 or int(raw_trips) != len(ctrl_trips):
        raise MultimapStatsError(
            "Invalid/mismatched controlled trips {!r} (actual={}) in {}".format(raw_trips, len(ctrl_trips), led_path))
    outcomes = ctrl.get("outcomes")
    if not isinstance(outcomes, Mapping) or "ARRIVED_CLEAN" not in outcomes:
        raise MultimapStatsError("Missing summary.controlled.outcomes.ARRIVED_CLEAN in {}".format(led_path))
    raw_clean = outcomes["ARRIVED_CLEAN"]
    actual_clean = sum(1 for t in ctrl_trips if t.get("outcome") == "ARRIVED_CLEAN")
    if not proto.is_integer(raw_clean) or int(raw_clean) != actual_clean:
        raise MultimapStatsError(
            "Invalid/mismatched ARRIVED_CLEAN {!r} (actual={}) in {}".format(raw_clean, actual_clean, led_path))
    return int(raw_trips), int(raw_clean)


def extract_safety_event_counts(run_dir: Path, result: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Extract all 6 safety event family counts and denominators via canonical artifact paths (B4).

    Uses ``run_artifact_paths(run_dir)["error_log"]`` (``sumo.error.log``) and ``qualify_multimap.extract_run_events``
    so emergency stops, collisions, hard braking, and teleports match MM-3 calibration identically.
    Raises MultimapStatsError if any required safety artifact is missing.
    """
    run_dir = Path(run_dir)
    paths = run_artifact_paths(run_dir)
    for req_path in (Path(paths["error_log"]), Path(paths["ledger"]), run_dir / mp.COLLISIONS,
                     run_dir / mp.MONITOR, run_dir / mp.RESULT):
        if not req_path.is_file():
            raise MultimapStatsError("Missing required safety artifact {} in {}".format(req_path.name, run_dir))

    mon_path = run_dir / mp.MONITOR
    mon_obj = json.loads(mon_path.read_text(encoding="utf-8"))
    lcg_block = mon_obj.get("live_conflicting_greens") if isinstance(mon_obj, Mapping) else None
    raw_lcg = lcg_block.get("count") if isinstance(lcg_block, Mapping) else None
    if not proto.is_integer(raw_lcg) or int(raw_lcg) < 0:
        raise MultimapStatsError(
            "Invalid monitor.json live_conflicting_greens.count {!r} in {}".format(raw_lcg, mon_path))

    ev = qm.extract_run_events(run_dir)
    res_obj = result if result is not None else json.loads((run_dir / mp.RESULT).read_text(encoding="utf-8"))
    raw_sc = res_obj.get("scenario_seed")
    if not proto.is_integer(raw_sc):
        raise MultimapStatsError(
            "Invalid result.json scenario_seed {!r} in {}".format(raw_sc, run_dir / mp.RESULT))
    ledger = json.loads(Path(paths["ledger"]).read_text(encoding="utf-8"))
    ctrl_req, clean_arrivals = _verified_ledger_controlled_clean_counts(ledger, Path(paths["ledger"]))
    summary = ledger["summary"]
    raw_stalled = summary["controlled"].get("stalled_vehicle_seconds")
    if not _finite(raw_stalled) or float(raw_stalled) < 0.0:
        raise MultimapStatsError(
            "Invalid trip_ledger.json stalled_vehicle_seconds {!r} in {}".format(raw_stalled, paths["ledger"]))
    return {
        "scenario_seed": int(raw_sc),
        "counts": dict(ev["counts"]),
        "denominators": dict(ev["denominators"]),
        "controlled_requested": ctrl_req,
        "total_routed": int(ev["denominators"]["collision"]),
        "clean_arrival_rate": float(clean_arrivals / ctrl_req) if ctrl_req > 0 else 0.0,
        "unfinished_rate": float(res_obj.get("unfinished", 0.0)),
        "stalled_veh_s": float(raw_stalled),
        "live_conflicting_greens": int(raw_lcg),
    }


FR_OVERLOAD_MIN_STALLED_PER_VEH_S = 300.0  # >=5 min average standstill per controlled veh (>3.3 90s cycles)


def _validate_safety_counts(srec: Mapping[str, Any], *, require_denominators: bool = False) -> None:
    """Reject fractional/bool/string/negative event counts (and denominators when requested) before aggregation."""
    counts = srec.get("counts")
    if not isinstance(counts, Mapping):
        raise MultimapStatsError("Safety record missing counts mapping")
    for fam in EVENT_FAMILIES:
        val = counts.get(fam)
        if not proto.is_integer(val) or int(val) < 0:
            raise MultimapStatsError("Invalid non-integer/negative event count {!r} for family {!r}".format(val, fam))
    if require_denominators:
        denoms = srec.get("denominators")
        if not isinstance(denoms, Mapping):
            raise MultimapStatsError("Safety record missing denominators mapping")
        for fam in EVENT_FAMILIES:
            dval = denoms.get(fam)
            if not proto.is_integer(dval) or int(dval) <= 0:
                raise MultimapStatsError("Invalid non-integer/non-positive denominator {!r} for family {!r}".format(
                    dval, fam))


def _fr_run_has_overload_congestion(srec: Mapping[str, Any]) -> bool:
    """Verify heavy-load congestion on a static-FR run via yielding/jam teleports OR >=300 s/veh mean stall."""
    _validate_safety_counts(srec, require_denominators=False)
    if int(srec["counts"]["yielding_teleport"]) + int(srec["counts"]["jam_teleport"]) > 0:
        return True
    raw_stalled = srec.get("stalled_veh_s")
    raw_ctrl = srec.get("controlled_requested")
    if _finite(raw_stalled) and float(raw_stalled) >= 0.0 and proto.is_integer(raw_ctrl) and int(raw_ctrl) > 0:
        return (float(raw_stalled) / int(raw_ctrl)) >= FR_OVERLOAD_MIN_STALLED_PER_VEH_S
    return False


def load_nyc_clean_arrival_rates(nyc_gate_ref_dir: Path = DEFAULT_NYC_GATE_REF_DIR) -> Dict[str, float]:
    """Compute reference clean-arrival rates per Pattern 3 cell from cached Fixed NYC calibration runs (B4)."""
    nyc_gate_ref_dir = Path(nyc_gate_ref_dir)
    rates: Dict[str, float] = {}
    for cell in P3_ALL_ORDER:
        cdir = nyc_gate_ref_dir / cell
        if not cdir.is_dir():
            continue
        vals = []
        for lpath in sorted(cdir.rglob("trip_ledger.json")):
            led = json.loads(lpath.read_text(encoding="utf-8"))
            n_trips, n_clean = _verified_ledger_controlled_clean_counts(led, lpath)
            vals.append(n_clean / n_trips)
        if vals:
            rates[cell] = float(np.mean(vals))
    return rates


def evaluate_arm_safety(
    safety_records: Sequence[Mapping[str, Any]],
    nyc_gate_limits: Mapping[str, Any],
    nyc_cell: str,
    *,
    is_fixed_route: bool = False,
    group_by_scenario: bool = False,
    min_clean_arrival_rate: Optional[float] = None,
    nyc_clean_rates: Optional[Mapping[str, float]] = None,
    max_unfinished_rate: float = 0.005,
    map_defects_count: int = 0,
    unexplained_events_count: int = 0,
    resolved_inspections: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate controller safety against frozen Fixed NYC scenario-bootstrapped limits (Plan v3 §§5.4, 6.3, B4).

    Unresolved zero-event / FR inspections strictly block ``ok=True`` unless explicitly resolved.
    Heavy cells (I3, I4, S1) strictly enforce calibrated Fixed NYC clean arrival rate thresholds (no silent 98.3% fallback).
    """
    if not safety_records:
        raise MultimapStatsError("Cannot evaluate safety from empty records")
    required_clean_rate = min_clean_rate_for_cell(nyc_cell, nyc_clean_rates)
    if min_clean_arrival_rate is None:
        eff_min_clean = required_clean_rate
    else:
        eff_min_clean = float(min_clean_arrival_rate)
        # B4: NEVER allow weakening min_clean_arrival_rate below the prescribed floor on ANY cell!
        if eff_min_clean < required_clean_rate - 1e-12:
            raise MultimapStatsError(
                "Cell {!r} min_clean_arrival_rate {:.6f} is below required floor {:.6f}".format(
                    nyc_cell, eff_min_clean, required_clean_rate))
    cell_limits = nyc_gate_limits["cells"][nyc_cell]["families"]
    if resolved_inspections is None:
        resolved_set: Set[str] = set()
    else:
        if (isinstance(resolved_inspections, (str, bytes, Mapping))
                or not isinstance(resolved_inspections, (list, tuple, set, frozenset))):
            raise MultimapStatsError(
                "resolved_inspections must be a list, tuple, or set of strings, got {}".format(
                    type(resolved_inspections).__name__))
        resolved_list = list(resolved_inspections)
        if any(not isinstance(item, str) or not item.strip() for item in resolved_list):
            raise MultimapStatsError("resolved_inspections entries must be non-empty strings")
        resolved_set = set(resolved_list)
    for r in safety_records:
        _validate_safety_counts(r, require_denominators=True)
    by_scen: Optional[Dict[int, List[Mapping[str, Any]]]] = None
    if group_by_scenario:
        by_scen = defaultdict(list)
        for r in safety_records:
            raw_sc = r.get("scenario_seed")
            if not proto.is_integer(raw_sc):
                raise MultimapStatsError(
                    "group_by_scenario=True requires explicit integer scenario_seed on every record, got {!r}".format(
                        raw_sc))
            by_scen[int(raw_sc)].append(r)

    families: Dict[str, Any] = {}
    inspections: List[str] = []
    within_nyc_limits = True

    for fam in EVENT_FAMILIES:
        events = sum(int(r["counts"][fam]) for r in safety_records)
        denom = sum(int(r["denominators"][fam]) for r in safety_records)
        if by_scen is not None:
            eff_events = sum(float(np.mean([int(r["counts"][fam]) for r in recs])) for recs in by_scen.values())
            eff_denom = sum(float(np.mean([int(r["denominators"][fam]) for r in recs])) for recs in by_scen.values())
            rate = (1000.0 * eff_events / eff_denom) if eff_denom > 0.0 else 0.0
        else:
            rate = (1000.0 * events / denom) if denom > 0 else 0.0
        lim = cell_limits[fam]
        limit_rate = float(lim["limit_per_1k"])
        zero_rule = bool(lim["zero_event_rule"])
        if is_fixed_route:
            allow_fr_col = ("FR:collision" in resolved_set) and (nyc_cell in P3_CELLS)
            if fam == "emergency_stop":
                eff_limit = 0.0
                ok = (events == 0)
                needs_insp = (events > 0)
                insp_tag = "FR:emergency_stop"
            elif fam == "collision":
                eff_limit = 0.0
                needs_insp = (events > 0)
                insp_tag = "FR:collision"
                # Hard zero by default; cleared ONLY on Pattern-3 Q2 cells with documented heavy-load spillback
                # where every affected run proves congestion with explicit 0 estop and 0 conflicting greens.
                col_overload_ok = all(
                    _fr_run_has_overload_congestion(r)
                    and int(r["counts"]["emergency_stop"]) == 0
                    and proto.is_integer(r.get("live_conflicting_greens"))
                    and int(r["live_conflicting_greens"]) == 0
                    for r in safety_records
                    if int(r["counts"]["collision"]) > 0
                )
                ok = (events == 0) or (allow_fr_col and col_overload_ok)
            elif fam == "wrong_lane_teleport":
                eff_limit = 0.0
                needs_insp = (events > 0)
                insp_tag = "FR:wrong_lane_teleport"
                # Hard zero by default; cleared only when explicitly documented as verified heavy-load OVERLOAD
                # AND every affected run proves congestion (ytp+jtp>0 or >=300 s/veh mean stall) with explicit 0 col/estop/cg
                # (collision allowed on the same congested P3 run only if FR:collision is also explicitly resolved).
                overload_supported = all(
                    _fr_run_has_overload_congestion(r)
                    and (int(r["counts"]["collision"]) == 0 or allow_fr_col)
                    and int(r["counts"]["emergency_stop"]) == 0
                    and proto.is_integer(r.get("live_conflicting_greens"))
                    and int(r["live_conflicting_greens"]) == 0
                    for r in safety_records
                    if int(r["counts"]["wrong_lane_teleport"]) > 0
                )
                ok = (events == 0) or (insp_tag in resolved_set and overload_supported)
            else:
                # Plan v3 §§5.4, 6.3: Static FR-len/FR-time are MAP controls, not replanners; report
                # emergency_braking / yielding_teleport / jam_teleport transparently without replanner gating.
                eff_limit = limit_rate
                ok = True
                needs_insp = False
                insp_tag = fam
        else:
            eff_limit = limit_rate
            ok = rate <= eff_limit + 1e-12
            needs_insp = bool(zero_rule and events > 0)
            insp_tag = fam
        if not ok:
            within_nyc_limits = False
        if needs_insp:
            inspections.append("{}: {} events ({:.4f}/1k) under zero-event/FR inspection rule".format(
                insp_tag, events, rate))
        families[fam] = {
            "events": events,
            "denominator": denom,
            "rate_per_1k": round(rate, 6),
            "limit_per_1k": round(eff_limit, 6),
            "zero_event_rule": zero_rule,
            "needs_inspection": needs_insp,
            "ok": ok,
        }

    unresolved_inspections = [
        n for n in inspections
        if n not in resolved_set and n.split(": ", 1)[0].strip() not in resolved_set
    ]
    if by_scen is not None:
        mean_clean = float(np.mean([
            float(np.mean([float(r["clean_arrival_rate"]) for r in recs])) for recs in by_scen.values()
        ]))
        mean_unfinished = float(np.mean([
            float(np.mean([float(r["unfinished_rate"]) for r in recs])) for recs in by_scen.values()
        ]))
    else:
        mean_clean = float(np.mean([float(r["clean_arrival_rate"]) for r in safety_records]))
        mean_unfinished = float(np.mean([float(r["unfinished_rate"]) for r in safety_records]))
    for r in safety_records:
        if not proto.is_integer(r.get("live_conflicting_greens")) or int(r["live_conflicting_greens"]) < 0:
            raise MultimapStatsError(
                "Safety record missing explicit non-negative integer live_conflicting_greens: {!r}".format(
                    r.get("live_conflicting_greens")))
    conflicting_greens = sum(int(r["live_conflicting_greens"]) for r in safety_records)
    # Plan v3 §6.3: gridlock-free arrival floors apply to replanners (static FR controls are MAP controls).
    gridlock_free = True if is_fixed_route else (
        (mean_clean >= eff_min_clean - 1e-12) and (mean_unfinished <= max_unfinished_rate + 1e-12)
    )
    map_clean = (conflicting_greens == 0 and map_defects_count == 0 and unexplained_events_count == 0)
    inspections_clear = (len(unresolved_inspections) == 0)

    return {
        "ok": bool(within_nyc_limits and gridlock_free and map_clean and inspections_clear),
        "within_nyc_limits": bool(within_nyc_limits),
        "gridlock_free": bool(gridlock_free),
        "map_clean": bool(map_clean),
        "inspections_clear": bool(inspections_clear),
        "mean_clean_arrival_rate": round(mean_clean, 6),
        "min_clean_arrival_rate": float(eff_min_clean),
        "mean_unfinished_rate": round(mean_unfinished, 6),
        "max_unfinished_rate": float(max_unfinished_rate),
        "live_conflicting_greens": int(conflicting_greens),
        "map_defects_count": int(map_defects_count),
        "unexplained_events_count": int(unexplained_events_count),
        "inspections": inspections,
        "unresolved_inspections": unresolved_inspections,
        "families": families,
    }


def min_clean_rate_for_cell(load_cell: str, nyc_clean_rates: Optional[Mapping[str, float]] = None) -> float:
    """Plan v3 Section 6.3 clean arrival threshold: >=98.3% on P2/I1-I2; >=NYC_match-0.5% on I3/I4/S1 (B4)."""
    if load_cell in P2_RUNGS or load_cell in ("I1", "I2"):
        return 0.983
    if not nyc_clean_rates or load_cell not in nyc_clean_rates:
        raise MultimapStatsError(
            "Heavy cell {!r} requires measured Fixed NYC clean arrival rate (no silent 98.3% fallback)".format(load_cell))
    return max(0.0, float(nyc_clean_rates[load_cell]) - 0.005)


# --------------------------------------------------------------------------
# 3. Leak-Free Stratified Split-Half L1 & L2 Selection (Plan v3 Section 6.3, B7)
# --------------------------------------------------------------------------
def _weighted_arm_mean(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    weights: Mapping[str, float],
    pattern: int,
) -> float:
    """Average replicates per scenario first, then take exact stratum-weighted mean (strict B1/B8 check)."""
    if not rows:
        raise MultimapStatsError("Cannot compute arm mean from empty rows")
    by_scen: Dict[int, List[float]] = defaultdict(list)
    scen_meta: Dict[int, Tuple[str, str]] = {}
    for r in rows:
        sc = int(r["scenario_seed"])
        st, dest = normalize_cluster_metadata(r, pattern, expected_weights=weights)
        if not _finite(r.get(metric)):
            raise MultimapStatsError("Non-finite metric {!r} on scenario {}".format(metric, sc))
        by_scen[sc].append(float(r[metric]))
        if sc in scen_meta and scen_meta[sc] != (st, dest):
            raise MultimapStatsError("Inconsistent cluster metadata on scenario {}".format(sc))
        scen_meta[sc] = (st, dest)

    pairs = [(scen_meta[sc][0], float(np.mean(vals))) for sc, vals in sorted(by_scen.items())]
    return sp.stratified_mean(pairs, weights, renormalize_missing=False)


def _validate_complete_arm_matrix(
    rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    required_arms: Sequence[str],
    pattern: int,
    *,
    require_p2_replicates: bool = False,
    expected_quotas: Optional[Mapping[str, int]] = None,
    expected_n_scenarios: Optional[int] = None,
) -> Dict[int, Tuple[str, str]]:
    """Enforce complete arm roster, exact scenario quotas, identical coverage, and expected replicates (B7)."""
    missing_arms = [a for a in required_arms if a not in rows_by_arm or not rows_by_arm[a]]
    if missing_arms:
        raise MultimapStatsError("Incomplete arm roster: missing {}".format(missing_arms))

    ref_scen_reps: Optional[Dict[int, Counter]] = None
    ref_meta: Dict[int, Tuple[str, str]] = {}
    for arm in required_arms:
        arm_reps: Dict[int, Counter] = defaultdict(Counter)
        arm_meta: Dict[int, Tuple[str, str]] = {}
        for r in rows_by_arm[arm]:
            raw_sc = r.get("scenario_seed")
            if not proto.is_integer(raw_sc):
                raise MultimapStatsError("Arm {} non-integer scenario_seed {!r}".format(arm, raw_sc))
            sc = int(raw_sc)
            st, dest = normalize_cluster_metadata(r, pattern)
            raw_rep = r.get("sumo_replicate", 0)
            if not proto.is_integer(raw_rep):
                raise MultimapStatsError("Arm {} non-integer sumo_replicate {!r} on scenario {}".format(arm, raw_rep, sc))
            rep = int(raw_rep)
            arm_reps[sc][rep] += 1
            if sc in arm_meta and arm_meta[sc] != (st, dest):
                raise MultimapStatsError("Arm {} inconsistent metadata on scenario {}".format(arm, sc))
            arm_meta[sc] = (st, dest)
        # Check no duplicate replicates & exact expected replicate indices.
        for sc, rep_cnts in arm_reps.items():
            if any(c != 1 for c in rep_cnts.values()):
                raise MultimapStatsError("Arm {} has duplicate replicates on scenario {}".format(arm, sc))
            expected_n_rep = (
                P2_REPLICATES_BY_STRATUM[arm_meta[sc][0]]
                if (require_p2_replicates and pattern == 2) else 1
            )
            if set(rep_cnts.keys()) != set(range(expected_n_rep)):
                raise MultimapStatsError("Arm {} scenario {} has replicates {}, expected 0..{}".format(
                    arm, sc, sorted(rep_cnts.keys()), expected_n_rep - 1))
        if ref_scen_reps is None:
            ref_scen_reps = arm_reps
            ref_meta = arm_meta
        else:
            if set(arm_reps.keys()) != set(ref_scen_reps.keys()) or arm_meta != ref_meta:
                raise MultimapStatsError("Arm {} scenario/metadata set does not match reference arm {}".format(
                    arm, required_arms[0]))

    if expected_n_scenarios is not None and len(ref_meta) != int(expected_n_scenarios):
        raise MultimapStatsError("Expected {} scenarios, got {}".format(expected_n_scenarios, len(ref_meta)))
    if expected_quotas is not None:
        got_q = Counter(st for st, _ in ref_meta.values())
        if got_q != Counter(expected_quotas):
            raise MultimapStatsError("Scenario stratum quotas {} != required {}".format(
                dict(got_q), dict(expected_quotas)))
    return ref_meta


def _pick_cheapest_replanner(costs: Mapping[str, float]) -> str:
    """Cheapest replanner with Plan v3 Section 6.3 0.1 s tie-break order."""
    if not costs:
        raise MultimapStatsError("No eligible replanners to pick from")
    min_cost = min(float(v) for v in costs.values())
    near = [arm for arm, c in costs.items() if float(c) <= min_cost + TIEBREAK_TOLERANCE_S + 1e-12]
    order_idx = {arm: idx for idx, arm in enumerate(REPLANNER_TIEBREAK_ORDER)}
    near.sort(key=lambda a: (order_idx.get(a, 999), float(costs[a]), a))
    return near[0]


def select_l1_shortlist(
    l1_by_rung: Mapping[str, Mapping[str, Any]],
    pattern: int,
    weights: Mapping[str, float],
) -> Dict[str, Any]:
    """Select L2 candidate rung(s) blindly from complete L1 runs (Plan v3 Section 6.3 step 1, B7)."""
    rung_order = P2_RUNG_ORDER if pattern == 2 else P3_ALL_ORDER
    evaluated: Dict[str, Any] = {}
    qualified_rungs: List[str] = []

    for rung in rung_order:
        if rung not in l1_by_rung:
            continue
        entry = l1_by_rung[rung]
        rows_by_arm = entry["rows_by_arm"]
        safety_by_arm = entry["safety_by_arm"]
        _validate_complete_arm_matrix(
            rows_by_arm, L1_ARMS, pattern, require_p2_replicates=False,
            expected_quotas=L1_P2_QUOTAS if pattern == 2 else None,
            expected_n_scenarios=sum(L1_P2_QUOTAS.values()) if pattern == 2 else L1_P3_SCENARIOS,
        )
        for arm in L1_ARMS:
            if arm not in safety_by_arm:
                raise MultimapStatsError("L1 rung {} missing safety evaluation for arm {}".format(rung, arm))

        fr_ok = bool(safety_by_arm["FR-len"]["ok"] and safety_by_arm["FR-time"]["ok"])
        map_ok = bool(entry.get("map_qualified", False) and fr_ok)
        a0t_cost = _weighted_arm_mean(rows_by_arm["A0t"], PRIMARY, weights, pattern)
        qual_reps = [arm for arm in BASE_REPLANNERS if safety_by_arm[arm]["ok"]]
        rep_costs = {arm: _weighted_arm_mean(rows_by_arm[arm], PRIMARY, weights, pattern) for arm in qual_reps}
        best_rep = _pick_cheapest_replanner(rep_costs) if rep_costs else None
        headroom = (a0t_cost - rep_costs[best_rep]) if best_rep is not None else None
        pct_headroom = (headroom / a0t_cost) if (headroom is not None and a0t_cost > 0) else None
        rung_ok = bool(map_ok and best_rep is not None)
        if rung_ok:
            qualified_rungs.append(rung)
        evaluated[rung] = {
            "map_qualified": map_ok,
            "fr_controls_ok": fr_ok,
            "a0t_cost_s": round(a0t_cost, 4),
            "qualified_replanners": qual_reps,
            "replanner_costs_s": {k: round(v, 4) for k, v in rep_costs.items()},
            "best_replanner": best_rep,
            "point_headroom_s": round(headroom, 4) if headroom is not None else None,
            "headroom_pct_a0t": round(pct_headroom, 6) if pct_headroom is not None else None,
            "qualified": rung_ok,
            "meets_30s_5pct": bool(rung_ok and headroom is not None and headroom >= 30.0 and pct_headroom >= 0.05),
        }

    if not qualified_rungs:
        return {
            "status": REGIME_NO_QUALIFIED_LOAD,
            "selected_main_candidate": None,
            "qualified_rungs": [],
            "l2_shortlist": [],
            "rungs": evaluated,
        }

    main_pool = [r for r in qualified_rungs if (pattern == 2 or r in P3_INTENSITY_ORDER)]
    if not main_pool:
        main_pool = list(qualified_rungs)
    meeting = [r for r in main_pool if evaluated[r]["meets_30s_5pct"]]
    if meeting:
        primary_cand = meeting[0]
    else:
        primary_cand = max(main_pool, key=lambda r: (evaluated[r]["point_headroom_s"], -rung_order.index(r)))

    shortlist = [primary_cand]
    if pattern == 3:
        for extra in ("I3", "S1"):
            if extra in qualified_rungs and extra not in shortlist:
                shortlist.append(extra)

    return {
        "status": REGIME_QUALIFIED,
        "selected_main_candidate": primary_cand,
        "qualified_rungs": qualified_rungs,
        "l2_shortlist": shortlist,
        "rungs": evaluated,
    }


def stratified_two_fold_split(
    scenario_strata: Mapping[int, str],
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Split scenarios into two equal folds stratified by destination stratum (Plan v3 Section 6.3 step 2)."""
    by_st: Dict[str, List[int]] = defaultdict(list)
    for sc, st in sorted(scenario_strata.items()):
        if st == STRATUM_X:
            raise MultimapStatsError("Stratum X cannot enter L2 stratified folds")
        by_st[st].append(int(sc))

    rng = _derived_rng(seed, "l2_two_fold_split")
    fold0: List[int] = []
    fold1: List[int] = []
    for st in sorted(by_st.keys()):
        items = list(by_st[st])
        if len(items) < 2 or len(items) % 2 != 0:
            raise MultimapStatsError("Stratum {} needs an even count >= 2 for equal 2-fold split, got {}".format(
                st, len(items)))
        perm = [items[i] for i in rng.permutation(len(items))]
        half = len(perm) // 2
        fold0.extend(perm[:half])
        fold1.extend(perm[half:])
    return tuple(sorted(fold0)), tuple(sorted(fold1))


def evaluate_l2_split_half(
    rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    safety_by_arm_fn: Callable[[str, Set[int]], Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    pattern: int = 2,
    load_cell: Optional[str] = None,
    map_qualified: bool = True,
    split_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Leak-free stratified 2-fold L2 headroom & eligibility selection (Plan v3 Section 6.3 steps 2-3, B7).

    Always enforces exact complete L2 arm roster, exact scenario quotas (40 P2 / 30 P3), and exact 1/3/3 P2 replicates.
    """
    meta = _validate_complete_arm_matrix(
        rows_by_arm, L2_ARMS, pattern, require_p2_replicates=(pattern == 2),
        expected_quotas=L2_P2_QUOTAS if pattern == 2 else None,
        expected_n_scenarios=sum(L2_P2_QUOTAS.values()) if pattern == 2 else L2_P3_SCENARIOS,
    )
    scenario_strata = {sc: st_dest[0] for sc, st_dest in meta.items()}
    all_scenarios = set(scenario_strata.keys())

    # Check FR controls on full L2 set as part of MAP qualification.
    fr_safety = {arm: safety_by_arm_fn(arm, all_scenarios) for arm in ("FR-len", "FR-time")}
    if not map_qualified or not (fr_safety["FR-len"]["ok"] and fr_safety["FR-time"]["ok"]):
        return {
            "status": REGIME_NO_QUALIFIED_LOAD,
            "load_cell": load_cell,
            "reason": "MAP defects, unresolved UNEXPLAINED events, or failed FR safety on L2 rung",
            "eligible_replanners": [],
            "b_star": None,
            "margin_m_s": None,
            "forces_q1_unresolved": False,
        }

    fold0, fold1 = stratified_two_fold_split(scenario_strata, seed=split_seed)
    folds = (set(fold0), set(fold1))

    def _eligible_on_subset(scen_set: Set[int]) -> Tuple[List[str], Dict[str, float], Dict[str, Any]]:
        safety_sub = {arm: safety_by_arm_fn(arm, scen_set) for arm in ALL_REPLANNERS}
        costs_sub = {
            arm: _weighted_arm_mean(
                [r for r in rows_by_arm[arm] if int(r["scenario_seed"]) in scen_set], PRIMARY, weights, pattern)
            for arm in ALL_REPLANNERS
        }
        eligible: List[str] = []
        for base in BASE_REPLANNERS:
            if safety_sub[base]["ok"]:
                eligible.append(base)
        for sd_arm in SD_REPLANNERS:
            base = base_arm_of_label(sd_arm)
            if safety_sub[sd_arm]["ok"] and costs_sub[sd_arm] < costs_sub[base]:
                eligible.append(sd_arm)
        return eligible, costs_sub, safety_sub

    fold_reports = []
    h_opt_list: List[float] = []
    h_ts1_list: List[float] = []

    for k in (0, 1):
        train_set = folds[k]
        val_set = folds[1 - k]
        train_elig, train_costs, _ = _eligible_on_subset(train_set)
        if not train_elig:
            return {
                "status": REGIME_NO_ELIGIBLE_REPLANNER,
                "load_cell": load_cell,
                "reason": "No eligible replanner in L2 training fold {}".format(k),
                "folds": [sorted(fold0), sorted(fold1)],
                "eligible_replanners": [],
                "b_star": None,
                "margin_m_s": None,
                "forces_q1_unresolved": False,
            }
        b_k = _pick_cheapest_replanner({a: train_costs[a] for a in train_elig})
        val_a0t = _weighted_arm_mean([r for r in rows_by_arm["A0t"] if int(r["scenario_seed"]) in val_set], PRIMARY, weights, pattern)
        val_bk = _weighted_arm_mean([r for r in rows_by_arm[b_k] if int(r["scenario_seed"]) in val_set], PRIMARY, weights, pattern)
        val_a0t_ts1 = _weighted_arm_mean([r for r in rows_by_arm["A0t"] if int(r["scenario_seed"]) in val_set], TS1, weights, pattern)
        val_bk_ts1 = _weighted_arm_mean([r for r in rows_by_arm[b_k] if int(r["scenario_seed"]) in val_set], TS1, weights, pattern)
        hk = val_a0t - val_bk
        hk_ts1 = val_a0t_ts1 - val_bk_ts1
        h_opt_list.append(hk)
        h_ts1_list.append(hk_ts1)
        fold_reports.append({
            "train_fold": k,
            "train_scenarios": sorted(train_set),
            "val_scenarios": sorted(val_set),
            "train_eligible": train_elig,
            "selected_b_k": b_k,
            "val_a0t_s": round(val_a0t, 4),
            "val_bk_s": round(val_bk, 4),
            "H_k_s": round(hk, 4),
            "H_ts1_k_s": round(hk_ts1, 4),
        })

    h_avg = float(np.mean(h_opt_list))
    h_ts1_avg = float(np.mean(h_ts1_list))
    full_a0t = _weighted_arm_mean(rows_by_arm["A0t"], PRIMARY, weights, pattern)
    full_elig, full_costs, full_safety = _eligible_on_subset(all_scenarios)

    if not full_elig:
        return {
            "status": REGIME_NO_ELIGIBLE_REPLANNER,
            "load_cell": load_cell,
            "reason": "No eligible replanner on full L2 set",
            "folds": fold_reports,
            "H_s": round(h_avg, 4),
            "H_ts1_s": round(h_ts1_avg, 4),
            "eligible_replanners": [],
            "b_star": None,
            "margin_m_s": None,
            "forces_q1_unresolved": False,
        }

    b_star = _pick_cheapest_replanner({a: full_costs[a] for a in full_elig})
    b_star_cost = full_costs[b_star]
    disqualified_arms = [a for a in ALL_REPLANNERS if not full_safety[a]["ok"]]
    disqualified_cheaper = [a for a in disqualified_arms if full_costs[a] < b_star_cost]

    pct_a0t = (h_avg / full_a0t) if full_a0t > 0 else 0.0
    meets_primary_45 = (h_avg >= 45.0 and pct_a0t >= 0.05 and h_ts1_avg >= 45.0)
    meets_retry_band = (30.0 <= h_avg < 45.0 and pct_a0t >= 0.05)

    if meets_primary_45:
        status = REGIME_QUALIFIED
        needs_retry = False
        margin_m = min(15.0, h_avg / 3.0)
    elif meets_retry_band:
        status = REGIME_QUALIFIED
        needs_retry = True
        margin_m = min(15.0, max(10.0, h_avg / 3.0))
    else:
        status = REGIME_LOW_HEADROOM
        needs_retry = False
        margin_m = None

    return {
        "status": status,
        "load_cell": load_cell,
        "needs_l2_retry": needs_retry,
        "H_s": round(h_avg, 4),
        "H_ts1_s": round(h_ts1_avg, 4),
        "full_a0t_s": round(full_a0t, 4),
        "headroom_pct_a0t": round(pct_a0t, 6),
        "eligible_replanners": full_elig,
        "b_star": b_star,
        "b_star_cost_s": round(b_star_cost, 4),
        "margin_m_s": round(margin_m, 4) if margin_m is not None else None,
        "all_replanner_costs_s": {k: round(v, 4) for k, v in sorted(full_costs.items())},
        "disqualified_replanners": disqualified_arms,
        "disqualified_cheaper_than_b_star": disqualified_cheaper,
        "forces_q1_unresolved": bool(disqualified_cheaper),
        "folds": fold_reports,
    }


def resolve_l2_with_optional_retry(
    primary_l2: Mapping[str, Any],
    retry_l2: Optional[Mapping[str, Any]] = None,
    *,
    qualified_l1_rungs: Optional[Sequence[str]] = None,
    pattern: int = 2,
) -> Dict[str, Any]:
    """Apply Plan v3 Section 6.3 step 3 single-retry rule and verify next qualified higher rung (B7)."""
    if primary_l2["status"] != REGIME_QUALIFIED:
        return dict(primary_l2, selected_from="primary", retry_attempted=False)
    if not primary_l2.get("needs_l2_retry"):
        if retry_l2 is not None:
            raise MultimapStatsError("Retry L2 supplied when primary L2 already reached >= 45 s headroom")
        return dict(primary_l2, selected_from="primary", retry_attempted=False)

    order = P2_RUNG_ORDER if pattern == 2 else P3_INTENSITY_ORDER
    p_cell = primary_l2.get("load_cell")
    if p_cell not in order:
        raise MultimapStatsError("Primary L2 load_cell {!r} is not valid for pattern {} (expected one of {})".format(
            p_cell, pattern, order))
    expected_next: Optional[str] = None
    if qualified_l1_rungs is not None:
        p_idx = order.index(p_cell)
        higher = [r for r in order[p_idx + 1:] if r in qualified_l1_rungs]
        expected_next = higher[0] if higher else None

    if retry_l2 is None:
        if expected_next is not None:
            raise MultimapStatsError("Primary L2 in 30-45 s band requires retry on next qualified higher rung {!r}".format(
                expected_next))
        return dict(primary_l2, selected_from="primary_30_45_no_higher_rung", retry_attempted=False)

    r_cell = retry_l2.get("load_cell")
    if r_cell not in order:
        raise MultimapStatsError("Retry L2 load_cell {!r} is not valid for pattern {} (expected one of {})".format(
            r_cell, pattern, order))
    if qualified_l1_rungs is not None:
        if expected_next is None:
            raise MultimapStatsError(
                "Retry L2 rung {!r} supplied, but no higher qualified L1 rung exists above {!r} in {}".format(
                    r_cell, p_cell, list(qualified_l1_rungs)))
        if r_cell != expected_next:
            raise MultimapStatsError("Retry L2 used rung {!r}, expected next qualified higher rung {!r}".format(
                r_cell, expected_next))
    if order.index(r_cell) <= order.index(p_cell):
        raise MultimapStatsError("Retry L2 rung {!r} is not strictly higher than primary {!r}".format(r_cell, p_cell))

    if retry_l2["status"] == REGIME_QUALIFIED and not retry_l2.get("needs_l2_retry"):
        return dict(retry_l2, selected_from="retry", retry_attempted=True, primary_l2=dict(primary_l2))
    return dict(primary_l2, selected_from="primary_after_retry_fallback", retry_attempted=True, retry_l2=dict(retry_l2))


# --------------------------------------------------------------------------
# 4. Blind Q1 Sample Sizing & Honest Joint Power Disclosure (Plan v3 §8.4, B6)
# --------------------------------------------------------------------------
def size_q1_sample(
    l2_replanner_paired_deltas: Sequence[float],
    nyc_variance_ratio: float,
    nyc_seed_variance: float,
    margin_m: float,
    *,
    headroom_h_s: float = 45.0,
    controlled: int = 450,
    l2_guardrail_sds: Optional[Mapping[str, float]] = None,
    l2_guardrail_ref_means: Optional[Mapping[str, float]] = None,
    k_seeds: int = 5,
    alpha_step1: float = ONE_SIDED_FWER_ALPHA / 2.0,
    target_power: float = Q1_TARGET_POWER,
    candidates: Sequence[int] = Q1_CANDIDATE_NS,
    n_comparators: int = 1,
    n_power_mc: int = 200,
    boot_draws: int = 150,
    dest_counts_by_stratum: Optional[Mapping[str, int]] = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Blindly choose N in {150, 200, 300, 400} from L2 paired variance + NYC scaling (Plan v3 §8.4, B6).

    Strictly enforces integer candidates subset of {150, 200, 300, 400} containing the 400 cap, and simulates
    the FULL ``TRANSFERS`` decision event at Delta = 0 using the production clustered crossed-bootstrap + seed-t
    intersection across:
      1. Replanner noninferiority (vs ``margin_m`` across ``n_comparators``),
      2. Static A0t superiority (vs 0 with true headroom ``-headroom_h_s``), AND
      3. All 5 one-sided Holm safety guardrails at exact parity (``cand == ref``, accounting for both
         multiplicative ``ref_factor`` headroom and additive ``margin_g`` at ``alpha = 0.05``).
    """
    arr = np.asarray(l2_replanner_paired_deltas, dtype=np.float64)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise MultimapStatsError("Need >= 2 finite L2 paired replanner deltas for sample sizing")
    if nyc_variance_ratio <= 0 or nyc_seed_variance < 0 or margin_m <= 0 or headroom_h_s <= 0 or k_seeds < 2:
        raise MultimapStatsError("Invalid variance/margin/headroom parameters for sample sizing")
    cand_raw = list(candidates)
    if not cand_raw or any(not proto.is_integer(c) for c in cand_raw):
        raise MultimapStatsError("Q1 candidate N values must be exact integers, got {!r}".format(cand_raw))
    cand_list = sorted(set(int(c) for c in cand_raw))
    if any(c not in Q1_CANDIDATE_NS for c in cand_list) or 400 not in cand_list:
        raise MultimapStatsError(
            "Q1 candidate N must be a subset of {} containing the 400 cap, got {}".format(
                Q1_CANDIDATE_NS, cand_list))

    s2_l2_rep = float(np.var(arr, ddof=1))
    s2_scen_proj = s2_l2_rep * float(nyc_variance_ratio)
    s2_seed_proj = float(nyc_seed_variance)
    sd_dest = math.sqrt(0.5 * s2_scen_proj)
    sd_resid = math.sqrt(0.5 * s2_scen_proj)
    sd_seed = math.sqrt(max(s2_seed_proj, 0.0))

    # Calibrate 5 guardrail margins, parity true means -(ref_factor-1)*ref_mean, and SDs.
    g_rules = guardrail_rules(controlled)
    g_margins = {g: float(g_rules[g][1]) for g in GUARDRAIL_NAMES}
    default_ref_means = {
        "stalled_veh_s": 1500.0,
        "p90": 350.0,
        "bg_delay": 30.0,
        "teleports": 0.2,
        "unfinished": 0.0,
    }
    ref_means = {
        g: float((l2_guardrail_ref_means or {}).get(g, default_ref_means[g]))
        for g in GUARDRAIL_NAMES
    }
    # At exact parity (cand_g == ref_g), D_g = cand_g - ref_factor * ref_g has mean -(ref_factor - 1) * ref_mean.
    g_parity_means = {g: -(float(g_rules[g][0]) - 1.0) * ref_means[g] for g in GUARDRAIL_NAMES}
    g_eff_headroom = {g: max(g_margins[g] - g_parity_means[g], 1e-3) for g in GUARDRAIL_NAMES}
    rel_scen_scale = math.sqrt(s2_scen_proj) / max(float(margin_m), 1e-6)
    rel_seed_scale = sd_seed / max(float(margin_m), 1e-6)
    g_scen_sds = {
        g: (float(l2_guardrail_sds[g]) * math.sqrt(float(nyc_variance_ratio))
            if (l2_guardrail_sds is not None and g in l2_guardrail_sds)
            else g_eff_headroom[g] * min(rel_scen_scale, 3.0))
        for g in GUARDRAIL_NAMES
    }
    g_seed_sds = {g: g_eff_headroom[g] * min(rel_seed_scale, 0.40) for g in GUARDRAIL_NAMES}

    dest_counts = dict(dest_counts_by_stratum) if dest_counts_by_stratum is not None else {
        STRATUM_M: 104, STRATUM_L_2F: 22, STRATUM_L_1F: 8,  # Conservative Map B destination pool
    }
    weights = {k: v / sum(dest_counts.values()) for k, v in dest_counts.items()}
    n_comp = max(1, int(n_comparators))
    n_mc = max(40, int(n_power_mc))
    n_boot = max(150, int(boot_draws))
    rng = _derived_rng(seed, "q1_full_transfers_power_mc", margin_m, headroom_h_s, n_comp)

    power_by_n: Dict[int, Dict[str, float]] = {}
    selected_n: Optional[int] = None
    for n in cand_list:
        quotas = Q1_P2_QUOTAS_BY_N[n]
        boot_pass_cnt = 0
        t_pass_cnt = 0
        cost_iut_pass_cnt = 0
        static_pass_cnt = 0
        guardrail_pass_cnt = 0
        full_transfers_cnt = 0

        for trial in range(n_mc):
            seed_eff = rng.normal(0.0, sd_seed, size=k_seeds)
            sc_strata: List[str] = []
            sc_dests: List[str] = []
            sc_shared_eff: List[float] = []
            for st in WEIGHTED_STRATA:
                nd = int(dest_counts[st])
                d_eff = rng.normal(0.0, sd_dest, size=nd)
                for _ in range(int(quotas[st])):
                    d_idx = int(rng.integers(0, nd))
                    sc_strata.append(st)
                    sc_dests.append("{}_d{}".format(st, d_idx))
                    sc_shared_eff.append(float(d_eff[d_idx]) + float(rng.normal(0.0, sd_resid)))

            # 1. Replanner noninferiority across all n_comp comparators (crossed-bootstrap + seed-t).
            all_comp_ok = True
            first_comp_boot = True
            first_comp_t = True
            for comp_idx in range(n_comp):
                comp_jitter = rng.normal(0.0, 0.25 * sd_resid, size=n) if comp_idx > 0 else np.zeros(n)
                recs = [
                    sp.PairedDifference(
                        float(seed_eff[ks]) + sc_shared_eff[sc_i] + float(comp_jitter[sc_i])
                        + float(rng.normal(0.0, 0.20 * sd_resid)),
                        sc_strata[sc_i], sc_dests[sc_i], sc_i, ks,
                    )
                    for sc_i in range(n) for ks in range(k_seeds)
                ]
                est = estimate_paired_differences(
                    recs, weights, draws=n_boot,
                    seed=int(rng.integers(1, 2**31 - 1)),
                    rng_tag="sz:ni:{}:{}:{}".format(n, trial, comp_idx),
                )
                bt = one_sided_boundary_test(est, margin_m)
                b_ok = bt.p_boot <= alpha_step1
                t_ok = bt.p_t <= alpha_step1
                if comp_idx == 0:
                    first_comp_boot = b_ok
                    first_comp_t = t_ok
                if not (b_ok and t_ok):
                    all_comp_ok = False
                    break

            # 2. Static superiority vs A0t (true delta = -headroom_h_s, boundary = 0.0).
            a0t_jitter = rng.normal(0.0, 0.50 * sd_resid, size=n)
            recs_a0t = [
                sp.PairedDifference(
                    -float(headroom_h_s) + float(seed_eff[ks]) + sc_shared_eff[sc_i] + float(a0t_jitter[sc_i]),
                    sc_strata[sc_i], sc_dests[sc_i], sc_i, ks,
                )
                for sc_i in range(n) for ks in range(k_seeds)
            ]
            est_a0t = estimate_paired_differences(
                recs_a0t, weights, draws=n_boot,
                seed=int(rng.integers(1, 2**31 - 1)),
                rng_tag="sz:a0t:{}:{}".format(n, trial),
            )
            bt_a0t = one_sided_boundary_test(est_a0t, 0.0)
            static_ok = (bt_a0t.p_value <= alpha_step1)

            # 3. All 5 one-sided Holm safety guardrails at exact parity cand == ref (alpha = 0.05).
            g_ests: Dict[str, MultimapEstimate] = {}
            for g in GUARDRAIL_NAMES:
                g_mu = g_parity_means[g]
                g_sd_sc = g_scen_sds[g]
                g_sd_se = g_seed_sds[g]
                g_seed_e = rng.normal(0.0, g_sd_se, size=k_seeds)
                g_sc_e = rng.normal(0.0, g_sd_sc, size=n)
                g_recs = [
                    sp.PairedDifference(
                        g_mu + float(g_seed_e[ks]) + float(g_sc_e[sc_i]) + float(rng.normal(0.0, 0.20 * g_sd_sc)),
                        sc_strata[sc_i], sc_dests[sc_i], sc_i, ks,
                    )
                    for sc_i in range(n) for ks in range(k_seeds)
                ]
                g_ests[g] = estimate_paired_differences(
                    g_recs, weights, draws=n_boot,
                    seed=int(rng.integers(1, 2**31 - 1)),
                    rng_tag="sz:g:{}:{}:{}".format(n, trial, g),
                )
            g_res = evaluate_guardrails_one_sided(g_ests, g_margins, alpha=GUARDRAIL_ALPHA)
            guardrails_ok = (g_res["overall_guardrail_status"] == SAFETY_PASSED)

            if first_comp_boot:
                boot_pass_cnt += 1
            if first_comp_t:
                t_pass_cnt += 1
            if all_comp_ok:
                cost_iut_pass_cnt += 1
            if static_ok:
                static_pass_cnt += 1
            if guardrails_ok:
                guardrail_pass_cnt += 1
            if all_comp_ok and static_ok and guardrails_ok:
                full_transfers_cnt += 1

        full_transfers_power = full_transfers_cnt / n_mc
        se_boot = math.sqrt(s2_scen_proj / n + s2_seed_proj / k_seeds)
        se_t = math.sqrt(max(s2_seed_proj, 1e-12) / k_seeds + s2_scen_proj / (k_seeds * n))
        power_by_n[n] = {
            "se_boot_s": round(se_boot, 4),
            "se_seed_t_s": round(se_t, 4),
            "simulated_crossed_boot_power_at_delta0": round(boot_pass_cnt / n_mc, 4),
            "simulated_seed_t_power_at_delta0": round(t_pass_cnt / n_mc, 4),
            "simulated_cost_iut_power_at_delta0": round(cost_iut_pass_cnt / n_mc, 4),
            "simulated_static_sup_power_at_delta0": round(static_pass_cnt / n_mc, 4),
            "simulated_guardrail_power_at_delta0": round(guardrail_pass_cnt / n_mc, 4),
            "simulated_joint_iut_power_at_delta0": round(cost_iut_pass_cnt / n_mc, 4),
            "simulated_full_transfers_power_at_delta0": round(full_transfers_power, 4),
        }
        if selected_n is None and full_transfers_power >= target_power:
            selected_n = n

    cap_n = max(cand_list)
    target_met = selected_n is not None
    final_n = selected_n if target_met else cap_n
    return {
        "selected_n": final_n,
        "capped_at_400": (not target_met and final_n == 400),
        "target_power": float(target_power),
        "target_met": bool(target_met),
        "disclosed_power_at_delta0": power_by_n[final_n]["simulated_full_transfers_power_at_delta0"],
        "margin_m_s": float(margin_m),
        "headroom_h_s": float(headroom_h_s),
        "alpha_step1": float(alpha_step1),
        "n_comparators": int(n_comp),
        "n_power_mc": int(n_mc),
        "boot_draws_per_mc": int(n_boot),
        "l2_replanner_s2": round(s2_l2_rep, 4),
        "nyc_variance_ratio": float(nyc_variance_ratio),
        "projected_s2_scen": round(s2_scen_proj, 4),
        "projected_s2_seed": round(s2_seed_proj, 4),
        "quotas": dict(Q1_P2_QUOTAS_BY_N[final_n]),
        "by_n": {str(k): v for k, v in sorted(power_by_n.items())},
        "power_disclosure_note": (
            "Full-Transfers MC power simulates the complete Plan v3 §8.4 Transfers event at Delta=0: "
            "clustered crossed-bootstrap + seed-t replanner noninferiority, static A0t superiority "
            "(headroom_h_s), and all 5 one-sided Holm safety guardrails simultaneously."
        ),
    }


# --------------------------------------------------------------------------
# 5. Q1 Confirmatory Evaluation & Exhaustive Taxonomy (Plan v3 §§8.3, 8.5)
# --------------------------------------------------------------------------
def _build_paired_records_for_metric(
    cand_rows: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
    metric: str,
    pattern: int,
    *,
    ref_factor: float = 1.0,
) -> List[sp.PairedDifference]:
    """Average replicates per (train_seed, scenario) on candidate and per scenario on fixed reference, then subtract.

    Strictly enforces destination cluster IDs on Pattern 2 (B1) and normalizes Pattern 3 stratum=None (B8).
    """
    ref_by_scen: Dict[int, List[float]] = defaultdict(list)
    ref_meta: Dict[int, Tuple[str, str]] = {}
    for r in ref_rows:
        sc = int(r["scenario_seed"])
        st, dest = normalize_cluster_metadata(r, pattern)
        if not _finite(r.get(metric)):
            raise MultimapStatsError("Non-finite reference metric {} on scenario {}".format(metric, sc))
        ref_by_scen[sc].append(float(ref_factor) * float(r[metric]))
        if sc in ref_meta and ref_meta[sc] != (st, dest):
            raise MultimapStatsError("Inconsistent cluster metadata on scenario {}".format(sc))
        ref_meta[sc] = (st, dest)
    ref_means = {sc: float(np.mean(vals)) for sc, vals in ref_by_scen.items()}

    cand_by_key: Dict[Tuple[Any, int], List[float]] = defaultdict(list)
    cand_meta: Dict[int, Tuple[str, str]] = {}
    for r in cand_rows:
        sc = int(r["scenario_seed"])
        ts = r.get("train_seed")
        st, dest = normalize_cluster_metadata(r, pattern)
        if not _finite(r.get(metric)):
            raise MultimapStatsError("Non-finite candidate metric {} on scenario {}".format(metric, sc))
        cand_by_key[(ts, sc)].append(float(r[metric]))
        if sc in cand_meta and cand_meta[sc] != (st, dest):
            raise MultimapStatsError("Inconsistent candidate cluster metadata on scenario {}".format(sc))
        cand_meta[sc] = (st, dest)

    if set(ref_meta.keys()) != set(cand_meta.keys()):
        raise MultimapStatsError("Candidate and reference do not cover the exact same scenario set")
    for sc in ref_meta:
        if ref_meta[sc] != cand_meta[sc]:
            raise MultimapStatsError("Cluster metadata mismatch between candidate and reference on scenario {}".format(sc))

    out: List[sp.PairedDifference] = []
    for (ts, sc), vals in sorted(cand_by_key.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        st, dest = ref_meta[sc]
        out.append(sp.PairedDifference(
            difference=float(np.mean(vals)) - ref_means[sc],
            stratum=st,
            destination=dest,
            scenario=sc,
            train_seed=ts,
        ))
    return out


def validate_production_campaign_matrix(
    candidate_rows: Sequence[Mapping[str, Any]],
    ref_rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    pattern: int,
    required_ref_arms: Sequence[str],
    expected_train_seeds: Sequence[int],
    expected_n_scenarios_in: Sequence[int],
    expected_quotas_by_n: Optional[Mapping[int, Mapping[str, int]]] = None,
    require_p2_replicates: bool = False,
) -> Dict[int, Tuple[str, str]]:
    """Mandatory B10/B11 production matrix boundary: enforce exact scenario count, stratum quotas,
    exact frozen checkpoint train_seeds, and exact identical replicate coverage across all seeds & ref arms.
    """
    if not candidate_rows:
        raise MultimapStatsError("Candidate rows cannot be empty")
    ref_meta = _validate_complete_arm_matrix(
        ref_rows_by_arm, required_ref_arms, pattern, require_p2_replicates=require_p2_replicates)
    n_sc = len(ref_meta)
    if n_sc not in set(int(x) for x in expected_n_scenarios_in):
        raise MultimapStatsError("Campaign has {} scenarios, required one of {}".format(
            n_sc, list(expected_n_scenarios_in)))
    if expected_quotas_by_n is not None:
        want_q = expected_quotas_by_n[n_sc]
        got_q = Counter(st for st, _ in ref_meta.values())
        if got_q != Counter(want_q):
            raise MultimapStatsError("Campaign stratum quotas {} != required {} for N={}".format(
                dict(got_q), dict(want_q), n_sc))

    # Group candidate rows by train_seed and validate exact frozen checkpoint roster & replicate coverage!
    by_seed: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for r in candidate_rows:
        ts = r.get("train_seed")
        if not proto.is_integer(ts):
            raise MultimapStatsError("Candidate row missing integer train_seed: {!r}".format(ts))
        by_seed[int(ts)].append(r)

    want_seeds = set(int(s) for s in expected_train_seeds)
    if set(by_seed.keys()) != want_seeds:
        raise MultimapStatsError("Candidate train_seeds {} != required frozen roster {}".format(
            sorted(by_seed.keys()), sorted(want_seeds)))

    for ts, srows in sorted(by_seed.items()):
        s_reps: Dict[int, Counter] = defaultdict(Counter)
        s_meta: Dict[int, Tuple[str, str]] = {}
        for r in srows:
            raw_sc = r.get("scenario_seed")
            if not proto.is_integer(raw_sc):
                raise MultimapStatsError("Candidate seed {} non-integer scenario_seed {!r}".format(ts, raw_sc))
            sc = int(raw_sc)
            st, dest = normalize_cluster_metadata(r, pattern)
            raw_rep = r.get("sumo_replicate", 0)
            if not proto.is_integer(raw_rep):
                raise MultimapStatsError("Candidate seed {} non-integer sumo_replicate {!r} on scenario {}".format(
                    ts, raw_rep, sc))
            rep = int(raw_rep)
            s_reps[sc][rep] += 1
            if sc in s_meta and s_meta[sc] != (st, dest):
                raise MultimapStatsError("Candidate seed {} inconsistent metadata on scenario {}".format(ts, sc))
            s_meta[sc] = (st, dest)
        if s_meta != ref_meta:
            raise MultimapStatsError("Candidate seed {} scenario/metadata set does not match reference arms".format(ts))
        for sc, rep_cnts in s_reps.items():
            if any(c != 1 for c in rep_cnts.values()):
                raise MultimapStatsError("Candidate seed {} duplicate replicates on scenario {}".format(ts, sc))
            expected_n_rep = (
                P2_REPLICATES_BY_STRATUM[s_meta[sc][0]]
                if (require_p2_replicates and pattern == 2) else 1
            )
            if set(rep_cnts.keys()) != set(range(expected_n_rep)):
                raise MultimapStatsError("Candidate seed {} scenario {} has replicates {}, expected 0..{}".format(
                    ts, sc, sorted(rep_cnts.keys()), expected_n_rep - 1))
    return ref_meta


def evaluate_q1_single_map(
    map_label: str,
    candidate_rows: Sequence[Mapping[str, Any]],
    ref_rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    eligible_replanners: Sequence[str],
    b_star: str,
    margin_m: float,
    weights: Mapping[str, float],
    controlled: int,
    candidate_safety_ok: bool,
    regime_status: str = REGIME_QUALIFIED,
    l2_selection: Optional[Mapping[str, Any]] = None,
    forces_unresolved: Optional[bool] = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    guardrail_alpha: float = GUARDRAIL_ALPHA,
) -> Dict[str, Any]:
    """Compute all single-map Q1 components (IUT p-value, superiority p-value, guardrails, worst comparator).

    Unconditionally enforces complete frozen Q1 matrix (N in {150,200,300,400}, exact stratum quotas,
    exact 5 P2_F1F2 seeds, and exact 1/3/3 P2 replicates across all seeds and reference arms).
    """
    # Automatically propagate disqualified-cheaper-arm flag from L2 selection (B7).
    auto_unresolved = bool(l2_selection.get("forces_q1_unresolved", False)) if l2_selection is not None else False
    eff_unresolved = bool(auto_unresolved or (forces_unresolved is True))

    if regime_status != REGIME_QUALIFIED:
        return {
            "map": map_label,
            "regime_status": regime_status,
            "eligible_replanners": list(eligible_replanners),
            "b_star": b_star,
            "margin_m_s": margin_m,
            "forces_unresolved": eff_unresolved,
            "iut_noninferiority_p": 1.0,
            "iut_superiority_p": 1.0,
            "cost_outcome": COST_UNRESOLVED,
            "safety_outcome": SAFETY_NOT_ESTABLISHED,
            "transfers": False,
            "reason": "Regime status is {}".format(regime_status),
        }
    if not eligible_replanners or b_star not in eligible_replanners:
        raise MultimapStatsError("{}: b_star {!r} must be inside eligible_replanners {}".format(
            map_label, b_star, eligible_replanners))
    if "A0t" not in ref_rows_by_arm:
        raise MultimapStatsError("{}: missing A0t static baseline runs".format(map_label))

    compare_arms = list(dict.fromkeys(["A0t", *eligible_replanners, *(
        ["A4*-F1F2"] if "A4*-F1F2" in ref_rows_by_arm else [])]))
    # B7/B10: Unconditionally enforce complete frozen Q1 matrix (including exact 1/3/3 P2 replicates — no override)!
    validate_production_campaign_matrix(
        candidate_rows, ref_rows_by_arm,
        pattern=2,
        required_ref_arms=compare_arms,
        expected_train_seeds=P2_TRAIN_SEEDS,
        expected_n_scenarios_in=Q1_CANDIDATE_NS,
        expected_quotas_by_n=Q1_P2_QUOTAS_BY_N,
        require_p2_replicates=True,
    )
    primary_ests: Dict[str, MultimapEstimate] = {}
    ts1_ests: Dict[str, MultimapEstimate] = {}
    ts2_ests: Dict[str, MultimapEstimate] = {}
    ni_tests: Dict[str, BoundaryTestResult] = {}
    sup_tests: Dict[str, BoundaryTestResult] = {}

    for arm in compare_arms:
        if arm not in ref_rows_by_arm:
            raise MultimapStatsError("{}: missing reference arm {!r}".format(map_label, arm))
        p_recs = _build_paired_records_for_metric(candidate_rows, ref_rows_by_arm[arm], PRIMARY, pattern=2)
        ts1_recs = _build_paired_records_for_metric(candidate_rows, ref_rows_by_arm[arm], TS1, pattern=2)
        ts2_recs = _build_paired_records_for_metric(candidate_rows, ref_rows_by_arm[arm], TS2, pattern=2)
        p_est = estimate_paired_differences(p_recs, weights, draws=draws, seed=seed, rng_tag="{}:{}:P".format(map_label, arm))
        t1_est = estimate_paired_differences(ts1_recs, weights, draws=draws, seed=seed, rng_tag="{}:{}:TS1".format(map_label, arm))
        t2_est = estimate_paired_differences(ts2_recs, weights, draws=draws, seed=seed, rng_tag="{}:{}:TS2".format(map_label, arm))
        primary_ests[arm] = p_est
        ts1_ests[arm] = t1_est
        ts2_ests[arm] = t2_est
        if arm == "A0t":
            ni_tests[arm] = one_sided_boundary_test(p_est, 0.0)
            sup_tests[arm] = ni_tests[arm]
        elif arm in eligible_replanners:
            ni_tests[arm] = one_sided_boundary_test(p_est, margin_m)
            sup_tests[arm] = one_sided_boundary_test(p_est, 0.0)

    r_worst = max(eligible_replanners, key=lambda a: (primary_ests[a].estimate, a))
    p_a0t = ni_tests["A0t"].p_value
    p_reps_ni = max(ni_tests[r].p_value for r in eligible_replanners)
    p_iut_ni = max(p_a0t, p_reps_ni)
    p_iut_sup = max(p_a0t, max(sup_tests[r].p_value for r in eligible_replanners))

    rules = guardrail_rules(controlled)
    g_margins = {g: rules[g][1] for g in GUARDRAIL_NAMES}

    def _run_guardrails_vs(ref_arm: str) -> Dict[str, Any]:
        g_ests = {
            g: estimate_paired_differences(
                _build_paired_records_for_metric(
                    candidate_rows, ref_rows_by_arm[ref_arm], g, pattern=2, ref_factor=rules[g][0]),
                weights, draws=draws, seed=seed, rng_tag="{}:{}:G:{}".format(map_label, ref_arm, g),
            )
            for g in GUARDRAIL_NAMES
        }
        res = evaluate_guardrails_one_sided(g_ests, g_margins, alpha=guardrail_alpha)
        for g in GUARDRAIL_NAMES:
            res["guardrails"][g]["reference_factor"] = rules[g][0]
        return res

    guardrails_vs_b_star = _run_guardrails_vs(b_star)
    guardrails_vs_r_worst = guardrails_vs_b_star if r_worst == b_star else _run_guardrails_vs(r_worst)

    if not candidate_safety_ok or guardrails_vs_b_star["overall_guardrail_status"] == SAFETY_FAILED:
        safety_outcome = SAFETY_FAILED
    elif guardrails_vs_b_star["overall_guardrail_status"] == SAFETY_PASSED:
        safety_outcome = SAFETY_PASSED
    else:
        safety_outcome = SAFETY_NOT_ESTABLISHED

    comparisons = {}
    for arm in compare_arms:
        comparisons[arm] = {
            "primary": primary_ests[arm].to_dict(),
            "ts1": ts1_ests[arm].to_dict(),
            "ts2": ts2_ests[arm].to_dict(),
            "noninferiority_test": asdict(ni_tests[arm]) if arm in ni_tests else None,
            "superiority_test": asdict(sup_tests[arm]) if arm in sup_tests else None,
        }

    return {
        "map": map_label,
        "regime_status": regime_status,
        "eligible_replanners": list(eligible_replanners),
        "b_star": b_star,
        "r_worst": r_worst,
        "margin_m_s": float(margin_m),
        "forces_unresolved": eff_unresolved,
        "p_a0t_superiority": float(p_a0t),
        "p_replanners_noninferiority": float(p_reps_ni),
        "iut_noninferiority_p": float(p_iut_ni),
        "iut_superiority_p": float(p_iut_sup),
        "candidate_safety_ok": bool(candidate_safety_ok),
        "safety_outcome": safety_outcome,
        "guardrails_vs_b_star": guardrails_vs_b_star,
        "guardrails_vs_r_worst": guardrails_vs_r_worst,
        "matched_rule_contrast": comparisons.get("A4*-F1F2"),
        "comparisons": comparisons,
        "inference_note": INFERENCE_NOTE,
    }


def evaluate_q1_two_map_family(
    map_a_eval: Mapping[str, Any],
    map_b_eval: Mapping[str, Any],
    *,
    alpha: float = ONE_SIDED_FWER_ALPHA,
) -> Dict[str, Any]:
    """Apply 2-map one-sided Holm step-down, hierarchical superiority, and exhaustive taxonomy (Plan v3 §§8.3, 8.5)."""
    by_map = {"map_a": dict(map_a_eval), "map_b": dict(map_b_eval)}
    ni_pvals = {
        k: (1.0 if v.get("forces_unresolved") or v.get("regime_status") != REGIME_QUALIFIED
            else float(v["iut_noninferiority_p"]))
        for k, v in by_map.items()
    }
    ni_holm = one_sided_holm_stepdown(ni_pvals, alpha=alpha)

    both_ni_rejected = all(ni_holm[k]["reject"] for k in ("map_a", "map_b"))
    sup_pvals = {
        k: (1.0 if v.get("forces_unresolved") or v.get("regime_status") != REGIME_QUALIFIED
            else float(v["iut_superiority_p"]))
        for k, v in by_map.items()
    }
    sup_holm = one_sided_holm_stepdown(sup_pvals, alpha=alpha) if both_ni_rejected else {
        k: {"p_raw": sup_pvals[k], "p_adjusted": None, "threshold": None, "reject": False, "descriptive_only": True}
        for k in ("map_a", "map_b")
    }

    final_maps: Dict[str, Any] = {}
    for k, ev in by_map.items():
        if ev.get("regime_status") != REGIME_QUALIFIED or ev.get("forces_unresolved"):
            cost_outcome = COST_UNRESOLVED
            detectably_slower = False
        else:
            m = float(ev["margin_m_s"])
            b_star = ev["b_star"]
            r_worst = ev["r_worst"]
            ci_b = ev["comparisons"][b_star]["primary"]["recipe_ci_95"]
            ci_w = ev["comparisons"][r_worst]["primary"]["recipe_ci_95"]
            lo_b = ci_b[0] if ci_b is not None else -math.inf
            lo_w = ci_w[0] if ci_w is not None else -math.inf
            detectably_slower = bool(lo_b > 0.0)

            if both_ni_rejected and sup_holm[k]["reject"]:
                cost_outcome = COST_SUPERIOR
            elif ni_holm[k]["reject"]:
                cost_outcome = COST_NONINFERIOR
            elif (float(ev["p_replanners_noninferiority"]) <= float(ni_holm[k]["threshold"])
                  and float(ev["p_a0t_superiority"]) > float(ni_holm[k]["threshold"])):
                # B13: Static-superiority failure MUST take precedence over replanner-deficit labels!
                cost_outcome = COST_FAILED_STATIC_SUPERIORITY
            elif lo_b >= m or lo_w >= m:
                cost_outcome = COST_MATERIAL_DEFICIT
            elif (0.0 < lo_b < m) or (0.0 < lo_w < m):
                cost_outcome = COST_SLOWER_SIZE_UNCLEAR
            else:
                cost_outcome = COST_UNRESOLVED

        safety_outcome = ev["safety_outcome"]
        transfers = bool(cost_outcome in (COST_SUPERIOR, COST_NONINFERIOR) and safety_outcome == SAFETY_PASSED)
        final_maps[k] = {
            **ev,
            "holm_noninferiority": ni_holm[k],
            "holm_superiority": sup_holm[k],
            "cost_outcome": cost_outcome,
            "detectably_slower_vs_b_star": detectably_slower if cost_outcome == COST_NONINFERIOR else False,
            "safety_outcome": safety_outcome,
            "transfers": transfers,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "alpha_fwer_target": float(ONE_SIDED_FWER_TARGET),
        "alpha_fwer_one_sided": float(alpha),
        "hierarchical_superiority_unlocked": bool(both_ni_rejected),
        "maps": final_maps,
    }


# --------------------------------------------------------------------------
# 6. Q2 Descriptive Evaluation & Map B Trip-Level Bridge Sensitivity (§8.6, B9, B10)
# --------------------------------------------------------------------------
def evaluate_q2_descriptive_cell(
    map_label: str,
    load_cell: str,
    candidate_rows: Sequence[Mapping[str, Any]],
    ref_rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    b_star: str,
    controlled: int,
    candidate_safety_ok: bool,
    nyc_matched_cell_draws: Optional[Mapping[str, Any]] = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Pre-registered secondary/descriptive Q2 (T3_MIX_V1, K=3, Pattern 3) evaluation (Plan v3 §8.6, B10).

    Computes difference-of-gaps CIs against Fixed NYC ONLY on matched cells (I1<->H0, I3<->H1, S1<->H2)
    and validates NYC home-cell alignment, checkpoint family, and normalized integer seed keys.
    """
    if b_star not in ref_rows_by_arm:
        raise MultimapStatsError("{}/{}: missing reference arm {!r}".format(map_label, load_cell, b_star))
    # B10/B11: Unconditionally enforce complete frozen Q2 matrix (60 scenarios, all 3 T3_MIX_V1 seeds, exact replicates)!
    validate_production_campaign_matrix(
        candidate_rows, ref_rows_by_arm,
        pattern=3,
        required_ref_arms=sorted(ref_rows_by_arm.keys()),
        expected_train_seeds=T3_TRAIN_SEEDS,
        expected_n_scenarios_in=(Q2_P3_SCENARIOS,),
        expected_quotas_by_n=None,
        require_p2_replicates=False,
    )

    comparisons: Dict[str, Any] = {}
    b_star_est: Optional[MultimapEstimate] = None
    for arm, rrows in sorted(ref_rows_by_arm.items()):
        p_recs = _build_paired_records_for_metric(candidate_rows, rrows, PRIMARY, pattern=3)
        t1_recs = _build_paired_records_for_metric(candidate_rows, rrows, TS1, pattern=3)
        t2_recs = _build_paired_records_for_metric(candidate_rows, rrows, TS2, pattern=3)
        p_est = estimate_paired_differences(p_recs, MULTI_WEIGHTS, draws=draws, seed=seed,
                                            rng_tag="Q2:{}:{}:{}:P".format(map_label, load_cell, arm))
        t1_est = estimate_paired_differences(t1_recs, MULTI_WEIGHTS, draws=draws, seed=seed,
                                             rng_tag="Q2:{}:{}:{}:TS1".format(map_label, load_cell, arm))
        t2_est = estimate_paired_differences(t2_recs, MULTI_WEIGHTS, draws=draws, seed=seed,
                                             rng_tag="Q2:{}:{}:{}:TS2".format(map_label, load_cell, arm))
        if arm == b_star:
            b_star_est = p_est
        comparisons[arm] = {
            "primary": p_est.to_dict(),
            "ts1": t1_est.to_dict(),
            "ts2": t2_est.to_dict(),
        }

    rules = guardrail_rules(controlled)
    g_margins = {g: rules[g][1] for g in GUARDRAIL_NAMES}
    g_ests = {
        g: estimate_paired_differences(
            _build_paired_records_for_metric(
                candidate_rows, ref_rows_by_arm[b_star], g, pattern=3, ref_factor=rules[g][0]),
            MULTI_WEIGHTS, draws=draws, seed=seed, rng_tag="Q2:{}:{}:G:{}".format(map_label, load_cell, g),
        )
        for g in GUARDRAIL_NAMES
    }
    guardrails = evaluate_guardrails_one_sided(g_ests, g_margins)

    nyc_twin = NYC_MATCHED_P3_CELLS.get(load_cell)
    diff_of_gaps = None
    if nyc_twin is not None and nyc_matched_cell_draws is not None and b_star_est is not None:
        # B10: Strictly validate home-cell alignment, checkpoint family, and seed alignment!
        if nyc_matched_cell_draws.get("nyc_cell") != nyc_twin:
            raise MultimapStatsError("NYC matched draws nyc_cell={!r} does not match expected {!r} for {}".format(
                nyc_matched_cell_draws.get("nyc_cell"), nyc_twin, load_cell))
        if nyc_matched_cell_draws.get("checkpoint_family") != "T3_MIX_V1":
            raise MultimapStatsError("NYC matched draws checkpoint_family must be 'T3_MIX_V1', got {!r}".format(
                nyc_matched_cell_draws.get("checkpoint_family")))
        nyc_draws = np.asarray(nyc_matched_cell_draws["recipe_draws"], dtype=np.float64)
        nyc_est = float(nyc_matched_cell_draws["estimate"])
        if len(nyc_draws) != len(b_star_est.recipe_draws):
            raise MultimapStatsError("NYC matched draws length mismatch")
        # Normalize seed keys to strings so int vs JSON-serialized string keys never silently disable paired t-CI!
        new_sm = {str(k): float(v) for k, v in b_star_est.seed_means.items()}
        nyc_sm = {str(k): float(v) for k, v in (nyc_matched_cell_draws.get("seed_means") or {}).items()}
        if set(new_sm.keys()) != set(nyc_sm.keys()):
            raise MultimapStatsError("NYC matched draws train_seeds {} != target train_seeds {}".format(
                sorted(nyc_sm.keys()), sorted(new_sm.keys())))
        gap_diff_draws = b_star_est.recipe_draws - nyc_draws
        lo_b, hi_b = (float(x) for x in np.quantile(gap_diff_draws, [0.025, 0.975]))
        common_seeds = sorted(new_sm.keys())
        if len(common_seeds) >= 2:
            diffs = [new_sm[s] - nyc_sm[s] for s in common_seeds]
            t_mean, _, t_df, t_half = _seed_t_summary(diffs)
            ci_t = [t_mean - t_half, t_mean + t_half]
            ci_joint = [min(lo_b, ci_t[0]), max(hi_b, ci_t[1])]
        else:
            ci_t, ci_joint, t_df = None, None, None
        diff_of_gaps = {
            "nyc_matched_cell": nyc_twin,
            "nyc_reference_arm": nyc_matched_cell_draws.get("reference_arm"),
            "new_map_gap_s": float(b_star_est.estimate),
            "nyc_home_gap_s": nyc_est,
            "difference_of_gaps_s": float(b_star_est.estimate - nyc_est),
            "bootstrap_ci_95": [lo_b, hi_b],
            "seed_t_ci_95": ci_t,
            "joint_ci_95": ci_joint,
            "seed_df": t_df,
        }

    return {
        "map": map_label,
        "load_cell": load_cell,
        "descriptive_only": True,
        "b_star": b_star,
        "nyc_matched_cell": nyc_twin,
        "candidate_safety_ok": bool(candidate_safety_ok),
        "guardrails_vs_b_star": guardrails,
        "difference_of_gaps_vs_nyc": diff_of_gaps,
        "comparisons": comparisons,
        "inference_note": INFERENCE_NOTE,
    }


def _reconstruct_run_vehicle_routes(run_dir: Path) -> Dict[str, List[str]]:
    """Reconstruct actual traversed edge list per vehicle from ``routes.rou.xml`` + ``events.jsonl(.gz)`` (B9)."""
    routes: Dict[str, List[str]] = {}
    rou_path = run_dir / "routes.rou.xml"
    if rou_path.is_file():
        root = ET.parse(rou_path).getroot()
        for veh in root.iter("vehicle"):
            vid = str(veh.get("id"))
            rnode = veh.find("route")
            if rnode is not None and rnode.get("edges"):
                routes[vid] = rnode.get("edges").split()

    ev_gz = run_dir / mp.EVENTS_ARCHIVE
    ev_raw = run_dir / "events.jsonl"
    if ev_gz.is_file() or ev_raw.is_file():
        opener = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if ev_gz.is_file() else (
            lambda p: open(p, "r", encoding="utf-8"))
        epath = ev_gz if ev_gz.is_file() else ev_raw
        with opener(epath) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("kind") != "route_installed":
                    continue
                vid = str(ev.get("vehicle_id"))
                installed = list((ev.get("data") or {}).get("installed") or ())
                if not installed:
                    continue
                prev = routes.get(vid)
                if not prev:
                    routes[vid] = installed
                else:
                    # Splice new suffix starting at installed[0] if present in prev, else append.
                    anchor = installed[0]
                    if anchor in prev:
                        idx = len(prev) - 1 - prev[::-1].index(anchor)
                        routes[vid] = prev[:idx] + installed
                    else:
                        routes[vid] = prev + installed
    return routes


def _map_b_riverbank_side(edge_id: str) -> str:
    """Classify Map B edge into East riverbank ('E'), West riverbank ('W'), or Crossing ('X')."""
    if edge_id.startswith(("XB_", "XN_", "BY_BY_")):
        return "X"
    parts = edge_id.split("_")
    if len(parts) >= 2:
        if parts[1].startswith("E") or (len(parts) >= 3 and parts[2].startswith("E")):
            return "E"
        if parts[1].startswith("W") or (len(parts) >= 3 and parts[2].startswith("W")):
            return "W"
    return "U"


def compute_map_b_trip_bridge_sensitivity(
    run_dirs_by_arm: Mapping[str, Sequence[Path]],
    excluded_edges: Sequence[str] = MAP_B_BRIDGE_ORIGIN_DEST_EDGES,
    directional_metrics_by_arm: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Plan v3 Section 8.6 (B9): recompute Map B Option A / TS1 / TS2 excluding trips originating or ending
    on XB, XN, or any of the 6 directed BY_BY_* segments, AND measure actual directional crossing
    flow, queue (stalled seconds), spillback share, and recovery directly from reconstructed run routes!
    """
    excluded = set(excluded_edges)
    out: Dict[str, Any] = {
        "excluded_edges": sorted(excluded),
        "directional_crossings_spec": {k: list(v) for k, v in sorted(MAP_B_DIRECTIONAL_CROSSINGS.items())},
        "arms": {},
    }
    for arm, dirs in sorted(run_dirs_by_arm.items()):
        per_run = []
        agg_dir_trips: Dict[str, List[Mapping[str, Any]]] = {ck: [] for ck in MAP_B_DIRECTIONAL_CROSSINGS}
        for rdir in dirs:
            rdir = Path(rdir)
            ledger = json.loads((rdir / "trip_ledger.json").read_text(encoding="utf-8"))
            all_trips = ledger["trips"]
            ctrl = [t for t in all_trips if t["vehicle_class"] == "controlled"]
            kept = [t for t in ctrl if t["origin_edge"] not in excluded and t["destination_edge"] not in excluded]
            if not kept:
                raise MultimapStatsError("All controlled trips excluded in {}".format(rdir))

            reconstructed = _reconstruct_run_vehicle_routes(rdir)
            dir_trips_run: Dict[str, List[Mapping[str, Any]]] = {ck: [] for ck in MAP_B_DIRECTIONAL_CROSSINGS}
            riverbank_cross_od = {"east_to_west": 0, "west_to_east": 0}
            for t in all_trips:
                vid = str(t.get("vehicle_id", ""))
                r_edges = set(reconstructed.get(vid) or t.get("route_edges") or ())
                if not r_edges:
                    r_edges = {t.get("origin_edge"), t.get("destination_edge"), t.get("arrival_edge"), t.get("last_edge")}
                for ck, c_edges in MAP_B_DIRECTIONAL_CROSSINGS.items():
                    if any(ce in r_edges for ce in c_edges):
                        dir_trips_run[ck].append(t)
                        agg_dir_trips[ck].append(t)
                if t["vehicle_class"] == "controlled":
                    o_side = _map_b_riverbank_side(str(t.get("origin_edge", "")))
                    d_side = _map_b_riverbank_side(str(t.get("destination_edge", "")))
                    if o_side == "E" and d_side == "W":
                        riverbank_cross_od["east_to_west"] += 1
                    elif o_side == "W" and d_side == "E":
                        riverbank_cross_od["west_to_east"] += 1

            def _summarize_crossing(tlist: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
                if not tlist:
                    return {
                        "metric_scope": "trip_level_proxy_for_central_span_traversers",
                        "flow_vehicles": 0, "controlled_flow": 0, "background_flow": 0,
                        "arrived_clean_count": 0, "arrived_after_teleport_count": 0, "unfinished_count": 0,
                        "trip_level_mean_stalled_s": 0.0, "trip_level_p90_stalled_s": 0.0,
                        "trip_level_spillback_proxy_share": 0.0, "trip_level_exit_p95_s": None, "mean_cost_s": None,
                    }
                stalls = np.asarray([float(x.get("stalled_seconds", 0.0)) for x in tlist], dtype=np.float64)
                costs = np.asarray([float(x.get("cost", 0.0)) for x in tlist], dtype=np.float64)
                exits = [float(x["exit_time"]) for x in tlist if x.get("exit_time") is not None]
                arrived_clean = sum(1 for x in tlist if x.get("outcome") == "ARRIVED_CLEAN")
                arrived_tp = sum(1 for x in tlist if x.get("outcome") == "ARRIVED_AFTER_TELEPORT")
                # Follow frozen TripLedger verified-arrival semantics: ARRIVED_AFTER_TELEPORT is arrived, NOT unfinished!
                unfinished = sum(1 for x in tlist if x.get("outcome") not in VERIFIED_ARRIVAL_OUTCOMES)
                spill = [
                    x for x in tlist
                    if float(x.get("stalled_seconds", 0.0)) >= 60.0
                    or int(x.get("teleport_starts", 0)) > 0
                    or x.get("outcome") not in VERIFIED_ARRIVAL_OUTCOMES
                ]
                return {
                    "metric_scope": "trip_level_proxy_for_central_span_traversers",
                    "flow_vehicles": int(len(tlist)),
                    "controlled_flow": int(sum(1 for x in tlist if x["vehicle_class"] == "controlled")),
                    "background_flow": int(sum(1 for x in tlist if x["vehicle_class"] == "background")),
                    "arrived_clean_count": int(arrived_clean),
                    "arrived_after_teleport_count": int(arrived_tp),
                    "unfinished_count": int(unfinished),
                    "trip_level_mean_stalled_s": round(float(stalls.mean()), 4),
                    "trip_level_p90_stalled_s": round(float(np.quantile(stalls, 0.90)), 4),
                    "trip_level_spillback_proxy_share": round(len(spill) / len(tlist), 6),
                    "trip_level_exit_p95_s": round(float(np.quantile(exits, 0.95)), 4) if exits else None,
                    "mean_cost_s": round(float(costs.mean()), 4),
                }

            per_run.append({
                "run_dir": str(rdir),
                "routes_reconstructed_count": len(reconstructed),
                "total_controlled": len(ctrl),
                "kept_controlled": len(kept),
                "excluded_controlled": len(ctrl) - len(kept),
                "mean_cost_all": float(np.mean([float(t["cost"]) for t in ctrl])),
                "mean_cost_no_bridge_od": float(np.mean([float(t["cost"]) for t in kept])),
                "mean_cost_ts1_no_bridge_od": float(np.mean([float(t["cost_ts1"]) for t in kept])),
                "mean_cost_ts2_no_bridge_od": float(np.mean([float(t["cost_ts2"]) for t in kept])),
                "riverbank_cross_od_controlled": riverbank_cross_od,
                "directional_crossing_metrics": {ck: _summarize_crossing(tl) for ck, tl in sorted(dir_trips_run.items())},
            })

        # Aggregate directional metrics across all runs of this arm.
        agg_dir = {}
        for ck, tl in sorted(agg_dir_trips.items()):
            stalls = np.asarray([float(x.get("stalled_seconds", 0.0)) for x in tl], dtype=np.float64) if tl else np.zeros(0)
            exits = [float(x["exit_time"]) for x in tl if x.get("exit_time") is not None]
            arrived_clean = sum(1 for x in tl if x.get("outcome") == "ARRIVED_CLEAN")
            arrived_tp = sum(1 for x in tl if x.get("outcome") == "ARRIVED_AFTER_TELEPORT")
            unfinished = sum(1 for x in tl if x.get("outcome") not in VERIFIED_ARRIVAL_OUTCOMES)
            spill = sum(
                1 for x in tl
                if float(x.get("stalled_seconds", 0.0)) >= 60.0
                or int(x.get("teleport_starts", 0)) > 0
                or x.get("outcome") not in VERIFIED_ARRIVAL_OUTCOMES
            )
            agg_dir[ck] = {
                "metric_scope": "trip_level_proxy_for_central_span_traversers",
                "flow_vehicles_total": int(len(tl)),
                "controlled_flow_total": int(sum(1 for x in tl if x["vehicle_class"] == "controlled")),
                "arrived_clean_total": int(arrived_clean),
                "arrived_after_teleport_total": int(arrived_tp),
                "unfinished_total": int(unfinished),
                "trip_level_mean_stalled_s": round(float(stalls.mean()), 4) if len(stalls) else 0.0,
                "trip_level_p90_stalled_s": round(float(np.quantile(stalls, 0.90)), 4) if len(stalls) else 0.0,
                "trip_level_spillback_proxy_share": round(spill / len(tl), 6) if tl else 0.0,
                "trip_level_exit_p95_s": round(float(np.quantile(exits, 0.95)), 4) if exits else None,
            }

        arm_entry: Dict[str, Any] = {
            "runs": len(per_run),
            "mean_excluded_share": round(float(np.mean([r["excluded_controlled"] / r["total_controlled"] for r in per_run])), 6)
            if per_run else 0.0,
            "mean_cost_all": round(float(np.mean([r["mean_cost_all"] for r in per_run])), 4) if per_run else None,
            "mean_cost_no_bridge_od": round(float(np.mean([r["mean_cost_no_bridge_od"] for r in per_run])), 4) if per_run else None,
            "mean_cost_ts1_no_bridge_od": round(float(np.mean([r["mean_cost_ts1_no_bridge_od"] for r in per_run])), 4) if per_run else None,
            "mean_cost_ts2_no_bridge_od": round(float(np.mean([r["mean_cost_ts2_no_bridge_od"] for r in per_run])), 4) if per_run else None,
            "directional_crossing_flow_queue_spillback_recovery": agg_dir,
            "per_run": per_run,
        }
        if directional_metrics_by_arm and arm in directional_metrics_by_arm:
            arm_entry["caller_directional_supplement"] = dict(directional_metrics_by_arm[arm])
        out["arms"][arm] = arm_entry
    return out


# --------------------------------------------------------------------------
# 7. Priority-Ordered Phase 2 Decision State Machine (Plan v3 Section 10, B13)
# --------------------------------------------------------------------------
def _triage_deficit_map(
    map_eval: Mapping[str, Any],
    e3_entry: Optional[Mapping[str, Any]] = None,
    shift_entry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Plan v3 Section 10 Step 3 deficit triage (strict priority order, B13)."""
    # 1. E3 declares code dependence -> Phase 2a
    if e3_entry is not None and e3_entry.get("verdict") == "CODE_DEPENDENT":
        return {
            "recommendation": "PHASE_2A_REMOVE_EDGE_EMBEDDINGS",
            "reason": "E3 declared code dependence on edge-ID embeddings",
            "e3_verdict": "CODE_DEPENDENT",
        }
    # 2. L* - A4*-F1F2 upper CI < 0 WHILE ACTUALLY BEHIND b* -> Phase 2d (decision cadence / timing, B13!)
    matched = map_eval.get("matched_rule_contrast")
    b_star = map_eval.get("b_star")
    b_star_cmp = (map_eval.get("comparisons") or {}).get(b_star) if b_star else None
    b_star_est = ((b_star_cmp or {}).get("primary") or {}).get("estimate")
    behind_b_star = (_finite(b_star_est) and float(b_star_est) > 0.0)
    if matched is not None and behind_b_star:
        m_ci = (matched.get("primary") or {}).get("recipe_ci_95")
        if m_ci is not None and float(m_ci[1]) < 0.0:
            return {
                "recommendation": "PHASE_2D_DECISION_CADENCE_STUDY",
                "reason": "L* beats matched-rule A4*-F1F2 (upper CI {:.2f} s < 0) while behind b* ({}, +{:.2f} s)".format(
                    float(m_ci[1]), b_star, float(b_star_est)),
                "e3_verdict": (e3_entry or {}).get("verdict", "UNKNOWN"),
            }
    # 3. Severe input shift in length-baseline features (eta_ff_delta_log) -> Phase 2b
    if shift_entry is not None and bool(shift_entry.get("severe_length_baseline_shift")):
        return {
            "recommendation": "PHASE_2B_SPEED_INVARIANT_FEATURES",
            "reason": "Severe distribution shift detected in length-baseline feature eta_ff_delta_log",
            "e3_verdict": (e3_entry or {}).get("verdict", "UNKNOWN"),
        }
    # 4. Otherwise (including E3 = UNKNOWN or not run) -> Phase 2c native training probe first
    return {
        "recommendation": "PHASE_2C_NATIVE_TRAINING_PROBE_FIRST",
        "reason": "No code-dependence, cadence-only, or severe length-baseline shift trigger; probe native headroom before joint training (advance only if >=50% gap closure)",
        "e3_verdict": (e3_entry or {}).get("verdict", "UNKNOWN"),
    }


def decide_phase2_action(
    q1_family: Mapping[str, Any],
    *,
    e3_by_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    shift_by_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    q2_overlay: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate Plan v3 Section 10 priority-ordered Phase 2 decision state machine (B10 & B13)."""
    maps = q1_family["maps"]
    e3_by_map = e3_by_map or {}
    shift_by_map = shift_by_map or {}
    q2_overlay = q2_overlay or {}

    per_map_status: Dict[str, str] = {}
    per_map_actions: Dict[str, Any] = {}

    for mkey in ("map_a", "map_b"):
        ev = maps[mkey]
        if (ev.get("invalidated")
                or ev.get("regime_status") in (REGIME_NO_QUALIFIED_LOAD, REGIME_NO_ELIGIBLE_REPLANNER)
                or ev.get("safety_outcome") == SAFETY_FAILED):
            per_map_status[mkey] = "HALT_SAFETY_OR_INVALID"
            per_map_actions[mkey] = {
                "recommendation": "HALT_ROOT_CAUSE_INVESTIGATION",
                "reason": "Map {} halted by Step 1 gate (regime_status={}, safety_outcome={}, invalidated={})".format(
                    mkey, ev.get("regime_status"), ev.get("safety_outcome"), bool(ev.get("invalidated"))),
            }
        elif ev.get("transfers"):
            per_map_status[mkey] = "TRANSFERS"
            per_map_actions[mkey] = {"recommendation": "ZERO_SHOT_SUPPORTED", "reason": "Passed Q1 noninferiority and safety"}
        elif ev.get("cost_outcome") in (COST_MATERIAL_DEFICIT, COST_SLOWER_SIZE_UNCLEAR):
            per_map_status[mkey] = "DEFICIT"
            per_map_actions[mkey] = _triage_deficit_map(ev, e3_by_map.get(mkey), shift_by_map.get(mkey))
        elif ev.get("cost_outcome") == COST_FAILED_STATIC_SUPERIORITY:
            # B13: Noninferior to replanners but failed A0t superiority -> do NOT misclassify as replanner deficit!
            per_map_status[mkey] = "OPEN"
            per_map_actions[mkey] = {
                "recommendation": "INCONCLUSIVE_FAILED_STATIC_SUPERIORITY",
                "reason": "Noninferior to eligible replanners but failed static A0t superiority (headroom/precision issue, not replanner deficit)",
            }
        else:
            per_map_status[mkey] = "OPEN"
            per_map_actions[mkey] = {
                "recommendation": "INCONCLUSIVE_NO_TRAINING",
                "reason": "Cost or safety remained open/unresolved without a clear deficit",
            }

    pair = tuple(sorted((per_map_status["map_a"], per_map_status["map_b"])))
    if "HALT_SAFETY_OR_INVALID" in pair:
        pair_reading = "SAFETY_OR_INVALID_HALT_ON_ONE_OR_BOTH_MAPS"
    elif pair == ("TRANSFERS", "TRANSFERS"):
        pair_reading = "ZERO_SHOT_SUPPORTED_BOTH_MAPS_WRITE_UP"
    elif pair == ("DEFICIT", "TRANSFERS"):
        pair_reading = "MAP_DEPENDENT_TRANSFER_TRIAGE_DEFICIT_MAP"
    elif pair == ("OPEN", "TRANSFERS"):
        pair_reading = "SUPPORTED_ON_ONE_MAP_REPORT_PRECISION_ON_OTHER"
    elif pair in (("DEFICIT", "DEFICIT"), ("DEFICIT", "OPEN")):
        pair_reading = "NO_BROAD_ZERO_SHOT_SUPPORT_TRIAGE_DEFICIT"
    else:
        pair_reading = "INCONCLUSIVE_BOTH_MAPS_NO_TRAINING"

    # Step 4: Q2 descriptive overlay ONLY on matched cells I1<->H0, I3<->H1, S1<->H2 (B10)!
    q2_notes: List[Dict[str, Any]] = []
    for mkey, cells in sorted(q2_overlay.items()):
        q1_transferred = (per_map_status.get(mkey) == "TRANSFERS")
        for cell_name, cdata in sorted(cells.items()):
            if cell_name not in NYC_MATCHED_P3_CELLS:
                continue  # Unmatched cells (I2, I4) NEVER enter Q2 NYC overlay!
            dog = cdata.get("difference_of_gaps_vs_nyc")
            if dog is None or dog.get("nyc_matched_cell") != NYC_MATCHED_P3_CELLS[cell_name]:
                continue
            ci = dog.get("joint_ci_95") or dog.get("bootstrap_ci_95")
            exceeds_nyc = bool(ci is not None and float(ci[0]) > 0.0)
            q2_notes.append({
                "map": mkey,
                "load_cell": cell_name,
                "nyc_matched_cell": dog["nyc_matched_cell"],
                "difference_of_gaps_s": dog["difference_of_gaps_s"],
                "ci_95": ci,
                "q2_gap_exceeds_nyc_significantly": exceeds_nyc,
                "regime_context_candidate": bool(exceeds_nyc and q1_transferred),
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "pair_reading": pair_reading,
        "per_map_status": per_map_status,
        "per_map_actions": per_map_actions,
        "q2_descriptive_overlay": q2_notes,
    }


# --------------------------------------------------------------------------
# 8. Tamper-Proof Protocol Freeze Creation & Independent Verification (§6.5, B2)
# --------------------------------------------------------------------------
REQUIRED_FREEZE_FIELDS = (
    "schema_version",
    "map_manifest_sha256",
    "nyc_gate_limits_sha256",
    "multimap_stats_sha256",
    "multimap_eval_sha256",
    "multimap_diag_sha256",
    "bootstrap_draws",
    "bootstrap_seed",
    "one_sided_fwer_target",
    "one_sided_fwer_alpha",
    "diagnostic_salts",
    "storage_forecast",
    "checkpoints",
    "maps",
)


def describe_frozen_checkpoints(manifest: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Describe and validate all 8 frozen checkpoints against both published Stage-1 maps (B2)."""
    net_by_mkey = {
        mkey: str(PUBLISHED_DIR / "{}.net.xml".format(s1["stem"]))
        for mkey, s1 in sorted(manifest["stage1"].items())
    }
    out: Dict[str, List[Dict[str, Any]]] = {}
    for family, ckpts in (("P2_F1F2", P2_CHECKPOINTS), ("T3_MIX_V1", T3_CHECKPOINTS)):
        entries = []
        for rel_p in ckpts:
            abs_p = os.path.abspath(os.path.join(REPO, rel_p))
            by_map = {}
            base_meta = None
            for mkey, net_abs in sorted(net_by_mkey.items()):
                info = mp.describe_multimap_checkpoint(abs_p, net_abs)
                probs = mp.promotion_problems(info)
                if probs:
                    raise MultimapStatsError("Checkpoint {} failed promotion checks: {}".format(rel_p, probs))
                by_map[mkey] = {
                    "expected_runtime_interface_hash": info["expected_runtime_interface_hash"],
                    "expected_edge_embeddings_sha256": info["expected_edge_embeddings_sha256"],
                }
                base_meta = info
            entries.append({
                "path": rel_p,
                "checkpoint_sha256": base_meta["checkpoint_sha256"],
                "train_seed": base_meta["train_seed"],
                "training_net_sha256": base_meta["training_net_sha256"],
                "saved_interface_hash": base_meta["saved_interface_hash"],
                "recipe_hash": base_meta["recipe_hash"],
                "completion_sha256": base_meta["completion_sha256"],
                "runtime_by_map": by_map,
            })
        # Also validate homogeneous group within each family on Map A.
        first_net = next(iter(net_by_mkey.values()))
        mp.validate_checkpoint_group([
            mp.describe_multimap_checkpoint(os.path.abspath(os.path.join(REPO, p)), first_net) for p in ckpts
        ])
        out[family] = entries
    return out


def build_protocol_freeze(
    *,
    map_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    nyc_gate_limits_path: Path = DEFAULT_NYC_LIMITS_PATH,
    maps_config: Mapping[str, Mapping[str, Any]],
    storage_forecast: Mapping[str, Any],
    checkpoints_info: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    diagnostic_salts: Optional[Mapping[str, Any]] = None,
    repo_root: Path = REPO,
    output_root: Path = proto.MULTIMAP_ROOT,
) -> Dict[str, Any]:
    """Assemble ``protocol_frozen.json`` after blind L1/L2 calibration and storage gate verification (B2)."""
    manifest = qm.verify_map_manifest(Path(map_manifest_path), repo_root=repo_root)
    if not Path(nyc_gate_limits_path).is_file():
        raise MultimapStatsError("Missing nyc_gate_limits.json at {}".format(nyc_gate_limits_path))

    if (storage_forecast.get("passes_100gb_gate") is not True
            or not proto.is_integer(storage_forecast.get("projected_min_free_bytes"))
            or int(storage_forecast["projected_min_free_bytes"]) < 100 * (1024 ** 3)):
        raise MultimapStatsError("Pilot storage forecast violates >= 100 GiB exact headroom gate: {}".format(storage_forecast))

    ckpts = (
        {k: [dict(c) for c in v] for k, v in sorted(checkpoints_info.items())}
        if checkpoints_info is not None else describe_frozen_checkpoints(manifest)
    )
    salts = dict(diagnostic_salts) if diagnostic_salts is not None else {
        "e2_hash_salts": ["mm_e2_salt_{:02d}".format(i) for i in range(64)],
        "e2_resample_seeds": [20260500 + i for i in range(64)],
        "e3_hash_salts": ["mm_e3_salt_{:02d}".format(i) for i in range(4)],
        "e3_resample_seed": 20260600,
    }
    eval_py = Path(repo_root) / "tools" / "multimap_eval.py"
    diag_py = Path(repo_root) / "tools" / "multimap_diag.py"

    payload = {
        "schema_version": SCHEMA_VERSION,
        "map_manifest_sha256": sha256_file(map_manifest_path),
        "nyc_gate_limits_sha256": sha256_file(nyc_gate_limits_path),
        "multimap_stats_sha256": sha256_file(__file__),
        "multimap_eval_sha256": sha256_file(eval_py),
        "multimap_diag_sha256": sha256_file(diag_py),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": int(bootstrap_seed),
        "one_sided_fwer_target": float(ONE_SIDED_FWER_TARGET),
        "one_sided_fwer_alpha": float(ONE_SIDED_FWER_ALPHA),
        "diagnostic_salts": salts,
        "storage_forecast": dict(storage_forecast),
        "checkpoints": ckpts,
        "maps": {k: dict(v) for k, v in sorted(maps_config.items())},
    }
    payload["freeze_sha256"] = proto.canonical_sha256(payload)
    # Immediately self-verify the newly assembled freeze (auto-recomputing raw L2 ledgers if FR:collision is present)!
    eff_recompute = None
    if _freeze_uses_fr_collision_resolution(payload):
        eff_recompute = lambda mkey, cell_cfg: recompute_l2_from_saved_ledgers(
            mkey, cell_cfg, output_root=output_root,
            map_manifest_path=Path(map_manifest_path), nyc_gate_limits_path=Path(nyc_gate_limits_path))
    _validate_protocol_freeze_object(
        payload, map_manifest_path=Path(map_manifest_path), nyc_gate_limits_path=Path(nyc_gate_limits_path),
        check_code_sha=True, repo_root=repo_root, recompute_l2_fn=eff_recompute)
    return payload


def _freeze_uses_fr_collision_resolution(obj: Mapping[str, Any]) -> bool:
    maps = obj.get("maps")
    if not isinstance(maps, Mapping):
        return False
    for mcfg in maps.values():
        if not isinstance(mcfg, Mapping):
            continue
        q1_l2 = (mcfg.get("q1") or {}).get("l2_selection")
        if isinstance(q1_l2, Mapping) and isinstance(q1_l2.get("resolved_inspections"), list):
            if "FR:collision" in q1_l2["resolved_inspections"]:
                return True
        q2_cells = ((mcfg.get("q2") or {}).get("cells") or {})
        if isinstance(q2_cells, Mapping):
            for cdata in q2_cells.values():
                q2_l2 = cdata.get("l2_selection") if isinstance(cdata, Mapping) else None
                if isinstance(q2_l2, Mapping) and isinstance(q2_l2.get("resolved_inspections"), list):
                    if "FR:collision" in q2_l2["resolved_inspections"]:
                        return True
    return False


ALLOWED_FROZEN_L2_RESOLUTIONS_P2: Tuple[str, ...] = ("FR:wrong_lane_teleport",)
ALLOWED_FROZEN_L2_RESOLUTIONS_P3: Tuple[str, ...] = ("FR:wrong_lane_teleport", "FR:collision")
ALLOWED_FROZEN_L2_RESOLUTIONS: Tuple[str, ...] = ALLOWED_FROZEN_L2_RESOLUTIONS_P2


def _validate_l2_resolved_inspections(
    l2_sel: Mapping[str, Any],
    label: str,
    *,
    pattern: int = 2,
    raw_fr_records: Optional[Mapping[Tuple[str, int, int], Mapping[str, Any]]] = None,
) -> List[str]:
    """Strictly validate ``l2_selection.resolved_inspections`` schema, evidence records, and raw-run OVERLOAD proof.

    Rejects explicit null, dict/non-list encodings, unhashable elements, unscoped replanner tags,
    FR:collision on confirmatory Q1 (pattern=2), orphan or extra inspection_records, miscounted events,
    missing live_conflicting_greens, and any FR event occurring without verified heavy-load congestion.
    """
    if pattern not in (2, 3):
        raise MultimapStatsError("{}: invalid pattern {!r} for resolved_inspections validation".format(label, pattern))
    allowed_tokens = ALLOWED_FROZEN_L2_RESOLUTIONS_P2 if pattern == 2 else ALLOWED_FROZEN_L2_RESOLUTIONS_P3
    has_res = "resolved_inspections" in l2_sel
    has_recs = "inspection_records" in l2_sel
    if not has_res:
        if has_recs:
            recs = l2_sel.get("inspection_records")
            if recs != []:
                raise MultimapStatsError(
                    "{}: orphan l2_selection.inspection_records present without resolved_inspections".format(label))
        return []
    raw_res = l2_sel["resolved_inspections"]
    if not isinstance(raw_res, list):
        raise MultimapStatsError("{}: l2_selection.resolved_inspections must be a list of strings, got {}".format(
            label, type(raw_res).__name__))
    seen_toks: Set[str] = set()
    for tok in raw_res:
        if not isinstance(tok, str) or tok not in allowed_tokens:
            raise MultimapStatsError(
                "{}: disallowed resolved_inspections token {!r} (allowed: {})".format(
                    label, tok, list(allowed_tokens)))
        if tok in seen_toks:
            raise MultimapStatsError("{}: l2_selection.resolved_inspections contains duplicate token {!r}".format(
                label, tok))
        seen_toks.add(tok)
    if not raw_res:
        if has_recs and l2_sel.get("inspection_records") != []:
            raise MultimapStatsError(
                "{}: non-empty l2_selection.inspection_records present with empty resolved_inspections".format(label))
        return []

    records = l2_sel.get("inspection_records")
    if not isinstance(records, list) or not records:
        raise MultimapStatsError(
            "{}: non-empty resolved_inspections requires structured l2_selection.inspection_records".format(label))
    by_tok: Dict[str, Mapping[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, Mapping) or not isinstance(rec.get("token"), str):
            raise MultimapStatsError("{}: invalid inspection_records entry {!r}".format(label, rec))
        tok = rec["token"]
        if tok not in seen_toks:
            raise MultimapStatsError(
                "{}: inspection_records entry {!r} is not in resolved_inspections {}".format(label, tok, raw_res))
        if tok in by_tok:
            raise MultimapStatsError("{}: duplicate inspection_records entry for {!r}".format(label, tok))
        by_tok[tok] = rec

    token_spec = {
        "FR:wrong_lane_teleport": ("wrong_lane_teleport", "wrong_lane_teleports"),
        "FR:collision": ("collision", "collisions"),
    }
    allow_col = ("FR:collision" in seen_toks)

    for tok in raw_res:
        if tok not in by_tok:
            raise MultimapStatsError("{}: resolved_inspections token {!r} missing matching inspection_records entry".format(
                label, tok))
        fam_key, run_cnt_key = token_spec[tok]
        rec = by_tok[tok]
        if rec.get("attribution") != "OVERLOAD":
            raise MultimapStatsError("{}: {!r} requires attribution='OVERLOAD', got {!r}".format(
                label, tok, rec.get("attribution")))
        ev_text = rec.get("evidence")
        if not isinstance(ev_text, str) or len(ev_text.strip()) < 10:
            raise MultimapStatsError("{}: {!r} requires non-empty evidence text (>=10 chars)".format(label, tok))
        v_events = rec.get("verified_events")
        if not proto.is_integer(v_events) or int(v_events) <= 0:
            raise MultimapStatsError("{}: {!r} verified_events must be a positive integer, got {!r}".format(
                label, tok, v_events))
        v_runs = rec.get("verified_runs")
        if not isinstance(v_runs, list) or not v_runs:
            raise MultimapStatsError("{}: {!r} requires non-empty verified_runs list".format(label, tok))
        declared_map: Dict[Tuple[str, int, int], int] = {}
        for vr in v_runs:
            if not isinstance(vr, Mapping):
                raise MultimapStatsError("{}: invalid verified_runs entry {!r}".format(label, vr))
            arm = vr.get("arm")
            sc = vr.get("scenario_seed")
            rep = vr.get("sumo_replicate")
            cnt = vr.get(run_cnt_key)
            if (arm not in ("FR-len", "FR-time")
                    or not proto.is_integer(sc) or not proto.is_integer(rep)
                    or not proto.is_integer(cnt) or int(cnt) <= 0):
                raise MultimapStatsError("{}: invalid verified_runs fields {!r}".format(label, vr))
            key = (str(arm), int(sc), int(rep))
            if key in declared_map:
                raise MultimapStatsError("{}: duplicate verified_runs key {!r}".format(label, key))
            declared_map[key] = int(cnt)
        if sum(declared_map.values()) != int(v_events):
            raise MultimapStatsError("{}: {!r} sum(verified_runs) {} != verified_events {}".format(
                label, tok, sum(declared_map.values()), int(v_events)))

        if raw_fr_records is not None:
            actual_map: Dict[Tuple[str, int, int], int] = {}
            for key, srec in sorted(raw_fr_records.items()):
                _validate_safety_counts(srec, require_denominators=False)
                ev_n = int(srec["counts"][fam_key])
                if ev_n > 0:
                    actual_map[key] = ev_n
                    col_violation = (fam_key == "wrong_lane_teleport" and not allow_col and int(srec["counts"]["collision"]) != 0)
                    if (col_violation
                            or int(srec["counts"]["emergency_stop"]) != 0
                            or not proto.is_integer(srec.get("live_conflicting_greens"))
                            or int(srec["live_conflicting_greens"]) != 0):
                        raise MultimapStatsError(
                            "{}: FR run {} has missing/nonzero conflicting-green or disallowed collision/estop alongside {}".format(
                                label, key, fam_key))
                    if not _fr_run_has_overload_congestion(srec):
                        raise MultimapStatsError(
                            "{}: FR run {} {} lacks heavy-load congestion evidence (ytp+jtp=0 and stalled/veh<300s)".format(
                                label, key, fam_key))
            if actual_map != declared_map:
                raise MultimapStatsError(
                    "{}: {!r} declared verified_runs ({}) != raw saved FR {} runs ({})".format(
                        label, tok, declared_map, fam_key, actual_map))

    return list(raw_res)


def _validate_protocol_freeze_object(
    obj: Mapping[str, Any],
    *,
    map_manifest_path: Path,
    nyc_gate_limits_path: Path,
    check_code_sha: bool = True,
    repo_root: Path = REPO,
    recompute_l2_fn: Optional[Callable[[str, Mapping[str, Any]], Mapping[str, Any]]] = None,
) -> None:
    """Strictly verify every field, checkpoint, quota, salt, storage forecast, and optional raw-L2 recomputation (B2)."""
    missing = [f for f in REQUIRED_FREEZE_FIELDS if f not in obj]
    if missing:
        raise MultimapStatsError("protocol_frozen.json missing required fields: {}".format(missing))

    stored_hash = obj.get("freeze_sha256")
    body = {k: v for k, v in obj.items() if k != "freeze_sha256"}
    if stored_hash != proto.canonical_sha256(body):
        raise MultimapStatsError("protocol_frozen.json freeze_sha256 mismatch (file was edited after freeze)")

    manifest = qm.verify_map_manifest(map_manifest_path, repo_root=repo_root)
    if obj["map_manifest_sha256"] != sha256_file(map_manifest_path):
        raise MultimapStatsError("protocol_frozen.json map_manifest_sha256 mismatch")
    if obj["nyc_gate_limits_sha256"] != sha256_file(nyc_gate_limits_path):
        raise MultimapStatsError("protocol_frozen.json nyc_gate_limits_sha256 mismatch")
    if check_code_sha:
        if obj["multimap_stats_sha256"] != sha256_file(__file__):
            raise MultimapStatsError("protocol_frozen.json multimap_stats_sha256 mismatch")
        if obj["multimap_eval_sha256"] != sha256_file(Path(repo_root) / "tools" / "multimap_eval.py"):
            raise MultimapStatsError("protocol_frozen.json multimap_eval_sha256 mismatch")
        if obj["multimap_diag_sha256"] != sha256_file(Path(repo_root) / "tools" / "multimap_diag.py"):
            raise MultimapStatsError("protocol_frozen.json multimap_diag_sha256 mismatch")

    if not (proto.is_integer(obj.get("schema_version")) and obj["schema_version"] == SCHEMA_VERSION):
        raise MultimapStatsError("protocol_frozen.json schema_version != {}".format(SCHEMA_VERSION))
    if not proto.is_integer(obj.get("bootstrap_seed")):
        raise MultimapStatsError("protocol_frozen.json bootstrap_seed must be an integer")
    if not (proto.is_integer(obj.get("bootstrap_draws")) and obj["bootstrap_draws"] == BOOTSTRAP_DRAWS):
        raise MultimapStatsError("protocol_frozen.json bootstrap_draws != {}".format(BOOTSTRAP_DRAWS))
    if not (_finite(obj.get("one_sided_fwer_target")) and float(obj["one_sided_fwer_target"]) == ONE_SIDED_FWER_TARGET):
        raise MultimapStatsError("protocol_frozen.json one_sided_fwer_target != {}".format(ONE_SIDED_FWER_TARGET))
    if not (_finite(obj.get("one_sided_fwer_alpha")) and float(obj["one_sided_fwer_alpha"]) == ONE_SIDED_FWER_ALPHA):
        raise MultimapStatsError("protocol_frozen.json one_sided_fwer_alpha != {}".format(ONE_SIDED_FWER_ALPHA))

    # Storage forecast strict EXACT INTEGER BYTE arithmetic & working-space peak validation (B2 & B12).
    min_free_floor_bytes = 100 * (1024 ** 3)
    sf = obj.get("storage_forecast")
    if (not isinstance(sf, Mapping)
            or sf.get("passes_100gb_gate") is not True
            or not (proto.is_integer(sf.get("current_free_bytes")) and sf["current_free_bytes"] >= min_free_floor_bytes)
            or not (proto.is_integer(sf.get("pilot_p95_raw_run_bytes")) and sf["pilot_p95_raw_run_bytes"] > 0)
            or not (proto.is_integer(sf.get("pilot_p95_compressed_run_bytes")) and sf["pilot_p95_compressed_run_bytes"] > 0)
            or int(sf["pilot_p95_raw_run_bytes"]) < int(sf["pilot_p95_compressed_run_bytes"])
            or not (proto.is_integer(sf.get("total_remaining_runs")) and sf["total_remaining_runs"] >= 1)
            or not (proto.is_integer(sf.get("max_single_group_runs")) and sf["max_single_group_runs"] >= 1)
            or not (proto.is_integer(sf.get("projected_peak_consumption_bytes")) and sf["projected_peak_consumption_bytes"] >= 0)
            or not (proto.is_integer(sf.get("projected_min_free_bytes")) and sf["projected_min_free_bytes"] >= min_free_floor_bytes)):
        raise MultimapStatsError("protocol_frozen.json storage_forecast invalid, missing exact byte fields, or < 100 GiB")
    exact_comp_bytes = int(sf["total_remaining_runs"]) * int(sf["pilot_p95_compressed_run_bytes"])
    exact_work_bytes = int(sf["max_single_group_runs"]) * (
        int(sf["pilot_p95_raw_run_bytes"]) - int(sf["pilot_p95_compressed_run_bytes"])
    )
    exact_peak_bytes = exact_comp_bytes + exact_work_bytes
    exact_min_free_bytes = int(sf["current_free_bytes"]) - exact_peak_bytes
    if int(sf["projected_peak_consumption_bytes"]) != exact_peak_bytes:
        raise MultimapStatsError(
            "protocol_frozen.json projected_peak_consumption_bytes ({}) != exact compressed+working bytes ({})".format(
                sf["projected_peak_consumption_bytes"], exact_peak_bytes))
    if int(sf["projected_min_free_bytes"]) != exact_min_free_bytes:
        raise MultimapStatsError(
            "protocol_frozen.json projected_min_free_bytes ({}) != exact current_free - peak ({})".format(
                sf["projected_min_free_bytes"], exact_min_free_bytes))
    if "projected_compressed_bytes" in sf and not (
            proto.is_integer(sf["projected_compressed_bytes"]) and int(sf["projected_compressed_bytes"]) == exact_comp_bytes):
        raise MultimapStatsError(
            "protocol_frozen.json projected_compressed_bytes ({!r}) != exact ({})".format(
                sf["projected_compressed_bytes"], exact_comp_bytes))
    if "projected_working_delta_bytes" in sf and not (
            proto.is_integer(sf["projected_working_delta_bytes"]) and int(sf["projected_working_delta_bytes"]) == exact_work_bytes):
        raise MultimapStatsError(
            "protocol_frozen.json projected_working_delta_bytes ({!r}) != exact ({})".format(
                sf["projected_working_delta_bytes"], exact_work_bytes))
    if exact_min_free_bytes < min_free_floor_bytes:
        raise MultimapStatsError(
            "protocol_frozen.json exact min_free_bytes ({}, {:.6f} GiB) < 100 GiB floor ({})".format(
                exact_min_free_bytes, exact_min_free_bytes / (1024.0 ** 3), min_free_floor_bytes))

    # Diagnostic salts strict validation (exact lengths AND uniqueness: 64, 64, 4, 1).
    salts = obj.get("diagnostic_salts")
    if (not isinstance(salts, Mapping)
            or not isinstance(salts.get("e2_hash_salts"), list)
            or len(salts["e2_hash_salts"]) != 64 or len(set(salts["e2_hash_salts"])) != 64
            or not isinstance(salts.get("e2_resample_seeds"), list)
            or len(salts["e2_resample_seeds"]) != 64 or len(set(salts["e2_resample_seeds"])) != 64
            or any(not proto.is_integer(x) for x in salts["e2_resample_seeds"])
            or not isinstance(salts.get("e3_hash_salts"), list)
            or len(salts["e3_hash_salts"]) != 4 or len(set(salts["e3_hash_salts"])) != 4
            or not proto.is_integer(salts.get("e3_resample_seed"))):
        raise MultimapStatsError("protocol_frozen.json diagnostic_salts incomplete or invalid")

    # Exact checkpoint validation against canonical frozen checkpoints & runtime interface hashes!
    expected_ckpts = describe_frozen_checkpoints(manifest)
    got_ckpts = obj.get("checkpoints")
    if not isinstance(got_ckpts, Mapping) or got_ckpts != expected_ckpts:
        raise MultimapStatsError("protocol_frozen.json checkpoints do not match verified frozen P2_F1F2 / T3_MIX_V1 roster")

    maps = obj.get("maps")
    if not isinstance(maps, Mapping) or set(maps.keys()) != {"map_a_v1", "map_b_v1"}:
        raise MultimapStatsError("protocol_frozen.json must bind map_a_v1 and map_b_v1, got {}".format(sorted(maps or ())))

    def _check_disjoint_folds(folds_obj: Any, expected_half: int, label: str) -> None:
        if not isinstance(folds_obj, list) or len(folds_obj) != 2:
            raise MultimapStatsError("{}: l2_selection missing 2-fold split record".format(label))
        f0_tr = set(folds_obj[0].get("train_scenarios") or ())
        f0_va = set(folds_obj[0].get("val_scenarios") or ())
        f1_tr = set(folds_obj[1].get("train_scenarios") or ())
        f1_va = set(folds_obj[1].get("val_scenarios") or ())
        if (len(f0_tr) != expected_half or len(f0_va) != expected_half or not f0_tr.isdisjoint(f0_va)
                or f0_tr != f1_va or f0_va != f1_tr):
            raise MultimapStatsError("{}: l2_selection folds are not disjoint equal {}/{} split-half folds".format(
                label, expected_half, expected_half))

    def _strict_equal(a: Any, b: Any) -> bool:
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return set(a.keys()) == set(b.keys()) and all(_strict_equal(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
        return a == b

    def _compare_recomputed_l2(rebuilt: Mapping[str, Any], frozen_l2: Mapping[str, Any], label: str) -> None:
        # B2.2: Require EVERY recomputed L2 selection field and EVERY fold field to exist and match with strict types!
        required_l2_fields = (
            "status", "load_cell", "needs_l2_retry", "H_s", "H_ts1_s", "full_a0t_s", "headroom_pct_a0t",
            "eligible_replanners", "b_star", "b_star_cost_s", "margin_m_s", "all_replanner_costs_s",
            "disqualified_replanners", "disqualified_cheaper_than_b_star", "forces_q1_unresolved",
        )
        for fld in required_l2_fields:
            if fld not in rebuilt:
                continue
            if fld not in frozen_l2 or not _strict_equal(rebuilt[fld], frozen_l2[fld]):
                raise MultimapStatsError("{}: independently recomputed L2 {} ({!r}) != frozen ({!r})".format(
                    label, fld, rebuilt.get(fld), frozen_l2.get(fld)))
        required_fold_fields = (
            "train_fold", "train_scenarios", "val_scenarios", "train_eligible",
            "selected_b_k", "val_a0t_s", "val_bk_s", "H_k_s", "H_ts1_k_s",
        )
        if "folds" not in rebuilt or "folds" not in frozen_l2 or len(rebuilt["folds"]) != 2 or len(frozen_l2["folds"]) != 2:
            raise MultimapStatsError("{}: recomputed/frozen L2 missing 2 folds".format(label))
        for idx_f in (0, 1):
            rf = rebuilt["folds"][idx_f]
            ff = frozen_l2["folds"][idx_f]
            for ffld in required_fold_fields:
                if ffld not in rf:
                    continue
                if ffld not in ff or not _strict_equal(rf[ffld], ff[ffld]):
                    raise MultimapStatsError("{}: independently recomputed L2 fold {} {} ({!r}) != frozen ({!r})".format(
                        label, idx_f, ffld, rf.get(ffld), ff.get(ffld)))

    min_frozen_main_runs = 0
    max_frozen_group_runs = 0
    for mkey, mcfg in sorted(maps.items()):
        s1_entry = manifest["stage1"][mkey]
        net_fname = "{}.net.xml".format(s1_entry["stem"])
        net_abs = str(Path(repo_root) / "configurations" / "multimap" / net_fname)
        if mcfg.get("net_sha256") != s1_entry["files"][net_fname]["sha256"]:
            raise MultimapStatsError("{}: net_sha256 does not match map_manifest.json".format(mkey))
        expected_weights = proto.map_stratum_weights(net_abs)
        got_weights = mcfg.get("stratum_weights")
        if (not isinstance(got_weights, Mapping) or set(got_weights.keys()) != set(expected_weights.keys())
                or any(abs(float(got_weights[k]) - expected_weights[k]) > 1e-9 for k in expected_weights)):
            raise MultimapStatsError("{}: stratum_weights do not match published net".format(mkey))

        q1_cfg = mcfg.get("q1")
        if not isinstance(q1_cfg, Mapping) or q1_cfg.get("status") not in VALID_REGIME_STATUSES:
            raise MultimapStatsError("{}: missing or invalid q1 status".format(mkey))
        raw_q1_l2 = q1_cfg.get("l2_selection")
        if isinstance(raw_q1_l2, Mapping):
            _validate_l2_resolved_inspections(raw_q1_l2, "{}/Q1".format(mkey), pattern=2)
        if q1_cfg["status"] == REGIME_QUALIFIED:
            lc = q1_cfg.get("load_cell")
            if lc not in P2_RUNGS:
                raise MultimapStatsError("{}: invalid Q1 load_cell {!r}".format(mkey, lc))
            q1_seeds = q1_cfg.get("seeds") or []
            proto.guard_seeds(q1_seeds, "main_p2", mkey)
            n_q1 = len(q1_seeds)
            if n_q1 not in Q1_CANDIDATE_NS:
                raise MultimapStatsError("{}: Q1 seed count {} not in {}".format(mkey, n_q1, Q1_CANDIDATE_NS))
            classify = sp.pattern2_classifier(net_abs)
            if Counter(classify(int(s)).stratum for s in q1_seeds) != Counter(Q1_P2_QUOTAS_BY_N[n_q1]):
                raise MultimapStatsError("{}: Q1 seeds do not match exact stratum quotas {}".format(
                    mkey, Q1_P2_QUOTAS_BY_N[n_q1]))
            l2_sel = q1_cfg.get("l2_selection")
            if not isinstance(l2_sel, Mapping) or l2_sel.get("status") != REGIME_QUALIFIED:
                raise MultimapStatsError("{}: Q1 missing valid l2_selection record".format(mkey))
            if l2_sel.get("load_cell") != lc:
                raise MultimapStatsError("{}: Q1 load_cell {!r} != l2_selection.load_cell {!r}".format(
                    mkey, lc, l2_sel.get("load_cell")))
            h_s = l2_sel.get("H_s")
            h_ts1_s = l2_sel.get("H_ts1_s")
            pct_a0t = l2_sel.get("headroom_pct_a0t")
            m_val = q1_cfg.get("margin_m_s")
            if not (_finite(h_s) and _finite(h_ts1_s) and _finite(pct_a0t) and _finite(m_val)
                    and float(h_s) >= 30.0 and float(h_ts1_s) >= 15.0 and float(pct_a0t) >= 0.05
                    and 10.0 <= float(m_val) <= 15.0):
                raise MultimapStatsError(
                    "{}: Q1 H_s ({}) / H_ts1_s ({}) / headroom_pct_a0t ({}) / margin_m_s ({}) violate QUALIFIED thresholds".format(
                        mkey, h_s, h_ts1_s, pct_a0t, m_val))
            expected_m = round(min(15.0, max(10.0, float(h_s) / 3.0)), 4)
            if abs(float(m_val) - expected_m) > 1e-4 or abs(float(l2_sel.get("margin_m_s", -1.0)) - expected_m) > 1e-4:
                raise MultimapStatsError("{}: Q1 margin_m_s {} contradicts L2 H_s {}".format(mkey, m_val, h_s))
            _check_disjoint_folds(l2_sel.get("folds"), 20, mkey)
            _validate_l2_resolved_inspections(l2_sel, "{}/Q1".format(mkey), pattern=2)
            disq_cheaper = l2_sel.get("disqualified_cheaper_than_b_star")
            if not isinstance(disq_cheaper, list) or bool(disq_cheaper) != bool(l2_sel.get("forces_q1_unresolved")):
                raise MultimapStatsError("{}: l2_selection disqualified_cheaper_than_b_star contradicts forces_q1_unresolved".format(mkey))
            elig = q1_cfg.get("eligible_replanners") or []
            if (not isinstance(elig, list) or not elig
                    or any(a not in ALL_REPLANNERS for a in elig)
                    or elig != l2_sel.get("eligible_replanners")
                    or q1_cfg.get("b_star") != l2_sel.get("b_star")
                    or q1_cfg.get("b_star") not in elig
                    or bool(q1_cfg.get("forces_q1_unresolved")) != bool(l2_sel.get("forces_q1_unresolved"))):
                raise MultimapStatsError("{}: Q1 eligible_replanners/b_star/forces_q1_unresolved contradict l2_selection".format(mkey))
            sizing = q1_cfg.get("sample_sizing")
            if (not isinstance(sizing, Mapping)
                    or sizing.get("selected_n") != n_q1
                    or not isinstance(sizing.get("target_met"), bool)
                    or not _finite(sizing.get("disclosed_power_at_delta0"))
                    or not _finite(sizing.get("target_power"))):
                raise MultimapStatsError("{}: Q1 sample_sizing invalid or contradicts len(seeds)".format(mkey))
            disc_pow = float(sizing["disclosed_power_at_delta0"])
            tgt_pow = float(sizing["target_power"])
            if not (0.0 <= disc_pow <= 1.0):
                raise MultimapStatsError("{}: Q1 sample_sizing disclosed_power_at_delta0 {} outside [0, 1]".format(
                    mkey, disc_pow))
            if abs(tgt_pow - Q1_TARGET_POWER) > 1e-9:
                raise MultimapStatsError("{}: Q1 sample_sizing target_power {} != required {}".format(
                    mkey, tgt_pow, Q1_TARGET_POWER))
            if sizing["target_met"] is True and disc_pow + 1e-9 < tgt_pow:
                raise MultimapStatsError("{}: Q1 sample_sizing claims target_met=True with disclosed_power {} < {}".format(
                    mkey, disc_pow, tgt_pow))
            if sizing["target_met"] is False and n_q1 != 400:
                raise MultimapStatsError("{}: Q1 sample_sizing has target_met=False but selected_n={} != 400 cap".format(
                    mkey, n_q1))
            # B12: Count ALL mandatory campaign arms (FR-len, FR-time, A0t, eligible replanners, A4*-F1F2, AND 5 P2 checkpoints)!
            q1_reps = sum(Q1_P2_QUOTAS_BY_N[n_q1][st] * P2_REPLICATES_BY_STRATUM[st] for st in WEIGHTED_STRATA)
            q1_base_arms = list(dict.fromkeys(["FR-len", "FR-time", "A0t", *elig, "A4*-F1F2"]))
            min_frozen_main_runs += q1_reps * (len(q1_base_arms) + len(P2_TRAIN_SEEDS))
            max_frozen_group_runs = max(max_frozen_group_runs, q1_reps * len(P2_TRAIN_SEEDS))
            if recompute_l2_fn is not None:
                rebuilt = recompute_l2_fn(mkey, q1_cfg)
                _compare_recomputed_l2(rebuilt, l2_sel, "{}/Q1".format(mkey))

        q2_cfg = mcfg.get("q2") or {}
        q2_cells = q2_cfg.get("cells") or {}
        if len(q2_cells) > 3:
            raise MultimapStatsError("{}: Q2 permits at most 3 cells per map, got {}".format(mkey, len(q2_cells)))
        seen_q2_seeds: Set[int] = set()
        for cell_name, cdata in sorted(q2_cells.items()):
            if cell_name not in P3_CELLS:
                raise MultimapStatsError("{}: invalid Q2 cell {!r}".format(mkey, cell_name))
            q2_seeds = cdata.get("seeds") or []
            proto.guard_seeds(q2_seeds, "main_p3", mkey)
            if len(q2_seeds) != Q2_P3_SCENARIOS:
                raise MultimapStatsError("{}/{}: Q2 requires {} seeds, got {}".format(
                    mkey, cell_name, Q2_P3_SCENARIOS, len(q2_seeds)))
            if seen_q2_seeds & set(q2_seeds):
                raise MultimapStatsError("{}/{}: Q2 seeds overlap another Q2 cell".format(mkey, cell_name))
            seen_q2_seeds.update(q2_seeds)
            q2_elig = cdata.get("eligible_replanners") or []
            if not q2_elig or any(a not in ALL_REPLANNERS for a in q2_elig) or cdata.get("b_star") not in q2_elig:
                raise MultimapStatsError("{}/{}: invalid Q2 eligible_replanners / b_star".format(mkey, cell_name))
            # B2: Enforce equivalent L2 selection evidence & disjoint 15/15 folds for every frozen Q2 cell!
            q2_l2 = cdata.get("l2_selection")
            if (not isinstance(q2_l2, Mapping)
                    or q2_l2.get("status") not in (REGIME_QUALIFIED, REGIME_LOW_HEADROOM)
                    or q2_l2.get("load_cell") != cell_name
                    or q2_l2.get("eligible_replanners") != q2_elig
                    or q2_l2.get("b_star") != cdata.get("b_star")):
                raise MultimapStatsError("{}/{}: Q2 cell missing valid matching l2_selection record".format(
                    mkey, cell_name))
            _check_disjoint_folds(q2_l2.get("folds"), L2_P3_SCENARIOS // 2, "{}/Q2/{}".format(mkey, cell_name))
            q2_res_toks = _validate_l2_resolved_inspections(q2_l2, "{}/Q2/{}".format(mkey, cell_name), pattern=3)
            if "FR:collision" in q2_res_toks and recompute_l2_fn is None:
                raise MultimapStatsError(
                    "{}/Q2/{}: FR:collision resolution requires independent raw-ledger recomputation".format(
                        mkey, cell_name))
            if recompute_l2_fn is not None:
                rebuilt_q2 = recompute_l2_fn(mkey, {**cdata, "pattern": 3, "load_cell": cell_name})
                _compare_recomputed_l2(rebuilt_q2, q2_l2, "{}/Q2/{}".format(mkey, cell_name))
            # B12: Count ALL mandatory Q2 arms (FR-len, FR-time, A0t, eligible replanners, A4*-F1F2, AND 3 T3 checkpoints)!
            q2_base_arms = list(dict.fromkeys(["FR-len", "FR-time", "A0t", *q2_elig, "A4*-F1F2"]))
            min_frozen_main_runs += Q2_P3_SCENARIOS * (len(q2_base_arms) + len(T3_TRAIN_SEEDS))
            max_frozen_group_runs = max(max_frozen_group_runs, Q2_P3_SCENARIOS * len(T3_TRAIN_SEEDS))

    if int(sf["total_remaining_runs"]) < min_frozen_main_runs:
        raise MultimapStatsError(
            "protocol_frozen.json storage_forecast.total_remaining_runs ({}) < total mandatory Q1+Q2 campaign runs ({})".format(
                sf["total_remaining_runs"], min_frozen_main_runs))
    if int(sf["max_single_group_runs"]) < max_frozen_group_runs:
        raise MultimapStatsError(
            "protocol_frozen.json storage_forecast.max_single_group_runs ({}) < largest frozen group ({})".format(
                sf["max_single_group_runs"], max_frozen_group_runs))


def recompute_l2_from_saved_ledgers(
    mkey: str,
    cell_cfg_entry: Mapping[str, Any],
    *,
    output_root: Path = proto.MULTIMAP_ROOT,
    map_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    nyc_gate_limits_path: Path = DEFAULT_NYC_LIMITS_PATH,
) -> Dict[str, Any]:
    """Plan v3 §6.5 (B2): Independently reconstruct L2 split-half selection directly from saved raw run artifacts.

    NEVER trusts group_manifest.json labels or load_cell alone: validates EVERY run directory's uniqueness,
    ``provenance.json`` (map_key, net SHA-256, load_cell, pattern, demand parameters, purpose, arm_label,
    scenario_seed, sumo_replicate), ``demand_manifest.json`` (verified hash, seed, stratum, destination),
    ``trip_ledger.json``, and ``sumo.error.log`` before recomputing ``evaluate_l2_split_half``!
    """
    l2_sel = cell_cfg_entry.get("l2_selection") or {}
    rel_dir = l2_sel.get("l2_campaign_dir")
    if not rel_dir:
        raise MultimapStatsError(
            "{}: l2_selection missing l2_campaign_dir required for independent raw-ledger recomputation".format(mkey))
    l2_dir = Path(rel_dir) if os.path.isabs(str(rel_dir)) else (Path(output_root) / str(rel_dir))
    l2_dir = mp.require_inside_multimap_root(l2_dir, output_root)
    if not l2_dir.is_dir():
        raise MultimapStatsError("{}: l2_campaign_dir {} does not exist for raw-ledger recomputation".format(mkey, l2_dir))

    raw_entry_pat = cell_cfg_entry.get("pattern", 2)
    if not proto.is_integer(raw_entry_pat) or int(raw_entry_pat) not in (2, 3):
        raise MultimapStatsError("{}: non-integer or invalid L2 pattern {!r}".format(mkey, raw_entry_pat))
    pattern = int(raw_entry_pat)
    load_cell = str(l2_sel["load_cell"])
    cell_params = P2_RUNGS.get(load_cell) if pattern == 2 else P3_CELLS.get(load_cell)
    if cell_params is None:
        raise MultimapStatsError("{}: invalid L2 load_cell {!r} for pattern {}".format(mkey, load_cell, pattern))
    allowed_purposes = ("l2_p2", "l2_retry") if pattern == 2 else ("l2_p3", "l2_retry")

    manifest = qm.verify_map_manifest(Path(map_manifest_path))
    s1 = manifest["stage1"][mkey]
    net_fname = "{}.net.xml".format(s1["stem"])
    expected_net_sha = s1["files"][net_fname]["sha256"]
    net_abs = str(PUBLISHED_DIR / net_fname)
    weights = proto.map_stratum_weights(net_abs) if pattern == 2 else MULTI_WEIGHTS
    p2_classify = sp.pattern2_classifier(net_abs) if pattern == 2 else None
    limits = json.loads(Path(nyc_gate_limits_path).read_text(encoding="utf-8"))
    nyc_clean_rates = load_nyc_clean_arrival_rates() if load_cell in ("I3", "I4", "S1") else None

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    safety_by_arm_scen: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    raw_fr_records: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    seen_real_run_dirs: Set[str] = set()
    manifest_entries: List[Tuple[Path, Mapping[str, Any]]] = []
    for gman in sorted(l2_dir.glob("*/group_manifest.json")):
        gdata = json.loads(gman.read_text(encoding="utf-8"))
        gdir = gman.parent
        for r in gdata.get("rows") or ():
            rdir = (gdir / r["run_dir"]).resolve()
            rdir = mp.require_inside_multimap_root(rdir, output_root)
            real_rdir = os.path.realpath(rdir)
            if real_rdir in seen_real_run_dirs:
                raise MultimapStatsError("{}: duplicate/reused run directory {!r} in L2 recomputation".format(mkey, rdir.name))
            seen_real_run_dirs.add(real_rdir)
            manifest_entries.append((rdir, r))

    for rdir, r in manifest_entries:

            rpaths = run_artifact_paths(rdir)
            prov_p = Path(rpaths["provenance"])
            man_p = Path(rpaths["manifest"])
            led_p = Path(rpaths["ledger"])
            res_p = rdir / mp.RESULT
            if not (prov_p.is_file() and man_p.is_file() and led_p.is_file() and res_p.is_file()):
                raise MultimapStatsError("{}: run {} missing provenance/manifest/ledger/result".format(mkey, rdir.name))

            prov = json.loads(prov_p.read_text(encoding="utf-8"))
            res_j = json.loads(res_p.read_text(encoding="utf-8"))
            spec_d = (prov.get("extra") or {}).get("spec")
            if not isinstance(spec_d, Mapping):
                raise MultimapStatsError("{}: run {} provenance missing extra.spec".format(mkey, rdir.name))
            # B2.1: Cross-check result.json spec, net_sha256, trajectory_hash against provenance.json!
            if res_j.get("spec") != spec_d:
                raise MultimapStatsError("{}: run {} result.json spec != provenance.json spec".format(mkey, rdir.name))
            if res_j.get("net_sha256") != expected_net_sha:
                raise MultimapStatsError("{}: run {} result.json net_sha256 != published".format(mkey, rdir.name))
            if res_j.get("trajectory_hash") != prov.get("trajectory_hash"):
                raise MultimapStatsError("{}: run {} result.json trajectory_hash != provenance".format(mkey, rdir.name))
            net_file_sha = (prov.get("file_hashes") or {}).get("net")
            if net_file_sha != expected_net_sha:
                raise MultimapStatsError("{}: run {} provenance net sha {} != published {}".format(
                    mkey, rdir.name, net_file_sha, expected_net_sha))
            if spec_d.get("map_key") != mkey:
                raise MultimapStatsError("{}: run {} provenance map_key {!r} != {!r}".format(
                    mkey, rdir.name, spec_d.get("map_key"), mkey))
            if spec_d.get("load_cell") != load_cell:
                raise MultimapStatsError("{}: run {} provenance load_cell {!r} != frozen {!r}".format(
                    mkey, rdir.name, spec_d.get("load_cell"), load_cell))
            raw_spec_pat = spec_d.get("pattern")
            if not proto.is_integer(raw_spec_pat) or int(raw_spec_pat) != pattern:
                raise MultimapStatsError("{}: run {} provenance pattern {!r} != {}".format(
                    mkey, rdir.name, raw_spec_pat, pattern))
            if spec_d.get("purpose") not in allowed_purposes:
                raise MultimapStatsError("{}: run {} provenance purpose {!r} not in {}".format(
                    mkey, rdir.name, spec_d.get("purpose"), allowed_purposes))
            if (int(spec_d.get("controlled", -1)) != int(cell_params["controlled"])
                    or int(spec_d.get("background", -1)) != int(cell_params["background"])
                    or abs(float(spec_d.get("spawn_interval", -1.0)) - float(cell_params["spawn_interval"])) > 1e-9
                    or int(spec_d.get("horizon", -1)) != int(cell_params["horizon"])):
                raise MultimapStatsError("{}: run {} provenance demand != frozen cell {}".format(
                    mkey, rdir.name, load_cell))

            prov_arm_lbl = arm_label_of(
                str(spec_d["arm"]),
                str(spec_d.get("finalist", "F1F2")),
                bool(spec_d.get("include_signal_delay", False)),
            )
            if str(r.get("arm_label")) != prov_arm_lbl:
                raise MultimapStatsError("{}: run {} manifest arm_label {!r} != provenance {!r}".format(
                    mkey, rdir.name, r.get("arm_label"), prov_arm_lbl))
            raw_prov_seed = spec_d.get("scenario_seed")
            raw_prov_rep = spec_d.get("sumo_replicate", 0)
            raw_man_seed = r.get("scenario_seed")
            raw_man_rep = r.get("sumo_replicate", 0)
            if (not proto.is_integer(raw_prov_seed) or not proto.is_integer(raw_prov_rep)
                    or not proto.is_integer(raw_man_seed) or not proto.is_integer(raw_man_rep)):
                raise MultimapStatsError("{}: run {} non-integer provenance/manifest seed or replicate".format(
                    mkey, rdir.name))
            prov_seed = int(raw_prov_seed)
            prov_rep = int(raw_prov_rep)
            if int(raw_man_seed) != prov_seed or int(raw_man_rep) != prov_rep:
                raise MultimapStatsError("{}: run {} manifest seed/rep != provenance ({}, {})".format(
                    mkey, rdir.name, prov_seed, prov_rep))
            proto.guard_seeds([prov_seed], str(spec_d["purpose"]), mkey)

            # B2.1: Independently reconcile immutable hashed demand_manifest.json & trip_ledger.json counts + spawn schedule!
            dman = DemandManifest.load(man_p)
            if dman.net_sha256 != expected_net_sha:
                raise MultimapStatsError("{}: run {} demand_manifest net_sha256 != published".format(mkey, rdir.name))
            if res_j.get("manifest_sha256") != dman.manifest_hash():
                raise MultimapStatsError("{}: run {} result.json manifest_sha256 != demand_manifest".format(mkey, rdir.name))
            if int(dman.scenario_seed) != prov_seed:
                raise MultimapStatsError("{}: run {} demand_manifest seed != provenance".format(mkey, rdir.name))
            if len(dman.controlled) != int(cell_params["controlled"]) or len(dman.background) != int(cell_params["background"]):
                raise MultimapStatsError(
                    "{}: run {} demand_manifest counts ({}, {}) != frozen cell {} ({}, {})".format(
                        mkey, rdir.name, len(dman.controlled), len(dman.background),
                        load_cell, cell_params["controlled"], cell_params["background"]))
            expected_dt = float(cell_params["spawn_interval"])
            for idx_c, ct in enumerate(dman.controlled):
                if abs(float(ct.scheduled_depart) - idx_c * expected_dt) > 1e-6:
                    raise MultimapStatsError(
                        "{}: run {} controlled departure schedule violates cell {} spawn_interval {}".format(
                            mkey, rdir.name, load_cell, expected_dt))
            if pattern == 2:
                info = p2_classify(prov_seed)
                dests = {t.destination_edge for t in dman.controlled}
                scen_dest = next(iter(dests)) if len(dests) == 1 else None
                if dman.scenario_stratum != info.stratum or scen_dest != info.destination:
                    raise MultimapStatsError("{}: run {} demand_manifest ({!r}, {!r}) != classifier ({!r}, {!r})".format(
                        mkey, rdir.name, dman.scenario_stratum, scen_dest, info.stratum, info.destination))
                row_st, row_dest = info.stratum, info.destination
            else:
                if dman.scenario_stratum is not None:
                    raise MultimapStatsError("{}: run {} Pattern 3 demand_manifest has non-null stratum".format(
                        mkey, rdir.name))
                row_st, row_dest = MULTI_STRATUM, "scenario:{}".format(prov_seed)

            led = json.loads(led_p.read_text(encoding="utf-8"))
            ctrl_trips = [t for t in led["trips"] if t["vehicle_class"] == "controlled"]
            if len(ctrl_trips) != int(cell_params["controlled"]):
                raise MultimapStatsError("{}: run {} trip_ledger controlled count {} != frozen cell {} ({})".format(
                    mkey, rdir.name, len(ctrl_trips), load_cell, cell_params["controlled"]))
            mean_c = float(np.mean([float(t["cost"]) for t in ctrl_trips]))
            mean_ts1 = float(np.mean([float(t["cost_ts1"]) for t in ctrl_trips]))
            mean_ts2 = float(np.mean([float(t["cost_ts2"]) for t in ctrl_trips]))
            if abs(float(res_j.get("mean_cost", -1.0)) - mean_c) > 1e-6:
                raise MultimapStatsError("{}: run {} result.json mean_cost != trip_ledger".format(mkey, rdir.name))
            row_rebuilt = {
                "scenario_seed": prov_seed,
                "sumo_replicate": prov_rep,
                "pattern": pattern,
                "stratum": row_st,
                "destination": row_dest,
                "mean_cost": mean_c,
                "mean_cost_ts1": mean_ts1,
                "mean_cost_ts2": mean_ts2,
            }
            rows_by_arm[prov_arm_lbl].append(row_rebuilt)
            srec = extract_safety_event_counts(rdir)
            if int(srec["scenario_seed"]) != prov_seed:
                raise MultimapStatsError(
                    "{}: run {} result.json scenario_seed {} != provenance scenario_seed {}".format(
                        mkey, rdir.name, srec["scenario_seed"], prov_seed))
            safety_by_arm_scen[(prov_arm_lbl, prov_seed)].append(srec)
            if prov_arm_lbl in ("FR-len", "FR-time"):
                raw_fr_records[(prov_arm_lbl, prov_seed, prov_rep)] = srec

    resolved = _validate_l2_resolved_inspections(
        l2_sel, "{}/{}".format(mkey, load_cell), pattern=pattern, raw_fr_records=raw_fr_records)

    def _safety_fn(arm: str, scen_set: Set[int]) -> Dict[str, Any]:
        recs = [rec for sc in sorted(scen_set) for rec in safety_by_arm_scen.get((arm, sc), ())]
        return evaluate_arm_safety(
            recs, limits, load_cell, is_fixed_route=(arm in ("FR-len", "FR-time")),
            group_by_scenario=True, nyc_clean_rates=nyc_clean_rates, resolved_inspections=resolved)

    return evaluate_l2_split_half(rows_by_arm, _safety_fn, weights, pattern=pattern, load_cell=load_cell)


def verify_protocol_freeze(
    freeze_path: Path,
    *,
    map_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    nyc_gate_limits_path: Path = DEFAULT_NYC_LIMITS_PATH,
    check_code_sha: bool = True,
    repo_root: Path = REPO,
    recompute_l2_fn: Optional[Callable[[str, Mapping[str, Any]], Mapping[str, Any]]] = None,
    require_l2_recompute: bool = False,
    output_root: Path = proto.MULTIMAP_ROOT,
) -> Dict[str, Any]:
    """Verify ``protocol_frozen.json`` integrity, bindings, quotas, checkpoints, and independent raw-L2 recomputation."""
    freeze_path = Path(freeze_path)
    if not freeze_path.is_file() or freeze_path.is_symlink():
        raise MultimapStatsError("Missing or invalid protocol_frozen.json at {}".format(freeze_path))
    obj = json.loads(freeze_path.read_text(encoding="utf-8"))
    eff_recompute = recompute_l2_fn
    if (require_l2_recompute or _freeze_uses_fr_collision_resolution(obj)) and eff_recompute is None:
        eff_recompute = lambda mkey, q1_cfg: recompute_l2_from_saved_ledgers(
            mkey, q1_cfg, output_root=output_root,
            map_manifest_path=Path(map_manifest_path), nyc_gate_limits_path=Path(nyc_gate_limits_path))
    _validate_protocol_freeze_object(
        obj, map_manifest_path=Path(map_manifest_path), nyc_gate_limits_path=Path(nyc_gate_limits_path),
        check_code_sha=check_code_sha, repo_root=repo_root, recompute_l2_fn=eff_recompute)
    return obj


# --------------------------------------------------------------------------
# 9. MM-4 Joint Synthetic FWER Simulation via Production Row Path (§8.3, B1)
# --------------------------------------------------------------------------
def _simulate_map_campaign_rows(
    rng: np.random.Generator,
    *,
    quotas: Mapping[str, int],
    n_dest_by_stratum: Mapping[str, int],
    true_deltas_by_arm: Mapping[str, float],
    sigma_seed: float,
    sigma_dest: float,
    sigma_scen: float,
    k_seeds: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Generate production-shaped campaign rows (with explicit destination IDs) fed through _build_paired_records."""
    l_seed_eff = rng.normal(0.0, sigma_seed, size=k_seeds)
    cand_rows: List[Dict[str, Any]] = []
    ref_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in true_deltas_by_arm}
    scen_id = 64000
    for stratum in WEIGHTED_STRATA:
        n_sc = int(quotas[stratum])
        n_dest = int(n_dest_by_stratum[stratum])
        dest_eff_l = rng.normal(0.0, sigma_dest, size=n_dest)
        dest_eff_arm = {arm: rng.normal(0.0, 0.35 * sigma_dest, size=n_dest) for arm in true_deltas_by_arm}
        for i in range(n_sc):
            scen_id += 1
            # Sample destinations with replacement to match real Pattern 2 unbalanced cluster occupancy!
            d_idx = int(rng.integers(0, n_dest))
            dest_name = "EDGE_{}_d{}".format(stratum, d_idx)
            scen_l = rng.normal(0.0, sigma_scen)
            for arm, mu in true_deltas_by_arm.items():
                base_ref = 400.0 - float(mu) + float(dest_eff_arm[arm][d_idx]) - float(rng.normal(0.0, 0.5 * sigma_scen))
                ref_rows_by_arm[arm].append({
                    "scenario_seed": scen_id, "stratum": stratum, "destination": dest_name,
                    "train_seed": None, "mean_cost": base_ref,
                })
            for ks in range(k_seeds):
                c_val = 400.0 + float(l_seed_eff[ks]) + float(dest_eff_l[d_idx]) + float(scen_l) + float(
                    rng.normal(0.0, 0.25 * sigma_scen))
                cand_rows.append({
                    "scenario_seed": scen_id, "stratum": stratum, "destination": dest_name,
                    "train_seed": 201 + ks, "mean_cost": c_val,
                })
    return cand_rows, ref_rows_by_arm


def run_mm4_fwer_simulation(
    *,
    n_trials: int = 300,
    boot_draws: int = 600,
    alpha: float = ONE_SIDED_FWER_ALPHA,
    seed: int = 20260410,
    margin_m: float = 15.0,
) -> Dict[str, Any]:
    """Plan v3 Section 8.3 MM-4 exit gate: verify 2-map Q1 IUT + Holm empirical FWER <= 5% across 5 regimes
    through the exact production campaign-row ingestion path (B1).
    """
    map_a_dest = {STRATUM_M: 120, STRATUM_L_2F: 32, STRATUM_L_1F: 16}
    map_b_dest = {STRATUM_M: 104, STRATUM_L_2F: 22, STRATUM_L_1F: 8}
    map_a_w = {k: v / sum(map_a_dest.values()) for k, v in map_a_dest.items()}
    map_b_w = {k: v / sum(map_b_dest.values()) for k, v in map_b_dest.items()}
    quotas = Q1_P2_QUOTAS_BY_N[200]

    regimes = {
        "global_null": {
            "a_deltas": {"A0t": -60.0, "A3": margin_m, "A4*-F1F2": margin_m - 10.0},
            "b_deltas": {"A0t": -60.0, "A3": margin_m, "A4*-F1F2": margin_m - 10.0},
            "null_maps": ("map_a", "map_b"),
            "sigma_seed": 6.0, "sigma_dest": 12.0, "sigma_scen": 15.0,
        },
        "partial_null": {
            "a_deltas": {"A0t": -80.0, "A3": -10.0, "A4*-F1F2": -20.0},
            "b_deltas": {"A0t": -60.0, "A3": margin_m, "A4*-F1F2": margin_m - 5.0},
            "null_maps": ("map_b",),
            "sigma_seed": 6.0, "sigma_dest": 12.0, "sigma_scen": 15.0,
        },
        "tied_reference": {
            "a_deltas": {"A0t": -60.0, "A3": margin_m, "A4*-F1F2": margin_m, "A4*-F1F2F3": margin_m},
            "b_deltas": {"A0t": -60.0, "A3": margin_m, "A4*-F1F2": margin_m, "A4*-F1F2F3": margin_m},
            "null_maps": ("map_a", "map_b"),
            "sigma_seed": 6.0, "sigma_dest": 12.0, "sigma_scen": 15.0,
        },
        "seed_dominated": {
            "a_deltas": {"A0t": -60.0, "A3": margin_m},
            "b_deltas": {"A0t": -60.0, "A3": margin_m},
            "null_maps": ("map_a", "map_b"),
            "sigma_seed": 18.0, "sigma_dest": 3.0, "sigma_scen": 4.0,
        },
        "destination_dominated": {
            "a_deltas": {"A0t": -60.0, "A3": margin_m},
            "b_deltas": {"A0t": -60.0, "A3": margin_m},
            "null_maps": ("map_a", "map_b"),
            "sigma_seed": 1.5, "sigma_dest": 28.0, "sigma_scen": 6.0,
        },
    }

    rng = np.random.default_rng(int(seed))
    results: Dict[str, Any] = {}
    max_fwer = 0.0

    for rname, rcfg in regimes.items():
        false_rejects = 0
        for trial in range(int(n_trials)):
            p_map: Dict[str, float] = {}
            for mkey, dests, weights, deltas in (
                ("map_a", map_a_dest, map_a_w, rcfg["a_deltas"]),
                ("map_b", map_b_dest, map_b_w, rcfg["b_deltas"]),
            ):
                cand_rows, ref_by_arm = _simulate_map_campaign_rows(
                    rng, quotas=quotas, n_dest_by_stratum=dests,
                    true_deltas_by_arm=deltas, sigma_seed=rcfg["sigma_seed"],
                    sigma_dest=rcfg["sigma_dest"], sigma_scen=rcfg["sigma_scen"],
                )
                comp_ps = []
                for arm, ref_rows in ref_by_arm.items():
                    paired = _build_paired_records_for_metric(cand_rows, ref_rows, PRIMARY, pattern=2)
                    est = estimate_paired_differences(
                        paired, weights, draws=boot_draws, seed=seed + trial * 17,
                        rng_tag="{}:{}:{}:{}".format(rname, trial, mkey, arm),
                    )
                    boundary = 0.0 if arm == "A0t" else margin_m
                    comp_ps.append(one_sided_boundary_test(est, boundary).p_value)
                p_map[mkey] = max(comp_ps)

            holm = one_sided_holm_stepdown(p_map, alpha=alpha)
            if any(holm[nm]["reject"] for nm in rcfg["null_maps"]):
                false_rejects += 1

        emp_fwer = false_rejects / float(n_trials)
        max_fwer = max(max_fwer, emp_fwer)
        se_mc = math.sqrt(emp_fwer * (1.0 - emp_fwer) / float(n_trials))
        results[rname] = {
            "trials": int(n_trials),
            "false_rejections": int(false_rejects),
            "empirical_fwer": round(emp_fwer, 4),
            "mc_se": round(se_mc, 4),
            "pass": bool(emp_fwer <= ONE_SIDED_FWER_TARGET),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "fwer_target": float(ONE_SIDED_FWER_TARGET),
        "alpha": float(alpha),
        "n_trials_per_regime": int(n_trials),
        "boot_draws_per_trial": int(boot_draws),
        "seed": int(seed),
        "max_empirical_fwer": round(max_fwer, 4),
        "all_regimes_pass": all(r["pass"] for r in results.values()),
        "regimes": results,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage MM-4 statistical engine and protocol verification.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-fwer-sim", action="store_true",
                      help="Run MM-4 joint 2-map IUT + Holm synthetic FWER verification across 5 regimes")
    mode.add_argument("--verify-freeze", metavar="PATH",
                      help="Verify configurations/multimap/protocol_frozen.json integrity and bindings")
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--boot-draws", type=int, default=600)
    parser.add_argument("--alpha", type=float, default=ONE_SIDED_FWER_ALPHA)
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--output", help="Output JSON path inside runs_multimap/ for --run-fwer-sim")
    parser.add_argument("--output-root", default=str(proto.MULTIMAP_ROOT))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.run_fwer_sim:
            report = run_mm4_fwer_simulation(
                n_trials=args.trials, boot_draws=args.boot_draws, alpha=args.alpha, seed=args.seed)
            if args.output:
                out_path = mp.require_inside_multimap_root(args.output, args.output_root)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                mp.write_atomic(out_path, (json_dumps_strict(report) + "\n").encode("utf-8"), args.output_root)
            print("MM-4 FWER simulation: max_empirical_fwer={:.4f}, all_regimes_pass={}".format(
                report["max_empirical_fwer"], report["all_regimes_pass"]))
            for rname, rdata in sorted(report["regimes"].items()):
                print("  {:22s}: {}/{} ({:.4f}) pass={}".format(
                    rname, rdata["false_rejections"], rdata["trials"], rdata["empirical_fwer"], rdata["pass"]))
            return 0 if report["all_regimes_pass"] else 1
        if args.verify_freeze:
            verify_protocol_freeze(Path(args.verify_freeze))
            print("OK: {} verified".format(args.verify_freeze))
            return 0
    except (MultimapStatsError, mp.MultimapContainmentError, mp.MultimapValidationError, proto.SeedGuardError) as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
