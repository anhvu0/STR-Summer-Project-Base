"""Statistical, safety, and preflight engine for Phase 3 Plan v3.

Implements:
- Independent-arm destination-clustered crossed bootstrap + Welch two-sample seed t
  (disjoint training seeds N: 150001-150010 vs A: 150011-150020 on shared target scenarios)
- Single 2-test two-sided Holm confirmatory family at alpha = 0.05 across {Map A, Map B}
- Secondary benchmark comparisons (A vs A0t, A4*-F1F2-sd, A3-sd) and relative guardrails
- Pooled absolute safety gate (with 5e-7 rounding tolerance on stored 6-decimal NYC limits),
  per-seed safety pass counts, equal-scenario & target-weighted yielding_teleport comparisons,
  and Phase 3 advancement decision rule
- Vectorized BLAS Monte Carlo preflight (5,000 trials x 2,000 bootstrap draws, seed 200005)
  calibrated to honest Phase 2 P2_F1F2_sd-only variance components with Clopper-Pearson FWER CIs

No SUMO, TraCI, or torch is imported here.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps

from tools import multimap_protocol as mprot
from tools import multimap_stats as ms
from tools import phase2_stats as p2s
from tools import stats_protocol as sp

# --------------------------------------------------------------------------
# Locked Phase 3 Plan v3 Statistical Constants
# --------------------------------------------------------------------------
ALPHA_FAMILY: float = 0.05
HOLM_THRESHOLDS: Tuple[float, float] = (0.025, 0.05)
GUARDRAIL_ALPHA: float = 0.05
BOOTSTRAP_DRAWS: int = 10000
ANALYSIS_RNG_SEED: int = 200001
PREFLIGHT_RNG_SEED: int = 200005
PREFLIGHT_TRIALS: int = 5000
PREFLIGHT_DRAWS: int = 2000

N_SEEDS_PER_ARM: int = 10
N_SCENARIOS: int = 100
RUNS_PER_GROUP: int = 184
PROD_QUOTAS: Dict[str, int] = {"M": 58, "L_2f": 28, "L_1f": 14}
EQUAL_SCENARIO_WEIGHTS: Dict[str, float] = {"M": 0.58, "L_2f": 0.28, "L_1f": 0.14}

USEFUL_EFFECT_S: float = 5.0
A3_SD_REFERENCE_MARGIN_S: float = 15.0
SAFETY_LIMIT_TOLERANCE: float = 5e-7
YIELDING_CONTROLLED_PER_RUN: int = 225

GUARDRAIL_MARGINS: Dict[str, float] = {
    "p90": 30.0,
    "bg_delay": 15.0,
    "teleports": 1.0,
    "unfinished": 0.005,
    "stalled_veh_s": 0.0,
}
GUARDRAIL_REF_FACTORS: Dict[str, float] = {"stalled_veh_s": 1.05}

OUTCOME_BENEFIT = "BENEFIT"
OUTCOME_HARM = "HARM"
OUTCOME_UNRESOLVED = "UNRESOLVED"


class Phase3StatsError(ValueError):
    """Raised when Phase 3 matrices, seeds, or statistical inputs violate Plan v3."""


def learned_group_key(recipe: str, train_seed: int, checkpoint_sha256: str) -> str:
    return "{}_s{}_{}".format(recipe, int(train_seed), str(checkpoint_sha256)[:12])


def holm_stepdown(p_by_key: Mapping[str, float], *, alpha: float = ALPHA_FAMILY) -> Dict[str, Dict[str, Any]]:
    """Exact step-down Holm-Bonferroni correction with deterministic key tie-breaking."""
    items = sorted(((float(v), str(k)) for k, v in p_by_key.items()), key=lambda x: (x[0], x[1]))
    m = len(items)
    if m == 0:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for idx, (p_raw, key) in enumerate(items):
        rem = m - idx
        thr = float(alpha) / float(rem)
        p_adj = min(1.0, max(running_max, p_raw * float(rem)))
        running_max = p_adj
        rej = bool(still_rejecting and (p_raw <= thr))
        if not rej:
            still_rejecting = False
        out[key] = {
            "p_raw": p_raw,
            "p_adjusted": p_adj,
            "rank": idx + 1,
            "threshold": thr,
            "reject": rej,
        }
    return out


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n <= 0 or k < 0 or k > n:
        raise Phase3StatsError("Invalid binomial counts k={}, n={}".format(k, n))
    lo = 0.0 if k == 0 else float(sps.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sps.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


# --------------------------------------------------------------------------
# Scenario Matrix Indexing & Replicate-Averaged Tensor Builder
# --------------------------------------------------------------------------
def _build_arm_scenario_matrix(
    rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    metric: str,
    *,
    expected_seeds: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    require_p2_replicates: bool = True,
) -> Tuple[np.ndarray, List[int], Dict[str, List[List[int]]]]:
    """Return matrix M of shape (n_seeds, n_scenarios) ordered by sorted scenario_seed,
    plus ordered scenario list and stratum -> list of destination cluster index lists.
    """
    seeds = [int(s) for s in expected_seeds]
    if set(int(k) for k in rows_by_seed.keys()) != set(seeds):
        raise Phase3StatsError("Seed mismatch: got {}, expected {}".format(sorted(rows_by_seed), sorted(seeds)))
    ordered_scenarios = sorted(int(s) for s in expected_scenarios_meta)
    scen_to_idx = {s: i for i, s in enumerate(ordered_scenarios)}

    # Build stratum -> destination -> scenario indices
    stratum_dest_idx: Dict[str, Dict[str, List[int]]] = {st: defaultdict(list) for st in mprot.WEIGHTED_STRATA}
    for s in ordered_scenarios:
        st, dest = expected_scenarios_meta[s]
        stratum_dest_idx[st][dest].append(scen_to_idx[s])
    stratum_clusters: Dict[str, List[List[int]]] = {
        st: [stratum_dest_idx[st][d] for d in sorted(stratum_dest_idx[st])]
        for st in mprot.WEIGHTED_STRATA
    }

    mat = np.empty((len(seeds), len(ordered_scenarios)), dtype=np.float64)
    for si, tseed in enumerate(seeds):
        rows = list(rows_by_seed[tseed])
        avg = p2s._replicate_average(rows, metric, expected_scenarios_meta, require_p2_replicates=require_p2_replicates)
        for j, s in enumerate(ordered_scenarios):
            val = float(avg[s])
            if not math.isfinite(val):
                raise Phase3StatsError("Non-finite {} for seed={} scenario={}".format(metric, tseed, s))
            mat[si, j] = val
    return mat, ordered_scenarios, stratum_clusters


def _scenario_weights_vector(
    ordered_scenarios: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    stratum_weights: Mapping[str, float],
) -> np.ndarray:
    counts = defaultdict(int)
    for s in ordered_scenarios:
        counts[expected_scenarios_meta[s][0]] += 1
    w = np.zeros(len(ordered_scenarios), dtype=np.float64)
    for j, s in enumerate(ordered_scenarios):
        st = expected_scenarios_meta[s][0]
        w[j] = float(stratum_weights[st]) / float(counts[st])
    return w


def _stratified_cluster_variance(
    mat_a: np.ndarray,
    mat_n: np.ndarray,
    stratum_clusters: Mapping[str, Sequence[Sequence[int]]],
    stratum_weights: Mapping[str, float],
    *,
    ref_factor: float = 1.0,
) -> float:
    """Exact stratified Taylor-linearized ratio cluster variance V_D of mean_s(A) - ref_factor * mean_s(N)."""
    diff_scen = mat_a.mean(axis=0) - float(ref_factor) * mat_n.mean(axis=0)
    vd = 0.0
    for st in mprot.WEIGHTED_STRATA:
        clusters = stratum_clusters[st]
        n_c = len(clusters)
        if n_c <= 1:
            continue
        sizes = np.array([len(c) for c in clusters], dtype=np.float64)
        c_means = np.array([float(np.mean(diff_scen[c])) for c in clusters], dtype=np.float64)
        tot_m = float(sizes.sum())
        m_h = float(np.sum(c_means * sizes) / tot_m)
        u_c = (sizes / (tot_m / float(n_c))) * (c_means - m_h)
        vd += (float(stratum_weights[st]) ** 2) * float(np.var(u_c, ddof=1)) / float(n_c)
    return float(vd)


def _welch_crossed_t(a_vals: np.ndarray, n_vals: np.ndarray, v_dest: float = 0.0) -> Dict[str, Any]:
    """Crossed Welch t using exact unbiased SE = sqrt(V_seed_A + V_seed_N + V_dest) and Welch seed df."""
    na, nn = int(a_vals.size), int(n_vals.size)
    ma, mn = float(np.mean(a_vals)), float(np.mean(n_vals))
    diff = ma - mn
    va = float(np.var(a_vals, ddof=1)) / na if na > 1 else 0.0
    vn = float(np.var(n_vals, ddof=1)) / nn if nn > 1 else 0.0
    v_seed = va + vn
    v_tot = v_seed + max(0.0, float(v_dest))
    if v_seed <= 1e-24:
        return {
            "estimate": diff,
            "se": math.sqrt(v_tot) if v_tot > 0.0 else 0.0,
            "se_seed": 0.0,
            "se_dest": math.sqrt(max(0.0, float(v_dest))),
            "t_stat": 0.0 if diff == 0.0 else math.copysign(math.inf, diff),
            "df": None,
            "p_two_sided": None,  # Undefined Welch seed df when V_W == 0 -> bootstrap-only fallback
            "ci_95": None,
            "degenerate_zero_seed_var": True,
        }
    denom = ((va ** 2) / (na - 1) if na > 1 and va > 0.0 else 0.0) + (
        (vn ** 2) / (nn - 1) if nn > 1 and vn > 0.0 else 0.0
    )
    df = (v_seed ** 2) / denom if denom > 0.0 else float(na + nn - 2)
    se = math.sqrt(v_tot)
    t_stat = diff / se
    p_two = float(2.0 * sps.t.sf(abs(t_stat), df))
    t_crit = float(sps.t.ppf(0.975, df))
    return {
        "estimate": diff,
        "se": se,
        "se_seed": math.sqrt(v_seed),
        "se_dest": math.sqrt(max(0.0, float(v_dest))),
        "t_stat": t_stat,
        "df": float(df),
        "p_two_sided": p_two,
        "ci_95": [diff - t_crit * se, diff + t_crit * se],
        "degenerate_zero_seed_var": False,
    }


def _independent_crossed_bootstrap(
    mat_a: np.ndarray,
    mat_n: np.ndarray,
    stratum_clusters: Mapping[str, Sequence[Sequence[int]]],
    stratum_weights: Mapping[str, float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = ANALYSIS_RNG_SEED,
    resample_seeds: bool = True,
    ref_factor: float = 1.0,
) -> np.ndarray:
    """Vectorized crossed bootstrap for independent arms A and N evaluated on shared scenarios.

    For each draw b:
    - Resamples destination clusters with replacement within each stratum (shared across A and N).
    - If resample_seeds=True, resamples A's seeds (n_a) and N's seeds (n_n) independently with replacement.
    - Returns array of shape (draws,) with bootstrap estimates mean(A) - ref_factor * mean(N).
    """
    na, n_scen = mat_a.shape
    nn = mat_n.shape[0]
    rng = np.random.default_rng(int(rng_seed))

    # Build destination cluster weight matrix W_dest of shape (draws, n_scen)
    # Within each stratum st, cluster c has size m_c; resampled destination counts k_{b,c} give
    # scenario weight w_st * k_{b,c} / sum_{c'} (k_{b,c'} * m_{c'}).
    w_scen = np.zeros((draws, n_scen), dtype=np.float64)
    for st in mprot.WEIGHTED_STRATA:
        clusters = stratum_clusters[st]
        if not clusters:
            continue
        n_c = len(clusters)
        c_sizes = np.array([len(c) for c in clusters], dtype=np.float64)
        idx = rng.integers(0, n_c, size=(draws, n_c))
        # Count occurrences of each cluster per draw via bincount/one-hot
        counts = np.zeros((draws, n_c), dtype=np.float64)
        np.add.at(counts, (np.arange(draws)[:, None], idx), 1.0)
        tot_scen = counts @ c_sizes  # (draws,)
        c_weights = (float(stratum_weights[st]) * counts) / tot_scen[:, None]  # (draws, n_c)
        for ci, scen_indices in enumerate(clusters):
            w_scen[:, scen_indices] = c_weights[:, ci : ci + 1]

    # Seed-level weighted scores per draw: A_scores (draws, na), N_scores (draws, nn)
    a_scores = w_scen @ mat_a.T  # (draws, na)
    n_scores = w_scen @ mat_n.T  # (draws, nn)

    if resample_seeds:
        if na > 1:
            sa = rng.integers(0, na, size=(draws, na))
            mean_a = np.take_along_axis(a_scores, sa, axis=1).mean(axis=1)
        else:
            mean_a = a_scores[:, 0]
        if nn > 1:
            sn = rng.integers(0, nn, size=(draws, nn))
            mean_n = np.take_along_axis(n_scores, sn, axis=1).mean(axis=1)
        else:
            mean_n = n_scores[:, 0]
    else:
        mean_a = a_scores.mean(axis=1)
        mean_n = n_scores.mean(axis=1)

    return mean_a - float(ref_factor) * mean_n


def evaluate_independent_arm_contrast(
    arm_a_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    arm_n_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    metric: str,
    *,
    expected_seeds_a: Sequence[int],
    expected_seeds_n: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    stratum_weights: Mapping[str, float],
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = ANALYSIS_RNG_SEED,
    require_p2_replicates: bool = True,
    ref_factor: float = 1.0,
) -> Dict[str, Any]:
    """Full two-sided & one-sided independent-arm contrast C(A) - ref_factor * C(N)."""
    mat_a, ordered_scenarios, stratum_clusters = _build_arm_scenario_matrix(
        arm_a_rows_by_seed, metric, expected_seeds=expected_seeds_a,
        expected_scenarios_meta=expected_scenarios_meta, require_p2_replicates=require_p2_replicates,
    )
    mat_n, _, _ = _build_arm_scenario_matrix(
        arm_n_rows_by_seed, metric, expected_seeds=expected_seeds_n,
        expected_scenarios_meta=expected_scenarios_meta, require_p2_replicates=require_p2_replicates,
    )

    w_vec = _scenario_weights_vector(ordered_scenarios, expected_scenarios_meta, stratum_weights)
    seed_means_a = mat_a @ w_vec
    seed_means_n = mat_n @ w_vec
    estimate = float(np.mean(seed_means_a) - float(ref_factor) * np.mean(seed_means_n))

    # Stratum-level point means
    strata_means: Dict[str, float] = {}
    for st in mprot.WEIGHTED_STRATA:
        idxs = [j for j, s in enumerate(ordered_scenarios) if expected_scenarios_meta[s][0] == st]
        if idxs:
            strata_means[st] = float(mat_a[:, idxs].mean() - float(ref_factor) * mat_n[:, idxs].mean())

    # Crossed bootstrap (recipe-level: seeds + destination clusters)
    boot_recipe = _independent_crossed_bootstrap(
        mat_a, mat_n, stratum_clusters, stratum_weights,
        draws=draws, rng_seed=rng_seed, resample_seeds=True, ref_factor=ref_factor,
    )
    boot_fixed = _independent_crossed_bootstrap(
        mat_a, mat_n, stratum_clusters, stratum_weights,
        draws=draws, rng_seed=rng_seed + 17, resample_seeds=False, ref_factor=ref_factor,
    )

    # Centered bootstrap two-sided p-value (null = 0)
    centered = boot_recipe - float(np.mean(boot_recipe))
    p_boot_two_sided = float((int(np.sum(np.abs(centered) >= abs(estimate))) + 1) / (draws + 1))
    # One-sided bootstrap p-values for benefit (<= 0) and harm (>= 0)
    p_boot_upper = float((int(np.sum(boot_recipe >= 0.0)) + 1) / (draws + 1))  # H0: delta >= 0 (tests benefit)
    p_boot_lower = float((int(np.sum(boot_recipe <= 0.0)) + 1) / (draws + 1))  # H0: delta <= 0 (tests harm)

    boot_ci_95 = [float(np.quantile(boot_recipe, 0.025)), float(np.quantile(boot_recipe, 0.975))]
    fixed_ci_95 = [float(np.quantile(boot_fixed, 0.025)), float(np.quantile(boot_fixed, 0.975))]

    v_dest = _stratified_cluster_variance(mat_a, mat_n, stratum_clusters, stratum_weights, ref_factor=ref_factor)
    welch = _welch_crossed_t(seed_means_a, float(ref_factor) * seed_means_n, v_dest=v_dest)
    if welch["degenerate_zero_seed_var"]:
        # V_W == 0 -> bootstrap-only fallback per Plan v3 §5
        p_two_sided = p_boot_two_sided
        recipe_ci_95 = list(boot_ci_95)
        inference_mode = "bootstrap_only_zero_seed_variance"
    else:
        p_two_sided = float(max(p_boot_two_sided, welch["p_two_sided"]))
        recipe_ci_95 = [
            float(min(boot_ci_95[0], welch["ci_95"][0])),
            float(max(boot_ci_95[1], welch["ci_95"][1])),
        ]
        inference_mode = "conservative_max_crossed_bootstrap_and_welch_t"

    # Leave-one-seed-out sensitivity
    loso_a = {}
    if len(expected_seeds_a) > 1:
        for i, s in enumerate(expected_seeds_a):
            mask = np.ones(len(expected_seeds_a), dtype=bool)
            mask[i] = False
            loso_a[str(int(s))] = float(seed_means_a[mask].mean() - float(ref_factor) * seed_means_n.mean())
    loso_n = {}
    if len(expected_seeds_n) > 1:
        for i, s in enumerate(expected_seeds_n):
            mask = np.ones(len(expected_seeds_n), dtype=bool)
            mask[i] = False
            loso_n[str(int(s))] = float(seed_means_a.mean() - float(ref_factor) * seed_means_n[mask].mean())

    return {
        "metric": metric,
        "estimate": estimate,
        "arm_a_mean": float(seed_means_a.mean()),
        "arm_n_mean": float(seed_means_n.mean()),
        "arm_a_seed_sd": float(np.std(seed_means_a, ddof=1)) if len(seed_means_a) > 1 else 0.0,
        "arm_n_seed_sd": float(np.std(seed_means_n, ddof=1)) if len(seed_means_n) > 1 else 0.0,
        "arm_a_seed_means": {str(int(s)): float(v) for s, v in zip(expected_seeds_a, seed_means_a)},
        "arm_n_seed_means": {str(int(s)): float(v) for s, v in zip(expected_seeds_n, seed_means_n)},
        "strata_means": strata_means,
        "clusters": {st: len(stratum_clusters[st]) for st in mprot.WEIGHTED_STRATA},
        "scenarios": len(ordered_scenarios),
        "n_seeds_a": len(expected_seeds_a),
        "n_seeds_n": len(expected_seeds_n),
        "draws": int(draws),
        "p_boot_two_sided": p_boot_two_sided,
        "p_boot_benefit": p_boot_upper,
        "p_boot_harm": p_boot_lower,
        "p_welch_two_sided": welch["p_two_sided"],
        "welch_t_stat": welch["t_stat"],
        "welch_df": welch["df"],
        "p_two_sided": p_two_sided,
        "recipe_boot_ci_95": boot_ci_95,
        "welch_ci_95": welch["ci_95"],
        "recipe_ci_95": recipe_ci_95,
        "fixed_checkpoint_ci_95": fixed_ci_95,
        "one_sided_upper_95_recipe": float(np.quantile(boot_recipe, 0.95)),
        "inference_mode": inference_mode,
        "leave_one_seed_out_a": loso_a,
        "leave_one_seed_out_n": loso_n,
    }


def evaluate_independent_guardrails_one_sided(
    arm_a_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    arm_n_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    expected_seeds_a: Sequence[int],
    expected_seeds_n: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    stratum_weights: Mapping[str, float],
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = ANALYSIS_RNG_SEED + 500,
    alpha: float = GUARDRAIL_ALPHA,
    require_p2_replicates: bool = True,
) -> Dict[str, Any]:
    """Evaluate the 5 frozen relative guardrails for independent arms A vs N (Holm one-sided at alpha)."""
    per_metric: Dict[str, Dict[str, Any]] = {}
    p_raw_map: Dict[str, float] = {}
    boot_cache: Dict[str, Tuple[np.ndarray, float, Dict[str, Any]]] = {}
    for idx, (metric, margin) in enumerate(GUARDRAIL_MARGINS.items()):
        rf = float(GUARDRAIL_REF_FACTORS.get(metric, 1.0))
        mat_a, ordered_scenarios, stratum_clusters = _build_arm_scenario_matrix(
            arm_a_rows_by_seed, metric, expected_seeds=expected_seeds_a,
            expected_scenarios_meta=expected_scenarios_meta, require_p2_replicates=require_p2_replicates,
        )
        mat_n, _, _ = _build_arm_scenario_matrix(
            arm_n_rows_by_seed, metric, expected_seeds=expected_seeds_n,
            expected_scenarios_meta=expected_scenarios_meta, require_p2_replicates=require_p2_replicates,
        )
        w_vec = _scenario_weights_vector(ordered_scenarios, expected_scenarios_meta, stratum_weights)
        sa = mat_a @ w_vec
        sn = rf * (mat_n @ w_vec)
        est = float(sa.mean() - sn.mean())
        boot = _independent_crossed_bootstrap(
            mat_a, mat_n, stratum_clusters, stratum_weights,
            draws=draws, rng_seed=rng_seed + idx * 31, resample_seeds=True, ref_factor=rf,
        )
        # H0: delta >= margin (one-sided noninferiority)
        centered = boot - float(np.mean(boot))
        p_ni_boot = float((int(np.sum(centered <= (est - margin))) + 1) / (draws + 1))
        v_dest = _stratified_cluster_variance(mat_a, mat_n, stratum_clusters, stratum_weights, ref_factor=rf)
        w = _welch_crossed_t(sa, sn, v_dest=v_dest)
        if w["degenerate_zero_seed_var"]:
            p_ni = p_ni_boot
            ci_95 = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
            upper_95 = float(np.quantile(boot, 0.95))
            lower_95 = float(np.quantile(boot, 0.05))
        else:
            t_ni = (est - margin) / w["se"]
            p_ni_t = float(sps.t.cdf(t_ni, w["df"]))
            p_ni = float(max(p_ni_boot, p_ni_t))
            t_crit_95 = float(sps.t.ppf(0.95, w["df"]))
            ci_95 = [float(min(np.quantile(boot, 0.025), w["ci_95"][0])), float(max(np.quantile(boot, 0.975), w["ci_95"][1]))]
            upper_95 = float(max(np.quantile(boot, 0.95), est + t_crit_95 * w["se"]))
            lower_95 = float(min(np.quantile(boot, 0.05), est - t_crit_95 * w["se"]))
        p_raw_map[metric] = p_ni
        boot_cache[metric] = (boot, est, w)
        per_metric[metric] = {
            "estimate": est,
            "margin": float(margin),
            "ref_factor": rf,
            "p_raw": p_ni,
            "recipe_ci_95": ci_95,
            "one_sided_upper_95": upper_95,
            "one_sided_lower_95": lower_95,
        }

    holm = holm_stepdown(p_raw_map, alpha=alpha)
    statuses = []
    for metric, rec in per_metric.items():
        h = holm[metric]
        rec["p_adjusted"] = float(h["p_adjusted"])
        rec["holm_reject"] = bool(h["reject"])
        rec["holm_threshold"] = float(h["threshold"])
        # F7: Holm-adjusted upper confidence envelope including pivotal inversion & Welch t
        boot, est, w = boot_cache[metric]
        alpha_i = float(h["threshold"])
        q_perc = float(np.quantile(boot, 1.0 - alpha_i))
        q_piv = float(est + (float(np.mean(boot)) - float(np.quantile(boot, alpha_i))))
        if w["degenerate_zero_seed_var"]:
            holm_upper = max(q_perc, q_piv)
        else:
            t_crit_h = float(sps.t.ppf(1.0 - alpha_i, w["df"]))
            holm_upper = max(q_perc, q_piv, est + t_crit_h * w["se"])
        rec["holm_adjusted_upper"] = float(holm_upper)
        rec["holm_adjusted_upper_within_margin"] = bool(holm_upper <= rec["margin"])
        if rec["holm_reject"] and rec["holm_adjusted_upper_within_margin"]:
            st = "PASSED"
        elif rec["recipe_ci_95"][0] > rec["margin"]:
            st = "FAILED"
        else:
            st = "NOT_ESTABLISHED"
        rec["status"] = st
        statuses.append(st)

    if any(s == "FAILED" for s in statuses):
        overall = "FAILED"
    elif all(s == "PASSED" for s in statuses):
        overall = "PASSED"
    else:
        overall = "NOT_ESTABLISHED"
    return {"alpha": float(alpha), "overall_guardrail_status": overall, "guardrails": per_metric}


# --------------------------------------------------------------------------
# Confirmatory 2-Test Holm Family (Map A & Map B)
# --------------------------------------------------------------------------
def evaluate_phase3_confirmatory_family(
    map_contrasts: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float = ALPHA_FAMILY,
) -> Dict[str, Any]:
    """Apply a single two-sided Holm correction across {map_a_v1, map_b_v1}."""
    expected_maps = ("map_a_v1", "map_b_v1")
    if set(map_contrasts.keys()) != set(expected_maps):
        raise Phase3StatsError("Confirmatory family requires exact maps {}, got {}".format(expected_maps, sorted(map_contrasts)))

    raw_p = {mk: float(map_contrasts[mk]["p_two_sided"]) for mk in expected_maps}
    holm = holm_stepdown(raw_p, alpha=alpha)
    per_map: Dict[str, Dict[str, Any]] = {}
    for mk in expected_maps:
        c = dict(map_contrasts[mk])
        h = holm[mk]
        if h["reject"]:
            verdict = OUTCOME_BENEFIT if float(c["estimate"]) < 0.0 else OUTCOME_HARM
        else:
            verdict = OUTCOME_UNRESOLVED
        c["holm"] = dict(h)
        c["classification"] = verdict
        per_map[mk] = c

    va, vb = per_map["map_a_v1"]["classification"], per_map["map_b_v1"]["classification"]
    if va == OUTCOME_BENEFIT and vb == OUTCOME_BENEFIT:
        joint = "BOTH_MAPS_BENEFIT"
    elif va == OUTCOME_BENEFIT and vb == OUTCOME_HARM:
        joint = "MIXED_BENEFIT_A_HARM_B"
    elif va == OUTCOME_HARM and vb == OUTCOME_BENEFIT:
        joint = "MIXED_HARM_A_BENEFIT_B"
    elif va == OUTCOME_HARM and vb == OUTCOME_HARM:
        joint = "BOTH_MAPS_HARM"
    elif va == OUTCOME_BENEFIT:
        joint = "MAP_A_BENEFIT_ONLY"
    elif vb == OUTCOME_BENEFIT:
        joint = "MAP_B_BENEFIT_ONLY"
    elif va == OUTCOME_HARM or vb == OUTCOME_HARM:
        joint = "SINGLE_MAP_HARM"
    else:
        joint = "BOTH_MAPS_UNRESOLVED"

    return {
        "alpha": float(alpha),
        "holm": holm,
        "maps": per_map,
        "joint_classification": joint,
    }


# --------------------------------------------------------------------------
# Safety Gate (with 5e-7 Tolerance) & Yielding-Teleport Comparisons
# --------------------------------------------------------------------------
def _apply_limit_tolerance(safety_report: Mapping[str, Any], tol: float = SAFETY_LIMIT_TOLERANCE) -> Dict[str, Any]:
    """Re-evaluate family rate <= limit + tol (5e-7 for 6-decimal stored NYC limits)."""
    out = dict(safety_report)
    fams = {k: dict(v) for k, v in safety_report["families"].items()}
    within_all = True
    for fam, rec in fams.items():
        if rec.get("zero_event_rule"):
            ok_tol = int(rec["events"]) == 0
        else:
            ok_tol = float(rec["rate_per_1k"]) <= float(rec["limit_per_1k"]) + float(tol)
        rec["ok"] = bool(ok_tol)
        rec["limit_tolerance_per_1k"] = float(tol)
        within_all = within_all and bool(ok_tol)
    out["families"] = fams
    out["within_nyc_limits"] = bool(within_all)
    out["ok"] = bool(
        within_all
        and out.get("gridlock_free", False)
        and out.get("map_clean", False)
        and out.get("inspections_clear", False)
        and int(out.get("live_conflicting_greens", 0)) == 0
        and int(out.get("unexplained_events_count", 0)) == 0
        and int(out.get("map_defects_count", 0)) == 0
    )
    return out


def evaluate_phase3_arm_safety(
    safety_records_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    nyc_gate_limits: Mapping[str, Any],
    *,
    nyc_cell: str = "R0",
    tolerance: float = SAFETY_LIMIT_TOLERANCE,
) -> Dict[str, Any]:
    """Pooled safety verdict (primary) + per-seed pass counts (diagnostic) with 5e-7 tolerance."""
    per_seed: Dict[str, Dict[str, Any]] = {}
    pooled_records: List[Mapping[str, Any]] = []
    pass_count = 0
    for s in sorted(int(k) for k in safety_records_by_seed):
        recs = list(safety_records_by_seed[s])
        pooled_records.extend(recs)
        raw_rep = ms.evaluate_arm_safety(recs, nyc_gate_limits, nyc_cell, group_by_scenario=True)
        rep = _apply_limit_tolerance(raw_rep, tol=tolerance)
        per_seed[str(s)] = rep
        if rep["ok"]:
            pass_count += 1
    raw_pooled = ms.evaluate_arm_safety(pooled_records, nyc_gate_limits, nyc_cell, group_by_scenario=True)
    pooled = _apply_limit_tolerance(raw_pooled, tol=tolerance)
    return {
        "pooled": pooled,
        "per_seed": per_seed,
        "per_seed_pass_count": int(pass_count),
        "per_seed_total": len(per_seed),
        "limit_tolerance_per_1k": float(tolerance),
    }


def evaluate_yielding_comparisons(
    arm_a_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    arm_n_rows_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    a3_sd_rows: Sequence[Mapping[str, Any]],
    *,
    expected_seeds_a: Sequence[int],
    expected_seeds_n: Sequence[int],
    expected_scenarios_meta: Mapping[int, Tuple[str, str]],
    target_weights: Mapping[str, float],
    draws: int = BOOTSTRAP_DRAWS,
    rng_seed: int = ANALYSIS_RNG_SEED + 900,
    require_p2_replicates: bool = True,
) -> Dict[str, Any]:
    """Compare yielding_teleport_per_1k for A vs A3-sd and A vs N on both equal-scenario and target-weighted scales."""
    a3_wrapped = {0: list(a3_sd_rows)}
    out: Dict[str, Any] = {}
    for scale_name, weights in (("equal_scenario", EQUAL_SCENARIO_WEIGHTS), ("target_weighted", target_weights)):
        vs_n = evaluate_independent_arm_contrast(
            arm_a_rows_by_seed, arm_n_rows_by_seed, "yielding_teleport_per_1k",
            expected_seeds_a=expected_seeds_a, expected_seeds_n=expected_seeds_n,
            expected_scenarios_meta=expected_scenarios_meta, stratum_weights=weights,
            draws=draws, rng_seed=rng_seed + (0 if scale_name == "equal_scenario" else 100),
            require_p2_replicates=require_p2_replicates,
        )
        vs_a3 = evaluate_independent_arm_contrast(
            arm_a_rows_by_seed, a3_wrapped, "yielding_teleport_per_1k",
            expected_seeds_a=expected_seeds_a, expected_seeds_n=[0],
            expected_scenarios_meta=expected_scenarios_meta, stratum_weights=weights,
            draws=draws, rng_seed=rng_seed + (50 if scale_name == "equal_scenario" else 150),
            require_p2_replicates=require_p2_replicates,
        )
        out[scale_name] = {"a_minus_n": vs_n, "a_minus_a3_sd": vs_a3}
    return out


def evaluate_advancement_decision(
    *,
    safety_a: Mapping[str, Any],
    guardrails_vs_a3_sd: Mapping[str, Any],
    guardrails_vs_n: Mapping[str, Any],
    yielding_equal_vs_a3_sd: Mapping[str, Any],
) -> Dict[str, Any]:
    """Phase 3 Plan v3 §6 advancement rule.

    Requires:
    1. Pooled absolute safety PASS for arm A
    2. All relative guardrails PASS vs A3-sd AND vs N
    3. Equal-scenario yielding_teleport recipe 95% upper CI vs A3-sd <= 0.0
       (an interval crossing zero is unresolved and withholds advancement)
    """
    reasons: List[str] = []
    if not safety_a["pooled"]["ok"]:
        reasons.append("pooled_absolute_safety_failed")
    if guardrails_vs_a3_sd["overall_guardrail_status"] != "PASSED":
        reasons.append("guardrails_vs_a3_sd_{}".format(guardrails_vs_a3_sd["overall_guardrail_status"]))
    if guardrails_vs_n["overall_guardrail_status"] != "PASSED":
        reasons.append("guardrails_vs_n_{}".format(guardrails_vs_n["overall_guardrail_status"]))
    y_ci = yielding_equal_vs_a3_sd["recipe_ci_95"]
    if float(y_ci[1]) > 0.0:
        reasons.append("yielding_vs_a3_sd_not_established_or_worse")
    return {
        "advance": len(reasons) == 0,
        "reasons": reasons,
        "pooled_safety_ok": bool(safety_a["pooled"]["ok"]),
        "per_seed_safety_pass_count": int(safety_a["per_seed_pass_count"]),
        "per_seed_safety_total": int(safety_a["per_seed_total"]),
    }


# --------------------------------------------------------------------------
# Honest sd-Only Batched-BLAS Preflight Simulation (5,000 x 2,000, seed 200005)
# --------------------------------------------------------------------------
def _cluster_resample_weights_batch(
    rng: np.random.Generator,
    mults_by_stratum: Mapping[str, Sequence[int]],
    stratum_weights: Mapping[str, float],
    draws: int,
) -> np.ndarray:
    """Pre-generate destination-cluster bootstrap weight matrix W of shape (draws, n_clusters_total)."""
    blocks = []
    for st in mprot.WEIGHTED_STRATA:
        sizes = np.asarray(mults_by_stratum[st], dtype=np.float64)
        n_c = int(sizes.size)
        idx = rng.integers(0, n_c, size=(draws, n_c))
        counts = np.zeros((draws, n_c), dtype=np.float64)
        np.add.at(counts, (np.arange(draws)[:, None], idx), 1.0)
        tot = counts @ sizes
        # Weight of cluster c in weighted mean = w_st * counts_c * sizes_c / tot
        w_block = (float(stratum_weights[st]) * counts * sizes[None, :]) / tot[:, None]
        blocks.append(w_block)
    return np.concatenate(blocks, axis=1)


def _simulate_preflight_scenario_batched(
    *,
    rng: np.random.Generator,
    n_seeds: int,
    trials: int,
    draws: int,
    mults_a: Mapping[str, Sequence[int]],
    mults_b: Mapping[str, Sequence[int]],
    weights_a: Mapping[str, float],
    weights_b: Mapping[str, float],
    seed_sd_a_arm_a: float,
    seed_sd_a_arm_n: float,
    seed_sd_b_arm_a: float,
    seed_sd_b_arm_n: float,
    dest_sd_a: float,
    dest_sd_b: float,
    scen_sd_a: float,
    scen_sd_b: float,
    resid_sd_a: float,
    resid_sd_b: float,
    corr_ab: float,
    eff_a: float,
    eff_b: float,
    batch_size: int = 250,
) -> Dict[str, Any]:
    """Run exact independent-arm crossed bootstrap + Welch t simulation in fast BLAS batches."""
    sizes_a = np.concatenate([np.asarray(mults_a[st], dtype=np.float64) for st in mprot.WEIGHTED_STRATA])
    sizes_b = np.concatenate([np.asarray(mults_b[st], dtype=np.float64) for st in mprot.WEIGHTED_STRATA])
    w_true_a = np.concatenate([
        np.full(len(mults_a[st]), float(weights_a[st])) * np.asarray(mults_a[st], dtype=np.float64) / float(sum(mults_a[st]))
        for st in mprot.WEIGHTED_STRATA
    ])
    w_true_b = np.concatenate([
        np.full(len(mults_b[st]), float(weights_b[st])) * np.asarray(mults_b[st], dtype=np.float64) / float(sum(mults_b[st]))
        for st in mprot.WEIGHTED_STRATA
    ])
    nc_a, nc_b = int(sizes_a.size), int(sizes_b.size)

    # Precompute Cholesky for cross-map seed correlation within each arm
    def _chol(sa: float, sb: float) -> np.ndarray:
        cov = np.array([[sa * sa, corr_ab * sa * sb], [corr_ab * sa * sb, sb * sb]], dtype=np.float64)
        return np.linalg.cholesky(cov)

    chol_a = _chol(seed_sd_a_arm_a, seed_sd_b_arm_a)
    chol_n = _chol(seed_sd_a_arm_n, seed_sd_b_arm_n)

    # Destination-mean residual SD for cluster of size m: sqrt((scen_sd^2 + resid_sd^2) / m)
    # Note: common destination/scenario main effects cancel on shared scenarios; arm-specific
    # destination-by-arm + scenario-by-arm variance uses 1/sqrt(2) of historical difference SD per arm.
    c_arm_sd_a = np.sqrt((dest_sd_a ** 2) + (scen_sd_a ** 2) / sizes_a)
    c_arm_sd_b = np.sqrt((dest_sd_b ** 2) + (scen_sd_b ** 2) / sizes_b)
    c_res_sd_a = resid_sd_a / np.sqrt(sizes_a)
    c_res_sd_b = resid_sd_b / np.sqrt(sizes_b)

    def _st_slices(mults: Mapping[str, Sequence[int]], w: Mapping[str, float]):
        out, off = [], 0
        for st in mprot.WEIGHTED_STRATA:
            sz = np.asarray(mults[st], dtype=np.float64)
            out.append((off, off + len(sz), float(w[st]), sz))
            off += len(sz)
        return out

    sl_a = _st_slices(mults_a, weights_a)
    sl_b = _st_slices(mults_b, weights_b)

    p_vals = np.empty((trials, 2), dtype=np.float64)
    # Seed bootstrap index tensors reused cleanly per batch
    done = 0
    while done < trials:
        bs = min(batch_size, trials - done)
        # Disjoint independent seeds for A and N: (bs, n_seeds, 2)
        u_a = rng.standard_normal((bs, n_seeds, 2)) @ chol_a.T
        u_n = rng.standard_normal((bs, n_seeds, 2)) @ chol_n.T

        # Draw cluster-averaged tables per map & arm: (bs, n_seeds, nc)
        for mi, (nc, w_true, sls, mults, w_map, c_arm_sd, c_res_sd, eff) in enumerate((
            (nc_a, w_true_a, sl_a, mults_a, weights_a, c_arm_sd_a, c_res_sd_a, eff_a),
            (nc_b, w_true_b, sl_b, mults_b, weights_b, c_arm_sd_b, c_res_sd_b, eff_b),
        )):
            # Cluster-by-arm effect (shared across seeds within arm, independent across arms)
            d_a = rng.standard_normal((bs, 1, nc)) * c_arm_sd[None, None, :]
            d_n = rng.standard_normal((bs, 1, nc)) * c_arm_sd[None, None, :]
            e_a = rng.standard_normal((bs, n_seeds, nc)) * c_res_sd[None, None, :]
            e_n = rng.standard_normal((bs, n_seeds, nc)) * c_res_sd[None, None, :]
            y_a = u_a[:, :, mi : mi + 1] + d_a + e_a + float(eff)
            y_n = u_n[:, :, mi : mi + 1] + d_n + e_n

            # Exact seed weighted means: (bs, n_seeds)
            sm_a = y_a @ w_true
            sm_n = y_n @ w_true
            est = sm_a.mean(axis=1) - sm_n.mean(axis=1)

            # Exact unbiased crossed SE = sqrt(V_seed_A + V_seed_N + V_dest_cluster) with Welch seed df
            va = sm_a.var(axis=1, ddof=1) / n_seeds
            vn = sm_n.var(axis=1, ddof=1) / n_seeds
            diff_c = y_a.mean(axis=1) - y_n.mean(axis=1)
            vd = np.zeros(bs, dtype=np.float64)
            for s0, s1, wst, sz in sls:
                dc = diff_c[:, s0:s1]
                n_c = s1 - s0
                tot_m = float(sz.sum())
                m_h = (dc * sz[None, :]).sum(axis=1) / tot_m
                u_c = (sz[None, :] / (tot_m / float(n_c))) * (dc - m_h[:, None])
                vd += (wst ** 2) * u_c.var(axis=1, ddof=1) / float(n_c)
            se = np.sqrt(np.maximum(va + vn + vd, 1e-12))
            df = (va + vn) ** 2 / ((va ** 2) / (n_seeds - 1) + (vn ** 2) / (n_seeds - 1))
            p_welch = 2.0 * sps.t.sf(np.abs(est) / se, df)

            # Crossed bootstrap using fresh cluster weights W (draws, nc) and independent seed indices
            w_boot = _cluster_resample_weights_batch(rng, mults, w_map, draws)  # (draws, nc)
            sa_idx = rng.integers(0, n_seeds, size=(draws, n_seeds))
            sn_idx = rng.integers(0, n_seeds, size=(draws, n_seeds))
            # Convert seed resample indices into seed weight matrices (draws, n_seeds)
            ws_a = np.zeros((draws, n_seeds), dtype=np.float64)
            ws_n = np.zeros((draws, n_seeds), dtype=np.float64)
            np.add.at(ws_a, (np.arange(draws)[:, None], sa_idx), 1.0 / n_seeds)
            np.add.at(ws_n, (np.arange(draws)[:, None], sn_idx), 1.0 / n_seeds)

            # Fast batched contraction: for each trial t, boot[t, d] = sum_{s,c} ws[d,s] * y[t,s,c] * w_boot[d,c]
            # Step 1: (bs, n_seeds, nc) @ (nc, draws) -> (bs, n_seeds, draws)
            a_proj = np.einsum("tsc,dc->tsd", y_a, w_boot, optimize=True)
            n_proj = np.einsum("tsc,dc->tsd", y_n, w_boot, optimize=True)
            # Step 2: contract over seeds s with ws (draws, n_seeds) -> (bs, draws)
            boot_diff = np.einsum("tsd,ds->td", a_proj, ws_a) - np.einsum("tsd,ds->td", n_proj, ws_n)
            centered = boot_diff - boot_diff.mean(axis=1, keepdims=True)
            p_boot = (np.sum(np.abs(centered) >= np.abs(est)[:, None], axis=1) + 1.0) / float(draws + 1)

            p_vals[done : done + bs, mi] = np.maximum(p_boot, p_welch)
        done += bs

    # 2-test Holm at alpha = 0.05 (rank-1 0.025, rank-2 0.05)
    pmin = np.minimum(p_vals[:, 0], p_vals[:, 1])
    rej_a = (p_vals[:, 0] <= 0.025) | ((p_vals[:, 1] <= 0.025) & (p_vals[:, 0] <= 0.05))
    rej_b = (p_vals[:, 1] <= 0.025) | ((p_vals[:, 0] <= 0.025) & (p_vals[:, 1] <= 0.05))
    rej_both = rej_a & rej_b
    rej_any = pmin <= 0.025

    # True-null FWER check for this configuration
    null_a = eff_a == 0.0
    null_b = eff_b == 0.0
    if null_a and null_b:
        fwer_hits = int(np.sum(rej_any))
    elif null_a:
        fwer_hits = int(np.sum(rej_a))
    elif null_b:
        fwer_hits = int(np.sum(rej_b))
    else:
        fwer_hits = 0
    fwer_rate = fwer_hits / float(trials)
    fwer_ci = clopper_pearson_ci(fwer_hits, trials, alpha=0.05) if (null_a or null_b) else None

    return {
        "eff_a": float(eff_a),
        "eff_b": float(eff_b),
        "trials": int(trials),
        "draws": int(draws),
        "reject_a_rate": float(rej_a.mean()),
        "reject_b_rate": float(rej_b.mean()),
        "reject_both_rate": float(rej_both.mean()),
        "reject_any_rate": float(rej_any.mean()),
        "true_null_fwer": float(fwer_rate) if (null_a or null_b) else None,
        "true_null_fwer_ci_95": list(fwer_ci) if fwer_ci is not None else None,
        "fwer_gate_ok": (bool(fwer_ci[1] <= ALPHA_FAMILY) if fwer_ci is not None else True),
    }


def run_phase3_preflight(
    mults_a: Mapping[str, Sequence[int]],
    mults_b: Mapping[str, Sequence[int]],
    weights_a: Mapping[str, float],
    weights_b: Mapping[str, float],
    *,
    variance_params: Mapping[str, float],
    n_seeds: int = N_SEEDS_PER_ARM,
    trials: int = PREFLIGHT_TRIALS,
    draws: int = PREFLIGHT_DRAWS,
    rng_seed: int = PREFLIGHT_RNG_SEED,
) -> Dict[str, Any]:
    """Run honest P2_F1F2_sd-only Monte Carlo preflight (FWER-gated, power reported)."""
    import time
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(rng_seed))

    sd_a = float(variance_params["seed_sd_a"])
    sd_b = float(variance_params["seed_sd_b"])
    dest_a = float(variance_params["dest_sd_a"])
    dest_b = float(variance_params["dest_sd_b"])
    scen_a = float(variance_params["scen_sd_a"])
    scen_b = float(variance_params["scen_sd_b"])
    res_a = float(variance_params["resid_sd_a"])
    res_b = float(variance_params["resid_sd_b"])
    corr = float(variance_params["corr_ab"])

    cases = {
        "base_global_null": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=0.0, eff_b=0.0,
        ),
        "base_partial_null_a_only": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=-10.0, eff_b=0.0,
        ),
        "base_partial_null_b_only": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=0.0, eff_b=-10.0,
        ),
        "base_all_benefit_10s": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=-10.0, eff_b=-10.0,
        ),
        "base_all_benefit_5s": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=-5.0, eff_b=-5.0,
        ),
        "stress_asymmetric_var_null": dict(
            seed_sd_a_arm_a=1.5 * sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=1.5 * sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=dest_a, dest_sd_b=dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=0.0, eff_b=0.0,
        ),
        "stress_dest_2x_null": dict(
            seed_sd_a_arm_a=sd_a, seed_sd_a_arm_n=sd_a, seed_sd_b_arm_a=sd_b, seed_sd_b_arm_n=sd_b,
            dest_sd_a=2.0 * dest_a, dest_sd_b=2.0 * dest_b, scen_sd_a=scen_a, scen_sd_b=scen_b,
            resid_sd_a=res_a, resid_sd_b=res_b, eff_a=0.0, eff_b=0.0,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    max_fwer_upper = 0.0
    max_fwer_point = 0.0
    fwer_ok = True
    for name, kw in cases.items():
        res = _simulate_preflight_scenario_batched(
            rng=rng, n_seeds=n_seeds, trials=trials, draws=draws,
            mults_a=mults_a, mults_b=mults_b, weights_a=weights_a, weights_b=weights_b,
            corr_ab=corr, **kw,
        )
        results[name] = res
        if res["true_null_fwer"] is not None:
            max_fwer_point = max(max_fwer_point, float(res["true_null_fwer"]))
            max_fwer_upper = max(max_fwer_upper, float(res["true_null_fwer_ci_95"][1]))
            fwer_ok = fwer_ok and bool(res["fwer_gate_ok"])

    return {
        "schema_version": 1,
        "rng_seed": int(rng_seed),
        "n_seeds_per_arm": int(n_seeds),
        "trials": int(trials),
        "draws": int(draws),
        "alpha_family": float(ALPHA_FAMILY),
        "variance_params": {k: float(v) for k, v in variance_params.items()},
        "cases": results,
        "max_empirical_fwer": float(max_fwer_point),
        "max_fwer_upper_95": float(max_fwer_upper),
        "passed": bool(fwer_ok),
        "power_report_only": {
            "all_benefit_10s_a": results["base_all_benefit_10s"]["reject_a_rate"],
            "all_benefit_10s_b": results["base_all_benefit_10s"]["reject_b_rate"],
            "all_benefit_10s_both": results["base_all_benefit_10s"]["reject_both_rate"],
            "single_target_10s_a": results["base_partial_null_a_only"]["reject_a_rate"],
            "single_target_10s_b": results["base_partial_null_b_only"]["reject_b_rate"],
        },
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
