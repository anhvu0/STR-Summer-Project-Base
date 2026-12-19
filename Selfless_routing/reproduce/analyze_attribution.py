"""Paired analysis of an attribution_eval.py output folder (docs/fix_design_2026-12.md A7).

Test convention (author decision 2026-12-19, plan.md Q4): one-sided paired Wilcoxon signed-rank
test over scenarios for every primary comparison. The direction is fixed here, before any rerun:
for a comparison (named, reference) the alternative is that the named controller has the LOWER
travel time. Each comparison reports the effect size with a confidence interval, the raw p and the
Holm-adjusted p over the family of primary comparisons.

Per comparison and scenario:
  * main set: vehicles that complete in every repeat of both arms (common completers); the
    scenario value of an arm is the mean over repeats of the mean time over that set;
  * penalized version: every vehicle in the intended demand, every non-completed trip charged
    PENALTY_SECONDS (fixed in advance), averaged over repeats.
Completion rates per arm are printed next to every comparison.

Usage:
  python Selfless_routing/reproduce/analyze_attribution.py --eval-dir <attribution_eval out-dir>
Writes <eval-dir>/analysis/{comparisons.csv, per_scenario.csv, per_arm.csv, analysis.json,
nyc_table.tex}. Refuses to
overwrite an existing analysis folder unless --force.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

# Fixed before any rerun (2026-12-19): the episode step cap of the NYC runs, in seconds.
PENALTY_SECONDS = 4000.0
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0
COMPLETED = {"arrived", "arrived_via_teleport"}

# (named, reference, label): alternative = named has the lower travel time.
PRIMARY_COMPARISONS = [
    ("mappo_on", "dijkstra", "MAPPO vs static shortest path"),
    ("mappo_on", "dijkstra_dynamic", "MAPPO vs travel-time replanner"),
    ("dijkstra_dynamic", "dijkstra", "replanner vs static shortest path"),
    ("mappo_on", "mappo_index0", "trained choice vs first feasible candidate"),
    ("mappo_on", "mappo_untrained", "trained vs untrained actor"),
    ("mappo_on", "mappo_off", "Layer A on vs off"),
]

# Row labels and order of the generated table (nyc_table.tex).
ARM_LABELS = [
    ("dijkstra", "Dijkstra (static)"),
    ("dijkstra_dynamic", "Dijkstra-dynamic"),
    ("mappo_index0", "MAPPO-index0"),
    ("mappo_untrained", "MAPPO-untrained"),
    ("mappo_off", "MAPPO-off"),
    ("mappo_on", "\\textbf{MAPPO (deployed)}"),
]


def holm(pvalues):
    """Holm step-down adjusted p-values, in input order (NaN entries are left out of the family)."""
    idx = [i for i, p in enumerate(pvalues) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    m = len(order)
    adjusted = [float("nan")] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_ci(diffs, level=0.95):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = np.asarray(diffs, dtype=float)
    means = rng.choice(diffs, size=(BOOTSTRAP_RESAMPLES, len(diffs)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def rank_biserial(diffs):
    """Matched-pairs rank-biserial correlation; negative = named arm faster."""
    d = np.asarray([x for x in diffs if x != 0.0], dtype=float)
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    pos, neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((pos - neg) / ranks.sum())


def load(eval_dir):
    manifest = json.load(open(os.path.join(eval_dir, "manifest.json")))
    if os.path.exists(os.path.join(eval_dir, "FAILED_CELLS.json")):
        raise SystemExit("evaluation has failed cells (FAILED_CELLS.json); analysis refused")
    veh = defaultdict(dict)  # (seed, arm, rep) -> vid -> (state, time)
    with open(os.path.join(eval_dir, "vehicles.csv")) as fh:
        for r in csv.DictReader(fh):
            key = (int(r["seed"]), r["arm"], int(r["sumo_seed"]))
            if r["vehicle_id"] in veh[key]:
                raise SystemExit("duplicate vehicle row %s %s" % (key, r["vehicle_id"]))
            t = r["time_primary"]
            veh[key][r["vehicle_id"]] = (r["state"], float(t) if t not in ("", "nan", "None") else float("nan"))
    seeds, arms, reps = manifest["seeds"], manifest["arms"], manifest["reps"]
    missing = [(s, a, r) for s in seeds for a in arms for r in reps if (s, a, r) not in veh]
    if missing:
        raise SystemExit("missing cells %s" % missing[:5])
    intended = {s: set(veh[(s, arms[0], reps[0])]) for s in seeds}
    for (s, a, r), d in veh.items():
        if set(d) != intended[s]:
            raise SystemExit("vehicle set differs for %s" % ((s, a, r),))
    return manifest, veh, seeds, arms, reps, intended


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    eval_dir = os.path.abspath(args.eval_dir)
    out = os.path.join(eval_dir, "analysis")
    if os.path.exists(out) and not args.force:
        raise SystemExit("%s exists; use --force to overwrite" % out)
    manifest, veh, seeds, arms, reps, intended = load(eval_dir)

    completion = {a: float(np.mean([
        sum(1 for st, _ in veh[(s, a, r)].values() if st in COMPLETED) / len(intended[s])
        for s in seeds for r in reps])) for a in arms}

    # Per-arm summary over the full intended demand: penalized mean (every vehicle, a non-completed
    # trip charged PENALTY_SECONDS) and completers-only mean, each averaged over repeats, then scenarios.
    per_arm = []
    for a in arms:
        pen_s, comp_s, capped = [], [], 0
        for s in seeds:
            pen_r, comp_r = [], []
            for r in reps:
                d = veh[(s, a, r)]
                pen_r.append(np.mean([t if st in COMPLETED else PENALTY_SECONDS for st, t in d.values()]))
                comp_r.append(np.mean([t for st, t in d.values() if st in COMPLETED]))
                capped += sum(1 for st, _ in d.values() if st not in COMPLETED)
            pen_s.append(float(np.mean(pen_r)))
            comp_s.append(float(np.mean(comp_r)))
        per_arm.append({"arm": a, "penalized_mean_s": round(float(np.mean(pen_s)), 2),
                        "completers_mean_s": round(float(np.mean(comp_s)), 2),
                        "completion": round(completion[a], 5), "non_completed_trips": capped,
                        "trips": sum(len(intended[s]) for s in seeds) * len(reps)})

    rows, per_scenario = [], []
    for named, ref, label in PRIMARY_COMPARISONS:
        if named not in arms or ref not in arms:
            continue
        main_diffs, pen_diffs, n_common = [], [], []
        for s in seeds:
            common = set(intended[s])
            for a in (named, ref):
                for r in reps:
                    common &= {v for v, (st, _) in veh[(s, a, r)].items() if st in COMPLETED}
            val = {}
            pen = {}
            for a in (named, ref):
                val[a] = float(np.mean([np.mean([veh[(s, a, r)][v][1] for v in common]) for r in reps])) if common else float("nan")
                pen[a] = float(np.mean([np.mean([
                    t if st in COMPLETED else PENALTY_SECONDS for st, t in veh[(s, a, r)].values()]) for r in reps]))
            main_diffs.append(val[named] - val[ref])
            pen_diffs.append(pen[named] - pen[ref])
            n_common.append(len(common))
            per_scenario.append({"comparison": "%s-%s" % (named, ref), "seed": s, "n_common": len(common),
                                 "named_mean_common": val[named], "ref_mean_common": val[ref],
                                 "diff_common": val[named] - val[ref],
                                 "named_mean_penalized": pen[named], "ref_mean_penalized": pen[ref],
                                 "diff_penalized": pen[named] - pen[ref]})
        for version, diffs in (("common_completers", main_diffs), ("penalized", pen_diffs)):
            d = [x for x in diffs if not math.isnan(x)]
            if len(d) < len(seeds):
                p = float("nan")
                note = "scenario without common completers"
            elif all(x == 0 for x in d):
                p, note = 1.0, "all differences zero"
            else:
                p, note = float(stats.wilcoxon(d, alternative="less").pvalue), ""
            lo, hi = bootstrap_ci(d) if d else (float("nan"), float("nan"))
            rows.append({
                "comparison": label, "named": named, "reference": ref, "version": version,
                "n_scenarios": len(d), "repeats": len(reps),
                "named_completion": round(completion[named], 4), "reference_completion": round(completion[ref], 4),
                "mean_common_vehicles": round(float(np.mean(n_common)), 1),
                "mean_diff_s": round(float(np.mean(d)), 2) if d else float("nan"),
                "mean_diff_ci95_lo": round(lo, 2), "mean_diff_ci95_hi": round(hi, 2),
                "median_diff_s": round(float(np.median(d)), 2) if d else float("nan"),
                "named_faster_scenarios": sum(1 for x in d if x < 0),
                "rank_biserial": round(rank_biserial(d), 3),
                "p_one_sided": p, "note": note,
            })
    for version in ("common_completers", "penalized"):
        fam = [r for r in rows if r["version"] == version]
        for r, padj in zip(fam, holm([r["p_one_sided"] for r in fam])):
            r["p_holm"] = padj

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "comparisons.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "per_scenario.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_scenario[0].keys()))
        w.writeheader()
        w.writerows(per_scenario)
    with open(os.path.join(out, "per_arm.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_arm[0].keys()))
        w.writeheader()
        w.writerows(per_arm)
    write_table(os.path.join(out, "nyc_table.tex"), per_arm, rows)
    json.dump({
        "eval_dir": eval_dir, "model_sha256": manifest.get("model_sha256"), "eval_protocol": manifest.get("eval_protocol"),
        "test": "one-sided paired Wilcoxon signed-rank over scenarios (scipy.stats.wilcoxon, alternative='less', "
                "method auto); alternative = named arm has the lower travel time; Holm over primary comparisons "
                "within each version",
        "penalty_seconds": PENALTY_SECONDS, "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                                                          "interval": "percentile 95% of the mean paired difference"},
        "completion_by_arm": completion, "per_arm": per_arm, "comparisons": rows,
    }, open(os.path.join(out, "analysis.json"), "w"), indent=1)
    for r in rows:
        print("%-45s %-17s diff %8.2f s [%7.2f, %7.2f]  faster %2d/%d  p=%.3g  p_holm=%.3g  compl %.3f vs %.3f" % (
            r["comparison"], r["version"], r["mean_diff_s"], r["mean_diff_ci95_lo"], r["mean_diff_ci95_hi"],
            r["named_faster_scenarios"], r["n_scenarios"], r["p_one_sided"], r["p_holm"],
            r["named_completion"], r["reference_completion"]), file=sys.stdout)


def write_table(path, per_arm, rows):
    """LaTeX tabular rows: arm, penalized mean, change vs static, completion; then the primary
    comparisons (penalized version) with mean paired difference, 95% CI, wins and Holm p."""
    by_arm = {r["arm"]: r for r in per_arm}
    base = by_arm.get("dijkstra")
    lines = ["% generated by analyze_attribution.py; do not edit by hand"]
    for arm, label in ARM_LABELS:
        if arm not in by_arm:
            continue
        r = by_arm[arm]
        rel = "--" if arm == "dijkstra" or base is None else "$%+.1f\\%%$" % (
            100.0 * (r["penalized_mean_s"] / base["penalized_mean_s"] - 1.0))
        lines.append("%s & %.1f & %s & %.2f \\\\" % (label, r["penalized_mean_s"], rel, 100.0 * r["completion"]))
    lines.append("% comparisons (penalized version, one-sided, Holm)")
    for r in rows:
        if r["version"] != "penalized":
            continue
        p = r["p_holm"]
        ptxt = "{<}.001" if p < 0.001 else ("%.3f" % p).lstrip("0") if p < 0.995 else "1.00"
        lines.append("%% %s & $%+.1f$ & [$%+.1f$, $%+.1f$] & %d/%d & %s \\\\" % (
            r["comparison"], r["mean_diff_s"], r["mean_diff_ci95_lo"], r["mean_diff_ci95_hi"],
            r["named_faster_scenarios"], r["n_scenarios"], ptxt))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
