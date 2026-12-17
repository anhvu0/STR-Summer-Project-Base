#!/usr/bin/env python
"""Analysis for the paper revision: attribution decomposition, PoA, bootstrap CIs.

Reads results/attribution_eval.csv (replicated, deterministic) and
results/poa_measurements.csv, and prints the numbers used in the revised paper:
per-arm fleet travel time averaged over SUMO-seed replications then over
scenarios, paired deltas with bootstrap CIs and Wilcoxon p-values, and the
information/coordination gaps from duaIterate.
"""
import csv
import math
import os
import random
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ATTR = os.path.join(HERE, "results", "attribution_eval.csv")
POA = os.path.join(HERE, "results", "poa_measurements.csv")

ARMS = ["dijkstra", "dijkstra_dynamic", "mappo_index0",
        "mappo_untrained", "mappo_on", "mappo_off"]


def load_attr():
    """Return per-(seed, arm) mean over SUMO-seed replications, for each metric.

    Deduplicates on (seed, arm, sumo_seed) keeping the last row, so smoke-test or
    resumed duplicates do not double-weight a replication.
    """
    dedup = {}
    for r in csv.DictReader(open(ATTR)):
        dedup[(int(r["seed"]), r["arm"], int(r["sumo_seed"]))] = r
    acc = defaultdict(lambda: defaultdict(list))  # (seed,arm) -> metric -> [vals]
    for (seed, arm, _ss), r in dedup.items():
        key = (seed, arm)
        for m in ("fleet_mean_tt", "fleet_p50_tt", "fleet_p90_tt", "fleet_p95_p50",
                  "fleet_completion", "fleet_deadline_misses"):
            acc[key][m].append(float(r[m]))
        if r["route_choice_nonzero_rate"] not in ("", "nan"):
            acc[key]["nonzero"].append(float(r["route_choice_nonzero_rate"]))
    per = {}  # (seed,arm)->metric->mean over reps
    reps = defaultdict(int)
    for key, md in acc.items():
        per[key] = {m: statistics.mean(v) for m, v in md.items()}
        reps[key] = len(md["fleet_mean_tt"])
    seeds = sorted(set(k[0] for k in per))
    return per, seeds, reps


def wilcoxon_p(d):
    d = [x for x in d if x != 0]
    if not d:
        return float("nan")
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue)
    except Exception:
        return float("nan")


def boot_ci(vals, nboot=10000, alpha=0.05):
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(0)
    n = len(vals)
    means = []
    for _ in range(nboot):
        s = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo = means[int(alpha / 2 * nboot)]
    hi = means[int((1 - alpha / 2) * nboot)]
    return (lo, hi)


def main():
    per, seeds, reps = load_attr()
    print("=== attribution: %d scenarios, reps/cell (min..max) = %d..%d ===" %
          (len(seeds), min(reps.values()), max(reps.values())))
    print("\n%-16s %8s %8s %8s %7s %7s %7s" %
          ("arm", "meanTT", "p90", "p50", "compl", "deadln", "nonzero"))
    arm_seed_tt = defaultdict(dict)
    for a in ARMS:
        tt = [per[(s, a)]["fleet_mean_tt"] for s in seeds if (s, a) in per]
        for s in seeds:
            if (s, a) in per:
                arm_seed_tt[a][s] = per[(s, a)]["fleet_mean_tt"]
        p90 = [per[(s, a)]["fleet_p90_tt"] for s in seeds if (s, a) in per]
        p50 = [per[(s, a)]["fleet_p50_tt"] for s in seeds if (s, a) in per]
        comp = [per[(s, a)]["fleet_completion"] for s in seeds if (s, a) in per]
        dl = [per[(s, a)]["fleet_deadline_misses"] for s in seeds if (s, a) in per]
        nz = [per[(s, a)].get("nonzero", float("nan")) for s in seeds if (s, a) in per]
        nz = [x for x in nz if not math.isnan(x)]
        print("%-16s %8.1f %8.1f %8.1f %7.3f %7.1f %7.3f" %
              (a, statistics.mean(tt), statistics.mean(p90), statistics.mean(p50),
               statistics.mean(comp), statistics.mean(dl),
               statistics.mean(nz) if nz else float("nan")))

    def paired(a, b):
        return [arm_seed_tt[a][s] - arm_seed_tt[b][s] for s in seeds
                if s in arm_seed_tt[a] and s in arm_seed_tt[b]]

    print("\n=== paired mean-TT deltas (negative = first arm faster); bootstrap 95% CI ===")
    contrasts = [
        ("dijkstra_dynamic", "dijkstra"),   # info gap captured by replanning
        ("mappo_index0", "dijkstra"),       # engineered stack over static
        ("mappo_index0", "dijkstra_dynamic"),
        ("mappo_untrained", "mappo_index0"),  # does random routing help?
        ("mappo_on", "dijkstra"),           # full policy over static
        ("mappo_on", "dijkstra_dynamic"),   # KEY: policy over equal-info replanner
        ("mappo_off", "dijkstra_dynamic"),
        ("mappo_on", "mappo_index0"),       # value of the learned detours
        ("mappo_off", "mappo_on"),          # guard ablation (should be ~noise)
    ]
    for a, b in contrasts:
        d = paired(a, b)
        med = statistics.median(d)
        mean = statistics.mean(d)
        lo, hi = boot_ci(d)
        p = wilcoxon_p(d)
        wins = sum(1 for x in d if x < 0)
        print("%-16s - %-16s: mean=%+7.1f [%+7.1f,%+7.1f] median=%+7.1f wins=%2d/%d p=%.3f" %
              (a, b, mean, lo, hi, med, wins, len(d), p))

    # PoA: internally consistent decomposition read straight from the duaIterate
    # workdirs (all three totals use duration+departDelay, same demand):
    #   T_static = iteration-0 assignment (free-flow shortest path, executed)
    #   T_DUE    = converged plain duaIterate (dynamic user equilibrium)
    #   T_SO     = converged --marginal-cost duaIterate (system optimum)
    poa_dir = os.path.join(HERE, "results", "poa")

    def _last_iter_tt(workdir):
        iters = sorted(int(d) for d in os.listdir(workdir) if d.isdigit())
        tp = os.path.join(workdir, "%03d" % iters[-1], "tripinfo_%03d.xml" % iters[-1])
        return _total_tt(tp)

    def _iter0_tt(workdir):
        return _total_tt(os.path.join(workdir, "000", "tripinfo_000.xml"))

    if os.path.isdir(poa_dir):
        print("\n=== measured PoA decomposition (duaIterate; s/veh) ===")
        print("%6s %10s %10s %10s %10s %9s %11s" %
              ("seed", "congest", "T_static", "T_DUE", "T_SO", "info", "coord(PoA)"))
        trend = []
        seeds_poa = sorted(int(d.split("_s")[1]) for d in os.listdir(poa_dir)
                           if d.startswith("due_s"))
        for s in seeds_poa:
            due = os.path.join(poa_dir, "due_s%d" % s)
            so = os.path.join(poa_dir, "so_s%d" % s)
            if not (os.path.isdir(due) and os.path.isdir(so)):
                continue
            try:
                t_stat, n0 = _iter0_tt(due)
                t_due, nd = _last_iter_tt(due)
                t_so, ns = _last_iter_tt(so)
            except Exception:
                continue
            info = t_stat / t_due if t_due else float("nan")
            coord = t_due / t_so if t_so else float("nan")
            congest = arm_seed_tt["dijkstra"].get(s, t_stat / n0)
            trend.append((congest, coord, info))
            print("%6d %10.1f %10.1f %10.1f %10.1f %9.3f %11.3f" %
                  (s, congest, t_stat / n0, t_due / nd, t_so / ns, info, coord))
        if len(trend) >= 3:
            xs = [t[0] for t in trend]
            ys = [t[1] for t in trend]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
            sy = math.sqrt(sum((y - my) ** 2 for y in ys))
            r = cov / (sx * sy) if sx and sy else float("nan")
            print("corr(coordination gap, congestion) r = %.3f   (n=%d)" % (r, len(trend)))
            print("coord gap range: %.3f .. %.3f" % (min(ys), max(ys)))


def _total_tt(trip_path):
    import xml.etree.ElementTree as ET
    total, n = 0.0, 0
    for _ev, elem in ET.iterparse(trip_path):
        if elem.tag != "tripinfo":
            continue
        if float(elem.get("arrival", "-1")) >= 0:
            total += float(elem.get("duration")) + float(elem.get("departDelay", "0"))
            n += 1
        elem.clear()
    return total, n


if __name__ == "__main__":
    main()
