#!/usr/bin/env python
"""Compute every reported chained-Braess number from raw eval artifacts (R1).

Reads (produced by eval_braess_inference.py, so_grid_fine.py, due_regret.py):
  artifacts/braess_eval_<MARGINAL_TAG>.csv    per-seed, per-arm travel times
  artifacts/braess_eval_<DIFFERENCE_TAG>.csv
  artifacts/braess_so_grid.csv                tightened T_SO grid
  artifacts/braess_due_regret.csv             DUE best-response residual

Exposes `numbers()` for other scripts (make_braess_figure.py) and, run as a
script, writes ../numbers.tex with one \\newcommand per reported quantity so the
paper cannot drift from the artifacts.

Primary metric everywhere: tripinfo duration + departDelay, all road users.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
# Production checkpoints (see memory: Table 3 = marginal_noskip + bak_difference).
MARGINAL_TAG = "mappo_policy_braess_marginal_noskip.best"
DIFFERENCE_TAG = "mappo_policy_braess.best.pt"  # tag of ...best.pt.bak_difference
T_DUE = 406.0     # diag_braess_due_so.py 240 1.5 (duration+departDelay)
T_STATIC = 409.0


def _mean(xs):
    return sum(xs) / len(xs)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _arm(rows, arm):
    return [float(r["tripinfo_mean_tt"]) for r in rows if r["arm"] == arm]


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _wilcoxon_p(xs, ys, alternative):
    """Paired Wilcoxon signed-rank p-value (exact for n=20)."""
    from scipy.stats import wilcoxon
    return float(wilcoxon(xs, ys, alternative=alternative).pvalue)


def _pdisp(p):
    """Display string for a p-value macro, e.g. '{<}.001' or '.33'."""
    if p < 0.001:
        return "{<}.001"
    return f"{p:.2f}"[1:]  # strip leading 0: 0.33 -> .33


def numbers():
    marg = _read(os.path.join(ART, f"braess_eval_{MARGINAL_TAG}.csv"))
    diff = _read(os.path.join(ART, f"braess_eval_{DIFFERENCE_TAG}.csv"))
    so = _read(os.path.join(ART, "braess_so_grid.csv"))
    t_so = min(float(r["avg_tt"]) for r in so)

    # Iterated DUE (duaIterate, R2): mean of the last 5 iterations; the primary
    # equilibrium reference. The rerouting-device proxy (T_DUE) is kept for
    # comparison with the harness Dijkstra-dynamic arm.
    dua = _read(os.path.join(ART, "braess_duaiterate.csv"))
    t_due_iter = _mean([float(r["mean_tt"]) for r in dua[-5:]])

    n = {"TDUE": T_DUE, "TDUEIter": t_due_iter, "TSO": t_so, "TSTATIC": T_STATIC,
         "CoordGap": t_due_iter / t_so, "CoordGapDevice": T_DUE / t_so,
         "InfoGap": T_STATIC / t_due_iter, "InfoGapDevice": T_STATIC / T_DUE}

    def gap_pct(t):
        return 100.0 * (t_due_iter - t) / (t_due_iter - t_so)

    mg, dd = _arm(marg, "MAPPO-greedy"), _arm(marg, "Dijkstra-dynamic")
    dj = _arm(marg, "Dijkstra-static")
    dg = _arm(diff, "MAPPO-greedy")
    for key, xs in (("MappoMarg", mg), ("MappoDiff", dg),
                    ("DijStatic", dj), ("DijDynamic", dd)):
        n[key + "Mean"] = _mean(xs)
        n[key + "Median"] = _median(xs)
        n[key + "GapMedianPct"] = gap_pct(_median(xs))
    for key, xs in (("Marg", mg), ("Diff", dg)):
        diffs = [x - y for x, y in zip(xs, dd)]
        n[key + "Wins"] = sum(1 for d in diffs if d < 0)
        n[key + "PairedMean"] = _mean(diffs)
        n[key + "GapMeanPct"] = gap_pct(_mean(xs))
        n[key + "GapMedianPct"] = gap_pct(_median(xs))
        n[key + "PVal"] = _wilcoxon_p(xs, dd, "less")
    n["MargVsDiffPVal"] = _wilcoxon_p(mg, dg, "two-sided")

    reg_path = os.path.join(ART, "braess_due_regret.csv")
    if os.path.exists(reg_path):
        regs = sorted(float(r["regret"]) for r in _read(reg_path))
        n["DueRegretMedian"] = _median(regs)
        n["DueRegretMax"] = regs[-1]
        n["DueRegretFracFive"] = 100.0 * sum(1 for r in regs if r > 5.0) / len(regs)

    # Review response: the same one-vehicle best-response check applied to the
    # iterated (duaIterate) assignment itself (due_iter_regret.py). Digits are
    # spelled out in key names so the LaTeX macro name stays alphabetic.
    ireg_path = os.path.join(ART, "braess_due_iter_regret.csv")
    if os.path.exists(ireg_path):
        regs = sorted(float(r["regret"]) for r in _read(ireg_path))
        n["IterRegretMedian"] = _median(regs)
        n["IterRegretPNinety"] = regs[min(int(0.9 * (len(regs) - 1) + 0.999),
                                          len(regs) - 1)]
        n["IterRegretFracFive"] = 100.0 * sum(1 for r in regs if r > 5.0) / len(regs)

    # Review response: selfish reference band from best-response dynamics
    # (braess_br_due.py), two independent starts (duaIterate-seeded and the
    # all-Braess static assignment). Band = min/max of settled-round fleet
    # means after burn-in, residual = mean settled median regret.
    br_means, br_regs = [], []
    for suf, burn in (("", 15), ("_static", 18)):
        p = os.path.join(ART, f"braess_br_due_rounds{suf}.csv")
        if os.path.exists(p):
            late = _read(p)[burn:]
            br_means += [float(r["fleet_mean"]) for r in late]
            br_regs += [float(r["median_regret"]) for r in late]
    if br_means:
        n["BRBandLow"] = min(br_means)
        n["BRBandHigh"] = max(br_means)
        n["BRMean"] = _mean(br_means)
        n["BRMedRegret"] = _mean(br_regs)
        n["CoordGapBRLow"] = min(br_means) / t_so
        n["CoordGapBRHigh"] = max(br_means) / t_so
        n["CoordGapBR"] = _mean(br_means) / t_so
        n["InfoGapBR"] = T_STATIC / _mean(br_means)
        # Round-2 decomposition at the band center: the replanner's shortfall
        # splits into the reactive replanning penalty (replanner minus the
        # approximate equilibrium) and the equilibrium-to-optimum distance.
        # Quoted as band-center values because the two ranges overlap.
        n["ReactivePenaltySec"] = n["DijDynamicMean"] - n["BRMean"]
        n["EqToSoSec"] = n["BRMean"] - t_so

    # Round-2 unilateral deviation analysis: the one-vehicle best-response audit
    # pointed at the production MAPPO assignments on the 20 test seeds, with the
    # fleet effect of each profitable deviation (braess_mappo_regret.py).
    mr_s = os.path.join(ART, "braess_mappo_regret_summary.csv")
    mr_v = os.path.join(ART, "braess_mappo_regret_per_vehicle.csv")
    if os.path.exists(mr_s) and os.path.exists(mr_v) and br_means:
        srows = _read(mr_s)
        n["MRSeeds"] = len(srows)
        n["MRMedRegret"] = _mean([float(r["median_regret"]) for r in srows])
        n["MRReplayDelta"] = _mean([float(r["frozen_base_mean"]) - float(r["live_mean"])
                                    for r in srows])
        pv = _read(mr_v)
        floor = n["BRMedRegret"]
        gainers = [r for r in pv if float(r["regret"]) > floor]
        n["MRGainersPct"] = 100.0 * len(gainers) / len(pv)
        if gainers:
            worse = [g for g in gainers if float(g["fleet_delta"]) > 0]
            n["MRFleetWorsePct"] = 100.0 * len(worse) / len(gainers)
            n["MRMeanOwnGain"] = _mean([float(g["regret"]) for g in gainers])
            # Full-20-seed data: single-switch fleet effects are chaos dominated
            # (median rest-of-fleet change ~-121 s against p10/p90 tails of
            # -2331/+1949 s), so the paper quotes the median and signs nothing.
            n["MRRestMedian"] = _median([float(g["rest_delta"]) for g in gainers])

    # R4 baselines at nominal demand (braess_baselines_spawn1.5.csv).
    base_path = os.path.join(ART, "braess_baselines_spawn1.5.csv")
    if os.path.exists(base_path):
        base = _read(base_path)
        base_dd = _arm(base, "Dijkstra-dynamic")
        base_mg = _arm(base, "MAPPO-greedy")
        for arm, key in (("FixedSplit", "FixedSplit"), ("RandomSplit", "RandomSplit"),
                         ("TollDijkstra", "TollDijkstra"), ("ResvDijkstra", "ResvDijkstra")):
            xs = _arm(base, arm)
            if xs:
                n[key + "Mean"] = _mean(xs)
                n[key + "Median"] = _median(xs)
                n[key + "GapMedianPct"] = gap_pct(_median(xs))
                n[key + "WinsVsDyn"] = sum(
                    1 for x, y in zip(xs, base_dd) if x < y)
                n[key + "PVal"] = _wilcoxon_p(xs, base_dd, "less")
        # Reservation-channel attribution: does adding the reservation field to a
        # non-learning replanner recover the learned policy's gain? Report how much
        # of the replanner-to-MAPPO gap Resv-Dijkstra closes, and the MAPPO-vs-Resv
        # paired test.
        rv = _arm(base, "ResvDijkstra")
        if rv and base_mg and base_dd:
            denom = _mean(base_dd) - _mean(base_mg)
            if abs(denom) > 1e-6:
                n["ResvClosedPct"] = 100.0 * (_mean(base_dd) - _mean(rv)) / denom
            n["MappoWinsVsResv"] = sum(1 for x, y in zip(base_mg, rv) if x < y)
            n["MappoVsResvPVal"] = _wilcoxon_p(base_mg, rv, "less")
        fs = _arm(base, "FixedSplit")
        if fs and base_mg:
            n["FixedSplitWinsVsMappo"] = sum(
                1 for x, y in zip(fs, base_mg) if x < y)
            n["FixedSplitVsMappoPVal"] = _wilcoxon_p(fs, base_mg, "less")
        for arm, key in (("RandomSplit", "MappoWinsVsRandom"),
                         ("TollDijkstra", "MappoWinsVsToll")):
            xs = _arm(base, arm)
            if xs and base_mg:
                n[key] = sum(1 for m, x in zip(base_mg, xs) if m < x)

    # R4 demand-shift sweep: mean TT per arm at each spawn interval (suffix
    # letters A..E map to spawn 1.2/1.35/1.5/1.8/2.1 s).
    for suffix, spawn in zip("ABCDE", ("1.2", "1.35", "1.5", "1.8", "2.1")):
        p = os.path.join(ART, f"braess_baselines_spawn{spawn}.csv")
        if not os.path.exists(p):
            continue
        rows = _read(p)
        for arm, key in (("MAPPO-greedy", "SweepMappo"), ("FixedSplit", "SweepFixed"),
                         ("TollDijkstra", "SweepToll"), ("Dijkstra-dynamic", "SweepDijDyn")):
            xs = _arm(rows, arm)
            if xs:
                n[key + suffix] = _mean(xs)

    # R3 sacrifice accounting (production), seed-level means over the pooled file.
    sac_path = os.path.join(ART, "braess_sacrifice_marginal_noskip.csv")
    if os.path.exists(sac_path):
        sac = _read(sac_path)
        n["SacHarmedPct"] = 100.0 * _mean([float(r["harmed_frac"]) for r in sac])
        n["SacHarmedThirtyPct"] = 100.0 * _mean([float(r["harmed_frac_30s"]) for r in sac])
        n["SacMeanSacrifice"] = _mean([float(r["mean_sacrifice_s"]) for r in sac])
        n["SacMaxSacrifice"] = max(float(r["max_sacrifice_s"]) for r in sac)
        n["SacBeneficiaryPct"] = 100.0 * _mean([float(r["beneficiary_frac"]) for r in sac])
        n["SacMeanGain"] = _mean([float(r["mean_gain_s"]) for r in sac])
        n["SacNetGain"] = _mean([float(r["net_fleet_gain_s"]) for r in sac])
        n["SacEfficiency"] = _mean([float(r["altruism_efficiency"]) for r in sac])
        # Pooled efficiency: total fleet seconds gained / total seconds sacrificed
        # across all seeds (vs SacEfficiency, the mean of per-seed ratios).
        tot_gain = sum(float(r["beneficiary_frac"]) * float(r["n_paired"])
                       * float(r["mean_gain_s"]) for r in sac)
        tot_sac = sum(float(r["harmed_frac"]) * float(r["n_paired"])
                      * float(r["mean_sacrifice_s"]) for r in sac)
        if tot_sac > 0:
            n["SacEfficiencyPooled"] = tot_gain / tot_sac
        n["SacGiniMappo"] = _mean([float(r["gini_mappo"]) for r in sac])
        n["SacGiniDijkstra"] = _mean([float(r["gini_dijkstra_dyn"]) for r in sac])

    # R5 ablations (braess_ablations.csv): mean per arm, paired delta vs the
    # production policy (positive = ablation worse), wins vs Dijkstra-dynamic.
    abl_path = os.path.join(ART, "braess_ablations.csv")
    if os.path.exists(abl_path):
        abl = _read(abl_path)
        abl_mappo = _arm(abl, "MAPPO")
        for arm, key in (("MAPPO-index0", "AblIndexZero"),
                         ("MAPPO-untrained", "AblUntrained"),
                         ("MAPPO-noresv", "AblNoResv"),
                         ("MAPPO-noguard", "AblNoGuard"),
                         ("MAPPO-alpha0", "AblAlphaZero"),
                         ("MAPPO-shared", "AblShared")):
            xs = _arm(abl, arm)
            if xs:
                n[key + "Mean"] = _mean(xs)
                n[key + "Median"] = _median(xs)
                n[key + "Delta"] = _mean([x - y for x, y in zip(xs, abl_mappo)])
                n[key + "WinsVsDyn"] = sum(1 for x, y in zip(xs, dd) if x < y)
                n[key + "PVal"] = _wilcoxon_p(xs, abl_mappo, "two-sided")

    # R6 reliability: per-training-seed mean paired diff vs Dijkstra-dynamic.
    import glob
    r6_diffs = []
    for p in sorted(glob.glob(os.path.join(ART, "braess_eval_mappo_braess_marginal_ts*.best.csv"))):
        rows = _read(p)
        mgx, ddx = _arm(rows, "MAPPO-greedy"), _arm(rows, "Dijkstra-dynamic")
        if mgx and ddx:
            r6_diffs.append(_mean([x - y for x, y in zip(mgx, ddx)]))
    if r6_diffs:
        n["RSixSeeds"] = len(r6_diffs)
        n["RSixBestDiff"] = min(r6_diffs)
        n["RSixWorstDiff"] = max(r6_diffs)

    # R7 dose-response third point: the Pigou bottleneck map. Produced by
    # scratch_braess/eval_bottleneck_baselines.py (arms, 20 test seeds),
    # eval_bottleneck_so_grid.py (T_SO + T_static, harness demand, seeds
    # 7000-7002) and bottleneck_ue_from_grid.py (empirical Wardrop T_DUE).
    # Emitted as \Bneck* macros (see main()).
    bn_path = os.path.join(ART, "bottleneck_baselines_spawn1.csv")
    if os.path.exists(bn_path):
        bn = _read(bn_path)
        bn_so = _read(os.path.join(ART, "bottleneck_so_grid.csv"))
        bn_ue = _read(os.path.join(ART, "bottleneck_ue_grid.csv"))
        so_best = min(bn_so, key=lambda r: float(r["mean_tt"]))
        t_so_bn = float(so_best["mean_tt"])
        t_static_bn = next(float(r["mean_tt"]) for r in bn_so
                           if float(r["fa"]) == 1.0 and float(r["fb"]) == 0.0)
        ue_best = min(bn_ue, key=lambda r: float(r["wardrop_residual"]))
        t_due_bn = float(ue_best["mean_tt"])
        n["BneckTSO"] = t_so_bn
        n["BneckTDUE"] = t_due_bn
        n["BneckTSTATIC"] = t_static_bn
        n["BneckCoordGap"] = t_due_bn / t_so_bn
        n["BneckInfoGap"] = t_static_bn / t_due_bn
        n["BneckUEResidual"] = float(ue_best["wardrop_residual"])
        # Review response: near-equilibrium band, all splits whose Wardrop
        # residual is within 2x of the minimum.
        bn_rmin = min(float(r["wardrop_residual"]) for r in bn_ue)
        bn_band = [float(r["mean_tt"]) for r in bn_ue
                   if float(r["wardrop_residual"]) <= 2.0 * bn_rmin]
        n["BneckUEBandLow"] = min(bn_band)
        n["BneckUEBandHigh"] = max(bn_band)
        n["BneckCoordGapLow"] = min(bn_band) / t_so_bn
        n["BneckCoordGapHigh"] = max(bn_band) / t_so_bn

        def bn_gap_pct(t):
            return 100.0 * (t_due_bn - t) / (t_due_bn - t_so_bn)

        bmg, bdd = _arm(bn, "MAPPO-greedy"), _arm(bn, "Dijkstra-dynamic")
        for arm, key in (("MAPPO-greedy", "BneckMappo"),
                         ("Dijkstra-dynamic", "BneckDijDynamic"),
                         ("Dijkstra-static", "BneckDijStatic"),
                         ("TollDijkstra", "BneckToll"),
                         ("FixedSplit", "BneckFixedSplit")):
            xs = _arm(bn, arm)
            n[key + "Mean"] = _mean(xs)
            n[key + "Median"] = _median(xs)
            n[key + "GapMedianPct"] = bn_gap_pct(_median(xs))
        n["BneckMappoGapMeanPct"] = bn_gap_pct(_mean(bmg))
        n["BneckMargWins"] = sum(1 for x, y in zip(bmg, bdd) if x < y)
        n["BneckMargPVal"] = _wilcoxon_p(bmg, bdd, "less")
        n["BneckMargPairedMean"] = _mean([x - y for x, y in zip(bmg, bdd)])
        btoll = _arm(bn, "TollDijkstra")
        n["BneckWinsVsToll"] = sum(1 for x, y in zip(bmg, btoll) if x < y)
        n["BneckVsTollPVal"] = _wilcoxon_p(bmg, btoll, "less")
        bfx = _arm(bn, "FixedSplit")
        n["BneckFixedWinsVsMappo"] = sum(1 for x, y in zip(bfx, bmg) if x < y)
    return n


def main():
    n = numbers()
    out = os.path.join(HERE, "..", "numbers.tex")
    with open(out, "w") as fh:
        fh.write("% AUTO-GENERATED by reproduce/braess_numbers.py; do not edit.\n")
        for k in sorted(n):
            v = n[k]
            if k.endswith("PVal"):
                s = _pdisp(v)
            elif float(v) == int(v) and ("Wins" in k or "Seeds" in k):
                s = f"{int(v)}"
            else:
                s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 1000 else f"{v:.0f}"
            name = k[5:] if k.startswith("Bneck") else "Braess" + k
            if k.startswith("Bneck"):
                name = "Bneck" + name
            fh.write(f"\\newcommand{{\\{name}}}{{{s}}}\n")
    print("wrote", os.path.abspath(out))
    for k in sorted(n):
        print(f"  {k:20s} {n[k]:8.2f}")


if __name__ == "__main__":
    main()
