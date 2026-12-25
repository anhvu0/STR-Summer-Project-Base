"""Figures and tables of the Fixed NYC results, from the outputs of eval_suite.py.

    python tools/generate_results_report.py --runs-dir runs --output-dir docs/figures

Reads the locked TEST run and the VAL-compare screens and writes four PNG files and
summary_tables.json. Runs no simulation. All numbers are computed from the result rows
with the estimators of tools/stats_protocol.py. The superiority claim is computed again
with eval_suite.evaluate_claim() and must equal the one stored by the TEST run.

Nothing is written unless all nine inputs pass validate_inputs(): one existing network, the
right seed blocks, the frozen scenarios with their strata and SUMO replicates, complete pairs,
the expected learned policies, a TEST run that is the one recorded when the TEST block was
opened, and the claim above.

Means are weighted over the strata M, L_2f and L_1f. The stress scenarios (stratum X)
have no weight and are left out. Differences are "candidate minus reference", so
negative is better for every metric shown.
"""

import argparse
import atexit
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict, namedtuple
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:  # So that the script also runs without PYTHONPATH.
    sys.path.insert(0, str(REPO))


def _ensure_matplotlib_config_dir():
    """Give matplotlib a temporary config directory if the usual one is not writable."""
    if os.environ.get("MPLCONFIGDIR"):
        return
    usual = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "matplotlib"
    try:
        usual.mkdir(parents=True, exist_ok=True)
        writable = os.access(usual, os.W_OK | os.X_OK)
    except OSError:
        writable = False
    if not writable:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="matplotlib_")
        atexit.register(shutil.rmtree, os.environ["MPLCONFIGDIR"], ignore_errors=True)


_ensure_matplotlib_config_dir()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from eval_suite import TEST_LOCK, evaluate_claim, paired_differences  # noqa: E402
from core.mappo import describe_checkpoint  # noqa: E402
from core.provenance import sha256_file  # noqa: E402
from tools.stats_protocol import (  # noqa: E402
    DEFAULT_QUOTAS, NYC_WEIGHTS, STRATUM_X, block_of_seed, freeze_seeds, opened_test_blocks,
    pattern2_classifier, stratified_estimate, stratified_mean)

LEARNED = "L*"
MATCHED = "A4*"
ARM_LABELS = {
    "L*": "L* (P2_F1F2, learned)",
    "A3": "A3 (live-ETA Dijkstra)",
    "A4*": "A4* (matched F1F2)",
    "A4-G2": "A4-G2 (legacy cadence)",
    "A2m": "A2m (feasible baseline)",
    "A0t": "A0t (free-flow Dijkstra)",
    "A0-leg": "A0-leg (legacy Dijkstra)",
}
ARMS_ORDER = tuple(ARM_LABELS)  # All of them must be in the TEST run.
STRATA = ("M", "L_2f", "L_1f")
METRICS = ("mean_cost", "mean_cost_ts1", "mean_cost_ts2", "p90", "teleports", "bg_delay", "stalled_veh_s",
           "unfinished", "clean_arrivals")

# Label, directory and finalist rules of each learned VAL-compare arm. In every one of these
# files the learned arm is called L* and its reference, which has the same rules, A4*.
PHASE1 = (
    ("P1_L0", "legacy reward", "val_compare_p1_L0", "F1"),
    ("P1_R1", "clean, γ=1", "val_compare_p1_R1", "F1"),
    ("P1_R2", "clean, γ=0.999", "val_compare_p1_R2", "F1"),
    ("P1_R3", "R2 + entropy, clip", "val_compare_p1_R3", "F1"),
)
PHASE2 = (
    ("P2_F2F3", "", "val_compare_p2_F2F3", "F1F2F3"),  # Its reference is A4* with all rules.
    ("P2_F1F3", "", "val_compare_p2_F1F3", "F1F3"),
    ("P2_F1F2F3", "", "val_compare_p2_F1F2F3", "F1F2F3"),
    ("P2_F1F2", "", "val_compare_p2_F1F2_v2", "F1F2"),
)

# What the checkpoints behind L* must be. F2 and F3 follow from the finalist rules; F1 does not,
# because the Stage B policies observe no live ETA although their reference uses it.
Identity = namedtuple("Identity", "run_name finalist reward_mode schema live_eta")
TEST = "TEST"
VAL_COMPARE = "VAL-compare"
IDENTITIES = {
    TEST: Identity("P2_F1F2_confirm", "F1F2", "legacy", "v2", True),
    "P1_L0": Identity("P1_L0", "F1", "legacy", "v1", False),
    "P1_R1": Identity("P1_R1", "F1", "clean", "v1", False),
    "P1_R2": Identity("P1_R2", "F1", "clean", "v1", False),
    "P1_R3": Identity("P1_R3", "F1", "clean", "v1", False),
    "P2_F2F3": Identity("P2_F2F3", "F1F2F3", "legacy", "v1", True),
    "P2_F1F3": Identity("P2_F1F3", "F1F3", "legacy", "v2", True),
    "P2_F1F2F3": Identity("P2_F1F2F3", "F1F2F3", "legacy", "v2", True),
    "P2_F1F2": Identity("P2_F1F2", "F1F2", "legacy", "v2", True),
}
CLAIM_TOLERANCE = 1e-6
SCREENING_SEEDS = (101, 102, 103)  # Training seeds of the VAL-compare screens, which chose the finalist.
CLAIM_DRAWS = 10000  # What eval_suite.py uses for the stored claim.

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
HIGHLIGHT, LEARNED_FILL, REFERENCE_FILL = "#257de0", "#a9cbf3", "#b9b9b9"
ARM_COLORS = {"L*": "#257de0", "A3": "#f47230", "A4*": "#00b894", "A0t": "#f2a600"}

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 9, "legend.frameon": False,
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_run(path):
    """The payload of a results.json. Refuses a run that eval_suite.py found faulty."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("{} does not exist. Name the inputs with --test-results and --runs-dir.".format(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["report"].get("problems"):
        raise ValueError("{} has unresolved problems: {}".format(path, payload["report"]["problems"][:3]))
    return payload


def load_validation(runs_dir):
    return {name: load_run(Path(runs_dir) / directory / "results.json") for name, _, directory, _ in PHASE1 + PHASE2}


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def require(condition, message, *values):
    if not condition:
        raise ValueError(message.format(*values))


def repo_path(path):
    """Paths in the results are relative to the repository."""
    return Path(os.path.normpath(REPO / path))


def check_scenarios(payloads):
    """One network, clean rows, one demand, stratum and destination per scenario and the right seed
    block. Returns the network."""
    nets, manifests, scenarios = set(), {}, {}  # The last two are shared by all inputs.
    for name, payload in payloads.items():
        require(payload["results"], "{} has no results", name)
        block = TEST if name == TEST else VAL_COMPARE
        require(not payload["report"].get("problems"), "{} has unresolved problems", name)
        for r in payload["results"]:
            seed, net, manifest = r["scenario_seed"], r["run"].get("net"), r.get("manifest_sha256")
            require(r["problems"] == [], "{} has a run with problems: {}", name, r["problems"])
            require(block_of_seed(seed) == block, "{} has scenario seed {} of block {}, expected only {}",
                    name, seed, block_of_seed(seed), block)
            require(net, "{} has a run without a network", name)
            path = repo_path(net)
            require(path in nets or path.is_file(), "{} has a run on the network {}, which does not exist", name, path)
            nets.add(path)
            require(manifest and manifests.setdefault(seed, manifest) == manifest,
                    "{} has a missing or different demand manifest for scenario {}", name, seed)
            found = r.get("stratum"), r.get("destination")
            require(all(found), "{} has a run of scenario {} without a stratum or destination", name, seed)
            known = scenarios.setdefault(seed, found)
            require(found == known, "{} has a run of scenario {} with (stratum, destination) {}, but another has {}",
                    name, seed, found, known)
            missing = [metric for metric in METRICS if r.get(metric) is None]
            require(not missing, "{} has a run of {} without {}", name, r["arm"], missing)
    require(len(nets) == 1, "The results come from different networks: {}", sorted(map(str, nets)))
    return nets.pop()


def paired_keys(name, results, required_arms):
    """The (scenario, SUMO replicate) pairs, which every arm and training seed must cover exactly once."""
    covered = defaultdict(list)
    for r in results:
        covered[r["arm"], r.get("train_seed", 0)].append((r["scenario_seed"], r["sumo_replicate"]))
    missing = set(required_arms) - {arm for arm, _ in covered}
    require(not missing, "{} lacks the arms {}", name, sorted(missing))
    everything = set().union(*covered.values())
    for (arm, train_seed), keys in covered.items():
        require(len(keys) == len(set(keys)), "{}: {} (training seed {}) has duplicate runs", name, arm, train_seed)
        absent = sorted(everything - set(keys))
        require(not absent, "{}: {} (training seed {}) has incomplete coverage, {} runs are missing, such as {}",
                name, arm, train_seed, len(absent), absent[:3])
    return everything


def check_replicates(name, results):
    """The SUMO replicates of eval_suite.plan_runs(): three for the chaotic one-lane strata, else one."""
    replicates, strata = defaultdict(set), {}
    for r in results:
        replicates[r["scenario_seed"]].add(r["sumo_replicate"])
        strata[r["scenario_seed"]] = r["stratum"]
    for seed, found in sorted(replicates.items()):
        expected = {0, 1, 2} if strata[seed].startswith("L_") else {0}
        require(found == expected, "{}: scenario {} of stratum {} should have the SUMO replicates {}, found {}",
                name, seed, strata[seed], sorted(expected), sorted(found))


def check_coverage(payloads, screening_seeds):
    """Complete pairs in every input, and the same scenarios and screening seeds in all VAL-compare screens."""
    keys = {}
    for name, payload in payloads.items():
        required = ARMS_ORDER if name == TEST else (LEARNED, MATCHED)
        keys[name] = paired_keys(name, payload["results"], required)
        check_replicates(name, payload["results"])
        if name != TEST:
            train_seeds = {r["train_seed"] for r in payload["results"] if r["arm"] == LEARNED}
            require(train_seeds == set(screening_seeds), "{} should have the screening seeds {}, found {}",
                    name, sorted(set(screening_seeds)), sorted(train_seeds))
    first, *others = [name for name in payloads if name != TEST]
    for name in others:
        require(keys[name] == keys[first], "{} covers other scenarios than {}", name, first)


def check_frozen_design(test_results, val_runs, net_path, skip_frozen_design=False):
    """The scenarios must be exactly those that the frozen quotas select on this network.

    ``val_runs`` has the result rows of each VAL-compare screen by name. The stratum and the
    destination of every row are compared with those that the scenario seed draws.
    """
    if skip_frozen_design:
        return
    classify = pattern2_classifier(str(net_path))
    frozen = freeze_seeds(classify, {block: DEFAULT_QUOTAS[block] for block in (TEST, VAL_COMPARE)})
    for name, results in {TEST: test_results, **val_runs}.items():
        block = TEST if name == TEST else VAL_COMPARE
        expected, found = set(frozen.seeds(block)), {r["scenario_seed"] for r in results}
        missing, extra = sorted(expected - found), sorted(found - expected)
        require(not missing and not extra, "{} should have the {} frozen scenarios of {}, found {}: "
                "{} missing, such as {}, and {} not in the design, such as {}",
                name, len(expected), block, len(found), len(missing), missing[:3], len(extra), extra[:3])
        drawn = {seed: tuple(classify(seed)) for seed in expected}  # (destination, stratum)
        for r in results:
            destination, stratum = drawn[r["scenario_seed"]]
            require((r["stratum"], r["destination"]) == (stratum, destination),
                    "{}: scenario {} has (stratum, destination) {}, but its seed draws {}",
                    name, r["scenario_seed"], (r["stratum"], r["destination"]), (stratum, destination))


def check_test_lock(results, lock_path):
    """The TEST rows must be the runs that eval_suite.py recorded when it opened the TEST block."""
    if not Path(lock_path).is_file():  # opened_test_blocks() takes a missing file for "never opened".
        raise FileNotFoundError("{} does not exist. Name the record of the TEST opening with --test-lock.".format(
            lock_path))
    openings = [opening for opening in opened_test_blocks(lock_path) if opening["block"] == TEST]
    require(len(openings) == 1, "{} should record one opening of the TEST block, found {}", lock_path, len(openings))
    opening, = openings
    details = opening["details"]
    absent = {"runs", "arms", "checkpoints"} - set(details)
    require(not absent, "{} does not record the {} of the TEST run", lock_path, sorted(absent))
    require(details.get("mode") == "finalist", "{} records the mode {} for the TEST run, expected finalist",
            lock_path, details.get("mode"))
    first, last = opening["first"], opening["last"]
    outside = sorted({r["scenario_seed"] for r in results if not first <= r["scenario_seed"] <= last})
    require(not outside, "TEST has {} scenario seeds outside the opened block {}-{} of {}, such as {}",
            len(outside), first, last, lock_path, outside[:3])

    require(len(results) == details["runs"], "TEST has {} runs, but {} records {}",
            len(results), lock_path, details["runs"])
    arms = sorted({r["arm"] for r in results})
    require(arms == sorted(details["arms"]), "TEST has the arms {}, but {} records {}",
            arms, lock_path, sorted(details["arms"]))
    strata, expected = {r["stratum"] for r in results}, {*STRATA, STRATUM_X}
    require(strata == expected, "TEST should have the strata {}, found {}", sorted(expected), sorted(strata))

    recorded = details["checkpoints"]
    used = {r["run"].get("checkpoint") for r in results if r["arm"] == LEARNED}
    require(used == set(recorded), "TEST has the L* checkpoints {}, but {} records {}",
            sorted(map(str, used)), lock_path, sorted(recorded))
    for checkpoint, digest in recorded.items():
        path = repo_path(checkpoint)
        require(path.is_file(), "The TEST checkpoint {} does not exist", path)
        found = sha256_file(path)
        require(found == digest, "The TEST checkpoint {} has SHA-256 {}, but {} records {}",
                checkpoint, found, lock_path, digest)


def check_checkpoint(name, path, train_seed, interface_hash, net_sha256):
    """Compare the checkpoint file with the identity of its arm. Returns its hash."""
    expected, info = IDENTITIES[name], describe_checkpoint(str(path))
    training = info["training"] or {}
    found = {"run_name": training.get("run_name"), "train_seed": training.get("train_seed"),
             "reward_mode": training.get("reward_mode"), "net_sha256": training.get("net_sha256"),
             **{key: info[key] for key in (
                 "schema", "live_eta", "first_meaningful_branch", "f3_cadence", "interface_hash")}}
    wanted = {"run_name": expected.run_name, "train_seed": train_seed,
              "reward_mode": expected.reward_mode, "net_sha256": net_sha256,
              "schema": expected.schema, "live_eta": expected.live_eta,
              "first_meaningful_branch": "F2" in expected.finalist, "f3_cadence": "F3" in expected.finalist,
              "interface_hash": interface_hash}
    wrong = {key: (found[key], wanted[key]) for key in wanted if found[key] != wanted[key]}
    require(not wrong, "{}: {} is not the expected checkpoint, (found, expected): {}", name, path, wrong)
    return info["sha256"]


def check_identities(payloads, net):
    """Every L* must be the policy that its label says."""
    net_sha256 = sha256_file(net)
    run_names = {identity.run_name for identity in IDENTITIES.values()}
    hashes, owners, unread = {}, {}, 0
    for name, payload in payloads.items():
        expected = IDENTITIES[name]
        finalists = {r["run"].get("finalist") for r in payload["results"]}
        require(finalists == {expected.finalist}, "{} should have the rules {}, found {}",
                name, expected.finalist, finalists)
        rows = [r for r in payload["results"] if r["arm"] == LEARNED]
        found = {r.get("interface_hash") for r in rows}
        require(len(found) == 1 and None not in found, "{} needs one interface hash for L*, found {}", name, found)
        hashes[name] = found.pop()
        rules = {(r["rules"]["first_meaningful_branch"], r["rules"]["switch_gain_s"] > 0) for r in rows}
        wanted = "F2" in expected.finalist, "F3" in expected.finalist
        require(rules == {wanted}, "{}: L* should have (first_meaningful_branch, switch_gain_s > 0) = {}, found {}",
                name, wanted, rules)

        checkpoints = {(r["train_seed"], r["run"].get("checkpoint")) for r in rows}
        require(len(checkpoints) == len({seed for seed, _ in checkpoints}),
                "{} has several checkpoints for one training seed", name)
        for train_seed, checkpoint in sorted(checkpoints, key=str):
            require(checkpoint, "{} has a run of L* without a checkpoint", name)
            # Whole path components, because P2_F1F2 is also the start of P2_F1F2F3.
            named = run_names & set(Path(checkpoint).parts)
            require(named == {expected.run_name}, "{} needs checkpoints of the run {}, found {}",
                    name, expected.run_name, checkpoint)
            path = repo_path(checkpoint)
            identities = [str(path)]
            if path.is_file():
                identities.append(check_checkpoint(name, path, train_seed, hashes[name], net_sha256))
            else:
                unread += 1
            for identity in identities:
                other = owners.setdefault(identity, (name, train_seed))
                require(other == (name, train_seed), "{} and {} use the same checkpoint {}",
                        other, (name, train_seed), checkpoint)
    # Equal interfaces have equal hashes and different ones do not. P2_F2F3 and P2_F1F2F3 have the
    # same rules and differ only in the observation schema.
    names = list(payloads)
    for index, name in enumerate(names):
        for other in names[:index]:
            same = all(getattr(IDENTITIES[name], key) == getattr(IDENTITIES[other], key)
                       for key in ("finalist", "schema", "live_eta"))
            require((hashes[name] == hashes[other]) == same, "{} and {} should have {} interface hash",
                    other, name, "the same" if same else "a different")
    if unread:
        print("NOTE: {} checkpoint(s) are not on this disk, so only their paths were checked.".format(unread))


def claim_differences(stored, computed, path=""):
    """Every difference between two JSON values as "path: stored ..., recomputed ..."."""
    if isinstance(stored, dict) and isinstance(computed, dict):
        found = []
        for key in [*computed, *(key for key in stored if key not in computed)]:
            name = "{}.{}".format(path, key) if path else key
            if key in stored and key in computed:
                found += claim_differences(stored[key], computed[key], name)
            else:
                found.append("{}: only in the {} claim".format(name, "stored" if key in stored else "recomputed"))
        return found
    numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (stored, computed))
    if numbers:
        same = math.isclose(stored, computed, rel_tol=0.0, abs_tol=CLAIM_TOLERANCE)
    else:
        same = type(stored) is type(computed) and stored == computed
    return [] if same else ["{}: stored {}, recomputed {}".format(path, stored, computed)]


def check_claim(payload, screening_seeds=SCREENING_SEEDS, draws=CLAIM_DRAWS):
    """The stored claim must be what evaluate_claim() makes of the stored rows.

    Its bootstrap has a fixed seed, so the intervals and p-values agree too, provided that
    ``draws`` is the number that was used for the stored claim.
    """
    claim = payload["report"].get("claim")
    require(claim, "The TEST results contain no claim about {} against {}", LEARNED, MATCHED)
    computed = evaluate_claim(payload["results"], candidate=LEARNED, reference=MATCHED,
                              screening_seeds=screening_seeds, draws=draws)
    # Through JSON, because the stored claim has strings for integer keys and lists for tuples.
    differences = claim_differences(claim, json.loads(json.dumps(computed)))
    require(not differences, "The stored claim does not follow from these results with {} draws, {} difference(s): {}",
            draws, len(differences), "; ".join(differences[:8]))


def validate_inputs(test, validation, test_lock, screening_seeds=SCREENING_SEEDS, claim_draws=CLAIM_DRAWS,
                    allow_custom_seeds=False):
    """Raise an error unless the TEST payload and the VAL-compare payloads by arm fit together.

    ``allow_custom_seeds`` skips only check_frozen_design(). It is meant for tests with a dummy network.
    """
    payloads = {TEST: test, **validation}
    require(set(payloads) == set(IDENTITIES), "Expected the inputs {}, got {}", sorted(IDENTITIES), sorted(payloads))
    net = check_scenarios(payloads)
    check_coverage(payloads, screening_seeds)
    check_test_lock(test["results"], test_lock)
    check_frozen_design(test["results"], {name: payload["results"] for name, payload in validation.items()}, net,
                        skip_frozen_design=allow_custom_seeds)
    check_identities(payloads, net)
    check_claim(test, screening_seeds, claim_draws)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def scenario_seeds(results):
    return {r["scenario_seed"] for r in results if r["stratum"] in NYC_WEIGHTS}


def arm_summary(results, arm):
    """Stratified mean of every metric and mean cost per stratum of one arm.

    SUMO replicates are averaged first, as in stratified_estimate(), so that differences
    of these means equal the paired estimates.
    """
    rows = [r for r in results if r["arm"] == arm and not r["problems"] and r["stratum"] in NYC_WEIGHTS]
    if not rows:
        raise ValueError("No results for arm {}".format(arm))
    summary = {"runs": len(rows), "scenarios": len(scenario_seeds(rows))}
    for metric in METRICS:
        groups = defaultdict(list)
        for r in rows:
            if r.get(metric) is not None:
                groups[r["stratum"], r["scenario_seed"], r.get("train_seed", 0)].append(r[metric])
        if not groups:
            continue
        values = [(key[0], float(np.mean(group))) for key, group in groups.items()]
        summary[metric] = stratified_mean(values)
        if metric == "mean_cost":
            summary["stratum_mean_cost"] = {
                h: float(np.mean([value for stratum, value in values if stratum == h])) for h in STRATA}
    return summary


def contrast(results, candidate, reference, draws):
    """Weighted paired difference in mean cost with its bootstrap interval."""
    estimate = stratified_estimate(paired_differences(results, candidate, reference), draws=draws)
    return {"estimate": estimate.estimate, "lower": estimate.lower, "upper": estimate.upper}


def seed_contrasts(results, reference, draws):
    """The contrast of L* with ``reference`` for each training seed on its own."""
    seeds = sorted({r["train_seed"] for r in results if r["arm"] == LEARNED})
    others = [r for r in results if r["arm"] == reference]
    return {seed: contrast([r for r in results if r["arm"] == LEARNED and r["train_seed"] == seed] + others,
                           LEARNED, reference, draws) for seed in seeds}


def summarize_test(payload, draws, screening_seeds=SCREENING_SEEDS, claim_draws=CLAIM_DRAWS):
    check_claim(payload, screening_seeds, claim_draws)  # Also for callers that skip validate_inputs().
    results, claim = payload["results"], payload["report"]["claim"]
    arms = {arm: arm_summary(results, arm) for arm in ARMS_ORDER}
    return {
        "scenarios": len({r["scenario_seed"] for r in results}),
        "weighted_scenarios": len(scenario_seeds(results)),
        "arms": arms,
        "claim": {
            "contrast": "{} - {}".format(LEARNED, MATCHED),
            **{key: claim["primary"][key] for key in ("estimate", "lower", "upper", "p_value")},
            **{key: claim[key] for key in ("category", "claim_allowed", "claim_blockers", "seed_t_upper")},
        },
        "guardrails": claim["guardrails"],
        "per_seed": {"{} - {}".format(LEARNED, ref): seed_contrasts(results, ref, draws) for ref in (MATCHED, "A3")},
    }


def summarize_validation(payloads, draws):
    """Learned arms and their references of both screens, all on the same scenarios."""
    arms, references = {}, {}
    for name, description, _, rules in PHASE1 + PHASE2:
        results = payloads[name]["results"]
        arms[name] = dict(arm_summary(results, LEARNED), description=description, rules=rules,
                          vs_matched_reference=contrast(results, LEARNED, MATCHED, draws))
        references.setdefault(rules, arm_summary(results, MATCHED))
    # With the F1 rules only, A4* decides like A4-G2.
    named = {"A4-G2": references["F1"], "A4*(F1F2)": references["F1F2"], "A4*(F1F2F3)": references["F1F2F3"]}
    return {"scenarios": len(scenario_seeds(results)), "arms": arms, "references": named}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def signed(value, digits=1):
    return "{:+,.{}f}".format(value, digits).replace("-", "−")


def interval(entry, digits=1):
    return "{} [{}, {}]".format(*(signed(entry[key], digits) for key in ("estimate", "lower", "upper")))


def error_lengths(centers, lowers, uppers):
    """Error-bar lengths, without the tiny negative values that rounding can give."""
    centers = np.asarray(centers, float)
    return np.maximum([centers - lowers, uppers - centers], 0.0)


def header(figure, title, subtitle):
    """Title and subtitle in inches from the top edge, so they never meet the panels."""
    height = figure.get_figheight()
    figure.text(0.012, 1 - 0.14 / height, title, fontsize=13.5, fontweight="bold", va="top")
    figure.text(0.012, 1 - 0.44 / height, subtitle, fontsize=9.5, color=MUTED, va="top", linespacing=1.4)


def save(figure, path):
    figure.savefig(path, dpi=200)
    plt.close(figure)


def horizontal_bars(axis, labels, values, colors, pattern, xlabel, title, show_labels=True):
    positions = np.arange(len(values))
    axis.barh(positions, values, height=0.62, color=colors)
    largest = max(max(values), 1e-9)
    for y, value in zip(positions, values):
        axis.text(value + 0.015 * largest, y, pattern.format(value), va="center", fontsize=9.5)
    axis.set_xlim(0, largest * 1.2)
    axis.set_yticks(positions, labels if show_labels else [""] * len(labels))
    axis.invert_yaxis()
    axis.tick_params(length=0)  # No grid: every bar carries its value.
    axis.spines["bottom"].set_visible(False)
    axis.set_xlabel(xlabel)
    axis.set_title(title)


def figure_test_arms(test, path):
    arms, claim = test["arms"], test["claim"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    labels = [ARM_LABELS[arm] for arm in arms]
    colors = [HIGHLIGHT if arm == LEARNED else REFERENCE_FILL for arm in arms]
    horizontal_bars(axes[0], labels, [a["mean_cost"] for a in arms.values()], colors, "{:.1f}",
                    "seconds per trip, lower is better", "Option A mean cost (s)")
    horizontal_bars(axes[1], labels, [a["teleports"] for a in arms.values()], colors, "{:.2f}",
                    "teleports per run, lower is better", "Teleports", show_labels=False)
    for axis in axes:
        axis.get_yticklabels()[list(arms).index(LEARNED)].set_fontweight("bold")
    header(figure, "Locked TEST on Fixed NYC: all arms",
           "L* - A4* = {} s (95% CI), {}, claim_allowed={}\n"
           "{} scenarios; means are weighted over the strata M, L_2f and L_1f ({} scenarios).".format(
               interval(claim), claim["category"], claim["claim_allowed"],
               test["scenarios"], test["weighted_scenarios"]).replace("L* - A4*", "L* − A4*"))
    figure.subplots_adjust(left=0.185, right=0.985, top=0.74, bottom=0.115, wspace=0.06)
    save(figure, path)


def figure_strata_and_seeds(test, path):
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    width = 0.2
    for index, (arm, color) in enumerate(ARM_COLORS.items()):
        values = [test["arms"][arm]["stratum_mean_cost"][h] for h in STRATA]
        positions = np.arange(len(STRATA)) + (index - 1.5) * width
        left.bar(positions, values, width=width * 0.92, color=color, label=arm)
        for x, value in zip(positions, values):
            left.annotate("{:.0f}".format(value), (x, value), (0, 3), textcoords="offset points",
                          ha="center", fontsize=9)
    left.set_xticks(range(len(STRATA)), ["{}\n(weight {:.0%})".format(h, NYC_WEIGHTS[h]) for h in STRATA])
    left.tick_params(length=0)
    left.set_ylabel("Option A mean cost (s)")
    left.set_title("Mean cost per stratum", pad=30)
    left.legend(ncols=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0), handlelength=1, columnspacing=1.4)

    seeds = list(next(iter(test["per_seed"].values())))
    for offset, (name, by_seed) in zip((-0.15, 0.15), test["per_seed"].items()):
        entries = [by_seed[seed] for seed in seeds]
        centers = [e["estimate"] for e in entries]
        errors = error_lengths(centers, [e["lower"] for e in entries], [e["upper"] for e in entries])
        right.errorbar(centers, np.arange(len(seeds)) + offset, xerr=errors, fmt="o", markersize=7, elinewidth=2,
                       zorder=3, color=ARM_COLORS[name.split(" - ")[1]], label=name.replace(" - ", " − "))
        for y, entry in enumerate(entries):
            right.annotate(signed(entry["estimate"]), (entry["estimate"], y + offset), (0, 5),
                           textcoords="offset points", ha="center", fontsize=8.5, zorder=2,
                           bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})
    right.axvline(0, color=INK, linewidth=1.2)
    right.set_yticks(range(len(seeds)), ["seed {}".format(seed) for seed in seeds])
    right.set_ylim(len(seeds) - 0.5, -0.5)
    right.tick_params(length=0)
    right.grid(axis="x", color=GRID, linewidth=0.8)
    right.set_xlabel("paired cost difference (s) with 95% CI, below 0 favors L*")
    right.set_title("Difference per training seed", pad=30)
    right.legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0), handlelength=1.6)
    header(figure, "Locked TEST on Fixed NYC: strata and training seeds",
           "Each interval holds the training seed fixed and resamples destinations.")
    figure.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.12, wspace=0.17)
    save(figure, path)


GUARDRAIL_PANELS = (  # Metric, label, unit, scale, digits.
    ("stalled_veh_s", "Stalled time", "1000 veh s", 1e-3, 1),
    ("p90", "P90 trip cost", "s", 1.0, 1),
    ("bg_delay", "Background delay", "s", 1.0, 1),
    ("teleports", "Teleports", "per run", 1.0, 2),
    ("unfinished", "Unfinished trips", "% of trips", 100.0, 3),
)


def figure_guardrails(test, path):
    guardrails = test["guardrails"]
    figure, axes = plt.subplots(len(GUARDRAIL_PANELS), 1, figsize=(11, 7.2))
    for axis, (metric, label, unit, scale, digits) in zip(axes, GUARDRAIL_PANELS):
        entry = guardrails[metric]
        axis.set_yticks([0], ["{}\n({})".format(label, unit)])
        axis.set_ylim(-1, 1)
        axis.spines["left"].set_visible(False)
        axis.tick_params(length=0)
        if "estimate" not in entry:
            axis.text(0.5, 0.5, entry["status"], transform=axis.transAxes, ha="center", va="center")
            axis.set_xticks([])
            continue
        center, lower, upper, margin = (entry[k] * scale for k in ("estimate", "lower", "upper", "margin"))
        span = max(upper, margin, 0) - min(lower, 0)
        axis.set_xlim(min(lower, 0) - 0.06 * span, max(upper, margin, 0) + 0.06 * span)
        axis.axvspan(margin, axis.get_xlim()[1], color="#f3f3f3", zorder=0)
        axis.axvline(0, color=INK, linewidth=1.2)
        axis.axvline(margin, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)))
        axis.errorbar([center], [0], xerr=error_lengths([center], [lower], [upper]), fmt="o", color=HIGHLIGHT,
                      markersize=8, elinewidth=2.2, capsize=4)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        scaled = {"estimate": center, "lower": lower, "upper": upper}
        axis.text(1.02, 0.5, "{}  (p_adj={:.4f})\n{}\nmargin {}".format(
            entry["status"], entry["p_adjusted"], interval(scaled, digits), signed(margin, digits)),
            transform=axis.transAxes, va="center", fontsize=9, linespacing=1.4)
    passed = sum(entry["status"] == "PASSED" for entry in guardrails.values())
    improved = sum(entry.get("upper", 0) < 0 for entry in guardrails.values())
    axes[-1].set_xlabel("L* − A4* with 95% CI, below 0 favors L*")
    header(figure, "Locked TEST on Fixed NYC: safety guardrails",
           "{0} of {2} passed, {1} of {2} with the whole interval below 0. Solid line: no difference. "
           "Dashed line: non-inferiority margin, shaded beyond it.".format(passed, improved, len(guardrails)))
    figure.subplots_adjust(left=0.135, right=0.755, top=0.89, bottom=0.075, hspace=0.6)
    save(figure, path)


def figure_ablation(validation, path):
    learned, references = validation["arms"], validation["references"]

    def label(name):
        description = learned[name]["description"]
        return "{}\n({})".format(name, description) if description else name

    stage_b = [(label(row[0]), learned[row[0]], "learned") for row in PHASE1]
    stage_b.append(("A4-G2", references["A4-G2"], "reference"))
    stage_c = [(name if name != "P1_L0" else "P1_L0\n(Stage B winner)", learned[name], "learned")
               for name in ("P1_L0", *(row[0] for row in PHASE2))]
    stage_c += [(name, references[name], "reference") for name in ("A4*(F1F2)", "A4*(F1F2F3)")]

    figure, axes = plt.subplots(1, 5, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.25, 0.8, 0.62, 1.25, 0.8]})
    axes[2].axis("off")  # Room for the labels of the right panel.
    for (cost_axis, teleport_axis), rows, title in (
            (axes[:2], stage_b, "Stage B: reward"), (axes[3:], stage_c, "Stage C: feature bundle")):
        best = min((row for row in rows if row[2] == "learned"), key=lambda row: row[1]["mean_cost"])
        colors = [HIGHLIGHT if row is best else LEARNED_FILL if row[2] == "learned" else REFERENCE_FILL
                  for row in rows]
        labels = [row[0] for row in rows]
        horizontal_bars(cost_axis, labels, [row[1]["mean_cost"] for row in rows], colors, "{:.1f}",
                        "mean cost (s)", title)
        horizontal_bars(teleport_axis, labels, [row[1]["teleports"] for row in rows], colors, "{:.2f}",
                        "teleports per run", "", show_labels=False)
    figure.legend(handles=[Patch(color=HIGHLIGHT, label="best learned arm of the stage"),
                           Patch(color=LEARNED_FILL, label="other learned arms"),
                           Patch(color=REFERENCE_FILL, label="non-learned references")],
                  loc="upper right", bbox_to_anchor=(0.99, 0.995), ncols=3, handlelength=1, fontsize=9)
    header(figure, "Ablation on Fixed NYC (VAL-compare)",
           "{} scenarios, weighted over strata. Lower is better in every panel.".format(validation["scenarios"]))
    figure.subplots_adjust(left=0.105, right=0.985, top=0.81, bottom=0.1, wspace=0.12)
    save(figure, path)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def rounded(value):
    """Six significant digits are enough for tables and keep the file small."""
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return float("{:.6g}".format(value)) if isinstance(value, float) else value


def build_parser():
    parser = argparse.ArgumentParser(description="Draw the figures of the Fixed NYC results.")
    parser.add_argument("--runs-dir", "--val-p1-dir", dest="runs_dir", default=str(REPO / "runs"),
                        help="Directory that holds all val_compare_p1_* and val_compare_p2_* run directories.")
    parser.add_argument("--test-results", default=None,
                        help="results.json of the locked TEST run. "
                             "Default: test_finalist_p2_F1F2/results.json in --runs-dir.")
    parser.add_argument("--output-dir", default=str(REPO / "docs" / "figures"))
    parser.add_argument("--bootstrap-draws", type=int, default=2000,
                        help="Draws for the intervals per training seed and of VAL-compare.")
    parser.add_argument("--claim-draws", type=int, default=CLAIM_DRAWS,
                        help="Draws for computing the claim again. Must be the number used for the stored claim.")
    parser.add_argument("--screening-seeds", nargs="+", type=int, default=list(SCREENING_SEEDS),
                        help="Training seeds that every VAL-compare screen must have. The claim needs others.")
    parser.add_argument("--test-lock", default=str(REPO / TEST_LOCK),
                        help="Record of the TEST opening, with its number of runs, arms and checkpoint hashes. "
                             "Default: {}.".format(TEST_LOCK))
    parser.add_argument("--allow-custom-seeds", action="store_true",
                        help="Accept scenarios other than the frozen TEST and VAL-compare ones. Only for tests "
                             "with a dummy network, never for reported results.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    test_path = args.test_results or Path(args.runs_dir) / "test_finalist_p2_F1F2" / "results.json"
    test_payload, validation_payloads = load_run(test_path), load_validation(args.runs_dir)
    validate_inputs(test_payload, validation_payloads, args.test_lock, args.screening_seeds, args.claim_draws,
                    allow_custom_seeds=args.allow_custom_seeds)
    test = summarize_test(test_payload, args.bootstrap_draws, args.screening_seeds, args.claim_draws)
    validation = summarize_validation(validation_payloads, args.bootstrap_draws)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure_test_arms(test, output / "fig1_locked_test_arms.png")
        figure_strata_and_seeds(test, output / "fig2_locked_test_strata_and_seeds.png")
        figure_guardrails(test, output / "fig3_locked_test_guardrails.png")
        figure_ablation(validation, output / "fig4_ablation_progression.png")
    tables = {"claim_bootstrap_draws": args.claim_draws, "per_seed_bootstrap_draws": args.bootstrap_draws,
              "locked_test": test, "val_compare": validation}
    (output / "summary_tables.json").write_text(json.dumps(rounded(tables), indent=1) + "\n", encoding="utf-8")
    print("Wrote 4 figures and summary_tables.json to {}".format(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
