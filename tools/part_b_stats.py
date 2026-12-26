"""Provenance check and gate report for evaluations of ``tools/part_b_eval.py`` (Plan v3, stage S1a).

    python tools/part_b_stats.py runs_part_b/t3_zeroshot_H2
    python tools/part_b_stats.py runs_part_b/new_policy --reference "L*" --reference-dir runs_part_b/champion
    python tools/part_b_stats.py --freeze-l2 H0 runs_part_b/t3_l2_H0 --freeze-l2 H2 runs_part_b/t3_l2_H2 \
        --output runs_part_b/l2_selection.json
    python tools/part_b_stats.py --track3 H0 runs_part_b/t3_zeroshot_H0 --track3 H2 runs_part_b/t3_zeroshot_H2 \
        --l2-selection runs_part_b/l2_selection.json --output runs_part_b/track3_decision.json

Every difference is "candidate minus reference", so negative is better. If the results do not
match ``plan.json`` and the provenance of every run, nothing is compared and nothing is written.
Reports are new files inside ``runs_part_b/``; no file is ever replaced.

``--freeze-l2`` ends stage L2: it names the retained regimes, their loads and the cheapest live
replanner of each in a new file. ``--track3`` gives the decision of stage S1c. Its regimes, loads
and references come only from that file, never from the benchmark or the command line. The file
is checked against the evaluations of stage L2, so they must stay where they were.

    python tools/part_b_stats.py --s4-pilot H1 runs_part_b/s4_pilot_H1 --s4-pilot H2 runs_part_b/s4_pilot_H2 \
        --s4-context P2_300 H1 runs_part_b/s4_pilot_H1_p2300 --output runs_part_b/s4_pilot_decision.json

``--s4-pilot`` gives the stop rule of the S4 pilot (stage S4-2): CONTINUE or STOP_PILOT.

    python tools/part_b_stats.py --freeze-s4-refs P2 runs_part_b/s4_refs_P2 --freeze-s4-refs H1 runs_part_b/s4_refs_H1 \
        --freeze-s4-refs H2 runs_part_b/s4_refs_H2 --freeze-s4-refs H0 runs_part_b/s4_refs_H0
    python tools/part_b_stats.py --freeze-s4-spec
    python tools/part_b_stats.py --s4-gate screen --s4-spec runs_part_b/s4_spec.json \
        --s4-dir candidate H1 runs_part_b/s4_screen_H1_mix --s4-dir control H1 runs_part_b/s4_screen_H1_p2300 ... \
        --output runs_part_b/s4_screen_decision.json

The first two write what a mixture of stage S4 is selected and judged by, before it is trained.
``--s4-gate`` gives the decision of the screen, its retry or the confirmation, see ``evaluate_s4_gate``.
If anything does not fit, the decision is INVALID, with the reasons in the report.

Three designs:

* ``learned_vs_fixed``: K training seeds against a reference without training seeds;
* ``learned_vs_learned_paired``: both sides have the same training seeds, compared seed by seed;
* ``learned_vs_learned_independent``: each side resamples its own training seeds.

All of them share the scenarios. The joint 95% interval is the envelope of the crossed
bootstrap (training seeds x destination or scenario clusters) and the t interval over training
seeds (Welch for independent seeds). See ``INFERENCE_NOTE`` for what few seeds cannot show.

In simulations with normal effects and no true difference, the joint rule says BETTER in 1% to
4% of cases (nominal 2.5%), the bootstrap alone in up to 15%. The 4% occur with 5 seeds when
seeds and scenarios add equally much noise. See test/test_part_b_track3.py.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from scipy import stats as scipy_stats  # noqa: E402

import eval_suite  # noqa: E402
from tools import part_b_eval  # noqa: E402
from core import training_mixture as tm  # noqa: E402
from core.training_mixture import P3_PILOT_REGIMES, PILOT_EPISODES, PILOT_TRAINING_SEEDS  # noqa: E402
from tools import stats_protocol as sp  # noqa: E402
from tools.part_b_eval import LEARNED, MULTI, PLAN_NAME, split_arm  # noqa: E402
from tools.stats_protocol import FAILED, NOT_ESTABLISHED, PASSED, PairedDifference  # noqa: E402

VS_FIXED = "learned_vs_fixed"
PAIRED = "learned_vs_learned_paired"
INDEPENDENT = "learned_vs_learned_independent"
DESIGNS = (VS_FIXED, PAIRED, INDEPENDENT)
MULTI_WEIGHTS = {MULTI: 1.0}
MIN_MULTI_SCENARIOS = 20
DESCRIPTIVE_PURPOSES = ("ladder_l1", "pilot", "s4_pilot", "s4_reference")  # Never a verdict.
PRIMARY, TS1, TS2 = "mean_cost", "mean_cost_ts1", "mean_cost_ts2"
GUARDRAILS = tuple(sp.GUARDRAIL_MARGINS)
ENDPOINTS = (PRIMARY, TS1, TS2, *GUARDRAILS)
MARGIN_S = sp.DELTA_S
REPORT_NAME = "gate_report.json"

INFERENCE_NOTE = (
    "With few training seeds, the t interval assumes that the effects of the seeds are roughly normal. A rare "
    "catastrophic seed breaks this: if a share p of all training runs fails, K seeds show none of them with "
    "probability (1-p)^K, and the intervals then cannot warn. The results hold for the trained policies that "
    "were evaluated; for the training algorithm they hold only under this assumption.")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
# Equal for all arms of a scenario. manifest_sha256 covers the requested trips.
SHARED_HASHES = ("manifest_sha256", "background_routes_sha256", "controlled_deadlines_sha256",
                 "depart_defaults_sha256")
# Legacy arms such as A0-leg start on one edge, so these are equal only within one kind of arm.
INITIAL_ROUTE_HASHES = ("controlled_init_routes_sha256", "route_file_order_sha256")
PLAN_FIELDS = ("purpose", "pattern", "controlled", "background", "spawn_interval", "horizon", "time_to_teleport",
               "backend", "net", "trip_ledger_sha256", "arms", "seeds", "replicates", "policy_seeds", "finalist",
               "checkpoints", "include_signal_delay", "runs")
KEY_FIELDS = ("arm", "scenario_seed", "sumo_replicate", "policy_seed", "train_seed")


@lru_cache(maxsize=4)
def _free_flow_times(net_path: str, net_sha256: str) -> part_b_eval.FreeFlowTimes:
    """The hash is part of the key, so a replaced net is read again."""
    return part_b_eval.FreeFlowTimes(net_path)


@lru_cache(maxsize=4)
def _pattern2_classifier(net_path: str, net_sha256: str):
    return sp.pattern2_classifier(net_path)


class ValidationError(ValueError):
    """The results must not be used. ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        shown = self.problems[:10] + (["... {} in total".format(len(self.problems))] if len(self.problems) > 10 else [])
        super().__init__("; ".join(shown))


@dataclass(frozen=True)
class Evaluation:
    directory: Path
    plan: Mapping[str, Any]
    rows: Tuple[Mapping[str, Any], ...]
    calibration: Optional[Mapping[str, Any]] = None  # Load and flow by arm, with the insertion delay.

    def arm(self, name: str) -> List[Mapping[str, Any]]:
        return [row for row in self.rows if row["arm"] == name]


def _key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return tuple(row.get(name) for name in KEY_FIELDS)


def planned_keys(plan: Mapping[str, Any]) -> List[Tuple[Any, ...]]:
    """The complete matrix, from the settings of the plan and not from its list of runs."""
    keys = []
    for label in plan["arms"]:
        spec = eval_suite.ARMS[split_arm(label)[0]]
        train_seeds = [c["train_seed"] for c in plan["checkpoints"]] if spec.kind == "learned" else [0]
        keys += [(label, seed, replicate, policy_seed, train_seed)
                 for seed in plan["seeds"] for replicate in range(plan["replicates"][str(seed)])
                 for policy_seed in range(plan["policy_seeds"] if spec.uses_policy_seed else 1)
                 for train_seed in train_seeds]
    return keys


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cluster_problems(rows: Iterable[Mapping[str, Any]], pattern: int, classify=None) -> List[str]:
    """Rows whose stratum or destination, the cluster of the bootstrap, is not that of the scenario.

    Pattern 3: both follow from the scenario seed. Pattern 2: one pair per scenario seed, and the
    one of ``classify`` if given.
    """
    if pattern not in (2, 3):
        raise ValueError("No clusters are defined for pattern {!r}".format(pattern))
    expected: Dict[int, Tuple[str, str]] = {}
    problems = []
    for row in rows:
        seed, found = row["scenario_seed"], (row.get("stratum"), row.get("destination"))
        if seed not in expected:
            if pattern == 3:
                expected[seed] = MULTI, "scenario:{}".format(seed)
            elif classify is not None:
                info = classify(seed)
                expected[seed] = info.stratum, info.destination
            else:
                expected[seed] = found
        if found != expected[seed] or None in found:
            problems.append("{}: stratum and destination of scenario {} are {!r}, expected {!r}".format(
                row.get("run_id"), seed, found, expected[seed]))
    return problems


def _rule_problems(row: Mapping[str, Any], provenance_rules: Any, entry: Mapping[str, Any],
                   plan: Mapping[str, Any]) -> List[str]:
    """Whether all rules in effect are exactly those that the arm or bundle promises."""
    name, bundle = split_arm(entry["arm"])
    arm = eval_suite.get_arm(name)
    if arm.kind == "learned":  # One bundle for the whole evaluation, that of the checkpoints.
        bundle = plan["finalist"]
    expected = asdict(eval_suite.arm_rules(arm, bundle or entry["finalist"]))
    problems = []
    for source, found in (("row", row.get("rules")), ("provenance", provenance_rules)):
        found = found if isinstance(found, Mapping) else {}
        # Compared as JSON, where True is not 1.
        wrong = [field for field in sorted({*expected, *found}) if field not in found or field not in expected
                 or json.dumps(found[field]) != json.dumps(expected[field])]
        if wrong:
            problems.append("{}: the rules of {} in the {} are wrong: {}".format(
                entry["run_id"], entry["arm"], source, ", ".join("{}={!r}, expected {!r}".format(
                    field, found.get(field, "missing"), expected.get(field, "no such rule")) for field in wrong)))
    return problems


def _run_problems(row: Mapping[str, Any], entry: Mapping[str, Any], plan: Mapping[str, Any],
                  directory: Path) -> List[str]:
    """Compare one merged row with the plan, its provenance and its own result file."""
    from core.provenance import derive_stream_seed
    problems = []

    def expect(what, found, expected):
        if found != expected:
            problems.append("{}: {} is {!r}, expected {!r}".format(entry["run_id"], what, found, expected))

    expect("run directory", row.get("run_dir"), entry["run_dir"])
    run_dir = directory / entry["run_dir"]
    if os.path.commonpath([os.path.realpath(directory), os.path.realpath(run_dir)]) != os.path.realpath(directory):
        return problems + ["{}: run directory outside the evaluation".format(entry["run_id"])]
    try:
        provenance, original = _read_json(run_dir / "provenance.json"), _read_json(run_dir / "result.json")
        extra, files = provenance["extra"], provenance["file_hashes"]
        run, seeds = extra["run"], provenance["seeds"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        return problems + ["{}: unreadable provenance or result: {!r}".format(entry["run_id"], error)]

    name = split_arm(entry["arm"])[0]
    spec = eval_suite.ARMS[name]
    expect("net SHA-256", files.get("net"), plan["net"]["sha256"])
    expect("net SHA-256 of the row", row.get("net_sha256"), plan["net"]["sha256"])
    expect("trip ledger SHA-256", provenance.get("trip_ledger_sha256"), plan["trip_ledger_sha256"])
    expect("trip ledger SHA-256 of the row", row.get("trip_ledger_sha256"), provenance.get("trip_ledger_sha256"))
    interface = (provenance.get("config_hashes") or {}).get("interface")
    if not interface:
        problems.append("{}: no interface hash in the provenance".format(entry["run_id"]))
    expect("interface hash of the row", row.get("interface_hash"), interface)
    expect("rules of the row", row.get("rules"), extra.get("rules"))
    problems += _rule_problems(row, extra.get("rules"), entry, plan)
    settings = dict(
        {k: plan[k] for k in ("pattern", "controlled", "background", "spawn_interval", "horizon", "time_to_teleport",
                              "backend", "include_signal_delay")},
        arm=name, finalist=entry["finalist"], net=plan["net"]["path"],
        **{k: entry[k] for k in KEY_FIELDS if k != "arm"})
    checkpoint = {}
    if spec.kind == "learned":
        expect("bundle of the plan", entry["finalist"], plan["finalist"])
        checkpoint = next(c for c in plan["checkpoints"] if c["train_seed"] == entry["train_seed"])
        expect("stored training seed", checkpoint["stored_train_seed"] in (None, entry["train_seed"]), True)
        expect("interface hash", interface, checkpoint["interface_hash"])
        expect("checkpoint SHA-256", files.get("checkpoint"), checkpoint["sha256"])
    settings["checkpoint"] = checkpoint.get("path")
    for source, values in (("provenance", run), ("result", row.get("run") or {})):
        for field, value in settings.items():
            expect("{} in the {}".format(field, source), values.get(field), value)
    expect("scenario seed of the simulation", seeds.get("scenario"), entry["scenario_seed"])
    expect("SUMO seed", seeds.get("sumo"),
           derive_stream_seed(entry["scenario_seed"], "sumo:{}".format(entry["sumo_replicate"])))
    for field in SHARED_HASHES + INITIAL_ROUTE_HASHES:
        if not extra.get(field):
            problems.append("{}: no {} in the provenance".format(entry["run_id"], field))
        expect(field, row.get(field), extra.get(field))
    for field in ("trajectory_hash", "event_hash"):
        expect(field, row.get(field), provenance.get(field))
    expect("trips", row.get("trips"), plan["controlled"])
    for field in ENDPOINTS:
        if not _finite(row.get(field)):
            problems.append("{}: {} is not finite: {!r}".format(entry["run_id"], field, row.get(field)))
        else:
            expect(field, row[field], original.get(field))
    return problems


def _demand_problems(rows: Iterable[Mapping[str, Any]]) -> List[str]:
    """Scenarios whose arms, replicates or directories did not get the same demand."""
    found = defaultdict(set)
    for row in rows:
        matched = eval_suite.ARMS[split_arm(row["arm"])[0]].matched
        for field in SHARED_HASHES:
            found[row["scenario_seed"], field, ""].add(row.get(field))
        for field in INITIAL_ROUTE_HASHES:
            kind = " among the {} arms".format("matched" if matched else "legacy")
            found[row["scenario_seed"], field, kind].add(row.get(field))
    return ["scenario {}: {} differs{}".format(seed, field, kind)
            for (seed, field, kind), values in found.items() if len(values) > 1]


def _differences(name: str, found: Any, expected: Any) -> List[str]:
    """Where two summaries differ by more than rounding."""
    if isinstance(expected, Mapping):
        if not isinstance(found, Mapping) or set(found) != set(expected):
            return ["{}: has not exactly the entries {}".format(name, sorted(expected))]
        return [p for key in expected for p in _differences("{} {}".format(name, key), found[key], expected[key])]
    if _finite(found) and _finite(expected):
        same = math.isclose(found, expected, rel_tol=1e-9, abs_tol=1e-9)
    else:
        same = found == expected
    return [] if same else ["{} is {!r}, but {!r} by the trip ledgers".format(name, found, expected)]


def verified_calibration(rows: Sequence[Mapping[str, Any]], directory: Path, free_flow,
                         stored: Any) -> Dict[str, Any]:
    """Load and flow by arm, computed again from the trip ledgers of the runs.

    The ledgers must agree with the result rows, and the ``stored`` summary with both. Raises
    ``ValidationError``. The stored summary is only checked, never used.
    """
    problems, by_arm = [], defaultdict(list)
    for row in rows:
        try:
            ledger = _read_json(directory / row["run_dir"] / "trip_ledger.json")
            found = part_b_eval.run_calibration(ledger, free_flow)
            summary, counts = ledger["summary"], found["counts"]["controlled"]
            facts = {"manifest_sha256": summary["manifest_sha256"], "trips": counts["requested"],
                     "mean_cost": found["mean_cost"],
                     "clean_arrivals": len(found["clean_arrival_times"]) / counts["requested"],
                     "unfinished": 1.0 - counts["finished"] / counts["requested"]}
            horizon = row["run"]["horizon"]
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            problems.append("{}: unusable trip ledger: {!r}".format(row["run_id"], error))
            continue
        problems += _differences("{}:".format(row["run_id"]), {name: row.get(name) for name in facts}, facts)
        problems += _differences("{}: horizon".format(row["run_id"]), horizon, summary["horizon"])
        by_arm[row["arm"]].append(found)
    if not problems:
        calibration = {arm: part_b_eval.summarize_calibration(found) for arm, found in by_arm.items()}
        problems = _differences("calibration", stored, calibration)
    if problems:
        raise ValidationError(problems)
    return calibration


def load_evaluation(directory, allow_other_net: bool = False) -> Evaluation:
    """Read and check one output directory of ``part_b_eval``. Raises ``ValidationError``.

    ``allow_other_net`` is for unit tests. Otherwise the net must be Fixed NYC.
    """
    from core.provenance import sha256_file
    directory = Path(directory)
    try:
        plan = _read_json(directory / PLAN_NAME)
        results = _read_json(directory / "results.json")
        rows = results["results"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValidationError(["{}: plan or results cannot be read: {!r}".format(directory, error)])
    missing = [name for name in PLAN_FIELDS if name not in plan]
    if missing:
        raise ValidationError(["{} has no {}".format(PLAN_NAME, ", ".join(missing))])
    problems = []
    try:
        sp.refuse_closed_test_seeds(plan["seeds"], str(directory))
    except sp.SeedProtocolError as error:
        problems.append(str(error))
    try:
        net = str(REPO / plan["net"]["path"]), plan["net"]["sha256"]
        part_b_eval.require_fixed_net(net[1], allow_other_net)
        if sha256_file(net[0]) != net[1]:
            problems.append("{} is not the net of the evaluation any more".format(net[0]))
    except (OSError, KeyError, TypeError, part_b_eval.PreflightError) as error:
        raise ValidationError(problems + ["net: {}".format(error)])
    if not isinstance(results.get("report"), dict):
        raise ValidationError(["results.json has no report"])
    if results["report"].get("incomplete"):
        problems.append("results.json is marked as incomplete")
    if len({c["sha256"] for c in plan["checkpoints"]}) != len(plan["checkpoints"]):
        problems.append("one checkpoint is used for several training seeds")

    try:
        keys = planned_keys(plan)
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError(problems + ["{} is inconsistent: {!r}".format(PLAN_NAME, error)])
    entries = {_key(entry): entry for entry in plan["runs"]}
    if Counter(map(_key, plan["runs"])) != Counter(keys):
        problems.append("the runs listed in {} are not its full matrix of arms and seeds".format(PLAN_NAME))
    counts = Counter(map(_key, rows))
    problems += ["missing run: {}".format(key) for key in keys if not counts[key]]
    problems += ["duplicate run: {} ({} times)".format(key, n) for key, n in counts.items() if n > 1]
    problems += ["unplanned run: {}".format(key) for key in counts if key not in set(keys)]
    usable = []
    for row in rows:
        if row.get("problems") or row.get("error") or "problems" not in row:
            problems.append("{}: failed run: {}".format(row.get("run_id"), row.get("problems")))
        elif _key(row) in entries:
            problems += _run_problems(row, entries[_key(row)], plan, directory)
            usable.append(row)
    problems += _demand_problems(usable)
    if problems:  # The rest needs a complete evaluation and the right net.
        raise ValidationError(problems)
    try:
        problems = cluster_problems(rows, plan["pattern"], _pattern2_classifier(*net) if plan["pattern"] == 2 else None)
    except ValueError as error:
        problems = [str(error)]
    if problems:
        raise ValidationError(problems)
    calibration = verified_calibration(rows, directory, _free_flow_times(*net), results["report"].get("calibration"))
    return Evaluation(directory, plan, tuple(rows), calibration)


def check_comparable(first: Evaluation, second: Evaluation) -> None:
    """Whether arms from two directories may be compared: same load, map, scenarios and demand."""
    problems = ["{} differs between the two evaluations".format(name) for name in (
        "pattern", "controlled", "background", "spawn_interval", "horizon", "time_to_teleport", "backend",
        "trip_ledger_sha256", "replicates") if first.plan[name] != second.plan[name]]
    if first.plan["net"]["sha256"] != second.plan["net"]["sha256"]:
        problems.append("the evaluations use different nets")
    problems += _demand_problems([*first.rows, *second.rows])
    if problems:
        raise ValidationError(problems)


# --------------------------------------------------------------------------
# Joint intervals
# --------------------------------------------------------------------------
class Interval(NamedTuple):
    lower: float
    upper: float
    p_value: float  # Two-sided, for a difference of zero.
    df: float


def _t_interval(mean: float, error: float, df: float, confidence: float) -> Interval:
    if error == 0.0:  # All seeds agree exactly.
        return Interval(mean, mean, 1.0 if mean == 0.0 else 0.0, df)
    half = float(scipy_stats.t.ppf(0.5 + confidence / 2.0, df)) * error
    return Interval(mean - half, mean + half, float(2.0 * scipy_stats.t.sf(abs(mean) / error, df)), df)


def seed_interval(seed_means: Sequence[float], confidence: float = 0.95) -> Interval:
    values = np.asarray(seed_means, float)
    if len(values) < 2:
        raise ValueError("A t interval needs at least two training seeds")
    return _t_interval(float(values.mean()), float(values.std(ddof=1)) / math.sqrt(len(values)), len(values) - 1,
                       confidence)


def welch_interval(first: Sequence[float], second: Sequence[float], confidence: float = 0.95) -> Interval:
    """Difference of the means of two independent groups of training seeds, with unequal variances."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    if min(len(a), len(b)) < 2:
        raise ValueError("A Welch interval needs at least two training seeds on each side")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    parts = va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)
    df = float((va + vb) ** 2 / parts) if parts > 0 else float(len(a) + len(b) - 2)
    return _t_interval(float(a.mean() - b.mean()), math.sqrt(va + vb), df, confidence)


@dataclass(frozen=True)
class JointEstimate:
    """Bootstrap and seed interval of one endpoint, and their envelope."""
    estimate: float
    bootstrap: Interval
    seed: Optional[Interval]  # None with a single training seed: nothing can be concluded then.
    draws: np.ndarray
    strata: Mapping[str, float]
    scenarios: int
    clusters: Mapping[str, int]
    seed_means: Mapping[str, Mapping[Any, float]]

    @property
    def lower(self) -> float:
        return min(self.bootstrap.lower, self.seed.lower) if self.seed else -math.inf

    @property
    def upper(self) -> float:
        return max(self.bootstrap.upper, self.seed.upper) if self.seed else math.inf

    @property
    def p_value(self) -> float:
        return max(self.bootstrap.p_value, self.seed.p_value) if self.seed else 1.0

    def to_dict(self) -> Dict[str, Any]:
        joint = [self.lower, self.upper] if self.seed else None
        return {
            "estimate": self.estimate, "joint": joint, "p_value": self.p_value,
            "bootstrap": [self.bootstrap.lower, self.bootstrap.upper],
            "seed_t": [self.seed.lower, self.seed.upper] if self.seed else None,
            "seed_df": self.seed.df if self.seed else None,
            "strata": dict(self.strata), "scenarios": self.scenarios, "clusters": dict(self.clusters),
            "seed_means": {side: {str(k): v for k, v in means.items()} for side, means in self.seed_means.items()}}


def independent_estimate(candidate: Sequence[PairedDifference], reference: Sequence[PairedDifference],
                         weights: Mapping[str, float], draws: int = 10000, confidence: float = 0.95,
                         seed: int = 0) -> JointEstimate:
    """Difference of two arms whose training seeds have nothing to do with each other.

    The records hold the value of one arm, not a difference. Each draw resamples the training
    seeds of both arms separately, but the same scenario clusters for both.
    """
    sides = [[r for r in records if r.stratum != sp.STRATUM_X] for records in (candidate, reference)]
    if any(not math.isfinite(r.difference) for side in sides for r in side):
        raise ValueError("Values must be finite")
    if any({r.stratum for r in side} != set(weights) for side in sides):
        raise ValueError("Both arms need data for exactly the strata {}".format(sorted(weights)))
    train_seeds = [sorted({r.train_seed for r in side}, key=str) for side in sides]
    rng = np.random.default_rng(seed)
    seed_counts = [rng.multinomial(len(ks), np.full(len(ks), 1.0 / len(ks)), size=draws) for ks in train_seeds]
    total = sum(weights.values())
    sampled = np.zeros(draws)
    per_seed = [np.zeros(len(ks)) for ks in train_seeds]
    strata, clusters, scenarios = {}, {}, 0
    for stratum, weight in weights.items():
        tables = [sp._stratum_table([r for r in side if r.stratum == stratum], ks)
                  for side, ks in zip(sides, train_seeds)]
        found = [{(r.scenario, r.destination) for r in side if r.stratum == stratum} for side in sides]
        if found[0] != found[1]:
            raise ValueError("The arms have different scenarios in stratum {}".format(stratum))
        _, cluster, names = tables[0]
        size = np.bincount(cluster, minlength=len(names))
        cluster_counts = rng.multinomial(len(names), np.full(len(names), 1.0 / len(names)), size=draws)
        means = []
        for side, (table, _, _) in enumerate(tables):
            sums = np.zeros((len(names), len(table)))
            np.add.at(sums, cluster, table.T)
            resampled = ((seed_counts[side] @ sums.T) * cluster_counts).sum(axis=1)
            sampled += (1 - 2 * side) * weight / total * resampled / (len(table) * (cluster_counts @ size))
            per_seed[side] += weight / total * table.mean(axis=1)
            means.append(float(table.mean()))
        strata[stratum], clusters[stratum] = means[0] - means[1], len(names)
        scenarios += len(cluster)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(sampled, [tail, 1.0 - tail])
    p_value = min(1.0, 2.0 * (1 + min((sampled >= 0).sum(), (sampled <= 0).sum())) / (draws + 1))
    enough = min(map(len, train_seeds)) > 1
    return JointEstimate(
        float(per_seed[0].mean() - per_seed[1].mean()), Interval(float(lower), float(upper), float(p_value), math.nan),
        welch_interval(*per_seed, confidence) if enough else None, sampled, strata, scenarios, clusters,
        {side: dict(zip(ks, map(float, means)))
         for side, ks, means in zip(("candidate", "reference"), train_seeds, per_seed)})


def difference_estimate(records: Sequence[PairedDifference], weights: Mapping[str, float], draws: int = 10000,
                        confidence: float = 0.95, seed: int = 0) -> JointEstimate:
    """Joint interval of paired differences: the designs with one set of training seeds."""
    found = sp.stratified_estimate(records, weights, draws=draws, confidence=confidence, seed=seed)
    means = found.train_seed_means
    return JointEstimate(
        found.estimate, Interval(found.lower, found.upper, found.p_value, math.nan),
        seed_interval(list(means.values()), confidence) if len(means) > 1 else None, found.draws,
        found.stratum_means, sum(found.stratum_scenarios.values()), found.stratum_destinations,
        {"difference": dict(means)})


def _is_learned(rows: Sequence[Mapping[str, Any]]) -> bool:
    return any((row.get("run") or {}).get("checkpoint") for row in rows)


def _values(rows: Sequence[Mapping[str, Any]], metric: str, pattern: int,
            factor: float = 1.0) -> List[PairedDifference]:
    """One record per training seed and scenario. SUMO and policy seeds are repeats and are averaged.

    Wrong clusters would hide the scenario noise, so they are refused here too.
    """
    problems = cluster_problems(rows, pattern)
    if problems:
        raise ValidationError(problems)
    values, info = defaultdict(list), {}
    learned = _is_learned(rows)
    for row in rows:
        if not _finite(row.get(metric)):
            raise ValueError("{} of {} is not finite".format(metric, row.get("run_id")))
        key = row["train_seed"] if learned else None, row["scenario_seed"]
        values[key].append(factor * row[metric])
        info[row["scenario_seed"]] = row["stratum"], row["destination"]
    return [PairedDifference(float(np.mean(found)), *info[scenario], scenario, train_seed)
            for (train_seed, scenario), found in values.items()]


def pair_records(design: str, candidate: Sequence[PairedDifference],
                 reference: Sequence[PairedDifference]) -> List[PairedDifference]:
    """Differences by scenario, and also by training seed for the paired design."""
    values = {(r.train_seed, r.scenario): r.difference for r in reference}
    seeds = [{r.train_seed for r in side} for side in (candidate, reference)]
    scenarios = [{(r.scenario, r.stratum, r.destination) for r in side} for side in (candidate, reference)]
    if scenarios[0] != scenarios[1]:
        raise ValueError("The arms do not have the same scenarios")
    if design == PAIRED and seeds[0] != seeds[1]:
        raise ValueError("The paired design needs the same training seeds on both sides, got {} and {}".format(
            *(sorted(s, key=str) for s in seeds)))
    if design == VS_FIXED and len(seeds[1]) != 1:
        raise ValueError("A fixed reference cannot have several training seeds")
    fixed = next(iter(seeds[1]))
    return [r._replace(difference=r.difference - values[r.train_seed if design == PAIRED else fixed, r.scenario])
            for r in candidate]


def estimate_metric(design: str, candidate: Sequence[PairedDifference], reference: Sequence[PairedDifference],
                    weights: Mapping[str, float], draws: int = 10000, seed: int = 0,
                    confidence: float = 0.95) -> JointEstimate:
    if design not in DESIGNS:
        raise ValueError("Unknown design {!r}".format(design))
    if design == INDEPENDENT:
        return independent_estimate(candidate, reference, weights, draws, confidence, seed)
    return difference_estimate(pair_records(design, candidate, reference), weights, draws, confidence, seed)


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------
def guardrail_rules(controlled: int) -> Dict[str, Tuple[float, float]]:
    """metric -> (factor on the reference, limit of candidate - factor x reference).

    A relative margin becomes a factor, so that the noise of the reference counts too. More
    controlled vehicles have proportionally more teleports.
    """
    rules = {}
    for name, rule in sp.GUARDRAIL_MARGINS.items():
        rules[name] = (1.0 + rule.margin, 0.0) if rule.relative else (1.0, rule.margin)
    rules["teleports"] = 1.0, max(1.0, controlled / 450.0) * sp.GUARDRAIL_MARGINS["teleports"].margin
    return rules


def judge_guardrails(estimates: Mapping[str, JointEstimate], limits: Mapping[str, float],
                     alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """PASSED needs the Holm-corrected bootstrap test and the upper end of the seed interval.

    FAILED means that the whole joint interval is above the margin. All guardrails must be given.
    """
    if set(estimates) != set(GUARDRAILS) or set(limits) != set(GUARDRAILS):
        raise ValueError("Need exactly the guardrails {}".format(GUARDRAILS))
    p_values = {name: float((1 + (e.draws >= limits[name]).sum()) / (len(e.draws) + 1))
                for name, e in estimates.items()}
    corrected = sp.holm_bonferroni(p_values, alpha)
    verdicts = {}
    for name, estimate in estimates.items():
        limit = limits[name]
        bootstrap = corrected[name]["reject"] and estimate.estimate < limit
        seeds = estimate.seed is not None and estimate.seed.upper <= limit
        status = PASSED if bootstrap and seeds else FAILED if estimate.lower > limit else NOT_ESTABLISHED
        verdicts[name] = dict(
            estimate.to_dict(), status=status, margin=limit, p_adjusted=corrected[name]["p_adjusted"],
            bootstrap_passed=bool(bootstrap), seed_t_passed=bool(seeds))
    return verdicts


def compare(candidate: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]], design: str,
            pattern: int, controlled: int, descriptive: bool = False, draws: int = 10000,
            seed: int = 0) -> Dict[str, Any]:
    """Primary cost, TS1, TS2 and all guardrails of one candidate against one reference.

    Without enough training seeds or scenarios, or if ``descriptive``, the estimates are given
    but no verdict: ``category`` is None, no guardrail has a status, and ``not_inferential``
    says why.
    """
    learned = _is_learned(candidate), _is_learned(reference)
    if learned != (True, design != VS_FIXED):
        raise ValueError("{} does not fit these arms".format(design))
    if design != VS_FIXED and design != choose_design(candidate, reference):
        raise ValueError("{} does not fit the training seeds: paired needs the same ones on both sides, "
                         "independent needs different ones".format(design))
    weights = MULTI_WEIGHTS if pattern == 3 else sp.NYC_WEIGHTS

    def estimate(metric, factor=1.0):
        return estimate_metric(design, _values(candidate, metric, pattern),
                               _values(reference, metric, pattern, factor), weights,
                               draws, seed)

    rules = guardrail_rules(controlled)
    primary, first, second = (estimate(metric) for metric in (PRIMARY, TS1, TS2))
    guardrails = judge_guardrails({name: estimate(name, rules[name][0]) for name in GUARDRAILS},
                                  {name: limit for name, (_, limit) in rules.items()})
    for name, entry in guardrails.items():
        entry["reference_factor"] = rules[name][0]

    reasons = ["descriptive calibration"] if descriptive else []
    if primary.seed is None:
        reasons.append("needs at least two training seeds")
    if pattern == 3 and primary.scenarios < MIN_MULTI_SCENARIOS:
        reasons.append("needs at least {} scenarios, has {}".format(MIN_MULTI_SCENARIOS, primary.scenarios))
    if pattern == 2 and min(primary.clusters.values()) < 2:
        reasons.append("needs at least two destinations in every stratum")
    result: Dict[str, Any] = {
        "design": design, "not_inferential": reasons, "primary": primary.to_dict(), "ts1": first.to_dict(),
        "ts2": second.to_dict(), "guardrails": guardrails, "category": None, "better": False, "gate_passed": False}
    if reasons:
        for entry in guardrails.values():
            entry["status"] = None
        return result
    statuses = [entry["status"] for entry in guardrails.values()]
    better = primary.upper < 0
    result.update(
        category=sp.classify_outcome(primary.lower, primary.upper), better=better,
        ts_sign_survives=all(np.sign(e.estimate) == np.sign(primary.estimate) for e in (first, second)),
        all_guardrails_passed=all(s == PASSED for s in statuses), any_guardrail_failed=FAILED in statuses)
    result["ts_sign_survives"] = bool(result["ts_sign_survives"])
    result["gate_passed"] = bool(better and first.estimate < 0 and second.estimate < 0
                                 and result["all_guardrails_passed"])
    return result


# --------------------------------------------------------------------------
# Track 3
# --------------------------------------------------------------------------
def regime_summary(comparison: Mapping[str, Any]) -> Dict[str, Any]:
    """What ``classify_track3_decision`` needs of the comparison with the best live replanner."""
    if comparison["not_inferential"]:
        raise ValueError("No decision from this comparison: {}".format("; ".join(comparison["not_inferential"])))
    lower, upper = comparison["primary"]["joint"]
    return {"lower": lower, "upper": upper,
            "guardrails": {name: entry["status"] for name, entry in comparison["guardrails"].items()}}


def classify_track3_decision(regimes_summary: Mapping[str, Mapping[str, Any]]) -> str:
    """Decision of Plan v3, stage S1c, from ``{regime: regime_summary(...)}``.

    B (deficit): in some regime the interval is above zero and reaches ``MARGIN_S``, or a
    guardrail FAILED. A (generalizes): otherwise, if every upper end is below ``MARGIN_S`` and
    every guardrail PASSED. C (unresolved): anything else.
    """
    if not regimes_summary:
        raise ValueError("No regimes")
    for name, regime in regimes_summary.items():
        lower, upper = regime["lower"], regime["upper"]
        if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
            raise ValueError("{}: invalid interval [{}, {}]".format(name, lower, upper))
        if set(regime["guardrails"]) != set(GUARDRAILS):
            raise ValueError("{}: need exactly the guardrails {}".format(name, GUARDRAILS))
        if not set(regime["guardrails"].values()) <= {PASSED, FAILED, NOT_ESTABLISHED}:
            raise ValueError("{}: unknown guardrail status".format(name))
    regimes = list(regimes_summary.values())
    if any((r["lower"] > 0 and r["upper"] >= MARGIN_S) or FAILED in r["guardrails"].values() for r in regimes):
        return "B"
    if all(r["upper"] < MARGIN_S and set(r["guardrails"].values()) == {PASSED} for r in regimes):
        return "A"
    return "C"


def variance_components(deltas) -> Dict[str, float]:
    """ANOVA estimates for a table [training seed, scenario] of paired differences.

    delta = mean + seed effect + scenario effect + rest. Negative estimates become zero.
    """
    table = np.asarray(deltas, float)
    if table.ndim != 2 or min(table.shape) < 2 or not np.isfinite(table).all():
        raise ValueError("Need a finite table with at least two training seeds and two scenarios")
    seeds, scenarios = table.shape
    by_seed, by_scenario = table.mean(axis=1), table.mean(axis=0)
    rest = table - by_seed[:, None] - by_scenario[None, :] + table.mean()
    residual = float((rest ** 2).sum() / ((seeds - 1) * (scenarios - 1)))
    return {"s2_scen": max(float(by_scenario.var(ddof=1)) - residual / seeds, 0.0),
            "s2_seed": max(float(by_seed.var(ddof=1)) - residual / scenarios, 0.0), "s2_residual": residual}


def select_benchmark_n(pilot_results, candidates: Sequence[int] = (40, 60, 100),
                       target_halfwidth: float = 15.0) -> Dict[str, Any]:
    """Number of scenarios for the zero-shot benchmark, chosen once and never extended.

    ``pilot_results`` is the table [training seed, scenario] of paired differences. The result
    is the smallest candidate whose projected joint half-width is at most ``target_halfwidth``,
    or the largest candidate if none is (``target_met`` is False then). For N scenarios and K
    training seeds, the half-width is the larger one of

    * bootstrap: 1.96 sqrt(s2_scen / N + s2_seed / K + s2_residual / (K N));
    * seed t interval: t(K-1) sqrt((s2_seed + s2_residual / N) / K).
    """
    parts = variance_components(pilot_results)
    k = np.asarray(pilot_results).shape[0]
    options = sorted(set(map(int, candidates)))
    if not options or options[0] < 1 or not target_halfwidth > 0:
        raise ValueError("Need positive candidates and a positive target")
    projected = {}
    for n in options:
        by_seed = (parts["s2_seed"] + parts["s2_residual"] / n) / k
        projected[n] = max(float(scipy_stats.norm.ppf(0.975)) * math.sqrt(parts["s2_scen"] / n + by_seed),
                           float(scipy_stats.t.ppf(0.975, k - 1)) * math.sqrt(by_seed))
    reached = [n for n in options if projected[n] <= target_halfwidth]
    return dict(parts, n=reached[0] if reached else options[-1], target_met=bool(reached),
                target_halfwidth=target_halfwidth, projected_halfwidth=projected, training_seeds=k)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def arm_cost(evaluation: Evaluation, label: str) -> float:
    return arm_mean(evaluation, label, PRIMARY)


def arm_mean(evaluation: Evaluation, label: str, metric: str) -> float:
    weights = MULTI_WEIGHTS if evaluation.plan["pattern"] == 3 else sp.NYC_WEIGHTS
    records = _values(evaluation.arm(label), metric, evaluation.plan["pattern"])
    return sp.stratified_mean([(r.stratum, r.difference) for r in records if r.stratum in weights],
                              weights, renormalize_missing=True)


def live_replanner_costs(evaluation: Evaluation) -> Dict[str, float]:
    """Mean cost of every arm that replans by live ETA, cheapest first."""
    costs = {label: arm_cost(evaluation, label) for label in evaluation.plan["arms"]
             if eval_suite.ARMS[split_arm(label)[0]].needs_live_eta}
    return dict(sorted(costs.items(), key=lambda item: (item[1], item[0])))


def choose_design(candidate: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]]) -> str:
    """Two learned arms are paired if they have the same training seeds, independent if they share none."""
    if not _is_learned(reference):
        return VS_FIXED
    first, second = ({row["train_seed"] for row in rows} for rows in (candidate, reference))
    if first == second:
        return PAIRED
    if first & second:
        raise ValueError("The training seeds overlap only in part: {} and {}. They must be the same or have none in "
                         "common.".format(sorted(first), sorted(second)))
    return INDEPENDENT


def gate_report(evaluation: Evaluation, candidate: str = LEARNED, references: Optional[Sequence[str]] = None,
                reference_evaluation: Optional[Evaluation] = None, design: Optional[str] = None,
                draws: int = 10000, allow_other_net: bool = False) -> Dict[str, Any]:
    """All comparisons of one validated evaluation. By default, L* against every other arm."""
    plan, source = evaluation.plan, reference_evaluation or evaluation
    if reference_evaluation is not None:
        check_comparable(evaluation, reference_evaluation)
    part_b_eval.require_fixed_net(plan["net"]["sha256"], allow_other_net)
    replanners = live_replanner_costs(evaluation)
    report: Dict[str, Any] = {
        "directory": str(evaluation.directory), "valid": True, "purpose": plan["purpose"], "regime": plan.get("regime"),
        "pattern": plan["pattern"], "controlled": plan["controlled"], "net_sha256": plan["net"]["sha256"],
        "runs": len(evaluation.rows), "live_replanner_costs": replanners,
        "best_live_replanner": next(iter(replanners), None), "calibration": evaluation.calibration,
        "inference_note": INFERENCE_NOTE, "comparisons": []}
    rows = evaluation.arm(candidate)
    if not rows:
        if references or candidate != LEARNED:
            raise ValueError("No runs of {}".format(candidate))
        return report  # A ladder without a learned arm.
    if references is None:
        references = [arm for arm in source.plan["arms"] if source is not evaluation or arm != candidate]
    descriptive = plan["purpose"] in DESCRIPTIVE_PURPOSES
    for reference in references:
        others = source.arm(reference)
        if not others:
            raise ValueError("No runs of {} in {}".format(reference, source.directory))
        if source is evaluation and reference == candidate:
            raise ValueError("{} cannot be compared with itself. Use --reference-dir.".format(candidate))
        entry = compare(rows, others, design or choose_design(rows, others), plan["pattern"], plan["controlled"],
                        descriptive, draws)
        report["comparisons"].append(dict(entry, candidate=candidate, reference=reference,
                                          reference_directory=str(source.directory)))
    if plan["purpose"] == "pilot" and report["best_live_replanner"] and len({r["train_seed"] for r in rows}) > 1:
        records = pair_records(
            VS_FIXED, _values(rows, PRIMARY, plan["pattern"]),
            _values(evaluation.arm(report["best_live_replanner"]), PRIMARY, plan["pattern"]))
        table = defaultdict(dict)
        for r in records:
            table[r.train_seed][r.scenario] = r.difference
        report["benchmark_size"] = select_benchmark_n(
            [[found[s] for s in sorted(found)] for _, found in sorted(table.items())])
    return report


def holm_confidence(p_values: Mapping[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Holm's test, and for each name the confidence of the interval that belongs to its step.

    The smallest of m p-values is tested at alpha/m, the next at alpha/(m-1), and so on until
    one is not rejected. That one and all after it keep the level of the step that stopped.
    """
    corrected = sp.holm_bonferroni(p_values, alpha)
    level, stopped = alpha, False
    for index, name in enumerate(sorted(p_values, key=lambda name: (p_values[name], name))):
        if not stopped:
            level = alpha / (len(p_values) - index)
            stopped = not corrected[name]["reject"]
        corrected[name]["confidence"] = 1.0 - level
    return corrected


LIVE_REPLANNERS = ("A3", "A4-G2", "A4*-F1F2", "A4*-F1F2F3")  # Among them, L2 selects b*.
NO_REPLANNING = "A0t"
BASE_REGIME = "H0"  # Always retained.
LOAD_FIELDS = ("controlled", "background", "spawn_interval", "net_sha256")


def regime_load(plan: Mapping[str, Any]) -> Dict[str, Any]:
    return dict({name: plan[name] for name in LOAD_FIELDS[:-1]}, net_sha256=plan["net"]["sha256"])


def _content_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def evaluation_sha256(evaluation: Evaluation) -> str:
    """Digest of the files that ``load_evaluation`` checked."""
    from core.provenance import sha256_file
    names = [PLAN_NAME, "results.json", *("{}/{}".format(row["run_dir"], name) for row in evaluation.rows
                                          for name in ("provenance.json", "result.json", "trip_ledger.json"))]
    return _content_sha256({name: sha256_file(evaluation.directory / name) for name in names})


def _check_regime(name: str, directory: Any, plan: Mapping[str, Any], purpose: str) -> None:
    if plan.get("regime") != name:
        raise ValueError("{} is regime {!r}, not {!r}".format(directory, plan.get("regime"), name))
    if plan["purpose"] != purpose:
        raise ValueError("{}: needs an evaluation with purpose {}, {} has {!r}".format(
            name, purpose, directory, plan["purpose"]))
    if plan["pattern"] != 3:
        raise ValueError("{}: needs pattern 3".format(name))


def _l2_entry(name: str, l2_dir: Any, allow_other_net: bool = False) -> Dict[str, Any]:
    """Everything that the selection says of one regime, from its validated evaluation."""
    evaluation = load_evaluation(l2_dir, allow_other_net)
    plan = evaluation.plan
    _check_regime(name, l2_dir, plan, "ladder_l2")
    missing = [arm for arm in (*LIVE_REPLANNERS, NO_REPLANNING) if arm not in plan["arms"]]
    if missing:
        raise ValueError("{}: the selection needs runs of {}".format(name, ", ".join(missing)))
    costs = {arm: cost for arm, cost in live_replanner_costs(evaluation).items() if arm in LIVE_REPLANNERS}
    reference = next(iter(costs))
    without = arm_cost(evaluation, NO_REPLANNING)
    return dict(
        regime_load(plan), reference=reference, live_replanner_costs=costs, a0t_cost=without,
        opportunity_delta_s=without - costs[reference], l2_dir=str(l2_dir), seeds=list(plan["seeds"]),
        validation_sha256=evaluation_sha256(evaluation))


def freeze_l2_selection(l2_regime_dirs: Mapping[str, Any], output_path,
                        allow_other_net: bool = False) -> Dict[str, Any]:
    """End stage L2: write the retained regimes and the reference b* of each to a new file.

    ``l2_regime_dirs`` are the retained regimes. Each evaluation must have all of
    ``LIVE_REPLANNERS``, of which the cheapest becomes b*, and A0t. The opportunity is the cost
    of A0t minus that of b*, so positive if replanning helps. The file names each evaluation as
    ``l2_dir``. It must stay there unchanged, because ``verify_l2_selection`` reads it again.
    """
    if BASE_REGIME not in l2_regime_dirs:
        raise ValueError("{} must be among the retained regimes, got {}".format(BASE_REGIME, sorted(l2_regime_dirs)))
    regimes = {name: _l2_entry(name, part_b_eval.require_inside_part_b(directory, "The L2 evaluation"),
                               allow_other_net) for name, directory in l2_regime_dirs.items()}
    selection: Dict[str, Any] = {
        "version": 1, "purpose": "l2_selection", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retained_regimes": sorted(regimes), "regimes": regimes}
    selection["selection_sha256"] = _content_sha256(selection)
    part_b_eval.write_text(output_path, json.dumps(selection, indent=1, allow_nan=False), what="The L2 selection")
    return selection


def load_l2_selection(path) -> Dict[str, Any]:
    """Read a file of ``freeze_l2_selection``. Refuses one that is incomplete or contradicts itself.

    Its digest finds accidents only: whoever changes the file can compute a new one. Use
    ``verify_l2_selection`` before anything depends on it.
    """
    real = part_b_eval.require_writable(path, "The L2 selection")
    try:
        selection = _read_json(real)
        content = {k: v for k, v in selection.items() if k != "selection_sha256"}
        if (selection["version"], selection["purpose"]) != (1, "l2_selection"):
            raise ValueError("not an L2 selection")
        if selection["selection_sha256"] != _content_sha256(content):
            raise ValueError("it was changed after it was frozen")
        regimes = selection["regimes"]
        if BASE_REGIME not in regimes or selection["retained_regimes"] != sorted(regimes):
            raise ValueError("the retained regimes are incomplete, {} is always one of them".format(BASE_REGIME))
        for name, entry in regimes.items():
            costs = entry["live_replanner_costs"]
            if set(costs) != set(LIVE_REPLANNERS) or not all(map(_finite, costs.values())):
                raise ValueError("{}: no costs of all live replanners".format(name))
            if entry["reference"] != min(costs, key=lambda arm: (costs[arm], arm)):
                raise ValueError("{}: the reference is not the cheapest live replanner".format(name))
            if any(entry[field] is None for field in (*LOAD_FIELDS, "l2_dir", "validation_sha256")):
                raise ValueError("{}: incomplete".format(name))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("{} is not a valid L2 selection: {!r}".format(path, error))
    return selection


def verify_l2_selection(path, allow_other_net: bool = False) -> Dict[str, Any]:
    """Read a selection and compute every regime again from its ``l2_dir``.

    The evaluations are validated in full, and every field must be exactly what they give now.
    """
    selection = load_l2_selection(path)
    problems = []
    for name, entry in selection["regimes"].items():
        try:
            l2_dir = part_b_eval.require_inside_part_b(entry["l2_dir"], "The L2 evaluation")
            expected = _l2_entry(name, l2_dir, allow_other_net)
        except ValidationError as error:
            problems += ["{}: the L2 evaluation is invalid: {}".format(name, p) for p in error.problems]
            continue
        except (ValueError, TypeError) as error:
            problems.append("{}: the L2 evaluation cannot be used: {}".format(name, error))
            continue
        # Compared as JSON, where True is not 1. Floats survive it exactly.
        problems += ["{}: {} of the L2 selection is {!r}, but its L2 evaluation gives {!r}".format(
            name, field, entry.get(field, "missing"), expected.get(field, "no such field"))
            for field in sorted({*entry, *expected}) if field not in entry or field not in expected
            or json.dumps(entry[field], sort_keys=True) != json.dumps(expected[field], sort_keys=True)]
    if problems:
        raise ValidationError(problems)
    return selection


def evaluate_track3_regimes(regime_dirs: Mapping[str, Any], l2_selection_path,
                            frozen_references: Optional[Mapping[str, str]] = None, draws: int = 10000,
                            alpha: float = 0.05, allow_other_net: bool = False) -> Dict[str, Any]:
    """Decision of stage S1c: L* against the frozen live replanner of every retained regime.

    The retained regimes, their loads and references come from ``freeze_l2_selection``. They are
    always computed again from the evaluations of stage L2, see ``verify_l2_selection``.
    ``regime_dirs`` must have exactly these regimes. ``frozen_references`` can only repeat what
    the file says. The primary intervals that ``classify_track3_decision`` gets are at the
    confidence of Holm's step over the regimes. An interval of a difference that Holm does not
    reject always contains zero. The guardrails are corrected within each regime, as in ``compare``.
    """
    selection = verify_l2_selection(l2_selection_path, allow_other_net)
    frozen = selection["regimes"]
    if set(regime_dirs) != set(frozen):
        raise ValueError("Every retained regime of the L2 selection needs its evaluation, and no other: got {}, "
                         "retained are {}".format(sorted(regime_dirs), sorted(frozen)))
    for name, reference in (frozen_references or {}).items():
        if name not in frozen or reference != frozen[name]["reference"]:
            raise ValueError("The reference {!r} for {} is not that of the L2 selection".format(reference, name))
    regimes: Dict[str, Dict[str, Any]] = {}
    samples, policies = {}, set()
    for name, directory in regime_dirs.items():
        evaluation, reference = load_evaluation(directory, allow_other_net), frozen[name]["reference"]
        plan = evaluation.plan
        _check_regime(name, directory, plan, "zeroshot")
        load = regime_load(plan)
        different = ["{} is {!r}, not {!r}".format(field, load[field], frozen[name][field])
                     for field in LOAD_FIELDS if load[field] != frozen[name][field]]
        if different:
            raise ValueError("{}: the load is not that of the L2 selection: {}".format(name, ", ".join(different)))
        if LEARNED not in plan["arms"] or reference not in plan["arms"]:
            raise ValueError("{}: needs runs of {} and of the frozen reference {!r}".format(name, LEARNED, reference))
        policies.add(tuple(sorted(c["sha256"] for c in plan["checkpoints"])))
        candidate, other = evaluation.arm(LEARNED), evaluation.arm(reference)
        entry = compare(candidate, other, VS_FIXED, 3, plan["controlled"], draws=draws)
        regime_summary(entry)  # Raises if there can be no verdict.
        samples[name] = _values(candidate, PRIMARY, 3), _values(other, PRIMARY, 3)
        regimes[name] = dict(entry, directory=str(directory), candidate=LEARNED, reference=reference,
                             live_replanner_costs=live_replanner_costs(evaluation), runs=len(evaluation.rows))
    if len(policies) != 1:
        raise ValueError("The regimes were evaluated with different checkpoints")

    summaries = {}
    corrected = holm_confidence({name: entry["primary"]["p_value"] for name, entry in regimes.items()}, alpha)
    for name, entry in regimes.items():
        found = estimate_metric(
            VS_FIXED, *samples[name], MULTI_WEIGHTS, draws, confidence=corrected[name]["confidence"])
        lower, upper = found.lower, found.upper
        if not corrected[name]["reject"]:
            lower, upper = min(lower, 0.0), max(upper, 0.0)
        entry["holm"] = dict(corrected[name], interval=[lower, upper])
        summaries[name] = dict(regime_summary(entry), lower=lower, upper=upper)
    return {"valid": True, "decision": classify_track3_decision(summaries), "alpha": alpha,
            "frozen_references": {name: entry["reference"] for name, entry in frozen.items()},
            "l2_selection": {"path": str(l2_selection_path), "sha256": selection["selection_sha256"]},
            "net_sha256": plan["net"]["sha256"], "regimes": regimes, "inference_note": INFERENCE_NOTE}


# --------------------------------------------------------------------------
# Pilot of stage S4
# --------------------------------------------------------------------------
CONTINUE = "CONTINUE"
STOP_PILOT = "STOP_PILOT"
S4_PILOT_REFERENCE = "A3"
S4_PILOT_MAX_GAP_S = {"H1": 40.0, "H2": 120.0}  # Mean cost of the pilot minus that of A3.
P2_300, H1_TRANSFER = tm.P2_300, "H1_TRANSFER"
P2_300_CHECKPOINTS = tm.P2_300_CHECKPOINTS  # The only files of this context.
S4_CONTEXTS = {P2_300: ("H1", "H2"), H1_TRANSFER: ("H2",)}  # Name -> regimes. H1_TRANSFER: the H1 pilot at H2.


def _load_pilot_evaluation(name: str, directory: Any, allow_other_net: bool = False) -> Evaluation:
    """One validated evaluation of purpose s4_pilot with exactly the load and scenarios of its regime."""
    evaluation, regime = load_evaluation(directory, allow_other_net), P3_PILOT_REGIMES[name]
    plan = evaluation.plan
    _check_regime(name, directory, plan, "s4_pilot")
    seeds = sp.resolve_seed_set("S4-PILOT-GATE-" + name)
    expected = {"controlled": regime.controlled, "background": regime.background,
                "spawn_interval": regime.spawn_interval, "seed_set": "S4-PILOT-GATE-" + name, "seeds": list(seeds),
                "replicates": {str(seed): 1 for seed in seeds}}
    wrong = [field for field, value in expected.items() if plan.get(field) != value]
    if wrong:
        raise ValueError("{}: {} of {} is not that of the pilot gate".format(name, ", ".join(wrong), directory))
    if LEARNED not in plan["arms"]:
        raise ValueError("{}: {} has no runs of {}".format(name, directory, LEARNED))
    return evaluation


def _describe_policies(plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What the checkpoint files say of their training. They must still be the evaluated ones."""
    from core.mappo import describe_checkpoint
    policies = []
    for entry in plan["checkpoints"]:
        try:
            info = describe_checkpoint(str(REPO / entry["path"]))
        except OSError as error:
            raise ValidationError(["checkpoint {} cannot be read: {!r}".format(entry["path"], error)])
        if info["sha256"] != entry["sha256"]:
            raise ValidationError(["{} is not the evaluated checkpoint any more".format(entry["path"])])
        training = info["training"] or {}
        policies.append(dict(
            {name: training.get(name) for name in ("run_name", "p3_pilot", "s4_smoke", "episodes")},
            train_seed=entry["train_seed"], sha256=entry["sha256"], path=entry["path"], updates=info["updates"]))
    return policies


def _require_pilot_policies(name: str, policies: Sequence[Mapping[str, Any]]) -> None:
    """Complete runs of this pilot: both seeds at H1. At H2 the first one, or both."""
    seeds, planned = tuple(sorted(p["train_seed"] for p in policies)), PILOT_TRAINING_SEEDS[name]
    if seeds != planned and not (name == "H2" and seeds == planned[:1]):
        raise ValueError("{}: the pilot needs training seeds {}{}, got {}".format(
            name, planned, " or only {}".format(planned[0]) if name == "H2" else "", seeds))
    for policy in policies:
        if (policy["p3_pilot"], bool(policy["s4_smoke"]), policy["episodes"], policy["updates"]) != (
                name, False, PILOT_EPISODES, PILOT_EPISODES):
            raise ValueError("{}: {} is not the final policy of a complete {} pilot: {}".format(
                name, policy["path"], name, dict(policy)))


def _require_second_h2_seed_allowed(regimes: Mapping[str, Mapping[str, Any]]) -> None:
    """The second H2 seed counts only if the plan asked for it: H1 passed and the first H2 seed alone failed."""
    if len(regimes["H2"]["policies"]) == 1:
        return
    first, second = PILOT_TRAINING_SEEDS["H2"]
    gap, limit = regimes["H2"]["gap_by_training_seed"][str(first)], S4_PILOT_MAX_GAP_S["H2"]
    if not regimes["H1"]["passed"] or not gap > limit:
        raise ValueError(
            "H2: training seed {} is not authorized. It needs a mean H1 gap of at most {:g} s, got {:.2f} s, and a gap "
            "of seed {} alone above {:g} s, got {:.2f} s. Evaluate seed {} alone".format(
                second, S4_PILOT_MAX_GAP_S["H1"], regimes["H1"]["mean_gap_s"], first, limit, gap, first))


def _pilot_gap(evaluation: Evaluation, reference: Evaluation) -> Dict[str, Any]:
    """Cost of L* minus that of A3 on the same scenarios, as a mean and by training seed."""
    learned = _values(evaluation.arm(LEARNED), PRIMARY, 3)
    other = _values(reference.arm(S4_PILOT_REFERENCE), PRIMARY, 3)
    by_seed = defaultdict(list)
    for record in pair_records(VS_FIXED, learned, other):
        by_seed[record.train_seed].append(record.difference)
    gaps = {seed: float(np.mean(found)) for seed, found in sorted(by_seed.items())}
    return {"mean_cost": float(np.mean([r.difference for r in learned])),
            "reference_cost": float(np.mean([r.difference for r in other])),
            "mean_gap_s": float(np.mean(list(gaps.values()))),
            "gap_by_training_seed": {str(k): g for k, g in gaps.items()}}


def classify_s4_pilot(gaps: Mapping[str, float]) -> str:
    """The stop rule: CONTINUE if the mean gap of every regime is at most its limit."""
    if set(gaps) != set(S4_PILOT_MAX_GAP_S) or not all(map(_finite, gaps.values())):
        raise ValueError("Need finite mean gaps for exactly {}, got {}".format(sorted(S4_PILOT_MAX_GAP_S), dict(gaps)))
    return CONTINUE if all(gaps[name] <= limit for name, limit in S4_PILOT_MAX_GAP_S.items()) else STOP_PILOT


def evaluate_s4_pilot(regime_dirs: Mapping[str, Any], contexts: Iterable[Tuple[str, str, Any]] = (),
                      allow_other_net: bool = False) -> Dict[str, Any]:
    """Decision of stage S4-2 from one evaluation per regime, each with L* and A3.

    ``contexts`` are (name, regime, directory) with a name of ``S4_CONTEXTS``. They and all other
    arms are only reported. If H1 passes and H2 fails with one training seed, the plan asks for
    a second H2 seed before stopping: ``second_h2_seed_needed`` is true and ``final`` false. Then
    evaluate both H2 policies together in a new directory. The second one is refused in any other case.
    """
    if set(regime_dirs) != set(S4_PILOT_MAX_GAP_S):
        raise ValueError("The pilot needs an evaluation of each of {}, got {}".format(
            sorted(S4_PILOT_MAX_GAP_S), sorted(regime_dirs)))
    evaluations, regimes = {}, {}
    for name, directory in regime_dirs.items():
        evaluation = evaluations[name] = _load_pilot_evaluation(name, directory, allow_other_net)
        if S4_PILOT_REFERENCE not in evaluation.plan["arms"]:
            raise ValueError("{}: {} has no runs of {}".format(name, directory, S4_PILOT_REFERENCE))
        policies = _describe_policies(evaluation.plan)
        _require_pilot_policies(name, policies)
        gap = _pilot_gap(evaluation, evaluation)
        regimes[name] = dict(
            gap, limit_s=S4_PILOT_MAX_GAP_S[name], passed=gap["mean_gap_s"] <= S4_PILOT_MAX_GAP_S[name],
            reference=S4_PILOT_REFERENCE, scenarios=len(evaluation.plan["seeds"]), policies=policies,
            arm_costs={arm: arm_cost(evaluation, arm) for arm in evaluation.plan["arms"]},
            directory=str(directory), evaluation_sha256=evaluation_sha256(evaluation))
    _require_second_h2_seed_allowed(regimes)

    context = []
    for label, name, directory in contexts:
        if name not in S4_CONTEXTS.get(label, ()):
            raise ValueError("Unknown context {} at {}. Known are {}".format(label, name, S4_CONTEXTS))
        if (label, name) in {(c["context"], c["regime"]) for c in context}:
            raise ValueError("Context {} at {} is given twice".format(label, name))
        evaluation = _load_pilot_evaluation(name, directory, allow_other_net)
        check_comparable(evaluation, evaluations[name])
        policies = _describe_policies(evaluation.plan)
        if label == H1_TRANSFER:
            same = {p["sha256"] for p in policies} == {p["sha256"] for p in regimes["H1"]["policies"]}
        else:
            same = ({p["run_name"] for p in policies} == {P2_300} and sorted(
                (p["train_seed"], p["sha256"]) for p in policies) == sorted(P2_300_CHECKPOINTS.items()))
        if not same:
            raise ValueError("{} does not have exactly the policies of {}: {}".format(
                directory, label, {p["train_seed"]: p["sha256"] for p in policies}))
        context.append(dict(
            _pilot_gap(evaluation, evaluations[name]), context=label, regime=name, policies=policies,
            directory=str(directory), evaluation_sha256=evaluation_sha256(evaluation)))

    decision = classify_s4_pilot({name: entry["mean_gap_s"] for name, entry in regimes.items()})
    second = regimes["H1"]["passed"] and not regimes["H2"]["passed"] and len(regimes["H2"]["policies"]) == 1
    return {"valid": True, "purpose": "s4_pilot", "decision": decision, "final": not second,
            "second_h2_seed_needed": second, "regimes": regimes, "context": context,
            "net_sha256": evaluations["H1"].plan["net"]["sha256"]}


def format_s4_pilot(report: Mapping[str, Any]) -> str:
    def line(entry, what):
        return "  {}: {} - {} = {:.1f} s ({}), costs {:.1f} and {:.1f}".format(
            entry["regime"], what, S4_PILOT_REFERENCE, entry["mean_gap_s"],
            ", ".join("seed {}: {:.1f}".format(*item) for item in entry["gap_by_training_seed"].items()),
            entry["mean_cost"], entry["reference_cost"])
    lines = ["S4 pilot: {}".format(report["decision"])]
    for name, entry in report["regimes"].items():
        lines.append("{}. Limit {:g} s: {}".format(
            line(dict(entry, regime=name), "pilot"), entry["limit_s"], "passed" if entry["passed"] else "failed"))
        lines += ["    {} costs {:.1f}".format(arm, cost) for arm, cost in entry["arm_costs"].items()
                  if arm not in (LEARNED, S4_PILOT_REFERENCE)]
    lines += [line(entry, "context " + entry["context"]) for entry in report["context"]]
    if report["second_h2_seed_needed"]:
        lines.append("Not final: H1 passed and H2 has one training seed. Train seed {}, evaluate both H2 policies "
                     "together and repeat this.".format(PILOT_TRAINING_SEEDS["H2"][1]))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Stage S4: frozen references and specification
# --------------------------------------------------------------------------
P2_F1F2 = "P2_F1F2"
# The same for the archived champion, trained on a GPU: only context, never a criterion.
P2_F1F2_CHECKPOINTS = {
    101: "44b66ddfead9c8bfd2ad16ec8e34031cfc1010af964ed1a1d915cc0fdb74f28e",
    102: "5185a2635f25c1295876689be25d6215dd03fb9440dd5ecadab2a0b2f750dd70",
    103: "523e7ff19f67cddccbd20677140f0edc430c195135c04d1692d077539a12baac"}
S4_P2_SCORES, S4_P2_MEAN, S4_SCORE_TOLERANCE_S = tm.S4_P2_SCORES, tm.S4_P2_MEAN, tm.S4_SCORE_TOLERANCE_S
S4_REPLANNERS = ("A4*-F1F2", "A3", "A4*-F1F2F3")
S4_BEST_REPLANNERS = {"H0": "A4*-F1F2", "H1": "A3", "H2": "A4*-F1F2F3"}  # Of stage L2. The file is read again.
S4_P3 = ("H0", "H1", "H2")
S4_SPEC_NAME = "s4_spec.json"
S4_THRESHOLDS: Dict[str, Any] = {
    "alpha": 0.05,
    "S1_max_s": {"H0": 8.0, "H1": 15.0, "H2": 30.0},
    "S2_min_closure": 0.70, "S2_min_deficit_s": 30.0,
    "S3_max_mean_s": 7.5, "S3_max_seed_s": 20.0,
    "C1_max_upper_s": 15.0, "C1_max_ts_s": 7.5, "C4_max_upper_s": 8.0, "C5_stalled_factor": 1.10,
    "matching_max_upper_s": 15.0}


class S4Stage(NamedTuple):
    purpose: str
    seed_sets: Mapping[str, str]  # By regime.
    attempt: Optional[int]  # None: the confirmation.
    mixture: Optional[str]  # None: that of the confirmation plan.
    control: str  # Run name.
    control_episodes: int


S4_STAGES = {
    "screen": S4Stage("s4_screen", {**dict.fromkeys(S4_P3, "S4-SCREEN-P3"), "P2A": "S4-SCREEN-P2A",
                                    "P2B": "S4-SCREEN-P2B"}, 1, "t3_mix_v1", P2_300, 300),
    "retry": S4Stage("s4_retry", {**dict.fromkeys(S4_P3, "S4-RETRY-P3"), "P2": "S4-RETRY-P2"}, 2, "t3_mix_v1b",
                     "P2_300_CTRL", 300),
    "confirm": S4Stage("s4_confirm", {**dict.fromkeys(S4_P3, "S4-CONFIRM-P3"), "P2": "S4-CONFIRM-P2"}, None, None,
                       "P2_F1F2_CPU", 150)}
# The evaluations at P2A that are older than S4: role -> directory and policies. Pinned in the specification.
S4_GRANDFATHERED = {"control": ("val_compare_P2_300", P2_300_CHECKPOINTS),
                    "reference": ("val_compare_ref", P2_F1F2_CHECKPOINTS)}


def _s4_regime(name: str) -> tm.Regime:
    return tm.MIXTURES["t3_mix_v1"].regime("P2" if name.startswith("P2") else name)


def _require_plan(what: str, plan: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    wrong = [name for name, value in expected.items() if plan.get(name) != value]
    if wrong:
        raise ValueError("{}: {} of the evaluation is not as planned".format(what, ", ".join(wrong)))


def _s4_load(name: str, seeds: Sequence[int], one_sumo_seed: bool) -> Dict[str, Any]:
    """What a plan must say of its load, scenarios and SUMO seeds."""
    regime = _s4_regime(name)
    replicates = {str(s): 1 for s in seeds}
    if not one_sumo_seed:
        classify = part_b_eval.fixed_net_classifier()
        replicates = {str(s): 3 if classify(s).stratum.startswith("L_") else 1 for s in seeds}
    return {"pattern": regime.pattern, "controlled": regime.controlled, "background": regime.background,
            "spawn_interval": regime.spawn_interval, "seeds": list(seeds), "replicates": replicates}


def _require_checkpoints(what: str, plan: Mapping[str, Any], pinned: Mapping[int, str]) -> None:
    found = {c["train_seed"]: c["sha256"] for c in plan["checkpoints"]}
    if found != dict(pinned):
        raise ValueError("{} does not have exactly the pinned checkpoints: {}".format(what, found))


def _frozen(payload: Mapping[str, Any], digest: str) -> Dict[str, Any]:
    """As it will be read back, with the hash of its content under the name ``digest``."""
    payload = json.loads(json.dumps(payload, allow_nan=False))
    return dict(payload, **{digest: _content_sha256(payload)})


def _write_frozen(path, payload: Mapping[str, Any], what: str) -> None:
    part_b_eval.write_text(path, json.dumps(payload, indent=1, allow_nan=False), what=what)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def freeze_s4_refs(regime_dirs: Mapping[str, Any], output_path) -> Dict[str, Any]:
    """Stage S4-3: the reference costs of checkpoint selection, from one ``s4_reference`` evaluation per regime.

    P2 has the mean cost of the three P2_300 policies, which must reproduce the scores of their
    trainings. H1, H2 and H0 have the cost of A3. Also writes ``s4_seed_sets.json`` next to the
    evaluations, unless it is already there with the same content. Both files are never replaced.
    """
    if set(regime_dirs) != set(tm.S4_REGIMES):
        raise ValueError("The references need an evaluation of each of {}, got {}".format(
            tm.S4_REGIMES, sorted(regime_dirs)))
    references: Dict[str, Dict[str, Any]] = {}
    ledgers = set()
    for name in tm.S4_REGIMES:
        directory = regime_dirs[name]
        evaluation = load_evaluation(directory)
        plan, seeds = evaluation.plan, part_b_eval.reference_seeds(name)
        what = "{} ({})".format(name, directory)
        _require_plan(what, plan, dict(_s4_load(name, seeds, True), purpose="s4_reference", regime=name))
        ledgers.add(plan["trip_ledger_sha256"])
        entry = {"seeds": list(seeds), "directory": str(directory), "evaluation_sha256": evaluation_sha256(evaluation)}
        if name == "P2":
            _require_checkpoints(what, plan, P2_300_CHECKPOINTS)
            if any(p["stored_device"] != "cpu" for p in _s4_policies(plan)):
                raise ValueError("{}: the policies were not trained on the CPU".format(what))
            by_seed = defaultdict(list)
            for record in _values(evaluation.arm(LEARNED), PRIMARY, 2):
                by_seed[record.train_seed].append((record.stratum, record.difference))
            scores = {seed: sp.stratified_mean(found) for seed, found in sorted(by_seed.items())}
            mean = float(np.mean(list(scores.values())))
            wrong = ["{}: {:.3f} s instead of {:.3f} s".format(seed, scores[seed], expected)
                     for seed, expected in S4_P2_SCORES.items() if abs(scores[seed] - expected) > S4_SCORE_TOLERANCE_S]
            if wrong or abs(mean - S4_P2_MEAN) > S4_SCORE_TOLERANCE_S:
                raise ValueError("P2_300 does not reproduce its stored scores, find out why first: {} (mean {:.3f} s)"
                                 .format("; ".join(wrong), mean))
            entry.update(cost=mean, arm=LEARNED, policies=P2_300, cost_by_training_seed=scores,
                         checkpoints=P2_300_CHECKPOINTS)
        else:
            arm = _s4_regime(name).baseline
            if arm not in plan["arms"]:
                raise ValueError("{} has no runs of {}".format(what, arm))
            entry.update(cost=arm_cost(evaluation, arm), arm=arm)
        references[name] = entry
    if len(ledgers) != 1:
        raise ValueError("The evaluations used different versions of the trip ledger")

    confirm = sp.resolve_seed_set(part_b_eval.S4_CONFIRM_P2, classify=part_b_eval.fixed_net_classifier())
    sets = _frozen({"version": 1, "purpose": "s4_seed_sets", "net_sha256": tm.FIXED_NYC_NET_SHA256,
                    "sets": {part_b_eval.S4_CONFIRM_P2: list(confirm)}}, "sets_sha256")
    sets_path = part_b_eval.PART_B_ROOT / part_b_eval.S4_SEED_SETS_NAME
    refs = _frozen({
        "version": 1, "purpose": "s4_refs", "created_at": _now(), "net_sha256": tm.FIXED_NYC_NET_SHA256,
        "trip_ledger_sha256": ledgers.pop(), "references": references,
        "aggregation": {"P2": "mean over training seeds of the cost weighted by stratum", "P3": "plain mean"},
        "nyc_weights": sp.NYC_WEIGHTS}, "refs_sha256")
    if os.path.lexists(output_path):  # Before the first of the two files.
        raise ValueError("{} exists already. No file is ever replaced".format(output_path))
    if os.path.lexists(sets_path):
        if part_b_eval.load_s4_seed_sets() != {part_b_eval.S4_CONFIRM_P2: confirm}:
            raise ValueError("{} exists with other seeds".format(sets_path))
    else:
        _write_frozen(sets_path, sets, "The S4 seed sets")
    _write_frozen(output_path, refs, "The S4 references")
    return refs


def _grandfathered_entry(role: str) -> Dict[str, Any]:
    """An evaluation at P2A from before S4, which has not the newer fields in its plan."""
    name, pinned = S4_GRANDFATHERED[role]
    directory = part_b_eval.PART_B_ROOT / name
    evaluation = load_evaluation(directory)
    plan = evaluation.plan
    _require_plan(name, plan, dict(
        _s4_load("P2A", sp.resolve_seed_set("S4-SCREEN-P2A"), False), purpose="val_screen", sumo_seeds=None))
    _require_checkpoints(name, plan, pinned)
    if role == "reference" and not set(S4_REPLANNERS) <= set(plan["arms"]):
        raise ValueError("{} needs runs of {}".format(name, S4_REPLANNERS))
    return {"directory": name, "evaluation_sha256": evaluation_sha256(evaluation),
            "checkpoints": {str(seed): sha for seed, sha in pinned.items()}}


def _spec_content(refs_path, l2_path) -> Dict[str, Any]:
    """The whole specification, except for its date, from the code and the two frozen files."""
    from core.provenance import sha256_file
    refs = {name: tm.load_s4_refs(refs_path, mixture) for name, mixture in tm.MIXTURES.items()}
    refs_sha256, = {r["sha256"] for r in refs.values()}
    if any(r["p2_seeds"] != tuple(part_b_eval.reference_seeds("P2")) for r in refs.values()):
        raise ValueError("The P2 reference of {} has other scenarios than VAL-select".format(refs_path))
    selection = load_l2_selection(l2_path)
    best = {name: entry["reference"] for name, entry in selection["regimes"].items()}
    if best != S4_BEST_REPLANNERS:
        raise ValueError("The best replanners of {} are {}, not {}".format(l2_path, best, S4_BEST_REPLANNERS))
    for name, entry in selection["regimes"].items():
        load, regime = {field: entry[field] for field in LOAD_FIELDS}, _s4_regime(name)
        if load != dict(controlled=regime.controlled, background=regime.background,
                        spawn_interval=regime.spawn_interval, net_sha256=tm.FIXED_NYC_NET_SHA256):
            raise ValueError("The load of {} in {} is another one: {}".format(name, l2_path, load))
    sets = sp.validate_s4_seed_sets(classify=part_b_eval.fixed_net_classifier())
    if part_b_eval.load_s4_seed_sets()[part_b_eval.S4_CONFIRM_P2] != sets[part_b_eval.S4_CONFIRM_P2]:
        raise ValueError("The frozen seeds of {} are other ones".format(part_b_eval.S4_CONFIRM_P2))
    return {
        "version": 1, "purpose": "s4_spec", "net_sha256": tm.FIXED_NYC_NET_SHA256, "thresholds": S4_THRESHOLDS,
        "seed_sets": {name: list(seeds) for name, seeds in sets.items()},
        "stages": {name: {
            "purpose": stage.purpose, "seed_sets": dict(stage.seed_sets), "mixture": stage.mixture,
            "control": stage.control, "control_episodes": stage.control_episodes,
            "training_seeds": list(tm.MIXTURE_TRAINING_SEEDS[stage.mixture] if stage.mixture
                                   else tm.CONFIRMATION_TRAINING_SEEDS)} for name, stage in S4_STAGES.items()},
        "best_replanners": best, "replanners": list(S4_REPLANNERS),
        "recipe_hashes": {name: tm.expected_recipe_hash(m, refs_sha256) for name, m in tm.MIXTURES.items()},
        "balance_bands": tm.BALANCE_BANDS,
        "s4_refs": {"path": Path(os.path.realpath(refs[next(iter(refs))]["path"])).relative_to(
            os.path.realpath(part_b_eval.PART_B_ROOT)).as_posix(), "sha256": refs_sha256},
        "l2_selection": {"path": Path(os.path.realpath(l2_path)).relative_to(
            os.path.realpath(part_b_eval.PART_B_ROOT)).as_posix(), "sha256": sha256_file(l2_path)}}


def freeze_s4_spec(refs_path, l2_path, output_path) -> Dict[str, Any]:
    """Write everything that the S4 gates depend on to a new file, before the first mixture is trained."""
    verify_l2_selection(l2_path)
    spec = _frozen(dict(_spec_content(refs_path, l2_path), created_at=_now(), grandfathered={
        role: _grandfathered_entry(role) for role in S4_GRANDFATHERED}), "spec_sha256")
    _write_frozen(output_path, spec, "The S4 specification")
    return spec


def load_s4_spec(path) -> Dict[str, Any]:
    """The specification, if it is unchanged and still what the code and the frozen files give."""
    real = part_b_eval.require_writable(path, "The S4 specification")
    root = part_b_eval.PART_B_ROOT
    try:
        spec = _read_json(real)
        if (spec["version"], spec["purpose"]) != (1, "s4_spec"):
            raise ValueError("not a specification of S4")
        if spec["spec_sha256"] != _content_sha256({k: v for k, v in spec.items() if k != "spec_sha256"}):
            raise ValueError("it was changed after it was frozen")
        for role, (name, pinned) in S4_GRANDFATHERED.items():
            entry = spec["grandfathered"][role]
            if entry["directory"] != name or entry["checkpoints"] != {str(k): v for k, v in pinned.items()}:
                raise ValueError("other evaluations at P2A")
        expected = json.loads(json.dumps(
            _spec_content(root / spec["s4_refs"]["path"], root / spec["l2_selection"]["path"])))
        wrong = [name for name in expected if spec.get(name) != expected[name]]
        if wrong:
            raise ValueError("{} differ from the code or the frozen files".format(", ".join(wrong)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("{} is not a valid S4 specification: {!r}".format(path, error))
    return spec


# --------------------------------------------------------------------------
# Stage S4: gates
# --------------------------------------------------------------------------
STOP_SAFETY, STOP_P3, RETRY_V1B, STOP_P2 = "STOP_SAFETY", "STOP_P3", "RETRY_V1B", "STOP_P2"
REVIEW_BALANCE, ASK_CONFIRMATION, INVALID = "REVIEW_BALANCE", "ASK_CONFIRMATION", "INVALID"
CONFIRMED_MATCHES, CONFIRMED_IMPROVES, NOT_CONFIRMED = "CONFIRMED_MATCHES", "CONFIRMED_IMPROVES", "NOT_CONFIRMED"
CONTROL = "control"
SCREEN_CRITERIA = ("S1", "S2", "S3", "S4", "S5")
CONFIRM_CRITERIA = ("C1", "C2", "C3", "C4", "C5", "C6")


def classify_s4_screen(criteria: Mapping[str, bool], balance_ok: bool, attempt: int) -> str:
    """The first row of the decision table that applies. ``attempt`` 2 is the retry."""
    if set(criteria) != set(SCREEN_CRITERIA) or any(type(v) is not bool for v in (*criteria.values(), balance_ok)):
        raise ValueError("Need true or false for exactly {} and the balance".format(SCREEN_CRITERIA))
    if attempt not in (1, 2):
        raise ValueError("Unknown attempt {!r}".format(attempt))
    if not criteria["S5"]:
        return STOP_SAFETY
    if not (criteria["S1"] and criteria["S2"]):
        return STOP_P3
    if not (criteria["S3"] and criteria["S4"]):
        return RETRY_V1B if attempt == 1 else STOP_P2
    return ASK_CONFIRMATION if balance_ok else REVIEW_BALANCE


def _statuses(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """Status of every guardrail, None if there is none."""
    return {name: (entry["guardrails"].get(name) or {}).get("status") for name in GUARDRAILS}


def _check(value: Any, limit: Any, passed: Any, **more) -> Dict[str, Any]:
    return dict(value=value, limit=limit, passed=bool(passed), **more)


def _criterion(checks: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    return {"passed": all(c["passed"] for c in checks.values()), "checks": dict(checks)}


def _no_failure(comparisons: Mapping[str, Mapping[str, Any]], pairs: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    """No guardrail FAILED. One without a status counts as a failure to show it."""
    checks = {}
    for regime, other in pairs:
        found = _statuses(comparisons[regime][other])
        checks["{} vs {}".format(regime, other)] = _check(
            found, "no FAILED", all(s in (PASSED, NOT_ESTABLISHED) for s in found.values()))
    return _criterion(checks)


def closure(control: float, candidate: float, best: float, minimum: float) -> Optional[float]:
    """Share of the deficit of the control that the candidate removes. None if the deficit is below ``minimum``."""
    deficit = control - best
    return None if deficit < minimum else (control - candidate) / deficit


def s4_screen_criteria(comparisons: Mapping[str, Mapping[str, Any]], costs: Mapping[str, Mapping[str, float]],
                       best: Mapping[str, str], limits: Mapping[str, Any] = S4_THRESHOLDS) -> Dict[str, Dict[str, Any]]:
    """S1 to S5. ``comparisons[regime][reference]`` come from ``compare``, ``costs[regime]`` has the mean costs."""
    p2 = [name for name in comparisons if name not in S4_P3]

    def estimate(regime, other):
        return comparisons[regime][other]["primary"]["estimate"]

    s1 = {r: _check(estimate(r, best[r]), limits["S1_max_s"][r], estimate(r, best[r]) <= limits["S1_max_s"][r])
          for r in S4_P3}
    s2, s3, s4 = {}, {}, {}
    for r in ("H1", "H2"):
        seeds = comparisons[r][CONTROL]["primary"]["seed_means"]["difference"]
        s2[r + " every training seed"] = _check(seeds, "< 0", max(seeds.values()) < 0)
        share = closure(costs[r][CONTROL], costs[r][LEARNED], costs[r][best[r]], limits["S2_min_deficit_s"])
        if share is None:
            s2[r + " closure"] = _check(
                [estimate(r, best[r]), estimate(r, CONTROL)], [limits["S1_max_s"][r], 0.0],
                s1[r]["passed"] and estimate(r, CONTROL) <= 0,
                rule="small deficit: S1 margin, and not worse than the control")
        else:
            s2[r + " closure"] = _check(
                share, limits["S2_min_closure"], share >= limits["S2_min_closure"], rule="closure")
    for r in p2:
        found = comparisons[r][CONTROL]["primary"]
        worst = max(found["seed_means"]["difference"].values())
        s3[r + " mean"] = _check(
            found["estimate"], limits["S3_max_mean_s"], found["estimate"] <= limits["S3_max_mean_s"])
        s3[r + " worst training seed"] = _check(worst, limits["S3_max_seed_s"], worst <= limits["S3_max_seed_s"])
        s4.update(_beats_replanners(comparisons[r], r))
    pairs = [(r, other) for r in S4_P3 for other in (best[r], CONTROL)]
    pairs += [(r, other) for r in p2 for other in (CONTROL, *S4_REPLANNERS)]
    return dict(zip(SCREEN_CRITERIA, (*map(_criterion, (s1, s2, s3, s4)), _no_failure(comparisons, pairs))))


def _beats_replanners(found: Mapping[str, Any], regime: str) -> Dict[str, Dict[str, Any]]:
    checks = {}
    for other in S4_REPLANNERS:
        primary = found[other]["primary"]
        if other == "A4*-F1F2F3":
            value, what = primary["estimate"], "estimate"
        else:
            value, what = primary["joint"][1], "joint upper end"
        checks["{} vs {}, {}".format(regime, other, what)] = _check(value, "< 0", value < 0)
    return checks


def s4_confirm_criteria(comparisons: Mapping[str, Mapping[str, Any]], holm: Mapping[str, Mapping[str, Any]],
                        stalled_excess: float, best: Mapping[str, str],
                        limits: Mapping[str, Any] = S4_THRESHOLDS) -> Dict[str, Dict[str, Any]]:
    """C1 to C6, with option B for the safety of P2 against the control.

    ``stalled_excess`` is the stalled time of the candidate at P2 minus ``C5_stalled_factor`` times that
    of the control. A guardrail that is NOT_ESTABLISHED, null or missing blocks wherever PASSED is needed.
    """
    p2 = comparisons["P2"]
    control = p2[CONTROL]
    upper = control["primary"]["joint"][1]
    c1 = {"joint upper end": _check(upper, limits["C1_max_upper_s"], upper < limits["C1_max_upper_s"])}
    for name in ("ts1", "ts2"):
        value = control[name]["estimate"]
        c1[name] = _check(value, limits["C1_max_ts_s"], value <= limits["C1_max_ts_s"])
    c2 = {}
    for r in ("H1", "H2"):
        c2[r + " Holm upper end"] = _check(
            holm[r]["interval"][1], "< 0", holm[r]["reject"] and holm[r]["interval"][1] < 0)
        for name in ("ts1", "ts2"):
            value = comparisons[r][CONTROL][name]["estimate"]
            c2["{} {}".format(r, name)] = _check(value, "< 0", value < 0)
    c3 = _beats_replanners(p2, "P2")
    for name in ("ts1", "ts2"):
        value = p2["A4*-F1F2"][name]["estimate"]
        c3["P2 vs A4*-F1F2, " + name] = _check(value, "< 0", value < 0)
    upper = comparisons["H0"][CONTROL]["primary"]["joint"][1]
    c4 = {"H0 joint upper end": _check(upper, limits["C4_max_upper_s"], upper < limits["C4_max_upper_s"])}

    found = _statuses(control)
    c5 = {"P2 vs control, " + name: _check(found[name], PASSED, found[name] == PASSED)
          for name in ("p90", "unfinished")}
    c5["P2 vs control, stalled_veh_s"] = _check(
        stalled_excess, 0.0, stalled_excess <= 0 and found["stalled_veh_s"] in (PASSED, NOT_ESTABLISHED),
        status=found["stalled_veh_s"], rule="candidate - {:g} x control".format(limits["C5_stalled_factor"]))
    for name in ("teleports", "bg_delay"):
        entry = control["guardrails"].get(name) or {}
        value, margin = entry.get("estimate"), entry.get("margin")
        c5["P2 vs control, " + name] = _check(
            value, margin, found[name] in (PASSED, NOT_ESTABLISHED) and _finite(value) and _finite(margin)
            and value <= margin, status=found[name])
    for regime, other in [("P2", other) for other in S4_REPLANNERS] + [(r, CONTROL) for r in S4_P3]:
        statuses = _statuses(comparisons[regime][other])
        c5["{} vs {}".format(regime, other)] = _check(statuses, "all PASSED", set(statuses.values()) == {PASSED})
    c6 = _no_failure(comparisons, [(r, best[r]) for r in S4_P3])
    return dict(zip(CONFIRM_CRITERIA, (*map(_criterion, (c1, c2, c3, c4, c5)), c6)))


def classify_s4_confirmation(criteria: Mapping[str, bool], matches: bool) -> str:
    """``matches``: at H0, H1 and H2 within the margin of the best replanner, with all guardrails PASSED."""
    if set(criteria) != set(CONFIRM_CRITERIA) or any(type(v) is not bool for v in (*criteria.values(), matches)):
        raise ValueError("Need true or false for exactly {} and the matching".format(CONFIRM_CRITERIA))
    if not all(criteria.values()):
        return NOT_CONFIRMED
    return CONFIRMED_MATCHES if matches else CONFIRMED_IMPROVES


def _s4_policies(plan: Mapping[str, Any], grandfathered: bool = False) -> List[Dict[str, Any]]:
    """The checkpoint files of an evaluation, read again. They must be what its plan says of them.

    Only a plan from before S4 may lack the newer fields.
    """
    from core.mappo import describe_checkpoint
    policies = []
    for entry in plan["checkpoints"]:
        path = str(REPO / entry["path"])
        try:
            info = describe_checkpoint(path)
        except OSError as error:
            raise ValidationError(["checkpoint {} cannot be read: {!r}".format(entry["path"], error)])
        training = info["training"] or {}
        completion = None
        if training.get("mixture") is not None:
            completion = tm.load_completion(path, training)
        found = {"sha256": info["sha256"], "interface_hash": info["interface_hash"]}
        if not grandfathered:
            found.update({name: info[name] for name in ("recipe_hash", "stored_device", "promotable")},
                         completion_sha256=completion and completion["completion_sha256"])
        wrong = [name for name, value in found.items() if name not in entry or entry[name] != value]
        if wrong:
            raise ValidationError(["{}: {} of the file is not that of the plan".format(
                entry["path"], ", ".join(wrong))])
        policies.append({
            "train_seed": entry["train_seed"], "path": entry["path"], "sha256": info["sha256"],
            "stored_train_seed": training.get("train_seed"), "run_name": training.get("run_name"),
            "mixture": training.get("mixture"), "smoke": bool(training.get("s4_smoke")),
            "recipe_hash": info["recipe_hash"], "stored_device": info["stored_device"],
            "promotable": info["promotable"], "interface_hash": info["interface_hash"], "completion": completion})
    return policies


def _require_cpu(what: str, policies: Sequence[Mapping[str, Any]]) -> None:
    wrong = [p["path"] for p in policies if p["stored_device"] != "cpu"]
    if wrong:
        raise ValueError("{}: not trained on the CPU: {}".format(what, wrong))


def _require_candidate(what: str, policies: Sequence[Mapping[str, Any]], mixture: str, recipe: str,
                       seeds: Sequence[int]) -> None:
    """The complete trainings of this mixture, one for every planned training seed."""
    if sorted(p["train_seed"] for p in policies) != sorted(seeds):
        raise ValueError("{}: needs training seeds {}, got {}".format(
            what, list(seeds), [p["train_seed"] for p in policies]))
    for p in policies:
        if (p["mixture"], p["recipe_hash"], p["promotable"], p["smoke"], p["stored_train_seed"]) != (
                mixture, recipe, True, False, p["train_seed"]) or p["completion"] is None:
            raise ValueError("{}: {} is not a complete training of {} with the frozen recipe".format(
                what, p["path"], mixture))
    if len({p["run_name"] for p in policies}) != 1:
        raise ValueError("{}: the policies have different run names".format(what))
    _require_cpu(what, policies)


def _require_one_completion(policies: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """The completion record of every training seed, which must be the same one in all regimes."""
    found = {regime: {str(p["train_seed"]): {name: p["completion"][name] for name in (
        "completion_sha256", "p2_accepted_step_share", "balance_ok", "accepted_actor_steps_by_regime")}
        for p in entries} for regime, entries in policies.items()}
    first, *others = found
    for regime in others:
        wrong = [seed for seed in found[first] if found[regime].get(seed) != found[first][seed]]
        if wrong or len(found[regime]) != len(found[first]):
            raise ValueError("The candidate has different completion records at {} and {}, for training seeds {}".format(
                first, regime, ", ".join(wrong)))
    return found[first]


def _require_control(what: str, policies: Sequence[Mapping[str, Any]], stage: Mapping[str, Any],
                     seeds: Sequence[int]) -> None:
    """The pinned P2_300 at the screen. Later, complete fresh trainings with the settings of P2_300."""
    if stage["control"] == P2_300:
        if {p["train_seed"]: p["sha256"] for p in policies} != P2_300_CHECKPOINTS:
            raise ValueError("{}: the control is not the pinned P2_300".format(what))
    else:
        if sorted(p["train_seed"] for p in policies) != sorted(seeds):
            raise ValueError("{}: the control needs training seeds {}".format(what, list(seeds)))
        for p in policies:
            if (p["run_name"], p["stored_train_seed"], p["mixture"]) != (stage["control"], p["train_seed"], None):
                raise ValueError("{}: {} is not a policy of {}".format(what, p["path"], stage["control"]))
            _require_finished_control(REPO / p["path"], stage["control_episodes"])
    _require_cpu(what, policies)


def _require_finished_control(checkpoint: Path, episodes: int) -> None:
    """A control has no completion.json: its stored settings, logs and policies show what it was and that it ended."""
    import csv
    import torch
    from core.mappo import MAPPOConfig
    from core.provenance import sha256_file
    stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    training, config = stored.get("training_provenance") or {}, stored.get("run_config") or {}
    name = training.get("run_name")
    wrong = [what for what, same in (
        ("PPO config", asdict(MAPPOConfig.from_checkpoint(stored["config"])) == tm.PPO_PRESET),
        ("reward mode", training.get("reward_mode") == "legacy"),
        ("executor", training.get("route_executor") == "matched"),
        ("net", training.get("net_sha256") == tm.FIXED_NYC_NET_SHA256),
        ("strict protocol", training.get("strict_protocol") is True),
        ("selection scenarios", training.get("frozen_eval_seeds") == list(part_b_eval.reference_seeds("P2"))),
        ("interface", config.get("interface_hash") == tm.INTERFACE_SHA256),
        ("protocol", config.get("protocol") == tm.PROTOCOL_PRESET)) if not same]
    if name in tm.S4_CONTROL_RUNS:
        eval_every = tm.CONTROL_LENGTHS[name][1]
        found, expected = training.get("control_settings") or {}, tm.expected_control_settings(name)
        wrong += ["stored " + part for part in expected if found.get(part) != expected[part]]
    elif name == P2_300 and sha256_file(checkpoint) in P2_300_CHECKPOINTS.values():
        eval_every = 100  # Older than the stored settings, but pinned.
    else:
        raise ValueError("{} is not a control of S4: run name {!r}".format(checkpoint, name))
    if wrong:
        raise ValueError("{} was not trained with the settings of P2_300: {}".format(checkpoint, ", ".join(wrong)))
    try:
        with open(checkpoint.parent / "policy.clean_episodes.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        raise ValueError("{} has no log of its training: {!r}".format(checkpoint, error))
    if ([row["episode"] for row in rows] != [str(e) for e in range(episodes)] or any(row["status"] != "ok" for row in rows)
            or not (checkpoint.parent / "policy.pt").is_file()):
        raise ValueError("{}: the training did not finish {} episodes without a failure".format(checkpoint, episodes))
    if {row["train_seed"] for row in rows} != {str(training.get("train_seed"))}:
        raise ValueError("{}: the log is that of another training seed".format(checkpoint))
    _require_selected_checkpoint(checkpoint, stored, rows, eval_every)


def _require_selected_checkpoint(checkpoint: Path, stored: Mapping[str, Any], log: Sequence[Mapping[str, str]],
                                 eval_every: int) -> None:
    """The file is the ``policy.best.pt`` that the evaluations of its training selected."""
    import csv
    from core.provenance import sha256_file
    best = checkpoint.parent / "policy.best.pt"
    if not best.is_file() or sha256_file(best) != sha256_file(checkpoint):
        raise ValueError("{} is not the selected policy.best.pt of its training".format(checkpoint))
    try:
        with open(checkpoint.parent / "policy.clean_frozen_eval.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        meta = _read_json(checkpoint.parent / "policy.best.pt.meta.json")
        found = [int(row["episode"]) for row in rows]
        keys = [tuple(json.loads(row["score_key"])) for row in rows]
        updated = [row["best_checkpoint_updated"] == "1" for row in rows]
        selected = meta["episode"], tuple(meta["score_key"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("{} has no usable record of its selection: {!r}".format(checkpoint, error))
    planned = [e for e in range(len(log)) if (e + 1) % eval_every == 0 or e == len(log) - 1]
    if found != planned:
        raise ValueError("{}: evaluated after the episodes {}, not {}".format(checkpoint, found, planned))
    if not all(len(key) == 3 and all(map(_finite, key)) for key in keys):
        raise ValueError("{}: a selection score is not finite".format(checkpoint))
    winner = keys.index(min(keys))  # A tie keeps the earlier one.
    if updated != [i == 0 or key < min(keys[:i]) for i, key in enumerate(keys)] or selected != (
            found[winner], keys[winner]):
        raise ValueError("{}: the record of its selection contradicts itself".format(checkpoint))
    if stored.get("update_steps") != int(log[found[winner]]["updates_cumulative"]):
        raise ValueError("{} is not the policy of episode {}, which was selected".format(checkpoint, found[winner]))


def _interval_at(candidate: Sequence[Mapping[str, Any]], reference: Sequence[Mapping[str, Any]], pattern: int,
                 confidence: float, draws: int) -> List[float]:
    """Joint interval of the mean cost at another confidence."""
    found = estimate_metric(
        choose_design(candidate, reference), _values(candidate, PRIMARY, pattern), _values(reference, PRIMARY, pattern),
        MULTI_WEIGHTS if pattern == 3 else sp.NYC_WEIGHTS, draws, confidence=confidence)
    return [found.lower, found.upper]


def paired_holm(samples: Mapping[str, Tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]],
                p_values: Mapping[str, float], alpha: float, draws: int) -> Dict[str, Dict[str, Any]]:
    """Holm's test at Pattern 3. An interval of a difference that it does not reject always contains zero."""
    corrected = holm_confidence(p_values, alpha)
    for name, entry in corrected.items():
        lower, upper = _interval_at(*samples[name], 3, entry["confidence"], draws)
        if not entry["reject"]:
            lower, upper = min(lower, 0.0), max(upper, 0.0)
        entry["interval"] = [lower, upper]
    return corrected


def _s4_directories(stage_name: str, dirs: Iterable[Tuple[str, str, Any]],
                    spec: Mapping[str, Any]) -> Dict[Tuple[str, str], Path]:
    """(role, regime) -> directory, with the default ones. Every role that decides must be complete."""
    regimes, found = tuple(S4_STAGES[stage_name].seed_sets), {}
    for role, regime, directory in dirs:
        if role not in ("candidate", CONTROL, "reference", "context") or regime not in regimes:
            raise ValueError("Unknown role or regime: {} {}. This gate has {}".format(role, regime, regimes))
        if (role, regime) in found:
            raise ValueError("{} {} is given twice".format(role, regime))
        if regime == "P2A" and role != "candidate":
            raise ValueError("{} P2A comes from the specification".format(role))
        found[role, regime] = part_b_eval.require_inside_part_b(directory, "The evaluation")
    for regime in regimes:
        if regime == "P2A":
            for role, entry in spec["grandfathered"].items():
                found[role, regime] = part_b_eval.PART_B_ROOT / entry["directory"]
            found["context", regime] = found["reference", regime]
        elif ("candidate", regime) in found:
            found.setdefault(("reference", regime), found["candidate", regime])
    missing = [(role, regime) for regime in regimes for role in ("candidate", CONTROL) if (role, regime) not in found]
    if missing:
        raise ValueError("Missing evaluations: {}".format(missing))
    return found


def _load_s4_evaluation(stage: S4Stage, role: str, regime: str, directory: Path,
                        spec: Mapping[str, Any]) -> Evaluation:
    evaluation = load_evaluation(directory)
    seed_set = stage.seed_sets[regime]
    expected = _s4_load(regime, spec["seed_sets"][seed_set], regime in S4_P3)
    if regime == "P2A" and role != "candidate":  # Only these two, and only unchanged.
        entry = spec["grandfathered"][CONTROL if role == CONTROL else "reference"]
        if evaluation_sha256(evaluation) != entry["evaluation_sha256"]:
            raise ValueError("{} was changed since the specification was frozen".format(directory))
    else:
        expected.update(purpose=stage.purpose, regime=regime, seed_set=seed_set)
    _require_plan("{} {} ({})".format(role, regime, directory), evaluation.plan, expected)
    return evaluation


def evaluate_s4_gate(stage_name: str, spec_path, dirs: Iterable[Tuple[str, str, Any]],
                     draws: int = 10000) -> Dict[str, Any]:
    """Decision of the S4 screen, its retry or the confirmation.

    ``dirs`` are (role, regime, directory). ``candidate`` and ``control`` have the policies as L*, and
    ``reference`` has the replanners, by default those of the candidate. ``context`` is only reported.
    At P2A everything but the candidate comes from the specification. Raises if any check fails:
    ``run_s4_gate`` turns that into the decision INVALID.
    """
    spec, stage = load_s4_spec(spec_path), S4_STAGES[stage_name]
    limits, best, planned = spec["thresholds"], spec["best_replanners"], spec["stages"][stage_name]
    mixture, seeds = planned["mixture"], planned["training_seeds"]
    if stage_name == "confirm":
        approved = tm.load_confirmation_plan()
        mixture, seeds = approved["mixture"], approved["training_seeds"]
    directories = _s4_directories(stage_name, dirs, spec)
    evaluations, policies = {}, {}
    for (role, regime), directory in directories.items():
        what = "{} {}".format(role, regime)
        evaluation = evaluations[role, regime] = _load_s4_evaluation(stage, role, regime, directory, spec)
        if role == "reference":
            needed = S4_REPLANNERS if regime not in S4_P3 else (best[regime],)
            if not set(needed) <= set(evaluation.plan["arms"]):
                raise ValueError("{}: needs runs of {}".format(what, ", ".join(needed)))
            continue
        if LEARNED not in evaluation.plan["arms"]:
            raise ValueError("{}: needs runs of {}".format(what, LEARNED))
        found = policies[role, regime] = _s4_policies(evaluation.plan, regime == "P2A" and role != "candidate")
        if role == "candidate":
            _require_candidate(what, found, mixture, spec["recipe_hashes"][mixture], seeds)
        elif role == CONTROL:
            _require_control(what, found, planned, seeds)
    for role in ("candidate", CONTROL):
        used = {tuple(sorted((p["train_seed"], p["sha256"]) for p in found))
                for (r, _), found in policies.items() if r == role}
        if len(used) != 1:
            raise ValueError("The {} has different checkpoints in different regimes".format(role))
    completions = _require_one_completion({r: policies["candidate", r] for r in stage.seed_sets})

    comparisons: Dict[str, Dict[str, Any]] = {}
    costs: Dict[str, Dict[str, float]] = {}
    samples, context = {}, []
    for regime in stage.seed_sets:
        candidate = evaluations["candidate", regime]
        pattern, controlled = candidate.plan["pattern"], candidate.plan["controlled"]
        others = {CONTROL: (evaluations[CONTROL, regime], LEARNED)}
        others.update((arm, (evaluations["reference", regime], arm))
                      for arm in (S4_REPLANNERS if pattern == 2 else (best[regime],)))
        comparisons[regime], costs[regime] = {}, {LEARNED: arm_cost(candidate, LEARNED)}
        rows = candidate.arm(LEARNED)
        for name, (source, arm) in others.items():
            check_comparable(candidate, source)
            entry = compare(rows, source.arm(arm), PAIRED if name == CONTROL else VS_FIXED, pattern, controlled,
                            draws=draws)
            if entry["not_inferential"]:
                raise ValueError("{} vs {}: no verdict: {}".format(regime, name, "; ".join(entry["not_inferential"])))
            comparisons[regime][name] = entry
            costs[regime][name] = arm_cost(source, arm)
            samples[regime, name] = rows, source.arm(arm)
        if ("context", regime) in evaluations:
            source = evaluations["context", regime]
            check_comparable(candidate, source)
            entry = compare(rows, source.arm(LEARNED), choose_design(rows, source.arm(LEARNED)), pattern, controlled,
                            descriptive=True, draws=draws)
            used = policies["context", regime]
            context.append({"regime": regime, "directory": str(directories["context", regime]),
                            "run_names": sorted({str(p["run_name"]) for p in used}), "cost": arm_cost(source, LEARNED),
                            "device_confounded": any(p["stored_device"] != "cpu" for p in used),
                            "candidate_minus_context": entry["primary"]})

    family = {r: samples[r, CONTROL] for r in ("H1", "H2")}
    holm = paired_holm(
        family, {r: comparisons[r][CONTROL]["primary"]["p_value"] for r in family}, limits["alpha"], draws)
    matching = {}
    for r in S4_P3:  # Three bounds that hold together with confidence 1 - alpha.
        confidence = 1.0 - limits["alpha"] / len(S4_P3)
        interval = _interval_at(*samples[r, best[r]], 3, confidence, draws)
        matching[r] = _check(interval[1], limits["matching_max_upper_s"], interval[1] < limits["matching_max_upper_s"],
                             reference=best[r], confidence=confidence, interval=interval,
                             guardrails_passed=set(_statuses(comparisons[r][best[r]]).values()) == {PASSED})
    balance_ok = all(c["balance_ok"] is True for c in completions.values())
    report: Dict[str, Any] = {
        "valid": True, "purpose": "s4_gate", "stage": stage_name, "mixture": mixture, "balance_ok": balance_ok,
        "completions": completions, "holm_vs_control": holm, "matching": matching}
    if stage_name == "confirm":
        factor = limits["C5_stalled_factor"]
        stalled = (arm_mean(evaluations["candidate", "P2"], LEARNED, "stalled_veh_s")
                   - factor * arm_mean(evaluations[CONTROL, "P2"], LEARNED, "stalled_veh_s"))
        criteria = s4_confirm_criteria(comparisons, holm, stalled, best, limits)
        matches = all(m["passed"] and m["guardrails_passed"] for m in matching.values())
        decision = classify_s4_confirmation({name: c["passed"] for name, c in criteria.items()}, matches)
        others = [comparisons["P2"][arm][name]["estimate"] for arm in S4_REPLANNERS[1:] for name in ("ts1", "ts2")]
        report.update(
            ts_restricted=not all(value < 0 for value in others),
            safety_not_established_vs_control=[
                name for name, status in _statuses(comparisons["P2"][CONTROL]).items() if status != PASSED],
            not_assessed="C7: repeat RG-1 to RG-4 and check the archive hashes before any claim")
    else:
        criteria = s4_screen_criteria(comparisons, costs, best, limits)
        decision = classify_s4_screen({name: c["passed"] for name, c in criteria.items()}, balance_ok, stage.attempt)
    report.update(
        decision=decision, criteria=criteria,
        blockers=["{}: {}".format(name, what) for name, c in criteria.items()
                  for what, check in c["checks"].items() if not check["passed"]],
        thresholds=limits, costs=costs, comparisons=comparisons, context=context,
        policies={role: [{k: v for k, v in p.items() if k != "completion"} for p in policies[role, "H1"]]
                  for role in ("candidate", CONTROL)},
        directories={"{} {}".format(*key): {"path": str(path), "evaluation_sha256": evaluation_sha256(evaluations[key])}
                     for key, path in directories.items()},
        spec={"path": str(spec_path), "sha256": spec["spec_sha256"]}, net_sha256=spec["net_sha256"],
        inference_note=INFERENCE_NOTE)
    return report


def run_s4_gate(stage_name: str, spec_path, dirs: Iterable[Tuple[str, str, Any]], draws: int = 10000) -> Dict[str, Any]:
    """``evaluate_s4_gate``, or the decision INVALID with the reasons."""
    try:
        return evaluate_s4_gate(stage_name, spec_path, dirs, draws)
    except (ValueError, OSError, KeyError, TypeError, tm.MixtureIntegrityError) as error:
        problems = error.problems if isinstance(error, ValidationError) else [
            str(error) if isinstance(error, (ValueError, tm.MixtureIntegrityError)) else repr(error)]
        return {"valid": False, "purpose": "s4_gate", "stage": stage_name, "decision": INVALID, "problems": problems}


def format_s4_gate(report: Mapping[str, Any]) -> str:
    lines = ["S4 {}: {}".format(report["stage"], report["decision"])]
    if not report["valid"]:
        return "\n".join(lines + ["PROBLEM " + problem for problem in report["problems"]])
    for name, criterion in report["criteria"].items():
        lines.append("  {} {}".format(name, "passed" if criterion["passed"] else "FAILED"))
        for what, check in criterion["checks"].items():
            value = check["value"]
            if isinstance(value, Mapping):
                value = ", ".join("{} {}".format(k, "{:.2f}".format(v) if _finite(v) else v) for k, v in value.items())
            elif _finite(value):
                value = "{:.3f}".format(value)
            lines.append("    {} {}: {} (limit {})".format(
                "ok  " if check["passed"] else "FAIL", what, value, check["limit"]))
    lines.append("  balance {}: P2 share of the accepted actor steps {}".format(
        "ok" if report["balance_ok"] else "NOT ok", ", ".join(
            "{} {}".format(seed, "none" if c["p2_accepted_step_share"] is None else "{:.3f}".format(
                c["p2_accepted_step_share"])) for seed, c in report["completions"].items())))
    for name, entry in report["holm_vs_control"].items():
        lines.append("  {} vs control: Holm interval [{:.2f}, {:.2f}], p {:.4f}".format(
            name, *entry["interval"], entry["p_adjusted"]))
    for name, entry in report["matching"].items():
        lines.append("  {} vs {}: upper end {:.2f} at {:.3%} (limit {:g}), guardrails {}".format(
            name, entry["reference"], entry["value"], entry["confidence"], entry["limit"],
            "all PASSED" if entry["guardrails_passed"] else "not all PASSED"))
    lines += ["  context {} at {}: {:.1f} s{}".format(
        ", ".join(c["run_names"]), c["regime"], c["cost"], ", device_confounded" if c["device_confounded"] else "")
        for c in report["context"]]
    if report["stage"] == "confirm":
        lines.append("  P2 safety not established against the control: {}".format(
            ", ".join(report["safety_not_established_vs_control"]) or "none"))
        lines.append("  advantage over live replanners depends on teleported trips: {}".format(
            "yes" if report["ts_restricted"] else "no"))
        lines.append("  not assessed: " + report["not_assessed"])
    return "\n".join([*lines, "", report["inference_note"]])


def format_l2_selection(selection: Mapping[str, Any]) -> str:
    lines = ["Frozen references of stage L2"]
    for name, entry in selection["regimes"].items():
        lines.append("  {}: {} at {:.1f} s, {} - {} = {:.1f} s. {} controlled + {} background every {} s".format(
            name, entry["reference"], entry["live_replanner_costs"][entry["reference"]], NO_REPLANNING,
            entry["reference"], entry["opportunity_delta_s"], entry["controlled"], entry["background"],
            entry["spawn_interval"]))
    return "\n".join(lines)


def format_track3(report: Mapping[str, Any]) -> str:
    lines = ["Track 3 decision: case {}".format(report["decision"])]
    for name, entry in report["regimes"].items():
        lines.append("  {}: L* - {} = {:.2f}, Holm interval [{:.2f}, {:.2f}], p {:.4f}, guardrails: {}".format(
            name, entry["reference"], entry["primary"]["estimate"], *entry["holm"]["interval"],
            entry["holm"]["p_adjusted"], ", ".join(
                "{} {}".format(metric, e["status"]) for metric, e in entry["guardrails"].items())))
        cheapest = next(iter(entry["live_replanner_costs"]))
        if cheapest != entry["reference"]:
            lines.append("    {} is cheaper in this benchmark. The frozen reference stays.".format(cheapest))
    return "\n".join([*lines, "", report["inference_note"]])


def format_report(report: Mapping[str, Any]) -> str:
    def interval(values):
        return "[{:8.2f}, {:8.2f}]".format(*values) if values else "[{:>8s}, {:>8s}]".format("-", "-")
    lines = ["{directory}: {runs} runs valid. Purpose {purpose}, regime {regime}, pattern {pattern}".format(**report)]
    for arm, cost in report["live_replanner_costs"].items():
        lines.append("  live replanner {:12s} mean cost {:8.1f}{}".format(
            arm, cost, "  <- cheapest" if arm == report["best_live_replanner"] else ""))
    if report["calibration"]:
        lines.append(part_b_eval.format_calibration(report["calibration"]))
    for entry in report["comparisons"]:
        verdict = entry["category"] or "no verdict: " + "; ".join(entry["not_inferential"])
        lines.append("\n{candidate} - {reference} ({design}): ".format(**entry) + verdict)
        lines.append("  {:14s} {:>9s} {:>20s} {:>20s} {:>20s}".format(
            "", "estimate", "bootstrap 95%", "seed t 95%", "joint 95%"))
        rows = [("mean cost", entry["primary"], ""), ("TS1", entry["ts1"], ""), ("TS2", entry["ts2"], "")]
        rows += [(name if e["reference_factor"] == 1.0 else "stalled 1.05R", e, "limit {:g} {}".format(
            e["margin"], e["status"] or "")) for name, e in entry["guardrails"].items()]
        for name, e, note in rows:
            lines.append("  {:14s} {:9.2f} {} {} {} {}".format(
                name, e["estimate"], interval(e["bootstrap"]), interval(e["seed_t"]), interval(e["joint"]), note)
                .rstrip())
        if entry["category"]:
            lines.append("  better and safe: {}".format("yes" if entry["gate_passed"] else "no"))
    size = report.get("benchmark_size")
    if size:
        lines.append("\nBenchmark size N = {n}, target of {target_halfwidth:g} s met: {target_met}. ".format(**size)
                     + "Projected half-widths: " + ", ".join(
                         "{}: {:.1f}".format(n, h) for n, h in size["projected_halfwidth"].items()))
    if report["comparisons"]:
        lines.append("\n" + report["inference_note"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("eval_dir", nargs="?", help="output directory of part_b_eval.py inside runs_part_b/")
    parser.add_argument("--candidate", default=LEARNED)
    parser.add_argument("--reference", nargs="+", metavar="ARM", help="default: every other arm")
    parser.add_argument("--reference-dir", help="take the references from this evaluation, for example another L*")
    parser.add_argument("--design", choices=DESIGNS,
                        help="default: paired if both sides have the same training seeds, else independent")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--output", help="new file for the JSON report. Default: {} in eval_dir".format(REPORT_NAME))
    parser.add_argument("--freeze-l2", nargs=2, action="append", metavar=("REGIME", "EVAL_DIR"),
                        help="once per retained regime: end stage L2 and write its selection. Needs --output")
    parser.add_argument("--track3", nargs=2, action="append", metavar=("REGIME", "EVAL_DIR"),
                        help="once per retained regime: give the decision of stage S1c. Needs --l2-selection and "
                             "--output")
    parser.add_argument("--s4-pilot", nargs=2, action="append", metavar=("REGIME", "EVAL_DIR"),
                        help="for H1 and for H2: give the decision of the S4 pilot. Needs --output")
    parser.add_argument("--s4-context", nargs=3, action="append", metavar=("NAME", "REGIME", "EVAL_DIR"),
                        help="with --s4-pilot: also report P2_300 at H1 or H2, or H1_TRANSFER at H2. Never decides")
    parser.add_argument("--l2-selection", metavar="PATH",
                        help="file of --freeze-l2, for --track3 and --freeze-s4-spec. Only the latter has a default: "
                             "runs_part_b/l2_selection.json")
    parser.add_argument("--freeze-s4-refs", nargs=2, action="append", metavar=("REGIME", "EVAL_DIR"),
                        help="for P2, H1, H2 and H0: write runs_part_b/{} and {}, or the first to --output".format(
                            tm.REFS_NAME, part_b_eval.S4_SEED_SETS_NAME))
    parser.add_argument("--freeze-s4-spec", action="store_true",
                        help="write runs_part_b/{}, or --output, with everything that the S4 gates depend on".format(
                            S4_SPEC_NAME))
    parser.add_argument("--s4-refs", metavar="PATH", help="for --freeze-s4-spec. Default: runs_part_b/" + tm.REFS_NAME)
    parser.add_argument("--s4-gate", choices=tuple(S4_STAGES), help="decision of a stage of S4. Needs --s4-spec, "
                                                                    "--s4-dir and --output")
    parser.add_argument("--s4-spec", metavar="PATH", help="file of --freeze-s4-spec")
    parser.add_argument("--s4-dir", nargs=3, action="append", metavar=("ROLE", "REGIME", "EVAL_DIR"),
                        help="with --s4-gate: role candidate, control, reference (default: the candidate) or context")
    return parser


def _print_invalid(error: ValidationError) -> int:
    print("INVALID: nothing is compared and no report is written")
    for problem in error.problems:
        print("PROBLEM", problem)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0: valid. 1: invalid results, or no verdict where the purpose needs one."""
    args = build_parser().parse_args(argv)
    modes = (args.eval_dir, args.track3, args.freeze_l2, args.s4_pilot, args.freeze_s4_refs, args.freeze_s4_spec,
             args.s4_gate)
    if sum(map(bool, modes)) != 1:
        raise SystemExit("REFUSED: give either an evaluation, --freeze-l2, --track3, --s4-pilot, --freeze-s4-refs, "
                         "--freeze-s4-spec or --s4-gate")
    if args.s4_context and not args.s4_pilot:
        raise SystemExit("REFUSED: --s4-context needs --s4-pilot")
    if bool(args.track3) != bool(args.l2_selection) and not args.freeze_s4_spec:
        raise SystemExit("REFUSED: --track3 and --l2-selection need each other")
    if args.s4_refs and not args.freeze_s4_spec:
        raise SystemExit("REFUSED: --s4-refs needs --freeze-s4-spec")
    if not bool(args.s4_gate) == bool(args.s4_spec) == bool(args.s4_dir):
        raise SystemExit("REFUSED: --s4-gate, --s4-spec and --s4-dir need each other")
    root = part_b_eval.PART_B_ROOT
    if args.freeze_s4_refs or args.freeze_s4_spec:
        args.output = args.output or str(root / (tm.REFS_NAME if args.freeze_s4_refs else S4_SPEC_NAME))
    if not args.eval_dir and (not args.output or args.reference or args.reference_dir or args.design
                              or args.candidate != LEARNED):
        raise SystemExit("REFUSED: --track3, --freeze-l2, --s4-pilot and --s4-gate need --output and allow only "
                         "--draws besides")
    if args.draws < 1000:
        raise SystemExit("REFUSED: at least 1000 draws are needed for corrected p-values")
    try:
        def evaluation_dir(path, what):
            real = part_b_eval.require_inside_part_b(path, what)
            if not real.is_dir():
                raise part_b_eval.PreflightError("{} is not a directory".format(real))
            return real

        directory = args.eval_dir and evaluation_dir(args.eval_dir, "The evaluation")
        other = args.reference_dir and evaluation_dir(args.reference_dir, "The reference")
        given = args.track3 or args.freeze_l2 or args.s4_pilot or args.freeze_s4_refs or ()
        regimes = {name: evaluation_dir(path, "The evaluation") for name, path in given}
        if len(regimes) != len(given):
            raise part_b_eval.PreflightError("A regime is given twice")
        contexts = [(label, name, evaluation_dir(path, "The context")) for label, name, path in args.s4_context or ()]
        output = part_b_eval.require_writable(args.output or directory / REPORT_NAME, "The report")
        if os.path.lexists(output):
            raise part_b_eval.PreflightError("{} exists already. No file is ever replaced".format(output))
        if not output.parent.is_dir():
            raise part_b_eval.PreflightError("{} is not a directory".format(output.parent))
    except part_b_eval.PreflightError as error:
        raise SystemExit("REFUSED: {}".format(error))
    try:
        if args.freeze_l2:  # Writes the file itself.
            print(format_l2_selection(freeze_l2_selection(regimes, output)))
            print("Written to", output)
            return 0
        if args.freeze_s4_refs:
            refs = freeze_s4_refs(regimes, output)
            print("\n".join("{}: {} costs {:.3f} s".format(name, entry.get("policies", entry["arm"]), entry["cost"])
                            for name, entry in refs["references"].items()))
            print("Written to", output)
            return 0
        if args.freeze_s4_spec:
            spec = freeze_s4_spec(args.s4_refs or root / tm.REFS_NAME, args.l2_selection or root / "l2_selection.json",
                                  output)
            print("\n".join("{}: recipe {}".format(*item) for item in spec["recipe_hashes"].items()))
            print("Written to", output)
            return 0
        if args.s4_gate:
            report = run_s4_gate(args.s4_gate, args.s4_spec, args.s4_dir, args.draws)
            part_b_eval.write_text(output, json.dumps(report, indent=1, allow_nan=False), what="The report")
            print(format_s4_gate(report))
            print("Written to", output)
            return 0 if report["valid"] else 1
        if args.track3:
            report = evaluate_track3_regimes(regimes, args.l2_selection, draws=args.draws)
        elif args.s4_pilot:
            report = evaluate_s4_pilot(regimes, contexts)
        else:
            report = gate_report(load_evaluation(directory), args.candidate, args.reference,
                                 load_evaluation(other) if other else None, args.design, args.draws)
        text = json.dumps(report, indent=1, allow_nan=False)
        part_b_eval.write_text(output, text, what="The report")  # Only a complete, valid report gets here.
    except ValidationError as error:
        return _print_invalid(error)
    except (ValueError, OSError) as error:
        raise SystemExit("REFUSED: {}".format(error))
    formatted = format_track3 if args.track3 else format_s4_pilot if args.s4_pilot else format_report
    print(formatted(report))
    print("Written to", output)
    if args.track3 or args.s4_pilot:
        return 0
    needs_verdict = report["purpose"] not in DESCRIPTIVE_PURPOSES
    return 1 if needs_verdict and any(entry["not_inferential"] for entry in report["comparisons"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
