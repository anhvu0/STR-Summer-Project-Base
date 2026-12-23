"""Statistical protocol of Plan v3 (sections 4 and 5).

Seed blocks and frozen scenario lists, the stratum-weighted estimator with its
crossed bootstrap, outcome categories, Holm correction, power and guardrails.

Every difference is "candidate minus reference" in seconds of capped mean cost, so
negative is better.

    python -m tools.stats_protocol --blocks DEV-cal DEV --output frozen_seeds.json
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats

from core.demand_manifest import (
    STRATA, STRATUM_L_1F, STRATUM_L_2F, STRATUM_M, STRATUM_X, build_stratum_map, load_net,
)

DELTA_S = 15.0
MIN_CONFIRMATION_SEEDS = 5  # Fresh training seeds of the finalist, see section 5.
PRIMARY_STRATA = (STRATUM_L_2F, STRATUM_L_1F, STRATUM_M)
# Eligible destinations per stratum on simple_nyc. Demand draws them uniformly.
NYC_WEIGHTS = {STRATUM_L_2F: 28 / 123, STRATUM_L_1F: 14 / 123, STRATUM_M: 81 / 123}
_NORMAL = NormalDist()


# --------------------------------------------------------------------------
# Seed blocks
# --------------------------------------------------------------------------
class SeedBlock(NamedTuple):
    name: str
    first: int
    last: int  # Inclusive.

    @property
    def seeds(self) -> range:
        return range(self.first, self.last + 1)


SEED_BLOCKS: Dict[str, SeedBlock] = {b.name: b for b in (
    SeedBlock("TRAIN", 20000, 24999),
    SeedBlock("DEV-cal", 30000, 30199),
    SeedBlock("DEV", 30200, 30999),
    SeedBlock("VAL-select", 31000, 31999),
    SeedBlock("VAL-compare", 32000, 33999),
    SeedBlock("DEV-ext", 34000, 34999),
    SeedBlock("TEST", 40000, 44999),
)}
# Seeds that earlier work has already looked at.
USED_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (0, 149), (4010, 4019), (6000, 6029), (7000, 7399), (8000, 8199))

NATURAL = "natural"  # Quota filled in seed order with any stratum except X.
DEFAULT_QUOTAS: Dict[str, Dict[str, int]] = {
    "DEV-cal": {NATURAL: 20},
    "DEV": {STRATUM_L_2F: 16, STRATUM_L_1F: 8, STRATUM_M: 36},
    "DEV-ext": {STRATUM_L_2F: 16, STRATUM_L_1F: 8, STRATUM_M: 36},
    "VAL-select": {NATURAL: 40},
    "VAL-compare": {STRATUM_L_2F: 27, STRATUM_L_1F: 13, STRATUM_M: 60},
    "TEST": {STRATUM_L_2F: 80, STRATUM_L_1F: 40, STRATUM_M: 280, STRATUM_X: 10},
}


def validate_seed_blocks(blocks: Iterable[SeedBlock] = tuple(SEED_BLOCKS.values())) -> None:
    """Raise if two blocks overlap or a block contains a used seed."""
    ranges = [(b.first, b.last, b.name) for b in blocks]
    ranges += [(first, last, "used seeds") for first, last in USED_SEED_RANGES]
    ranges.sort()
    for (first, last, name), (next_first, _, next_name) in zip(ranges, ranges[1:]):
        if next_first <= last:
            raise ValueError("Seed ranges overlap: {} and {}".format(name, next_name))
    if any(last < first for first, last, _ in ranges):
        raise ValueError("A seed range is empty")


def block_of_seed(seed: int) -> Optional[str]:
    return next((b.name for b in SEED_BLOCKS.values() if b.first <= int(seed) <= b.last), None)


class SeedProtocolError(ValueError):
    """A scenario seed is used for something its block does not allow."""


def refuse_test_seeds(seeds: Iterable[int], where: str) -> None:
    """Only ``eval_suite.py`` may open the TEST block, because it records the opening."""
    found = [int(s) for s in seeds if block_of_seed(s) == "TEST"]
    if found:
        raise SeedProtocolError("{} must not use TEST seeds, got {}. Use eval_suite.py --open-test-block.".format(
            where, found[:5]))


def require_scenarios(seeds: Sequence[int], block: str, classify: Callable[[int], "ScenarioInfo"],
                      all_strata: bool = False) -> Dict[int, str]:
    """Stratum per seed, after checking the block, that X is absent and, optionally, that
    every primary stratum is present."""
    if not seeds:
        raise SeedProtocolError("No {} seeds given".format(block))
    outside = [int(s) for s in seeds if block_of_seed(s) != block]
    if outside:
        used = [s for s in outside if any(a <= s <= b for a, b in USED_SEED_RANGES)]
        raise SeedProtocolError("Seeds {} are not in {}{}".format(
            outside[:5], block, "; earlier work already used {}".format(used[:5]) if used else ""))
    if len(set(seeds)) != len(seeds):
        raise SeedProtocolError("Duplicate {} seeds".format(block))
    strata = {int(s): classify(s).stratum for s in seeds}
    degenerate = [s for s, stratum in strata.items() if stratum == STRATUM_X]
    if degenerate:
        raise SeedProtocolError("Seeds {} are in stratum X".format(degenerate[:5]))
    missing = [h for h in PRIMARY_STRATA if h not in strata.values()]
    if all_strata and missing:
        raise SeedProtocolError("{} seeds have no scenario in strata {}".format(block, missing))
    return strata


def train_roster(classify: Callable[[int], "ScenarioInfo"]) -> Tuple[int, ...]:
    """Every TRAIN seed outside stratum X, in ascending order."""
    return tuple(s for s in SEED_BLOCKS["TRAIN"].seeds if classify(s).stratum != STRATUM_X)


def training_permutation(roster: Sequence[int], training_seed: int) -> Tuple[int, ...]:
    """The order in which one training seed visits the roster."""
    from core.provenance import derive_stream_seed
    rng = np.random.default_rng(derive_stream_seed(int(training_seed), "train-roster"))
    return tuple(int(roster[i]) for i in rng.permutation(len(roster)))


def stratified_mean(values: Iterable[Tuple[str, float]], weights: Mapping[str, float] = NYC_WEIGHTS,
                    renormalize_missing: bool = False) -> float:
    """Weighted mean of (stratum, value) pairs: the point estimate of the primary endpoint."""
    groups: Dict[str, List[float]] = defaultdict(list)
    for stratum, value in values:
        groups[stratum].append(float(value))
    unknown = set(groups) - set(weights)
    if unknown:
        raise ValueError("Strata without a weight: {}".format(sorted(unknown)))
    present = [h for h in weights if groups[h]]
    if not present or (len(present) < len(weights) and not renormalize_missing):
        raise ValueError("No data for strata {}".format([h for h in weights if h not in present]))
    total = sum(weights[h] for h in present)
    return float(sum(weights[h] / total * np.mean(groups[h]) for h in present))


# --------------------------------------------------------------------------
# Opening of the TEST block
# --------------------------------------------------------------------------
def opened_test_blocks(path) -> List[Dict[str, Any]]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))["openings"] if path.exists() else []


def validate_new_test_block(first: int, last: int) -> SeedBlock:
    """A replacement TEST block: outside every known block and every used seed."""
    block = SeedBlock("TEST-{}-{}".format(first, last), int(first), int(last))
    validate_seed_blocks([*SEED_BLOCKS.values(), block])
    return block


def record_test_opening(path, block: SeedBlock, details: Mapping[str, Any]) -> Dict[str, Any]:
    """Record that ``block`` is being opened, before its first run. Refuses a second time.

    The record is never removed. More data after an opening needs a new seed block, see
    ``validate_new_test_block``.
    """
    from datetime import datetime, timezone
    path = Path(path)
    openings = opened_test_blocks(path)
    for old in openings:
        if block.first <= old["last"] and old["first"] <= block.last:
            raise SeedProtocolError(
                "Seeds {}-{} were already opened at {} (see {}). A second look needs a new seed block.".format(
                    old["first"], old["last"], old["opened_at"], path))
    entry = {"block": block.name, "first": block.first, "last": block.last,
             "opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "details": dict(details)}
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"openings": openings + [entry]}, indent=1)
    if openings:
        temporary = path.with_name(path.name + ".new")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    else:
        with open(path, "x", encoding="utf-8") as handle:  # Fails if another process was first.
            handle.write(payload)
    return entry


def training_seed_pool(training_seed: int, size: int = 500) -> range:
    """Scenario seeds that training seed k may use: 500 seeds from 20000 + 500k."""
    block = SEED_BLOCKS["TRAIN"]
    first = block.first + size * int(training_seed)
    if training_seed < 0 or first + size - 1 > block.last:
        raise ValueError("training_seed {} is outside the TRAIN block".format(training_seed))
    return range(first, first + size)


class ScenarioInfo(NamedTuple):
    destination: str
    stratum: str


def pattern2_classifier(net_or_path) -> Callable[[int], ScenarioInfo]:
    """seed -> destination and stratum of a pattern 2 scenario, without SUMO.

    Repeats the generator's draw: the first random destination that some spawn edge
    can reach. It must follow generate_vehicles(pattern=2, exclude_same_edge=True);
    a test compares both.
    """
    from core.demand_manifest import eligible_destinations, eligible_origins, build_feeder_map, edges_reaching
    net = load_net(net_or_path)
    strata, feeders = build_stratum_map(net), build_feeder_map(net)
    eligible, origins = set(eligible_destinations(net, feeders)), set(eligible_origins(net))
    # random.choice depends on the order, which is that of the network file.
    destinations = [e.getID() for e in net.getEdges() if e.getID() in eligible]

    def classify(seed: int) -> ScenarioInfo:
        rng = random.Random(int(seed))
        for _ in range(500):
            destination = rng.choice(destinations)
            if (edges_reaching(destination, feeders) & origins) - {destination}:
                return ScenarioInfo(destination, strata[destination])
        raise ValueError("Seed {} has no reachable destination".format(seed))

    return classify


@dataclass(frozen=True)
class FrozenSeeds:
    """Scenario seeds chosen before any run."""
    blocks: Mapping[str, Tuple[Tuple[int, str, str], ...]]  # name -> (seed, destination, stratum)
    net_sha256: Optional[str] = None

    def seeds(self, block: str, strata: Optional[Iterable[str]] = None) -> List[int]:
        wanted = None if strata is None else set(strata)
        return [seed for seed, _, stratum in self.blocks[block] if wanted is None or stratum in wanted]

    def to_dict(self) -> Dict[str, Any]:
        return {"net_sha256": self.net_sha256,
                "blocks": {name: [list(row) for row in rows] for name, rows in sorted(self.blocks.items())}}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()

    def save(self, path) -> str:
        """Write once. A frozen list is never overwritten."""
        digest = self.sha256()
        with open(path, "x", encoding="utf-8") as handle:
            json.dump(dict(self.to_dict(), sha256=digest), handle, indent=1)
        return digest

    @classmethod
    def load(cls, path) -> "FrozenSeeds":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        frozen = cls({name: tuple((int(s), d, h) for s, d, h in rows) for name, rows in payload["blocks"].items()},
                     payload["net_sha256"])
        if frozen.sha256() != payload["sha256"]:
            raise ValueError("{} does not match its stored hash".format(path))
        return frozen


def freeze_seeds(
    classify: Callable[[int], ScenarioInfo],
    quotas: Mapping[str, Mapping[str, int]] = DEFAULT_QUOTAS,
    net_sha256: Optional[str] = None,
) -> FrozenSeeds:
    """Fill rule: go through each block in ascending order, take the first N per stratum."""
    validate_seed_blocks()
    result = {}
    for name, quota in quotas.items():
        unknown = set(quota) - set(STRATA) - {NATURAL}
        if unknown or (NATURAL in quota and len(quota) > 1):
            raise ValueError("Invalid quota for {}: {}".format(name, dict(quota)))
        left, rows = dict(quota), []
        for seed in SEED_BLOCKS[name].seeds:
            if not any(left.values()):
                break
            destination, stratum = classify(seed)
            key = NATURAL if NATURAL in left and stratum != STRATUM_X else stratum
            if left.get(key, 0) > 0:
                left[key] -= 1
                rows.append((seed, destination, stratum))
        if any(left.values()):
            raise ValueError("Block {} has too few seeds, still missing {}".format(name, left))
        result[name] = tuple(rows)
    return FrozenSeeds(result, net_sha256)


# --------------------------------------------------------------------------
# Estimator and intervals
# --------------------------------------------------------------------------
class PairedDifference(NamedTuple):
    """Candidate minus reference for one scenario, one training seed and one SUMO seed."""
    difference: float
    stratum: str
    destination: str
    scenario: Any
    train_seed: Any = 0
    sumo_seed: Any = 0


@dataclass(frozen=True)
class StratifiedEstimate:
    estimate: float
    lower: float
    upper: float
    p_value: float  # Two-sided, from the bootstrap.
    confidence: float
    stratum_means: Mapping[str, float]
    stratum_scenarios: Mapping[str, int]
    stratum_destinations: Mapping[str, int]
    weights: Mapping[str, float]
    train_seed_means: Mapping[Any, float]
    stress_mean: Optional[float]  # Stratum X, never part of the estimate.
    stress_scenarios: int
    warnings: Tuple[str, ...]
    draws: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        payload = {k: v for k, v in self.__dict__.items() if k != "draws"}
        payload["train_seed_means"] = {str(k): v for k, v in self.train_seed_means.items()}
        return payload


def _stratum_table(records: Sequence[PairedDifference], train_seeds: Sequence[Any]):
    """(scenario means [train seed, scenario], destination index per scenario, destinations)."""
    values: Dict[Tuple[Any, Any], List[float]] = defaultdict(list)
    destination_of: Dict[Any, str] = {}
    for record in records:
        if destination_of.setdefault(record.scenario, record.destination) != record.destination:
            raise ValueError("Scenario {!r} has two destinations".format(record.scenario))
        values[(record.train_seed, record.scenario)].append(float(record.difference))
    scenarios = sorted(destination_of, key=str)
    missing = [(k, j) for k in train_seeds for j in scenarios if (k, j) not in values]
    if missing:
        raise ValueError("Incomplete design, e.g. no result for (train seed, scenario) {}".format(missing[0]))
    table = np.array([[np.mean(values[(k, j)]) for j in scenarios] for k in train_seeds])
    destinations = sorted(set(destination_of.values()))
    return table, np.array([destinations.index(destination_of[j]) for j in scenarios]), destinations


def stratified_estimate(
    records: Iterable[PairedDifference],
    weights: Mapping[str, float] = NYC_WEIGHTS,
    draws: int = 10000,
    confidence: float = 0.95,
    seed: int = 0,
    renormalize_missing: bool = False,
) -> StratifiedEstimate:
    """sum over strata of weight x mean difference, with a crossed bootstrap interval.

    SUMO seeds are averaged first; they are repeats of a scenario and not new
    evidence. Each draw resamples training seeds (shared by all strata) and, inside
    each stratum, whole destinations, because scenarios with the same destination
    share its bottleneck.

    A missing stratum is an error, unless ``renormalize_missing`` accepts an
    estimate for the remaining strata only.
    """
    records = [PairedDifference(*r) for r in records]
    if any(not math.isfinite(r.difference) for r in records):
        raise ValueError("Differences must be finite")
    if STRATUM_X in weights:
        raise ValueError("Stratum X is not part of the primary estimand")
    unknown = {r.stratum for r in records} - set(weights) - {STRATUM_X}
    if unknown:
        raise ValueError("Records have strata without a weight: {}".format(sorted(unknown)))
    by_stratum = {h: [r for r in records if r.stratum == h] for h in weights}
    absent = [h for h, rows in by_stratum.items() if not rows]
    if absent and (not renormalize_missing or len(absent) == len(by_stratum)):
        raise ValueError("No data for strata {}".format(absent))
    present = [h for h in weights if h not in absent]
    total = sum(weights[h] for h in present)
    used = {h: weights[h] / total for h in present}

    train_seeds = sorted({r.train_seed for h in present for r in by_stratum[h]}, key=str)
    rng = np.random.default_rng(seed)
    k = len(train_seeds)
    seed_counts = rng.multinomial(k, np.full(k, 1.0 / k), size=draws)
    warnings = ["strata without data: {}".format(absent)] if absent else []
    if 1 < k < 9:
        warnings.append("few training seeds: also check seed_t_interval()")

    estimate, sampled, per_seed = 0.0, np.zeros(draws), np.zeros(k)
    means, sizes, clusters = {}, {}, {}
    for h in present:
        table, cluster, destinations = _stratum_table(by_stratum[h], train_seeds)
        count = len(destinations)
        sums = np.zeros((k, count))
        np.add.at(sums.T, cluster, table.T)
        size = np.bincount(cluster, minlength=count)
        cluster_counts = rng.multinomial(count, np.full(count, 1.0 / count), size=draws)
        resampled = np.einsum("bk,kc,bc->b", seed_counts, sums, cluster_counts, optimize=True)
        sampled += used[h] * resampled / (k * (cluster_counts @ size))
        means[h], sizes[h], clusters[h] = float(table.mean()), table.shape[1], count
        estimate += used[h] * means[h]
        per_seed += used[h] * table.mean(axis=1)
        if count < 2:
            warnings.append("stratum {} has one destination, so its variance is not included".format(h))

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(sampled, [tail, 1.0 - tail])
    # +1 keeps the p-value above zero with a finite number of draws.
    p_value = min(1.0, 2.0 * (1 + min((sampled >= 0).sum(), (sampled <= 0).sum())) / (draws + 1))
    stress = [r for r in records if r.stratum == STRATUM_X]
    stress_scenarios: Dict[Any, List[float]] = defaultdict(list)
    for r in stress:
        stress_scenarios[r.scenario].append(r.difference)
    return StratifiedEstimate(
        estimate=float(estimate), lower=float(lower), upper=float(upper), p_value=float(p_value),
        confidence=confidence, stratum_means=means, stratum_scenarios=sizes, stratum_destinations=clusters,
        weights=used, train_seed_means=dict(zip(train_seeds, map(float, per_seed))),
        stress_mean=float(np.mean([np.mean(v) for v in stress_scenarios.values()])) if stress else None,
        stress_scenarios=len(stress_scenarios), warnings=tuple(warnings), draws=sampled)


def seed_t_interval(seed_means: Sequence[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """(mean, lower, upper) over K training-seed means.

    The bootstrap is too narrow for small K, so a TEST claim needs both intervals to
    exclude zero.
    """
    values = np.asarray(seed_means, float)
    if len(values) < 2:
        raise ValueError("A t interval needs at least two training seeds")
    half = scipy_stats.t.ppf(0.5 + confidence / 2.0, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


# --------------------------------------------------------------------------
# Outcome categories
# --------------------------------------------------------------------------
BETTER = "BETTER"
WORSE = "WORSE"
EQUIVALENT = "EQUIVALENT"
REPLANNER_NONINFERIOR = "REPLANNER_NONINFERIOR"
UNRESOLVED = "UNRESOLVED"
CATEGORIES = (BETTER, WORSE, EQUIVALENT, REPLANNER_NONINFERIOR, UNRESOLVED)


def classify_outcome(lower: float, upper: float, delta: float = DELTA_S) -> str:
    """Category of the interval [lower, upper] of "learner minus replanner".

    The first match wins, so the categories are exclusive and exhaustive.
    REPLANNER_NONINFERIOR needs ``lower > -delta``: the learner is not better by a
    margin that matters. It says nothing about how much worse the learner may be.
    UNRESOLVED means more data is needed and is never evidence of equivalence.
    """
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise ValueError("Invalid interval [{}, {}]".format(lower, upper))
    if not delta > 0:
        raise ValueError("delta must be positive")
    if upper < 0:
        return BETTER
    if lower > 0:
        return WORSE
    if lower > -delta and upper < delta:
        return EQUIVALENT
    if lower > -delta:
        return REPLANNER_NONINFERIOR
    return UNRESOLVED


# --------------------------------------------------------------------------
# Multiple testing
# --------------------------------------------------------------------------
def holm_bonferroni(p_values: Mapping[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Holm step-down correction: name -> adjusted p-value and rejection."""
    if any(not 0.0 <= p <= 1.0 for p in p_values.values()):
        raise ValueError("p-values must be in [0, 1]")
    adjusted, running = {}, 0.0
    ordered = sorted(p_values, key=lambda name: (p_values[name], name))
    for index, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - index) * p_values[name]))
        adjusted[name] = running
    return {name: {"p": p_values[name], "p_adjusted": adjusted[name], "reject": adjusted[name] <= alpha}
            for name in p_values}


# --------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------
class StratumPlan(NamedTuple):
    weight: float
    sigma: float  # Standard deviation of the paired difference between scenarios.
    scenarios: int
    destinations: Optional[int] = None  # None: every scenario has its own destination.
    intraclass_correlation: float = 0.0

    @property
    def design_effect(self) -> float:
        """Variance inflation because scenarios share destinations."""
        if self.destinations is None:
            return 1.0
        per_cluster = max(self.scenarios / self.destinations, 1.0)
        return 1.0 + (per_cluster - 1.0) * self.intraclass_correlation


@dataclass(frozen=True)
class PowerPlan:
    """Normal-approximation power for a two-sided test of the weighted estimate.

    SE^2 = sigma_train^2 / K + sum of w^2 sigma^2 x design effect / n. Use
    ``training_seeds=None`` when two fixed policies are compared.
    """
    strata: Mapping[str, StratumPlan]
    training_seeds: Optional[int] = None
    sigma_train: float = 13.8
    alpha: float = 0.05

    @property
    def standard_error(self) -> float:
        variance = sum((s.weight * s.sigma) ** 2 * s.design_effect / s.scenarios for s in self.strata.values())
        if self.training_seeds is not None:
            variance += self.sigma_train ** 2 / self.training_seeds
        return math.sqrt(variance)

    def power(self, effect: float) -> float:
        shift = abs(effect) / self.standard_error
        critical = _NORMAL.inv_cdf(1.0 - self.alpha / 2.0)
        return _NORMAL.cdf(shift - critical) + _NORMAL.cdf(-shift - critical)

    def minimum_detectable_effect(self, power: float = 0.8) -> float:
        return (_NORMAL.inv_cdf(1.0 - self.alpha / 2.0) + _NORMAL.inv_cdf(power)) * self.standard_error

    def scenario_scale_for(self, effect: float, power: float = 0.8) -> Optional[float]:
        """Factor on all scenario counts that reaches ``power``, or None if no number
        of scenarios can, because training-seed variance alone is too large.

        The number of destinations stays fixed: a map has only so many.
        """
        if self.scaled(1e9).power(effect) < power:
            return None
        low, high = 0.0, 1.0
        while self.scaled(high).power(effect) < power:
            high *= 2.0
        for _ in range(60):
            middle = (low + high) / 2.0
            low, high = (low, middle) if self.scaled(middle).power(effect) >= power else (middle, high)
        return high

    def scaled(self, factor: float) -> "PowerPlan":
        strata = {name: s._replace(scenarios=s.scenarios * factor) for name, s in self.strata.items()}
        return PowerPlan(strata, self.training_seeds, self.sigma_train, self.alpha)


# --------------------------------------------------------------------------
# Guardrails
# --------------------------------------------------------------------------
class GuardrailMargin(NamedTuple):
    margin: float
    relative: bool = False  # Margin is a share of the reference mean.


GUARDRAIL_MARGINS: Dict[str, GuardrailMargin] = {
    "stalled_veh_s": GuardrailMargin(0.05, relative=True),
    "p90": GuardrailMargin(30.0),
    "bg_delay": GuardrailMargin(15.0),
    "teleports": GuardrailMargin(1.0),
    "unfinished": GuardrailMargin(0.005),
}
PASSED = "PASSED"
FAILED = "FAILED"
NOT_ESTABLISHED = "NOT_ESTABLISHED"


def check_guardrails(
    estimates: Mapping[str, StratifiedEstimate],
    reference_means: Optional[Mapping[str, float]] = None,
    primary: Optional[StratifiedEstimate] = None,
    sensitivities: Optional[Mapping[str, StratifiedEstimate]] = None,
    margins: Mapping[str, GuardrailMargin] = GUARDRAIL_MARGINS,
    alpha: float = 0.05,
    seed_t_upper: Optional[float] = None,
    matched_reference_verified: bool = False,
    fresh_confirmation_seeds_verified: Optional[bool] = None,
) -> Dict[str, Any]:
    """Non-inferiority of every safety metric, and whether superiority may be claimed.

    ``estimates`` maps each metric to its "candidate minus reference" estimate; higher
    is worse for all of them. PASSED needs a one-sided Holm-corrected test against
    the margin. FAILED means the interval lies above the margin. Anything else,
    including a metric without data, is NOT_ESTABLISHED and does not pass.

    ``sensitivities`` needs TS1 and TS2 once ``primary`` is given. The sign survives if
    both point estimates have the sign of the primary one; ``s11_passed`` says only
    that. ``claim_allowed`` is the unrestricted statement "the learner is better" and
    needs all of:

    * the primary interval below zero, and TS1 and TS2 estimates below zero;
    * the t interval over training seeds below zero. ``seed_t_upper`` is its upper end,
      computed from ``primary`` if that has several training seeds and none is given;
    * every guardrail PASSED;
    * ``matched_reference_verified``: the reference had the learner's F2/F3 rules;
    * ``fresh_confirmation_seeds_verified``, unless it is None (not assessed).

    ``claim_blockers`` lists what is missing.
    """
    unknown = set(estimates) - set(margins)
    if unknown:
        raise ValueError("No margin for {}".format(sorted(unknown)))
    limits, p_values = {}, {}
    for name, estimate in estimates.items():
        rule = margins[name]
        if rule.relative and name not in (reference_means or {}):
            raise ValueError("{} has a relative margin and needs a reference mean".format(name))
        limits[name] = rule.margin * reference_means[name] if rule.relative else rule.margin
        draws = estimate.draws
        p_values[name] = float((1 + (draws >= limits[name]).sum()) / (len(draws) + 1))
    # Metrics without data stay in the family, so leaving one out cannot help the others.
    corrected = holm_bonferroni({name: p_values.get(name, 1.0) for name in margins}, alpha)

    results = {}
    for name in margins:
        if name not in estimates:
            results[name] = {"status": NOT_ESTABLISHED, "reason": "no data"}
            continue
        estimate, limit = estimates[name], limits[name]
        if corrected[name]["reject"] and estimate.estimate < limit:
            status = PASSED
        else:
            status = FAILED if estimate.lower > limit else NOT_ESTABLISHED
        results[name] = {"status": status, "estimate": estimate.estimate, "lower": estimate.lower,
                         "upper": estimate.upper, "margin": limit, "p_adjusted": corrected[name]["p_adjusted"]}

    signs: Dict[str, bool] = {}
    if primary is not None:
        missing = {"TS1", "TS2"} - set(sensitivities or {})
        if missing:
            raise ValueError("Missing teleport sensitivities: {}".format(sorted(missing)))
        for name in ("TS1", "TS2"):
            signs[name] = bool(np.sign(sensitivities[name].estimate) == np.sign(primary.estimate))
    guardrails_passed = all(r["status"] == PASSED for r in results.values())
    if seed_t_upper is None and primary is not None and len(primary.train_seed_means) > 1:
        seed_t_upper = seed_t_interval(list(primary.train_seed_means.values()))[2]
    requirements = {
        "primary interval below zero": primary is not None and primary.upper < 0,
        "training-seed t interval below zero": seed_t_upper is None or seed_t_upper < 0,
        "TS1 estimate below zero": primary is not None and sensitivities["TS1"].estimate < 0,
        "TS2 estimate below zero": primary is not None and sensitivities["TS2"].estimate < 0,
        "all guardrails passed": guardrails_passed,
        "matched reference verified": bool(matched_reference_verified),
        "fresh confirmation seeds verified": fresh_confirmation_seeds_verified in (None, True),
    }
    return {
        "guardrails": results,
        "sign_survives": signs,
        "all_guardrails_passed": guardrails_passed,
        "any_guardrail_failed": any(r["status"] == FAILED for r in results.values()),
        "s11_passed": bool(signs) and all(signs.values()),
        "seed_t_upper": seed_t_upper,
        "claim_allowed": all(requirements.values()),
        "claim_blockers": [name for name, met in requirements.items() if not met],
        # Not blockers, because the caller did not provide them, but a claim needs them too.
        "claim_not_assessed": [name for name, value in (
            ("training-seed t interval", seed_t_upper),
            ("fresh confirmation seeds", fresh_confirmation_seeds_verified)) if value is None],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the scenario seeds of evaluation blocks.")
    parser.add_argument("--net", default="configurations/maps/simple_nyc.net.xml")
    parser.add_argument("--blocks", nargs="+", choices=sorted(DEFAULT_QUOTAS), default=sorted(DEFAULT_QUOTAS))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    from core.provenance import sha256_file
    frozen = freeze_seeds(pattern2_classifier(args.net), {b: DEFAULT_QUOTAS[b] for b in args.blocks},
                          sha256_file(args.net))
    digest = frozen.save(args.output)
    for name, rows in frozen.blocks.items():
        print(name, dict(Counter(stratum for _, _, stratum in rows)),
              "{} destinations".format(len({destination for _, destination, _ in rows})))
    print("sha256", digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
