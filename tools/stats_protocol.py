"""Statistical protocol of Plan v3 (sections 4 and 5).

Seed blocks and frozen scenario lists, the stratum-weighted estimator with its
crossed bootstrap, outcome categories, Holm correction, power and guardrails.

Every difference is "candidate minus reference" in seconds of capped mean cost, so
negative is better.

    python -m tools.stats_protocol --blocks DEV-cal DEV --output frozen_seeds.json
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import secrets
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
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
# Pattern 3 scenarios of stage S4 (T3_MIX, Plan v3). Kept apart from SEED_BLOCKS, whose blocks are for pattern 2.
PATTERN3_SEED_POOLS: Dict[str, SeedBlock] = {b.name: b for b in (
    SeedBlock("P3-TRAIN-H1", 25000, 26999),
    SeedBlock("P3-TRAIN-H2", 27000, 27999),
    SeedBlock("P3-TRAIN-H0", 28000, 28499),
    SeedBlock("P3-PILOT-TRAIN-H1", 28500, 28749),
    SeedBlock("P3-PILOT-TRAIN-H2", 28750, 28999),
    SeedBlock("P3-SELECT-H1", 29000, 29099),
    SeedBlock("P3-SELECT-H2", 29100, 29199),
    SeedBlock("P3-SELECT-H0", 29200, 29299),
    SeedBlock("P3-SPARE-1", 29300, 29399),  # No use is allowed for the spare ones.
    SeedBlock("P3-PILOT-GATE-H1", 29400, 29449),
    SeedBlock("P3-PILOT-GATE-H2", 29450, 29499),
    SeedBlock("P3-SPARE-2", 29500, 29999),
)}
# Seeds that earlier work has already looked at.
USED_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (0, 149), (4010, 4019), (6000, 6029), (7000, 7399), (8000, 8199))
# TEST seeds whose results are known. Nothing may use them again, whatever a lock file says.
SPENT_TEST_RANGES: Tuple[Tuple[int, int], ...] = ((40000, 44999),)
# Kept for the one confirmation campaign of Part B, which records its opening in PART_B_TEST_LOCK.
# Always refused without the authorization of that campaign, see require_authorized_batches.
RESERVED_TEST_RANGES: Tuple[Tuple[int, int], ...] = ((50000, 59999),)
_CONFIGURATIONS = Path(__file__).resolve().parent.parent / "configurations"
FROZEN_TEST_LOCK = _CONFIGURATIONS / "TEST_BLOCK_OPENED.json"  # Read-only for ever.
PART_B_TEST_LOCK = _CONFIGURATIONS / "TEST_BLOCK_OPENED_PART_B.json"
KNOWN_TEST_LOCKS: Tuple[Path, ...] = (FROZEN_TEST_LOCK, PART_B_TEST_LOCK)

NATURAL = "natural"  # Quota filled in seed order with any stratum except X.
DEFAULT_QUOTAS: Dict[str, Dict[str, int]] = {
    "DEV-cal": {NATURAL: 20},
    "DEV": {STRATUM_L_2F: 16, STRATUM_L_1F: 8, STRATUM_M: 36},
    "DEV-ext": {STRATUM_L_2F: 16, STRATUM_L_1F: 8, STRATUM_M: 36},
    "VAL-select": {NATURAL: 40},
    "VAL-compare": {STRATUM_L_2F: 27, STRATUM_L_1F: 13, STRATUM_M: 60},
    "TEST": {STRATUM_L_2F: 80, STRATUM_L_1F: 40, STRATUM_M: 280, STRATUM_X: 10},
}


def allocated_blocks() -> Tuple[SeedBlock, ...]:
    """Every range that has a purpose, for pattern 2 and pattern 3."""
    return (*SEED_BLOCKS.values(), *PATTERN3_SEED_POOLS.values())


def validate_seed_blocks(blocks: Optional[Iterable[SeedBlock]] = None) -> None:
    """Raise if two blocks overlap or a block contains a used seed. None: ``allocated_blocks()``."""
    ranges = [(b.first, b.last, b.name) for b in (allocated_blocks() if blocks is None else blocks)]
    ranges += [(first, last, "used seeds") for first, last in USED_SEED_RANGES]
    ranges.sort()
    for (first, last, name), (next_first, _, next_name) in zip(ranges, ranges[1:]):
        if next_first <= last:
            raise ValueError("Seed ranges overlap: {} and {}".format(name, next_name))
    if any(last < first for first, last, _ in ranges):
        raise ValueError("A seed range is empty")


def block_of_seed(seed: int) -> Optional[str]:
    refuse_negative_seeds([int(seed)], "A seed block")
    return next((b.name for b in SEED_BLOCKS.values() if b.first <= int(seed) <= b.last), None)


class SeedProtocolError(ValueError):
    """A scenario seed is used for something its block does not allow."""


def _in_ranges(seed: int, ranges: Iterable[Tuple[int, int]]) -> bool:
    return any(first <= int(seed) <= last for first, last in ranges)


def _overlaps(first: int, last: int, ranges: Iterable[Tuple[int, int]]) -> bool:
    return any(first <= end and start <= last for start, end in ranges)


def refuse_negative_seeds(seeds: Iterable[int], where: str) -> None:
    """``random.Random(-N)`` is ``random.Random(N)``, so -N is the scenario of N under another name."""
    negative = [s for s in seeds if s < 0]
    if negative:
        raise SeedProtocolError("{} must not use negative scenario seeds, got {}. They repeat the demand of the "
                                "positive ones.".format(where, negative[:5]))


def refuse_test_seeds(seeds: Iterable[int], where: str) -> None:
    """Refuse negative seeds, the TEST block and all spent and reserved TEST seeds, without exception.

    Only ``eval_suite.py`` may open a TEST block, because it records the opening.
    """
    seeds = [int(s) for s in seeds]
    refuse_closed_test_seeds(seeds, where)
    found = [s for s in seeds if block_of_seed(s) == "TEST"]
    if found:
        raise SeedProtocolError("{} must not use TEST seeds, got {}. Use eval_suite.py --open-test-block.".format(
            where, found[:5]))


def refuse_closed_test_seeds(seeds: Iterable[int], where: str, authorization: Optional["CampaignAuthorization"] = None,
                             batches: Sequence[Mapping[str, Any]] = (), whole_batches: bool = True) -> None:
    """Refuse negative seeds and the TEST seeds that no option can open.

    These are the spent ones, and the reserved ones without the ``authorization`` of a campaign
    that contains exactly ``batches``, see ``require_authorized_batches``. That the seeds were
    opened before is not enough. Seeds of any other TEST block are not checked here.
    """
    seeds = [int(s) for s in seeds]
    refuse_negative_seeds(seeds, where)
    spent = [s for s in seeds if _in_ranges(s, SPENT_TEST_RANGES)]
    if spent:
        raise SeedProtocolError("{} must not use TEST seeds that are spent, got {}. They can never be used "
                                "again.".format(where, spent[:5]))
    reserved = [s for s in seeds if _in_ranges(s, RESERVED_TEST_RANGES)]
    if not reserved:
        return
    if authorization is None:
        raise SeedProtocolError("{} must not use TEST seeds reserved for the confirmation of Part B, got {}".format(
            where, reserved[:5]))
    require_authorized_batches(authorization, batches, where, whole_batches)
    covered = {s for batch in batches for s in batch["scenarios"]}
    if not set(seeds) <= covered:
        raise SeedProtocolError("{}: reserved TEST seeds outside the authorized batches".format(where))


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


# --------------------------------------------------------------------------
# Pattern 3 pools and evaluation sets of stage S4
# --------------------------------------------------------------------------
def require_pool(seeds: Iterable[int], pool_name: str) -> Tuple[int, ...]:
    """The seeds, if all are different and in this pool of ``PATTERN3_SEED_POOLS``."""
    seeds = tuple(int(s) for s in seeds)
    refuse_test_seeds(seeds, "Pool {}".format(pool_name))
    if pool_name not in PATTERN3_SEED_POOLS:
        raise SeedProtocolError("Unknown pattern 3 pool {!r}".format(pool_name))
    if pool_name.startswith("P3-SPARE"):
        raise SeedProtocolError("{} is not for any use".format(pool_name))
    if not seeds:
        raise SeedProtocolError("No {} seeds given".format(pool_name))
    outside = [s for s in seeds if s not in PATTERN3_SEED_POOLS[pool_name].seeds]
    if outside:
        raise SeedProtocolError("Seeds {} are not in {}".format(outside[:5], pool_name))
    if len(set(seeds)) != len(seeds):
        raise SeedProtocolError("Duplicate {} seeds".format(pool_name))
    return seeds


def pattern3_permutation(pool_name: str, training_seed: int) -> Tuple[int, ...]:
    """The order in which one training seed visits a pattern 3 training pool."""
    from core.provenance import derive_stream_seed
    if "TRAIN" not in pool_name:
        raise SeedProtocolError("{} is not a training pool".format(pool_name))
    pool = require_pool(PATTERN3_SEED_POOLS[pool_name].seeds if pool_name in PATTERN3_SEED_POOLS else (), pool_name)
    rng = np.random.default_rng(derive_stream_seed(int(training_seed), "p3-roster:" + pool_name))
    return tuple(pool[i] for i in rng.permutation(len(pool)))


class EvaluationSet(NamedTuple):
    """Scenarios of one S4 evaluation: all of ``first`` to ``last``, or a frozen list inside that range."""
    name: str
    purpose: str  # The only purpose of tools/part_b_eval.py that may use it.
    first: int
    last: int
    listed_as: Optional[str] = None  # Key in runs_part_b/seed_sets.json.
    quota: Optional[Mapping[str, int]] = None  # Instead of a list: the first ones of each stratum.
    regime: Optional[str] = None  # None: any regime of pattern 3, or pattern 2.


_P2_QUOTA = {STRATUM_L_2F: 27, STRATUM_L_1F: 13, STRATUM_M: 60}
S4_SEED_SETS: Dict[str, EvaluationSet] = {s.name: s for s in (
    EvaluationSet("S4-PILOT-GATE-H1", "s4_pilot", 29400, 29419, regime="H1"),
    EvaluationSet("S4-PILOT-GATE-H2", "s4_pilot", 29450, 29469, regime="H2"),
    EvaluationSet("S4-SCREEN-P3", "s4_screen", 33200, 33239),
    EvaluationSet("S4-SCREEN-P2A", "s4_screen", 32000, 32153, "VAL_COMPARE"),
    EvaluationSet("S4-SCREEN-P2B", "s4_screen", 32400, 32515, "P2_300_REP"),
    EvaluationSet("S4-RETRY-P3", "s4_retry", 33040, 33079),
    EvaluationSet("S4-RETRY-P2", "s4_retry", 33700, 33850, "B2_REP"),
    EvaluationSet("S4-CONFIRM-P3", "s4_confirm", 33240, 33299),
    EvaluationSet("S4-CONFIRM-P2", "s4_confirm", 33400, 33538, quota=_P2_QUOTA),
)}
P2_SEED_LISTS = Path(__file__).resolve().parent.parent / "runs_part_b" / "seed_sets.json"
# Only an S4 seed set may use these. The two lists of P2A and P2B also belong to earlier stages.
_S4_ONLY = ("S4-SCREEN-P3", "S4-RETRY-P3", "S4-RETRY-P2", "S4-CONFIRM-P3", "S4-CONFIRM-P2")


def resolve_seed_set(name: str, seed_lists: Optional[Mapping[str, Sequence[int]]] = None,
                     classify: Optional[Callable[[int], "ScenarioInfo"]] = None) -> Tuple[int, ...]:
    """The seeds of an S4 evaluation set in ascending order, after checking them.

    ``seed_lists`` are those of ``runs_part_b/seed_sets.json``, which is read by default for a
    set that needs it. ``classify`` is needed for S4-CONFIRM-P2, and checks the strata of the
    other pattern 2 sets if given.
    """
    if name not in S4_SEED_SETS:
        raise SeedProtocolError("Unknown S4 seed set {!r}, expected one of {}".format(name, sorted(S4_SEED_SETS)))
    chosen = S4_SEED_SETS[name]
    seeds: Sequence[int] = range(chosen.first, chosen.last + 1)  # S4-CONFIRM-P2 is a part of this.
    if chosen.listed_as:
        if seed_lists is None:
            try:
                seed_lists = json.loads(P2_SEED_LISTS.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise SeedProtocolError("{} needs the lists in {}: {!r}".format(name, P2_SEED_LISTS, error))
        if chosen.listed_as not in seed_lists:
            raise SeedProtocolError("{}: there is no list {}".format(name, chosen.listed_as))
        seeds = sorted(int(s) for s in seed_lists[chosen.listed_as])
    # Before the classifier, which must not see a seed that this set may not use.
    refuse_test_seeds(seeds, name)
    if len(set(seeds)) != len(seeds):
        raise SeedProtocolError("Duplicate {} seeds".format(name))
    if chosen.regime:
        return require_pool(seeds, "P3-PILOT-GATE-" + chosen.regime)
    outside = [s for s in seeds if not chosen.first <= s <= chosen.last or block_of_seed(s) != "VAL-compare"]
    if outside:
        raise SeedProtocolError("{}: seeds {} are outside of {}-{} in VAL-compare".format(
            name, outside[:5], chosen.first, chosen.last))
    if chosen.listed_as:
        if len(seeds) != sum(_P2_QUOTA.values()):
            raise SeedProtocolError("{} has {} seeds, expected {}".format(name, len(seeds), sum(_P2_QUOTA.values())))
        if classify is not None and Counter(classify(s).stratum for s in seeds) != _P2_QUOTA:
            raise SeedProtocolError("{} does not have the strata {}".format(name, _P2_QUOTA))
    elif chosen.quota:
        if classify is None:
            raise SeedProtocolError("{} needs the classifier of the map".format(name))
        left, found = dict(chosen.quota), []
        for seed in seeds:
            stratum = classify(seed).stratum
            if left.get(stratum, 0) > 0:
                left[stratum] -= 1
                found.append(seed)
        if any(left.values()):
            raise SeedProtocolError("{} has too few seeds, still missing {}".format(name, left))
        seeds = found
    return tuple(seeds)


def validate_s4_seed_sets(seed_lists: Optional[Mapping[str, Sequence[int]]] = None,
                          classify: Optional[Callable[[int], "ScenarioInfo"]] = None) -> Dict[str, Tuple[int, ...]]:
    """Resolve every S4 set and check that no two share a seed.

    Without ``classify``, S4-CONFIRM-P2 counts with its whole range and is not in the result.
    """
    sets = {name: resolve_seed_set(name, seed_lists, classify) for name, chosen in S4_SEED_SETS.items()
            if classify is not None or not chosen.quota}
    ranges = {name: range(s.first, s.last + 1) for name, s in S4_SEED_SETS.items() if name not in sets}
    owner: Dict[int, str] = {}
    for name, seeds in {**sets, **ranges}.items():
        for seed in seeds:
            if owner.setdefault(seed, name) != name:
                raise SeedProtocolError("Seed {} is in {} and in {}".format(seed, owner[seed], name))
    return sets


def refuse_s4_seeds(seeds: Iterable[int], where: str) -> None:
    """Refuse the pattern 3 pools and the evaluation ranges that only S4 may use."""
    for seed in map(int, seeds):
        found = [b.name for b in PATTERN3_SEED_POOLS.values() if seed in b.seeds]
        found += [name for name in _S4_ONLY if S4_SEED_SETS[name].first <= seed <= S4_SEED_SETS[name].last]
        if found:
            raise SeedProtocolError("{} must not use seed {}, which is kept for {}".format(where, seed, found[0]))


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


def _refuse_opened(first: int, last: int, extra_lock=None) -> None:
    """Refuse seeds that any known lock file, or ``extra_lock``, records as opened."""
    paths = {Path(p).resolve() for p in (*KNOWN_TEST_LOCKS, *([extra_lock] if extra_lock else []))}
    for path in sorted(paths):
        for old in opened_test_blocks(path):
            if _overlaps(first, last, [(old["first"], old["last"])]):
                raise SeedProtocolError(
                    "Seeds {}-{} were already opened at {} (see {}). A second look needs a new seed block.".format(
                        old["first"], old["last"], old["opened_at"], path))


# --------------------------------------------------------------------------
# Authorization of the reserved TEST seeds
# --------------------------------------------------------------------------
class CampaignAuthorization(NamedTuple):
    """What the runs of an opened campaign must present. No command-line option creates one.

    ``secret`` exists only in the process that opened the campaign: the lock file has its hash.
    """
    campaign_id: str
    digest: str
    secret: str = ""

    def __repr__(self) -> str:  # The secret must not reach a log.
        return "CampaignAuthorization({!r}, {!r})".format(self.campaign_id, self.digest)


def campaign_digest(campaign: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(campaign, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def authorization_of(entry: Mapping[str, Any]) -> CampaignAuthorization:
    """The authorization that belongs to what ``record_test_opening`` returned.

    An entry that was read from the lock file is refused, because it has no secret.
    """
    if not entry.get("authorization_secret"):
        raise SeedProtocolError("Reserved TEST seeds are authorized only by what record_test_opening returned, not by "
                                "an entry of the lock file")
    return CampaignAuthorization(
        entry["campaign"]["campaign_id"], entry["campaign_digest"], entry["authorization_secret"])


def _check_campaign(campaign: Any, first: int, last: int) -> Dict[str, Any]:
    """A campaign is ``{"campaign_id", "batches"}``, with batches from ``eval_suite.campaign_batches``."""
    if not isinstance(campaign, Mapping) or set(campaign) != {"campaign_id", "batches"}:
        raise SeedProtocolError("Reserved TEST seeds need an explicit campaign with its ID and batches")
    if not isinstance(campaign["campaign_id"], str) or not campaign["campaign_id"] or not campaign["batches"]:
        raise SeedProtocolError("A campaign needs an ID and at least one batch")
    for batch in campaign["batches"]:
        if set(batch) != {"settings", "scenarios", "run_ids"} or not {
                "arm", "pattern", "checkpoint_sha256"} <= set(batch["settings"]):
            raise SeedProtocolError("A batch needs its scenarios, run IDs, arm, pattern and checkpoint SHA-256")
        scenarios = batch["scenarios"]
        if not scenarios or list(scenarios) != sorted(set(scenarios)):
            raise SeedProtocolError("The scenarios of a batch must be distinct and in ascending order")
        if len(set(batch["run_ids"])) != len(batch["run_ids"]) or len(batch["run_ids"]) != len(scenarios):
            raise SeedProtocolError("Reserved TEST seeds: a batch needs a run ID of its own for each scenario")
        if scenarios[0] < first or scenarios[-1] > last:
            raise SeedProtocolError("The campaign has scenarios outside of the block {}-{}".format(first, last))
    settings = [json.dumps(batch["settings"], sort_keys=True) for batch in campaign["batches"]]
    if len(set(settings)) != len(settings):
        raise SeedProtocolError("Two batches of the campaign have the same settings")
    return json.loads(json.dumps(campaign, allow_nan=False))  # As it will be read from the lock file.


def require_authorized_batches(authorization: CampaignAuthorization, batches: Sequence[Mapping[str, Any]],
                               where: str, whole_batches: bool = True) -> None:
    """Check runs against the campaign that ``PART_B_TEST_LOCK`` records for this authorization.

    ``batches`` must describe the runs that are about to start, with hashes of the files as
    they are now. Each needs a recorded batch with the same settings and the same runs (scenario
    and run ID), or some of them if not ``whole_batches``: a worker process has only one run. It does not
    get the secret either, but must claim its run with a token, see ``claim_authorized_run``.
    """
    def refuse(reason):
        raise SeedProtocolError("{}: reserved TEST seeds are not authorized: {}".format(where, reason))

    if not isinstance(authorization, CampaignAuthorization):
        refuse("no campaign authorization, got a {}".format(type(authorization).__name__))
    entries = [e for e in opened_test_blocks(PART_B_TEST_LOCK)
               if (e.get("campaign") or {}).get("campaign_id") == authorization.campaign_id]
    if len(entries) != 1:
        refuse("campaign {!r} is recorded {} times in {}".format(
            authorization.campaign_id, len(entries), PART_B_TEST_LOCK))
    entry, = entries
    campaign = _check_campaign(entry["campaign"], entry["first"], entry["last"])
    if not authorization.digest == entry.get("campaign_digest") == campaign_digest(campaign):
        refuse("the digest is not that of campaign {!r}".format(authorization.campaign_id))
    if whole_batches and _sha256(authorization.secret) != entry.get("authorization_sha256"):
        refuse("the authorization was not made by the opening of campaign {!r}".format(authorization.campaign_id))
    if not batches:
        refuse("the runs are not described")
    recorded = {json.dumps(b["settings"], sort_keys=True): b for b in campaign["batches"]}
    for batch in batches:
        known = recorded.get(json.dumps(batch["settings"], sort_keys=True))
        if known is None:
            refuse("arm {arm}, pattern {pattern}, checkpoint {checkpoint_sha256} with these settings is not in "
                   "the campaign".format(**batch["settings"]))
        runs, planned = (list(zip(b["scenarios"], b["run_ids"])) for b in (batch, known))
        same = runs == planned if whole_batches else set(runs) <= set(planned)
        if not same or not len(runs) == len(batch["scenarios"]) == len(batch["run_ids"]):
            refuse("the scenarios or run IDs of arm {} are not those of the campaign".format(batch["settings"]["arm"]))


def is_reserved_test_seed(seed: int) -> bool:
    return _in_ranges(seed, RESERVED_TEST_RANGES)


@contextmanager
def _campaign_entry(lock_path, authorization: CampaignAuthorization):
    """The entry of a campaign in ``PART_B_TEST_LOCK``. Changes are saved if the block succeeds."""
    path = Path(lock_path).resolve()
    if path != Path(PART_B_TEST_LOCK).resolve():
        raise SeedProtocolError("Reserved TEST seeds must be recorded in {}".format(PART_B_TEST_LOCK))
    _refuse_frozen_lock(path)
    if not isinstance(authorization, CampaignAuthorization) or not path.exists():
        raise SeedProtocolError("Reserved TEST seeds are not authorized: no recorded campaign")
    with _exclusive_lock(path):
        openings = opened_test_blocks(path)
        found = [e for e in openings if (e.get("campaign") or {}).get("campaign_id") == authorization.campaign_id]
        if len(found) != 1:
            raise SeedProtocolError("Reserved TEST seeds are not authorized: campaign {!r} is recorded {} times".format(
                authorization.campaign_id, len(found)))
        yield found[0]
        _write_atomically(path, json.dumps({"openings": openings}, indent=1))


def _batch_digests(entry: Mapping[str, Any], batches: Sequence[Mapping[str, Any]]) -> List[str]:
    """Digests of the recorded batches with the settings of ``batches``."""
    recorded = {json.dumps(b["settings"], sort_keys=True): campaign_digest(b) for b in entry["campaign"]["batches"]}
    return [recorded[json.dumps(batch["settings"], sort_keys=True)] for batch in batches]


def consume_authorized_batch(lock_path, authorization: CampaignAuthorization,
                             batches: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, str]:
    """Use up batches of the campaign, by default all, and return ``{run_id: token}``.

    A batch can be consumed once, whatever becomes of its runs. Either all ``batches`` are
    consumed or none. Every run has a token of its own, and its worker must get only that one.
    The lock file has only the hash of each token, next to the run it belongs to, so nobody can
    get a token from there. Unused tokens end with ``close_consumed_batches``.
    """
    from datetime import datetime, timezone
    with _campaign_entry(lock_path, authorization) as entry:
        batches = entry["campaign"]["batches"] if batches is None else batches
        require_authorized_batches(authorization, batches, "consume_authorized_batch")
        digests, consumed = _batch_digests(entry, batches), entry.setdefault("consumed_batches", [])
        repeated = sorted({b["digest"] for b in consumed} & set(digests))
        if repeated:
            raise SeedProtocolError("Reserved TEST seeds: {} of these batches were already consumed, e.g. {}. A batch "
                                    "runs only once.".format(len(repeated), repeated[0]))
        run_ids = [run_id for batch in batches for run_id in batch["run_ids"]]
        if len(set(run_ids)) != len(run_ids):  # Two bundles of A4*, for example.
            raise SeedProtocolError("Reserved TEST seeds: two of these batches have the same run IDs. Consume them in "
                                    "separate calls.")
        tokens = {run_id: secrets.token_hex(16) for run_id in run_ids}
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        consumed += [{
            "digest": digest, "consumed_at": now, "closed_at": None,
            "runs": [{"run_id": run_id, "scenario_seed": seed, "token_sha256": _sha256(tokens[run_id]),
                      "claimed_at": None} for seed, run_id in zip(batch["scenarios"], batch["run_ids"])],
        } for batch, digest in zip(batches, digests)]
    return tokens


def claim_authorized_run(lock_path, authorization: CampaignAuthorization, token: Optional[str],
                         batches: Sequence[Mapping[str, Any]]) -> None:
    """Called by a worker for its one run, just before it starts. This uses up its token.

    ``batches`` describe exactly one run. The token must be the one that was made for the same
    campaign, batch, run ID and scenario: that of another run of the batch is refused.
    """
    from datetime import datetime, timezone
    with _campaign_entry(lock_path, authorization) as entry:
        require_authorized_batches(authorization, batches, "claim_authorized_run", whole_batches=False)
        if len(batches) != 1 or len(batches[0]["scenarios"]) != 1:
            raise SeedProtocolError("Reserved TEST seeds: a token is for exactly one run")
        (digest,), (seed,), (run_id,) = (
            _batch_digests(entry, batches), batches[0]["scenarios"], batches[0]["run_ids"])
        found = [run for batch in entry.get("consumed_batches", ())
                 if batch["digest"] == digest and batch["closed_at"] is None
                 for run in batch["runs"] if (run["run_id"], run["scenario_seed"]) == (run_id, seed)]
        if not token or len(found) != 1 or found[0]["token_sha256"] != _sha256(token):
            raise SeedProtocolError("Reserved TEST seeds: this process has no active token for run {}. Only run_many "
                                    "starts such runs, and every run has a token of its own.".format(run_id))
        if found[0]["claimed_at"] is not None:
            raise SeedProtocolError("Reserved TEST seeds: run {} was already started".format(run_id))
        found[0]["claimed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def close_consumed_batches(lock_path, authorization: CampaignAuthorization, tokens: Iterable[str]) -> None:
    """End the batches of ``tokens`` when all workers are done.

    This needs all tokens of a batch, so a worker cannot end the runs of the others.
    """
    from datetime import datetime, timezone
    hashes = {_sha256(token) for token in tokens}
    with _campaign_entry(lock_path, authorization) as entry:
        for batch in entry.get("consumed_batches", ()):
            if batch["closed_at"] is None and {run["token_sha256"] for run in batch["runs"]} <= hashes:
                batch["closed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def _refuse_second_campaign(first: int, last: int) -> None:
    """Part B has one confirmation. Another one is refused even if its reserved seeds are still unused."""
    if not _overlaps(first, last, RESERVED_TEST_RANGES):
        return
    for path in KNOWN_TEST_LOCKS:
        for old in opened_test_blocks(path):
            if _overlaps(old["first"], old["last"], RESERVED_TEST_RANGES):
                raise SeedProtocolError(
                    "Part B has only one confirmation campaign on reserved TEST seeds, and seeds {}-{} were already "
                    "opened at {} (see {})".format(old["first"], old["last"], old["opened_at"], path))


def _refuse_reserved(first: int, last: int, campaign: Optional[Mapping[str, Any]]) -> None:
    if _overlaps(first, last, RESERVED_TEST_RANGES) and campaign is None:
        raise SeedProtocolError("Seeds {}-{} are reserved for the authorized confirmation of Part B".format(
            first, last))


def validate_new_test_block(first: int, last: int, campaign: Optional[Mapping[str, Any]] = None,
                            lock_path=None) -> SeedBlock:
    """A replacement TEST block: outside every known block, every used seed and every opening.

    Reserved seeds need a ``campaign``, which no command-line option can pass.
    """
    block = SeedBlock("TEST-{}-{}".format(first, last), int(first), int(last))
    refuse_negative_seeds((block.first, block.last), "A TEST block")
    validate_seed_blocks([*allocated_blocks(), block])
    _refuse_reserved(block.first, block.last, campaign)
    if campaign is not None:
        _check_campaign(campaign, block.first, block.last)
    _refuse_second_campaign(block.first, block.last)
    _refuse_opened(block.first, block.last, lock_path)
    return block


def _refuse_frozen_lock(path: Path) -> None:
    """``path`` must not lead to the frozen lock file, also not by a symlink or a hard link."""
    frozen = Path(FROZEN_TEST_LOCK)
    if path.resolve() == frozen.resolve() or (path.exists() and frozen.exists() and path.samefile(frozen)):
        raise SeedProtocolError("configurations/TEST_BLOCK_OPENED.json is frozen and read-only")


@contextmanager
def _exclusive_lock(path: Path):
    """Only one process at a time may check and change ``path``. Its ``.lock`` file stays."""
    descriptor = os.open(path.with_name(path.name + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)  # Also releases the lock.


def _write_atomically(path: Path, text: str) -> None:
    """Readers see the old or the new file, never a part of it."""
    temporary = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    try:
        with temporary:
            temporary.write(text)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary.name, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temporary.name, path)
    except BaseException:
        os.unlink(temporary.name)
        raise


def record_test_opening(path, block: SeedBlock, details: Mapping[str, Any],
                        campaign: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Record that ``block`` is being opened, before its first run. Refuses a second time.

    The record is never removed. More data after an opening needs a new seed block, see
    ``validate_new_test_block``. Openings in all ``KNOWN_TEST_LOCKS`` count, not only those
    in ``path``. Spent seeds are refused whatever the files say, and so are seeds of
    ``allocated_blocks()`` and used ones. Reserved seeds need a
    ``campaign`` and are recorded in ``PART_B_TEST_LOCK`` only, at most once for all of them;
    ``authorization_of`` gives what its runs must present. This works only with the returned entry,
    whose secret is not in the file, so the process that opens a campaign must also run it.
    ``FROZEN_TEST_LOCK`` is never written.
    """
    from datetime import datetime, timezone
    path = Path(path)
    _refuse_frozen_lock(path)  # First: nothing may be created next to it.
    path = path.resolve()  # A symlink stays, and its target is replaced.
    refuse_negative_seeds((block.first, block.last), "A TEST block")
    if block.last < block.first:
        raise SeedProtocolError("Empty TEST block {}-{}".format(block.first, block.last))
    if _overlaps(block.first, block.last, SPENT_TEST_RANGES):
        raise SeedProtocolError("Seeds {}-{} contain spent TEST seeds, which were already opened. A second look "
                                "needs a new seed block.".format(block.first, block.last))
    try:
        validate_seed_blocks([*allocated_blocks(), block])
    except ValueError as error:  # eval_suite.py reports only a SeedProtocolError.
        raise SeedProtocolError("Seeds {}-{} cannot be a TEST block: {}".format(block.first, block.last, error))
    _refuse_reserved(block.first, block.last, campaign)
    if (_overlaps(block.first, block.last, RESERVED_TEST_RANGES)
            and path != Path(PART_B_TEST_LOCK).resolve()):
        raise SeedProtocolError("Reserved TEST seeds must be recorded in {}".format(PART_B_TEST_LOCK))
    entry = {"block": block.name, "first": block.first, "last": block.last,
             "opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "details": dict(details)}
    secret = secrets.token_hex(16)
    if campaign is not None:
        campaign = _check_campaign(campaign, block.first, block.last)
        entry.update(campaign=campaign, campaign_digest=campaign_digest(campaign),
                     authorization_sha256=_sha256(secret), consumed_batches=[])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(path):  # Around the check and the write, so that two processes cannot both pass.
        _refuse_frozen_lock(path)
        _refuse_second_campaign(block.first, block.last)
        _refuse_opened(block.first, block.last, path)
        openings = opened_test_blocks(path)
        if campaign is not None and any(
                (old.get("campaign") or {}).get("campaign_id") == campaign["campaign_id"] for old in openings):
            raise SeedProtocolError("Campaign {!r} was already opened".format(campaign["campaign_id"]))
        _write_atomically(path, json.dumps({"openings": openings + [entry]}, indent=1))
    return entry if campaign is None else dict(entry, authorization_secret=secret)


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
