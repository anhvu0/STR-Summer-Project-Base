"""Seeds, scenario weights and run identity of the multi-map study (Phase 1 Plan v3, stage MM-0).

``seed_registry`` lists every seed range of the project once. ``guard_seeds`` is the only way in
which a multi-map run may get a scenario seed: it allows exactly the block of one purpose on one map.

No SUMO, TraCI or torch is imported here.
"""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from core.demand_manifest import STRATUM_L_1F, STRATUM_L_2F, STRATUM_M, STRATUM_X, classify_destinations
from tools import stats_protocol as sp

REPO = Path(__file__).resolve().parent.parent
MULTIMAP_ROOT = REPO / "runs_multimap"
# simple_nyc_fixed.net.xml, on which every checkpoint of the study was trained.
FIXED_NYC_NET_SHA256 = "93ed94a7030f55b2c8204ff95ca6338aa9018388cbe8ad09c6413328d721f2ab"
MAX_WORKERS = 12  # Threads of the machine.
WEIGHTED_STRATA = (STRATUM_M, STRATUM_L_2F, STRATUM_L_1F)


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of the sorted JSON text without spaces. NaN and infinity raise."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SeedGuardError(ValueError):
    """A scenario seed is not allowed for this purpose and map."""


# --------------------------------------------------------------------------
# Seed registry
# --------------------------------------------------------------------------
class SeedRange(NamedTuple):
    name: str
    first: int
    last: int  # Inclusive.
    status: str
    source: str
    inside: Optional[str] = None  # The range that contains this one, for the S4 reservations.


ALLOCATED, USED, SPENT, RESERVED, MULTIMAP, BLOCKED = (
    "ALLOCATED", "USED", "SPENT", "RESERVED", "MULTIMAP", "BLOCKED")

MAP_SEED_BASES: Dict[str, int] = {"map_a_v1": 60000, "map_a_v2": 70000, "map_b_v1": 80000, "map_b_v2": 90000}
MAP_SEED_SPAN = 10000
MAP_SEED_OFFSETS: Dict[str, Tuple[int, int]] = {
    "gate_d0_d3": (0, 199),
    "gate_d4_d6": (200, 499),
    "l1_p2": (500, 999),
    "l1_p3": (1000, 1199),
    "l2_p2": (1200, 2199),
    "l2_p3": (2200, 2399),
    "diag": (2400, 2999),
    "l2_retry": (3500, 3999),
    "main_p2": (4000, 6499),
    "main_p3": (6500, 7099),
}
BLOCKED_OFFSETS: Tuple[Tuple[int, int], ...] = ((3000, 3499), (7100, 9999))  # Not for any use.
SHARED_SEED_BLOCKS: Dict[str, Tuple[int, int]] = {  # Purposes without a map key.
    "nyc_gate_ref": (100000, 100999),
    "prototypes": (101000, 101199),
    "toy_roundtrip": (101200, 101299),
}
MULTIMAP_FIRST, MULTIMAP_LAST = 60000, 101299


def existing_seed_ranges() -> Tuple[SeedRange, ...]:
    """Every range of the project outside this study, each once.

    The TEST block and ``SPENT_TEST_RANGES`` are the same seeds, listed as SPENT. The S4 evaluation
    sets lie inside other blocks: they name the block, and are not a second claim to its seeds.
    """
    spent = [(first, last) for first, last in sp.SPENT_TEST_RANGES]
    ranges = [SeedRange("SPENT-TEST-{}".format(first), first, last, SPENT, "SPENT_TEST_RANGES")
              for first, last in spent]
    blocks = [SeedRange(b.name, b.first, b.last, ALLOCATED, "allocated_blocks")
              for b in sp.allocated_blocks() if (b.first, b.last) not in spent]
    ranges += blocks
    ranges += [SeedRange("USED-{}".format(first), first, last, USED, "USED_SEED_RANGES")
               for first, last in sp.USED_SEED_RANGES]
    ranges += [SeedRange("RESERVED-TEST-{}".format(first), first, last, RESERVED, "RESERVED_TEST_RANGES")
               for first, last in sp.RESERVED_TEST_RANGES]
    for chosen in sp.S4_SEED_SETS.values():
        owner = next((b.name for b in blocks if b.first <= chosen.first and chosen.last <= b.last), None)
        ranges.append(SeedRange(chosen.name, chosen.first, chosen.last, ALLOCATED, "S4_SEED_SETS", owner))
    return tuple(ranges)


def multimap_seed_ranges() -> Tuple[SeedRange, ...]:
    """All blocks of this study, with the blocked ones."""
    ranges = []
    for key, base in MAP_SEED_BASES.items():
        ranges += [SeedRange("{}/{}".format(key, purpose), base + first, base + last, MULTIMAP, "multimap")
                   for purpose, (first, last) in MAP_SEED_OFFSETS.items()]
        ranges += [SeedRange("{}/blocked+{}".format(key, first), base + first, base + last, BLOCKED, "multimap")
                   for first, last in BLOCKED_OFFSETS]
    ranges += [SeedRange(name, first, last, MULTIMAP, "multimap")
               for name, (first, last) in SHARED_SEED_BLOCKS.items()]
    return tuple(ranges)


def seed_registry() -> Tuple[SeedRange, ...]:
    return tuple(sorted((*existing_seed_ranges(), *multimap_seed_ranges()), key=lambda r: (r.first, -r.last, r.name)))


def _overlap_problems(ranges: Iterable[SeedRange]) -> List[str]:
    problems, widest = [], None
    for current in sorted(ranges, key=lambda r: (r.first, r.last)):
        if widest is not None and current.first <= widest.last:
            problems.append("{} ({}-{}) overlaps {} ({}-{})".format(
                current.name, current.first, current.last, widest.name, widest.first, widest.last))
        if widest is None or current.last > widest.last:
            widest = current
    return problems


def validate_multimap_seed_registry(existing: Optional[Iterable[SeedRange]] = None,
                                    multimap: Optional[Iterable[SeedRange]] = None) -> Tuple[SeedRange, ...]:
    """Raise ``SeedGuardError`` if any two ranges share a seed. Returns the whole registry.

    Every range of this study is compared with every other range, also with the S4 sets. An S4 set
    must lie inside one existing block, and is compared with the other S4 sets instead of that block.
    """
    existing = existing_seed_ranges() if existing is None else tuple(existing)
    multimap = multimap_seed_ranges() if multimap is None else tuple(multimap)
    wrong = ["{} needs integer bounds, got {!r} and {!r}".format(r.name, r.first, r.last)
             for r in (*existing, *multimap) if not (is_integer(r.first) and is_integer(r.last))]
    if wrong:  # Such bounds cannot be compared below.
        raise SeedGuardError("The seed registry is not valid: " + "; ".join(wrong))
    problems = ["{} is empty or negative".format(r.name) for r in (*existing, *multimap) if not 0 <= r.first <= r.last]
    problems += ["{} is not inside an allocated block".format(r.name)
                 for r in existing if r.source == "S4_SEED_SETS" and r.inside is None]
    problems += _overlap_problems(r for r in existing if r.inside is None)
    problems += _overlap_problems(r for r in existing if r.inside is not None)
    problems += _overlap_problems(multimap)
    problems += ["{} ({}-{}) overlaps {} ({}-{})".format(new.name, new.first, new.last, old.name, old.first, old.last)
                 for new in multimap for old in existing if new.first <= old.last and old.first <= new.last]
    covered = sum(r.last - r.first + 1 for r in multimap)
    if not problems and (min(r.first for r in multimap), max(r.last for r in multimap), covered) != (
            MULTIMAP_FIRST, MULTIMAP_LAST, MULTIMAP_LAST - MULTIMAP_FIRST + 1):
        problems.append("the multi-map blocks do not cover {}-{} exactly".format(MULTIMAP_FIRST, MULTIMAP_LAST))
    names = Counter(r.name for r in (*existing, *multimap))
    problems += ["{} is listed {} times".format(name, n) for name, n in names.items() if n > 1]
    if problems:
        raise SeedGuardError("The seed registry is not valid: " + "; ".join(problems))
    return tuple(sorted((*existing, *multimap), key=lambda r: (r.first, -r.last, r.name)))


def allowed_seeds(purpose: str, map_key: Optional[str] = None) -> range:
    """The block of a purpose. A map key is required for the purposes of one map, and refused for others."""
    if purpose in SHARED_SEED_BLOCKS:
        if map_key is not None:
            raise SeedGuardError("Purpose {} has no map key, got {!r}".format(purpose, map_key))
        first, last = SHARED_SEED_BLOCKS[purpose]
        return range(first, last + 1)
    if purpose not in MAP_SEED_OFFSETS:
        raise SeedGuardError("Unknown purpose {!r}, expected one of {}".format(
            purpose, sorted((*MAP_SEED_OFFSETS, *SHARED_SEED_BLOCKS))))
    if map_key not in MAP_SEED_BASES:
        raise SeedGuardError("Unknown map key {!r} for purpose {}, expected one of {}".format(
            map_key, purpose, sorted(MAP_SEED_BASES)))
    first, last = MAP_SEED_OFFSETS[purpose]
    return range(MAP_SEED_BASES[map_key] + first, MAP_SEED_BASES[map_key] + last + 1)


def guard_seeds(seeds: Iterable[int], purpose: str, map_key: Optional[str] = None) -> Tuple[int, ...]:
    """The seeds, if all are different and inside the block of ``(purpose, map_key)``."""
    seeds = tuple(seeds)
    block = allowed_seeds(purpose, map_key)
    where = purpose if map_key is None else "{} on {}".format(purpose, map_key)
    if not seeds:
        raise SeedGuardError("No scenario seeds given for {}".format(where))
    wrong = [s for s in seeds if isinstance(s, bool) or not hasattr(s, "__index__")]
    if wrong:
        raise SeedGuardError("Scenario seeds must be integers, got {!r}".format(wrong[:5]))
    seeds = tuple(s.__index__() for s in seeds)

    def refuse(found, reason):
        if found:
            raise SeedGuardError("{} must not use seeds {}: {}".format(where, found[:5], reason))

    refuse([s for s in seeds if s < 0], "negative seeds repeat the demand of the positive ones")
    refuse([s for s, n in Counter(seeds).items() if n > 1], "duplicate seeds")
    for ranges, reason in ((sp.SPENT_TEST_RANGES, "these TEST seeds are spent and can never be used again"),
                           (sp.RESERVED_TEST_RANGES, "these TEST seeds are reserved")):
        refuse([s for s in seeds if any(first <= s <= last for first, last in ranges)], reason)
    blocked = [r for r in multimap_seed_ranges() if r.status == BLOCKED]
    refuse([s for s in seeds if any(r.first <= s <= r.last for r in blocked)], "this block is not for any use")
    refuse([s for s in seeds if s not in block], "outside of the block {}-{}".format(block[0], block[-1]))
    return seeds


# --------------------------------------------------------------------------
# Strata of a map
# --------------------------------------------------------------------------
def map_stratum_weights(net_path, require_no_x: bool = True) -> Dict[str, float]:
    """Share of the eligible destinations of this map in M, L_2f and L_1f.

    Demand draws the destination uniformly, so these are the weights of the map's own scenarios. A
    stratum without a destination has the weight 0. Stratum X has no weight: it raises, unless
    ``require_no_x`` is False, and is then left out of the total.
    """
    counts = Counter(info.stratum for info in classify_destinations(str(net_path)).values())
    if counts[STRATUM_X] and require_no_x:
        raise ValueError("{} has {} destinations in stratum X, which has no weight".format(net_path, counts[STRATUM_X]))
    total = sum(counts[h] for h in WEIGHTED_STRATA)
    if not total:
        raise ValueError("{} has no eligible destination in {}".format(net_path, ", ".join(WEIGHTED_STRATA)))
    return {h: counts[h] / total for h in WEIGHTED_STRATA}


def select_stratified_p2_seeds(net_path, seed_pool: Iterable[int], quotas: Mapping[str, int]) -> Tuple[int, ...]:
    """The first seeds of the pool, in ascending order, that fill the quota of every stratum exactly.

    Raises if the pool runs out first. A quota is never reduced or moved to another stratum. The whole
    pool is checked before the first choice: integers only, and no negative, TEST or blocked seed.
    """
    unknown = sorted(set(quotas) - set(WEIGHTED_STRATA))
    if unknown or not quotas or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in quotas.values()):
        raise ValueError("Quotas must be counts for {}, got {}".format(", ".join(WEIGHTED_STRATA), dict(quotas)))
    pool = list(seed_pool)
    wrong = [s for s in pool if isinstance(s, bool) or not hasattr(s, "__index__")]
    if wrong:
        raise SeedGuardError("The seed pool must have integers only, got {!r}".format(wrong[:5]))
    pool = sorted(s.__index__() for s in pool)
    if len(set(pool)) != len(pool):
        raise ValueError("The seed pool has duplicates")
    sp.refuse_test_seeds(pool, "select_stratified_p2_seeds")  # Negative, spent and reserved ones.
    closed = [r for r in multimap_seed_ranges() if r.status == BLOCKED]
    wrong = [s for s in pool if any(r.first <= s <= r.last for r in closed)]
    if wrong:
        raise SeedGuardError("The seed pool has seeds of a block that is not for any use: {}".format(wrong[:5]))
    classify = sp.pattern2_classifier(str(net_path))
    left, found = dict(quotas), []
    for seed in pool:
        if not any(left.values()):
            break
        stratum = classify(seed).stratum
        if left.get(stratum, 0) > 0:
            left[stratum] -= 1
            found.append(seed)
    if any(left.values()):
        raise ValueError("The pool of {} seeds is exhausted, still missing {}".format(
            len(pool), {h: n for h, n in left.items() if n}))
    return tuple(found)


# --------------------------------------------------------------------------
# Identity of a run
# --------------------------------------------------------------------------
INTEGER_FIELDS = ("scenario_seed", "sumo_replicate", "pattern", "controlled", "background", "horizon",
                  "time_to_teleport", "policy_seed")


def is_integer(value: Any) -> bool:
    """An ``int`` that is not a boolean. 60.0 and "60" are none either: nothing is converted."""
    return isinstance(value, int) and not isinstance(value, bool)


def number_problems(spec: Mapping[str, Any]) -> List[str]:
    """Every setting of a run that does not have the type of number it needs."""
    problems = ["{} must be an integer, got {!r}".format(name, spec[name])
                for name in INTEGER_FIELDS if not is_integer(spec[name])]
    interval = spec["spawn_interval"]
    if not is_integer(interval) and not isinstance(interval, float):
        problems.append("spawn_interval must be a number, got {!r}".format(interval))
    return problems


def require_numbers(spec: Mapping[str, Any]) -> None:
    problems = number_problems(spec)
    if problems:
        raise ValueError("; ".join(problems))


def _slug(value: Any) -> str:
    """Letters, digits, dots and hyphens only. Not unique: ``run_id`` adds a hash of the exact key."""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", str(value).replace("*", "star")).strip("-.") or "x"


@dataclass(frozen=True)
class MultimapRunKey:
    """What makes a run of this study different from every other one (Plan v3, section 7.2)."""

    map_version: str
    net_sha256: str
    stage: str
    load_cell: str
    arm: str
    bundle: Optional[str]  # F2/F3 rules of A4* and L*, None for other arms.
    include_signal_delay: bool
    teleport_mode: str
    audit_mode: str
    variant_id: str
    replay_source: Optional[str]
    checkpoint_sha256: Optional[str]
    scenario_seed: int
    sumo_replicate: int
    sim_settings_sha256: str  # Demand, horizon, policy seed, backend and replay file: ``sim_settings_sha256``.

    def __post_init__(self):
        for name in ("scenario_seed", "sumo_replicate"):
            if not is_integer(getattr(self, name)):
                raise ValueError("{} must be an integer, got {!r}".format(name, getattr(self, name)))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MultimapRunKey":
        names = {f.name for f in fields(cls)}
        if set(payload) != names:
            raise ValueError("A run key needs exactly the fields {}".format(sorted(names)))
        return cls(**payload)

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def run_id(self) -> str:
        """A directory name: readable parts, then 64 bits of the hash of the exact key."""
        parts = [self.map_version, self.stage, self.load_cell, self.arm]
        parts += [self.bundle] if self.bundle else []
        parts += ["sd"] if self.include_signal_delay else []
        parts += ["tp-" + self.teleport_mode, self.variant_id, "s{}".format(self.scenario_seed),
                  "r{}".format(self.sumo_replicate)]
        return "{}_{}".format("_".join(_slug(p)[:24] for p in parts), self.sha256()[:16])


AUDIT_MODE = "junction-collisions-v1"  # The one SUMO option set of multimap_provenance.unified_sumo_options.
BUNDLE_ARMS = ("A4*", "L*")  # The arms whose F2/F3 rules follow from the finalist bundle.


def sim_settings_sha256(spec: Mapping[str, Any]) -> str:
    """Hash of the settings that change a simulation and have no field of their own in the key."""
    require_numbers(spec)
    return canonical_sha256({
        "pattern": spec["pattern"], "controlled": spec["controlled"], "background": spec["background"],
        "spawn_interval": float(spec["spawn_interval"]), "horizon": spec["horizon"],
        "policy_seed": spec["policy_seed"], "backend": spec["backend"], "replay_sha256": spec["replay_sha256"]})


def run_key_of(spec: Mapping[str, Any]) -> MultimapRunKey:
    """The key of a run from its settings: the fields of ``MultimapRunSpec``, plus the hashes
    ``net_sha256``, ``checkpoint_sha256`` and ``replay_sha256``."""
    require_numbers(spec)
    teleport = spec["time_to_teleport"]
    return MultimapRunKey(
        map_version=spec["map_key"] or spec["purpose"], net_sha256=spec["net_sha256"], stage=spec["stage"],
        load_cell=spec["load_cell"], arm=spec["arm"],
        bundle=spec["finalist"] if spec["arm"] in BUNDLE_ARMS else None,
        include_signal_delay=bool(spec["include_signal_delay"]),
        teleport_mode="on{}".format(teleport) if teleport > 0 else "off", audit_mode=AUDIT_MODE,
        variant_id=spec["variant_id"], replay_source=spec["replay_source"],
        checkpoint_sha256=spec["checkpoint_sha256"], scenario_seed=spec["scenario_seed"],
        sumo_replicate=spec["sumo_replicate"], sim_settings_sha256=sim_settings_sha256(spec))
