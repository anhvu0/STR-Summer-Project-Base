"""Compare the same runs on two maps: Fixed minus Original, per arm.

``eval_suite.py`` never sees both maps, because its checks do not know which map a run
used. This tool takes one directory per map, refuses anything that is not a clean pair,
and then uses the estimator of ``tools/stats_protocol.py``.

    python tools/compare_maps.py --orig-dir runs/attribution_orig --fixed-dir runs/attribution_fixed_dm \\
        --allow-eta-v2-vs-v3-golden configurations/maps/eta_v2_v3_golden.json --json comparison.json

Modes:

* ``common-routes``: the Fixed runs used ``--demand-net`` with the Original net, so trips,
  routes and deadlines are the same. Measures the changed network itself. Every demand
  hash must be recorded and equal on both sides. ``--allow-legacy-orig-routes`` accepts
  Original runs from before these hashes: it compares the route files instead and reports
  what stays unproven.
* ``common-requests``: the same trips, but each map routed them itself. Measures the
  network and the routing together.

A difference covers all repairs together (lanes, merges, signals, timing, ETA inputs).
Fewer teleports with fewer finished trips is not an improvement.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

if __package__ in (None, ""):  # Started as a script.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.demand_manifest import CONTROLLED, DEMAND_HASHES, STRATUM_X, DemandManifest, read_routes
from core.provenance import sha256_file
from tools.eta_golden import NEW_VERSION, OLD_VERSION, GoldenError, validate_golden
from tools.stats_protocol import NYC_WEIGHTS, PairedDifference, stratified_estimate, stratified_mean

COMMON_ROUTES, COMMON_REQUESTS = "common-routes", "common-requests"
METRICS = ("mean_cost", "mean_cost_ts1", "mean_cost_ts2", "p90", "teleports", "stalled_veh_s", "bg_delay",
           "clean_arrivals", "unfinished")  # The first is the primary endpoint.
KEY_FIELDS = ("arm", "scenario_seed", "sumo_replicate", "policy_seed", "train_seed", "hash_seed")
SETTINGS = ("controlled", "background", "spawn_interval", "pattern", "horizon", "time_to_teleport", "backend",
            "include_signal_delay", "calibrate")
EVIDENCE_HASHES, EVIDENCE_FILES = "hashes", "route files (legacy Original)"
# Recorded in result.json and in the "extra" part of provenance.json.
RECORDED_TWICE = DEMAND_HASHES + ("edge_embeddings_sha256", "interface_hash_by_eta_version")
SIGNAL_METRICS = ("tls_green_s", "main_green_s", "tls_observed_s")
TRIP_FIELDS = ("vehicle_id", "vehicle_class", "origin_edge", "destination_edge", "scheduled_depart", "routed",
               "drop_reason")
MAX_EXAMPLES = 5

Key = Tuple[Any, ...]


class ComparisonError(ValueError):
    """The two directories must not be compared."""


class Run(NamedTuple):
    key: Key
    result: Mapping[str, Any]
    provenance: Mapping[str, Any]
    ledger: Mapping[str, Any]  # Summary of trip_ledger.json.
    directory: Path

    @property
    def interface(self) -> Mapping[str, Any]:
        return self.provenance["extra"]["run_config"]["interface"]

    @property
    def net_sha256(self) -> str:
        return self.provenance["file_hashes"]["net"]

    @property
    def demand_net_sha256(self) -> Optional[str]:
        return self.provenance["file_hashes"].get("demand_net")

    @property
    def name(self) -> str:
        return self.result["run_id"]


def _refuse(title: str, details: Iterable[Any] = ()) -> None:
    details = [str(d) for d in details]
    more = len(details) - MAX_EXAMPLES
    raise ComparisonError(title + "".join("\n  " + d for d in details[:MAX_EXAMPLES])
                          + ("\n  and {} more".format(more) if more > 0 else ""))


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ComparisonError("Cannot read {}: {}".format(path, error)) from error


# --------------------------------------------------------------------------
# One side
# --------------------------------------------------------------------------
def load_side(directory, label: str) -> Dict[Key, Run]:
    """Read one directory of ``eval_suite.py`` and refuse it unless every run is usable."""
    from eval_suite import check_determinism, check_results
    directory = Path(directory)
    summary = directory / "results.json"
    if summary.exists():
        payload = _read_json(summary)
        results = payload["results"]
        if payload["report"].get("problems"):
            _refuse("{}: stop rule S1 or S2 failed".format(label), payload["report"]["problems"])
    else:
        folders = sorted(p for p in directory.iterdir() if p.is_dir()) if directory.is_dir() else []
        absent = [p.name for p in folders if not (p / "result.json").exists()]
        if absent:
            _refuse("{}: runs without a result".format(label), absent)
        results = [_read_json(p / "result.json") for p in folders]
    if not results:
        _refuse("{}: no runs in {}".format(label, directory))
    failed = ["{}: {}".format(r["run_id"], problem) for r in results for problem in r["problems"]]
    if failed:
        _refuse("{}: stop rule S1 or S2 failed".format(label), failed)

    runs: Dict[Key, Run] = {}
    for result in results:
        key = tuple(result[name] for name in KEY_FIELDS)
        if key in runs:
            _refuse("{}: duplicate pair key".format(label), [_key_text(key)])
        folder = directory / result["run_id"]
        run = Run(key, result, _read_json(folder / "provenance.json"),
                  _read_json(folder / "trip_ledger.json")["summary"], folder)
        if run.ledger["problems"]:
            _refuse("{}: the ledger of {} does not reconcile".format(label, run.name), run.ledger["problems"])
        if (run.provenance["trajectory_hash"] != result["trajectory_hash"]
                or run.ledger["manifest_sha256"] != result["manifest_sha256"]):
            _refuse("{}: result, provenance and ledger of {} are from different runs".format(label, run.name))
        for name, stored in (("net_sha256", run.net_sha256), ("demand_net_sha256", run.demand_net_sha256)):
            if result.get(name, stored) != stored:
                _refuse("{}: {} has two values of {}".format(label, run.name, name))
        recorded = [(name, run.provenance["extra"].get(name)) for name in RECORDED_TWICE]
        for name, stored in recorded + [("trip_ledger_sha256", run.provenance.get("trip_ledger_sha256"))]:
            if result.get(name) != stored:
                _refuse("{}: {} has two values of {}".format(label, run.name, name))
        runs[key] = run
    nets = {run.net_sha256 for run in runs.values()}
    if len(nets) != 1:
        _refuse("{}: runs on {} different simulation nets".format(label, len(nets)), sorted(nets))
    demand_nets = {run.demand_net_sha256 for run in runs.values()}
    if len(demand_nets) != 1:
        _refuse("{}: runs with different demand nets".format(label), sorted(map(str, demand_nets)))
    # Only now: both checks assume a single map.
    problems = check_results(results)
    problems += ["not deterministic: " + key for key, same in check_determinism(results).items() if not same]
    if problems:
        _refuse("{}: stop rule S1 or S2 failed".format(label), problems)
    return runs


def _key_text(key: Key) -> str:
    return " ".join("{}={}".format(name, value) for name, value in zip(KEY_FIELDS, key))


# --------------------------------------------------------------------------
# One pair
# --------------------------------------------------------------------------
def _settings(run: Run) -> Dict[str, Any]:
    """Everything that must be equal on both maps, apart from the ETA version."""
    extra = run.provenance["extra"]
    settings = {"run." + name: run.result["run"].get(name) for name in SETTINGS}
    settings.update({"protocol." + k: v for k, v in extra["run_config"]["protocol"].items() if k != "net_sha256"})
    settings.update({"interface." + k: v for k, v in run.interface.items() if k != "eta_estimator_version"})
    settings.update({"eta_settings." + k: v for k, v in run.result["eta_settings"].items() if k != "version"})
    settings.update({"rules." + k: v for k, v in run.result["rules"].items()})
    settings.update({"seed." + k: v for k, v in run.provenance["seeds"].items()})
    settings.update({
        "arm": extra["arm"], "checkpoint_sha256": run.provenance["file_hashes"].get("checkpoint"),
        "sumo_version": run.provenance["sumo_version"], "actual_backend": run.provenance["backend"],
        "stratum": run.result["stratum"], "destination": run.result["destination"]})
    return settings


def setting_problems(orig: Run, fixed: Run) -> List[str]:
    a, b = _settings(orig), _settings(fixed)
    # Runs from before an option was recorded lack it. Only options known on both sides can differ.
    for name in set(orig.provenance["effective_options"]) & set(fixed.provenance["effective_options"]):
        a["option." + name] = orig.provenance["effective_options"][name]
        b["option." + name] = fixed.provenance["effective_options"][name]
    problems = ["{}: {} {!r} against {!r}".format(orig.name, name, a.get(name), b.get(name))
                for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
    return problems + list(filter(None, [interface_problem(orig, fixed)]))


def interface_problem(orig: Run, fixed: Run) -> Optional[str]:
    """The interfaces must be equal in every field, edge embeddings included, except the ETA version.

    ``interface_hash`` covers all fields but also the version. So across versions, the Fixed
    run must have recorded what its hash would be under the version of the Original run.
    """
    old, new = orig.interface["eta_estimator_version"], fixed.interface["eta_estimator_version"]
    expected = fixed.result["interface_hash"]
    if old != new:
        expected = (fixed.result.get("interface_hash_by_eta_version") or {}).get(old)
        if not expected:
            return "{}: the interface hash under {} is not recorded".format(fixed.name, old)
    if orig.result["interface_hash"] != expected:
        return "{}: the model interfaces differ, apart from the ETA version".format(orig.name)
    embeddings = [run.result.get("edge_embeddings_sha256") for run in (orig, fixed)]
    if None not in embeddings and embeddings[0] != embeddings[1]:
        return "{}: the edge embeddings differ".format(orig.name)
    return None


def _versions(run: Run) -> Tuple[str, str]:
    return run.result["eta_settings"]["version"], run.interface["eta_estimator_version"]


def eta_version_problem(orig: Run, fixed: Run, golden_accepted: bool) -> Optional[str]:
    """ETA versions must be equal, except lane-group-2 on Original where it equals lane-group-3."""
    old, new = _versions(orig), _versions(fixed)
    if old == new:
        return None
    text = "{}: ETA version {} against {}".format(orig.name, old[0], new[0])
    if old != (OLD_VERSION,) * 2 or new != (NEW_VERSION,) * 2:
        return text
    if any(run.interface["live_eta"] and run.provenance["file_hashes"].get("checkpoint") for run in (orig, fixed)):
        return text + ", with a checkpoint that reads the live ETA"
    return None if golden_accepted else text + " without --allow-eta-v2-vs-v3-golden"


def _manifest(run: Run) -> DemandManifest:
    try:
        manifest = DemandManifest.load(run.directory / "demand_manifest.json")
    except (OSError, ValueError) as error:
        raise ComparisonError("{}: {}".format(run.name, error)) from error
    if manifest.manifest_hash() != run.result["manifest_sha256"]:
        raise ComparisonError("{}: demand_manifest.json is from another run".format(run.name))
    return manifest


def is_legacy(run: Run) -> bool:
    """Made before any demand hash was recorded."""
    return not any(run.result.get(name) for name in DEMAND_HASHES)


def route_problems(orig: Run, fixed: Run, allow_legacy: bool = False) -> Tuple[List[str], str]:
    """(problems, evidence) for equal demand. ``evidence`` says what was compared.

    All of ``DEMAND_HASHES`` are needed on both sides. The only exception is an Original run
    without any of them, and only with ``allow_legacy``: then both route files are compared.
    """
    if orig.result["manifest_sha256"] != fixed.result["manifest_sha256"]:
        return ["{}: different demand manifests".format(orig.name)], EVIDENCE_HASHES
    legacy = allow_legacy and is_legacy(orig)
    problems = ["{} run {}: {} is not recorded".format(label, run.name, name)
                for label, run in (("Original", orig), ("Fixed", fixed)) if not (legacy and run is orig)
                for name in DEMAND_HASHES if not run.result.get(name)]
    if legacy:
        return problems + _route_file_problems(orig, fixed), EVIDENCE_FILES
    return problems + ["{}: {} differs".format(orig.name, name) for name in DEMAND_HASHES
                       if orig.result.get(name) and fixed.result.get(name)
                       and orig.result[name] != fixed.result[name]], EVIDENCE_HASHES


def _route_file_problems(orig: Run, fixed: Run) -> List[str]:
    """Differences between the two routes.rou.xml: every vehicle, its attributes, route and position."""
    sides, problems = [], []
    for label, run in (("Original", orig), ("Fixed", fixed)):
        path = run.directory / "routes.rou.xml"
        if not path.exists():
            problems.append("{} run {}: routes.rou.xml is missing".format(label, run.name))
            continue
        if sha256_file(path) != run.provenance["file_hashes"].get("routes"):
            problems.append("{} run {}: routes.rou.xml is not the file that was simulated".format(label, run.name))
            continue
        try:
            rows = read_routes(path)
        except (ValueError, TypeError, SyntaxError) as error:  # ParseError is a SyntaxError.
            problems.append("{} run {}: routes.rou.xml: {}".format(label, run.name, error))
            continue
        controlled = {t.vehicle_id for t in _manifest(run).controlled}
        sides.append({"background routes": [r for r in rows if r.vehicle_id not in controlled],
                      "controlled routes": [r for r in rows if r.vehicle_id in controlled],
                      "order of all vehicles": [r.vehicle_id for r in rows]})
    if not problems:
        problems = ["{}: {} differ in routes.rou.xml".format(orig.name, name)
                    for name in sides[0] if sides[0][name] != sides[1][name]]
    return problems


def ledger_code_problem(orig: Run, fixed: Run, allow_legacy: bool = False) -> Optional[str]:
    """Outcomes and costs must come from the same core/trip_ledger.py."""
    a, b = (run.provenance.get("trip_ledger_sha256") for run in (orig, fixed))
    if not b:
        return "Fixed run {}: trip_ledger_sha256 is not recorded".format(fixed.name)
    if not a:
        return None if allow_legacy and is_legacy(orig) else (
            "Original run {}: trip_ledger_sha256 is not recorded".format(orig.name))
    return None if a == b else "{}: trip_ledger_sha256 differs".format(orig.name)


def legacy_provenance(pairs: Sequence[Tuple[Run, Run]], mode: str) -> Optional[Dict[str, Any]]:
    """What the accepted legacy Original runs leave unproven. None without such runs."""
    legacy = [orig for orig, _ in pairs if is_legacy(orig)]
    if not legacy or mode != COMMON_ROUTES and all(run.provenance.get("trip_ledger_sha256") for run in legacy):
        return None
    ledgers = sum(not run.provenance.get("trip_ledger_sha256") for run in legacy)
    entry: Dict[str, Any] = {
        "original_runs": len(legacy), "original_runs_without_trip_ledger_sha256": ledgers,
        "verified_from_route_files": [], "unrecorded_on_original": []}
    if mode == COMMON_ROUTES:
        entry["verified_from_route_files"] = [
            "background_routes", "controlled_init_routes", "route_file_order"]
        entry["unrecorded_on_original"] = ["controlled_deadlines_sha256", "depart_defaults_sha256"]
    if ledgers:
        entry["unrecorded_on_original"].append("trip_ledger_sha256")
    entry["note"] = "LEGACY ORIGINAL: {} runs did not record {}. Their equality with Fixed is NOT verified.".format(
        len(legacy), ", ".join(entry["unrecorded_on_original"]))
    return entry


def request_problems(orig: Run, fixed: Run) -> List[str]:
    trips = [{tuple(getattr(t, name) for name in TRIP_FIELDS) for t in _manifest(run).trips} for run in (orig, fixed)]
    different = sorted(trips[0] ^ trips[1], key=str)
    return ["{}: {} trips differ, e.g. {}".format(orig.name, len(different), different[0])] if different else []


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def _reasons(run: Run) -> Mapping[str, float]:
    return run.ledger[CONTROLLED]["teleport_reasons"]


def _estimate(pairs: Sequence[Tuple[Run, Run]], value, draws: int) -> Dict[str, Any]:
    """Both levels and the paired difference of one metric for one arm.

    Repeats of a scenario (SUMO, policy and hash seeds) are averaged first. Training
    seeds stay separate, because the bootstrap resamples them.
    """
    cells: Dict[Tuple[Any, Any], List[Tuple[float, float]]] = defaultdict(list)
    info, missing = {}, 0
    for orig, fixed in pairs:
        values = value(orig), value(fixed)
        if None in values:
            missing += 1
            continue
        scenario = orig.result["scenario_seed"]
        cells[(scenario, orig.result["train_seed"])].append(values)
        info[scenario] = orig.result["stratum"], orig.result["destination"]
    train_seeds = {train_seed for _, train_seed in cells}
    incomplete = sorted({s for s, _ in cells if any((s, k) not in cells for k in train_seeds)})
    means = {key: tuple(sum(v[i] for v in rows) / len(rows) for i in (0, 1))
             for key, rows in cells.items() if key[0] not in incomplete}
    result: Dict[str, Any] = {"pairs_without_value": missing, "scenarios_without_all_train_seeds": incomplete}
    primary = {key: m for key, m in means.items() if info[key[0]][0] != STRATUM_X}
    if not primary:
        return dict(result, original=None, fixed=None, estimate=None, lower=None, upper=None, scenarios=0,
                    warnings=["no scenario outside stratum X with a value"])
    estimate = stratified_estimate(
        [PairedDifference(m[1] - m[0], *info[scenario], scenario, train_seed)
         for (scenario, train_seed), m in sorted(means.items())], draws=draws, renormalize_missing=True)
    levels = [stratified_mean([(info[key[0]][0], m[i]) for key, m in primary.items()], renormalize_missing=True)
              for i in (0, 1)]
    result.update(estimate.to_dict(), original=levels[0], fixed=levels[1],
                  scenarios=sum(estimate.stratum_scenarios.values()))
    result["warnings"] = list(result["warnings"])
    if incomplete:
        result["warnings"].append("scenarios without all training seeds left out: {}".format(incomplete))
    return result


def _signals(pairs: Sequence[Tuple[Run, Run]], draws: int) -> Dict[str, Any]:
    """Realized green seconds of the timed signals, for pairs that recorded them on both sides."""
    unrecorded = {
        "legacy Original": sum("tls_green_s" not in a.result and is_legacy(a) for a, _ in pairs),
        "Original": sum("tls_green_s" not in a.result and not is_legacy(a) for a, _ in pairs),
        "Fixed": sum("tls_green_s" not in b.result for _, b in pairs)}
    notes = ["unrecorded on {} ({} of {} pairs)".format(side, n, len(pairs)) for side, n in unrecorded.items() if n]
    both = [pair for pair in pairs if all("tls_green_s" in run.result for run in pair)]
    signals = sorted({tls for pair in both for run in pair for tls in run.result["tls_green_s"]})
    return {"notes": notes, "signals": {
        tls: {name: _estimate(both, lambda run, name=name, tls=tls: (run.result.get(name) or {}).get(tls), draws)
              for name in SIGNAL_METRICS} for tls in signals}}


def compare(orig_dir, fixed_dir, mode: str = COMMON_ROUTES, golden=None, draws: int = 10000,
            allow_legacy_orig_routes: bool = False) -> Dict[str, Any]:
    """Compare two directories. Raises ``ComparisonError`` if they do not form clean pairs."""
    if mode not in (COMMON_ROUTES, COMMON_REQUESTS):
        raise ValueError("Unknown mode {!r}".format(mode))
    originals, fixeds = load_side(orig_dir, "Original"), load_side(fixed_dir, "Fixed")
    (first, second) = (next(iter(side.values())) for side in (originals, fixeds))
    orig_net, fixed_net = first.net_sha256, second.net_sha256
    if orig_net == fixed_net:
        _refuse("Both directories used the same simulation net {}".format(orig_net))
    if first.demand_net_sha256 not in (None, orig_net):
        _refuse("The Original runs used the demand of another net")
    if mode == COMMON_ROUTES and second.demand_net_sha256 != orig_net:
        _refuse("common-routes needs Fixed runs made with --demand-net <Original net>")
    if mode == COMMON_REQUESTS and second.demand_net_sha256 not in (None, fixed_net):
        _refuse("The Fixed runs used --demand-net: compare them in mode common-routes")
    if golden is not None:
        try:
            validate_golden(_read_json(Path(golden)), orig_net)
        except GoldenError as error:
            _refuse("{}: {}".format(golden, error))

    keys = [key for key in originals if key in fixeds]
    if not keys:
        _refuse("The directories have no run in common")
    pairs = [(originals[key], fixeds[key]) for key in keys]
    problems: List[str] = []
    evidence: Counter = Counter()
    for orig, fixed in pairs:
        problems += setting_problems(orig, fixed)
        problems += filter(None, [eta_version_problem(orig, fixed, golden is not None),
                                  ledger_code_problem(orig, fixed, allow_legacy_orig_routes)])
    if problems:
        _refuse("The pairs do not have the same settings", problems)
    for orig, fixed in pairs:
        if mode == COMMON_ROUTES:
            found, basis = route_problems(orig, fixed, allow_legacy_orig_routes)
            evidence[basis] += 1
        else:
            found, basis = request_problems(orig, fixed), None
        problems += found
    if problems:
        _refuse("The pairs do not have the same demand", problems)

    warnings = []
    legacy = legacy_provenance(pairs, mode)
    if legacy:
        warnings.append(legacy["note"])
    if any("default.departlane" not in run.provenance["effective_options"] for pair in pairs for run in pair):
        warnings.append("some runs did not record the default departure lane and speed")

    arms: Dict[str, Any] = {}
    for arm in sorted({orig.result["arm"] for orig, _ in pairs}):
        rows = [pair for pair in pairs if pair[0].result["arm"] == arm]
        reasons = sorted({reason for pair in rows for run in pair for reason in _reasons(run)})
        arms[arm] = {
            "pairs": len(rows),
            "metrics": {name: _estimate(rows, lambda run, name=name: run.result.get(name), draws)
                        for name in METRICS},
            "teleport_reasons": {name: _estimate(rows, lambda run, name=name: _reasons(run).get(name, 0), draws)
                                 for name in reasons},
            "tls_green_s": _signals(rows, draws)}
    return {
        "mode": mode, "orig_dir": str(orig_dir), "fixed_dir": str(fixed_dir), "orig_net_sha256": orig_net,
        "fixed_net_sha256": fixed_net, "eta_versions": sorted({(_versions(a)[0], _versions(b)[0]) for a, b in pairs}),
        "pairs": len(pairs), "route_evidence": dict(evidence), "legacy_provenance": legacy, "weights": NYC_WEIGHTS,
        "unpaired_original": [_key_text(key) for key in originals if key not in fixeds],
        "unpaired_fixed": [_key_text(key) for key in fixeds if key not in originals],
        "warnings": warnings, "arms": arms}


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def format_report(report: Mapping[str, Any]) -> str:
    def number(value):
        if value is None:
            return "n/a"
        return "{:.4f}".format(value) if abs(value) < 10 else "{:.1f}".format(value)

    lines = ["Fixed - Original, {} pairs, mode {}".format(report["pairs"], report["mode"]),
             "Original net {}, Fixed net {}".format(report["orig_net_sha256"][:12], report["fixed_net_sha256"][:12])]
    for side in ("original", "fixed"):
        unpaired = report["unpaired_" + side]
        lines.append("Unpaired {} runs: {}".format(side.capitalize(), len(unpaired)))
        lines += ["  " + text for text in unpaired]
    lines += ["WARNING: " + text for text in report["warnings"]]
    for arm, entry in report["arms"].items():
        lines += ["", "{} ({} pairs)".format(arm, entry["pairs"]),
                  "  {:26s} {:>11s} {:>11s} {:>11s}  {:25s} {:>9s}".format(
                      "metric", "Original", "Fixed", "delta", "95% interval", "scenarios")]
        rows = list(entry["metrics"].items())
        rows += [("teleports: " + name, row) for name, row in entry["teleport_reasons"].items()]
        rows += [("{} {}".format(name, tls), row) for tls, values in entry["tls_green_s"]["signals"].items()
                 for name, row in values.items()]
        for name, row in rows:
            # With one destination in a stratum, the bootstrap leaves out its variance.
            interval = ("[{}, {}]".format(number(row["lower"]), number(row["upper"]))
                        if row["scenarios"] and min(row["stratum_destinations"].values()) >= 2
                        else "too few destinations")
            lines.append("  {:26s} {:>11s} {:>11s} {:>11s}  {:25s} {:9d}".format(
                name, number(row["original"]), number(row["fixed"]), number(row["estimate"]), interval,
                row["scenarios"]))
        lines += ["  tls_green_s: " + text for text in entry["tls_green_s"]["notes"]]
        lines += ["  note: " + text for text in dict.fromkeys(text for _, row in rows for text in row["warnings"])]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--orig-dir", required=True, metavar="RUN_DIR", help="runs on the Original net")
    parser.add_argument("--fixed-dir", required=True, metavar="RUN_DIR", help="runs on the Fixed net")
    parser.add_argument("--mode", choices=(COMMON_ROUTES, COMMON_REQUESTS), default=COMMON_ROUTES)
    parser.add_argument("--allow-eta-v2-vs-v3-golden", metavar="PATH", dest="golden",
                        help="artifact of tools/eta_golden.py. Accepts lane-group-2 on Original against "
                             "lane-group-3 on Fixed")
    parser.add_argument("--allow-legacy-orig-routes", action="store_true",
                        help="accept Original runs from before demand hashes were recorded, if both routes.rou.xml "
                             "agree. Their deadlines, departure defaults and ledger code stay unverified, which "
                             "the report says")
    parser.add_argument("--draws", type=int, default=10000, help="bootstrap draws")
    parser.add_argument("--json", metavar="OUT", help="also write the full report")
    args = parser.parse_args(argv)
    try:
        report = compare(args.orig_dir, args.fixed_dir, args.mode, args.golden, args.draws,
                         args.allow_legacy_orig_routes)
    except ComparisonError as error:
        raise SystemExit("REFUSED: {}".format(error))
    print(format_report(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
