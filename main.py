'''
This test file needs the following files:
STR_SUMO.py, RouteController.py, Util.py, test.net.xml, test.rou.xml, myconfig.sumocfg and corresponding SUMO libraries.
'''
import argparse

from core.provenance import resolve_traci_backend

if __name__ == "__main__":
    # The modules below import TraCI, so the backend has to be known before them.
    _backend_parser = argparse.ArgumentParser(add_help=False)
    _backend_parser.add_argument("--backend", choices=["traci", "libsumo"], default="traci")
    _backend_parser.add_argument("--allow-backend-fallback", action="store_true")
    _backend_args, _ = _backend_parser.parse_known_args()
    resolve_traci_backend(
        _backend_args.backend, allow_fallback=_backend_args.allow_backend_fallback, install=True)

from core.STR_SUMO import StrSumo, build_runtime_sumocfg
import os
import sys
from xml.dom.minidom import parse, parseString
from core.Util import *
from controller.RouteController import *
from controller.DijkstraController import DijkstraPolicy
from controller.MAPPOController import MAPPOPolicy, load_mappo_checkpoint
from core.target_vehicles_generation_protocols import *
from core.ledger_runner import InsertionTimeView, Scenario, run_scenario
from core.mappo import describe_checkpoint, format_checkpoint_description, ledger_required
from core.provenance import backend_name, derive_stream_seed, sha256_file
from core.run_config import RUN_CONFIG_KEY, EvalProtocolConfig, RunConfig
from tools.stats_protocol import refuse_test_seeds
import copy
import dataclasses
import tempfile
import numpy as np

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("No environment variable SUMO_HOME!")

from sumolib import checkBinary
import sumolib
import traci


DEFAULT_SUMOCFG = "./configurations/myconfig.sumocfg"

DEFAULT_EVAL_SEEDS = ""
for i in range(10,20):
    DEFAULT_EVAL_SEEDS += str(4000+i) + ","
DEFAULT_EVAL_SEEDS = DEFAULT_EVAL_SEEDS[:-1]  # Remove trailing comma


def parse_seed_list(raw_value):
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return []
    return [int(token.strip()) for token in raw_value.split(",") if token.strip()]


def build_parser():
    parser = argparse.ArgumentParser(description="Run inference-time routing controllers in SUMO.")
    parser.add_argument(
        "--checkpoint", "--model-path",
        dest="model_path",
        default=None,
        help="Optional model checkpoint path. Defaults to the best frozen-eval checkpoint when present, otherwise the final checkpoint.",
    )
    parser.add_argument(
        "--sumocfg",
        default=DEFAULT_SUMOCFG,
        help="Path to SUMO .sumocfg file. Its network should be the one the checkpoint was trained on.",
    )
    parser.add_argument(
        "--allow-net-mismatch",
        action="store_true",
        help="Run a checkpoint on another network than the one it was trained on.",
    )
    parser.add_argument(
        "--spawn-interval",
        type=float,
        default=0.5,
        help="Release spacing for generated controlled vehicles. Defaults to frozen-eval training value.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional single seed for reproducible inference vehicle generation. Overrides --seeds.",
    )
    parser.add_argument(
        "--seeds",
        default=DEFAULT_EVAL_SEEDS,
        help="Comma-separated seeds for repeated Dijkstra/MAPPO comparison runs.",
    )
    parser.add_argument(
        "--controlled-vehicles",
        type=int,
        default=450,
        help="Number of controlled vehicles. Defaults to the frozen-eval training value.",
    )
    parser.add_argument(
        "--uncontrolled-vehicles",
        type=int,
        default=150,
        help="Number of uncontrolled background vehicles. Defaults to the frozen-eval training value.",
    )
    parser.add_argument(
        "--pattern",
        type=int,
        default=2,
        help="Vehicle generation pattern. Defaults to the training/frozen-eval pattern.",
    )
    parser.add_argument(
        "--traci-port",
        type=int,
        default=8873,
        help="TraCI port for SUMO inference runs. Use a different value if the port is busy.",
    )
    parser.add_argument(
        "--eval-policy",
        choices=["greedy", "stochastic"],
        default="greedy",
        help="MAPPO route selection at inference. greedy=argmax (reproducible); "
             "stochastic=sample from the policy so the fleet spreads across alternative "
             "routes. See docs/selfless_routing_analysis.md (§5).",
    )
    parser.add_argument(
        "--fast-mode",
        dest="fast_mode",
        action="store_true",
        help="Enable the stripped runtime SUMO config, skip heavy output files, and reduce log overhead.",
    )
    parser.add_argument(
        "--no-fast-mode",
        dest="fast_mode",
        action="store_false",
        help="Disable fast mode and keep the heavier debug outputs.",
    )
    parser.add_argument(
        "--disable-detour-throttle",
        action="store_true",
        help="Disable the Layer A saturation-aware detour veto. When ON (default), a "
             "detour onto a near-capacity alternative falls back to the shortest-path "
             "baseline at network saturation. See docs/coordination_throttle.md.",
    )
    parser.add_argument(
        "--disable-route-reservations",
        action="store_true",
        help="Disable the Layer B anticipatory reservation field at inference. When ON "
             "(default), committed routes book their leading edges so later deciders score "
             "against effective (live + reserved) density. See docs/coordination_throttle.md.",
    )
    parser.add_argument(
        "--use-ledger",
        dest="use_ledger",
        action="store_true",
        help="Score with the trip ledger: seconds from scheduled release to arrival, where a trip "
             "that fails or was teleported counts until step 4000. Writes no shared files. "
             "Turned on by itself for checkpoints of the matched executor.",
    )
    parser.add_argument(
        "--no-use-ledger",
        dest="use_ledger",
        action="store_false",
        help="Insist on the legacy run. An error for checkpoints of the matched executor.",
    )
    parser.add_argument(
        "--backend",
        choices=["traci", "libsumo"],
        default="traci",
        help="SUMO backend. libsumo is faster and has no port or GUI.",
    )
    parser.add_argument(
        "--allow-backend-fallback",
        action="store_true",
        help="Use traci, with a warning, if libsumo is not installed.",
    )
    parser.set_defaults(fast_mode=True, use_ledger=None)
    return parser


def resolve_model_path(raw_model_path=None):
    if raw_model_path:
        return raw_model_path
    best_model_path = "./configurations/model/mappo_policy_nyc.best.pt"
    final_model_path = "./configurations/model/mappo_policy_nyc.pt"
    if os.path.exists(best_model_path):
        return best_model_path
    return final_model_path


def resolve_sumocfg_paths(sumocfg_path):
    """(network path, route path) of a .sumocfg, resolved against its own directory like SUMO does."""
    config_dir = os.path.dirname(os.path.abspath(sumocfg_path))
    dom = parse(str(sumocfg_path))

    def resolve(tag):
        values = [node.getAttribute("value").strip() for node in dom.getElementsByTagName(tag)]
        if len(values) != 1 or not values[0] or "," in values[0]:
            raise ValueError("{} needs exactly one <{}> entry with one file, found {}".format(
                sumocfg_path, tag, values))
        return os.path.normpath(os.path.join(config_dir, values[0]))

    return resolve("net-file"), resolve("route-files")


def resolve_connection_info(connection_info, sumocfg_path):
    """``connection_info``, or that of the network of ``sumocfg_path`` if it is None."""
    if connection_info is not None:
        return connection_info
    return ConnectionInfo(resolve_sumocfg_paths(sumocfg_path)[0])


def check_checkpoint_net_compatibility(info, net_path, allow_mismatch=False):
    """Refuse a checkpoint that was trained on another network than ``net_path``.

    Checkpoints that did not record their network are accepted.
    """
    trained_on = (info.get("training") or {}).get("net_sha256")
    if not trained_on:
        return
    selected = sha256_file(net_path)
    if selected == trained_on:
        return
    message = "{} was trained on the network with SHA-256 {}, but {} has SHA-256 {}.".format(
        info.get("path", "The checkpoint"), trained_on, net_path, selected)
    if not allow_mismatch:
        raise ValueError(
            message + " Select its network with --sumocfg, for the Fixed NYC map --sumocfg "
            "configurations/fixed/myconfig_fixed.sumocfg (or pass --allow-net-mismatch to run it anyway).")
    print("WARNING: " + message + " Continuing because of --allow-net-mismatch.")


def announce_checkpoint(model_path, is_default):
    """Print where the checkpoint comes from. Returns its description."""
    info = describe_checkpoint(model_path)
    print(format_checkpoint_description(info))
    if is_default and not info["has_run_config"]:
        print("WARNING: no --checkpoint was given, so this is the default legacy checkpoint. It is not the "
              "best policy known (that is mappo_policy_nyc_phase2b.best.pt). Name the one you mean to test.")
    return info


def prepare_evaluation(args, model_path, net_path=None):
    """Check seeds and checkpoint before any demand exists. Returns the seeds.

    The checkpoint must also have been trained on the network ``net_path``. By default
    that is the network of ``args.sumocfg``.
    Sets ``args.use_ledger`` to what the checkpoint needs.
    """
    seeds = resolve_run_seeds(args.seed, args.seeds)
    refuse_test_seeds(seeds, "main.py")
    info = announce_checkpoint(model_path, is_default=args.model_path is None)
    if net_path is None and getattr(args, "sumocfg", None):
        net_path = resolve_sumocfg_paths(args.sumocfg)[0]
    if net_path is not None:
        check_checkpoint_net_compatibility(info, net_path, getattr(args, "allow_net_mismatch", False))
    requested, args.use_ledger = args.use_ledger, ledger_required(info, args.use_ledger)
    if args.use_ledger and requested is None:
        print("Matched executor: full initial routes and the trip ledger are turned on.")
    return seeds


def evaluate_with_ledger(args, model_path, seeds, sumocfg_path=None, connection_info=None):
    """Compare MAPPO with Dijkstra on ledger costs.

    A checkpoint of the matched executor is compared with the fastest free-flow route
    on the same executor. One of the junction stack is compared with legacy Dijkstra.
    ``sumocfg_path`` defaults to ``args.sumocfg``. ``connection_info`` must describe its network;
    without it, that network is read.
    """
    if sumocfg_path is None:
        sumocfg_path = getattr(args, "sumocfg", None) or DEFAULT_SUMOCFG
    connection_info = resolve_connection_info(connection_info, sumocfg_path)
    checkpoint = load_mappo_checkpoint(model_path)[2]
    saved = checkpoint.get(RUN_CONFIG_KEY)
    config = RunConfig.from_dict(saved) if saved is not None else None
    matched = config is not None and config.interface.route_executor == "matched"
    protocol = dataclasses.replace(
        config.protocol if config is not None else EvalProtocolConfig(), backend=backend_name(traci))
    net_path = connection_info.net_filename
    net = sumolib.net.readNet(net_path, withPrograms=True)
    scenario = Scenario(sumocfg_path, net_path, args.controlled_vehicles,
                        args.uncontrolled_vehicles, args.pattern, args.spawn_interval)

    def dijkstra(vehicles):
        if matched:
            return DijkstraPolicy(connection_info, "freeflow_time", explicit_route=True, net=net)
        return DijkstraPolicy(connection_info)

    def mappo(vehicles, seed):
        return MAPPOPolicy(
            {vid: InsertionTimeView(vehicle) for vid, vehicle in vehicles.items()} if not matched else vehicles,
            connection_info, model_path, net_xml_file=net_path, net=net,
            deterministic=args.eval_policy == "greedy",
            rng=np.random.default_rng(derive_stream_seed(seed, "deployment")),
            detour_throttle=False if args.disable_detour_throttle else None,
            route_reservations=False if args.disable_route_reservations else None)

    rows = {"Dijkstra": [], "MAPPO": []}
    for seed in seeds:
        for name, build_controller in (
                ("Dijkstra", dijkstra), ("MAPPO", lambda vehicles: mappo(vehicles, seed))):
            with tempfile.TemporaryDirectory(prefix="str_main_") as run_dir:
                row = run_scenario(scenario, seed, run_dir, connection_info, build_controller,
                                   protocol, matched=matched).summary()
            rows[name].append(row)
            print("[LEDGER] seed={} {}: mean_cost={:.1f} p90={:.1f} teleports={} unfinished={:.1%}".format(
                seed, name, row["mean_cost"], row["p90"], row["teleports"], row["unfinished"]))
    for name, results in rows.items():
        print("[LEDGER] {} over {} seed(s): mean_cost={:.1f} (teleports accepted: {:.1f})".format(
            name, len(results), sum(r["mean_cost"] for r in results) / len(results),
            sum(r["mean_cost_ts1"] for r in results) / len(results)))
    return rows


def resolve_run_seeds(single_seed=None, seed_list_raw=None):
    if single_seed is not None:
        return [int(single_seed)]
    seeds = parse_seed_list(seed_list_raw)
    if seeds:
        return seeds
    return parse_seed_list(DEFAULT_EVAL_SEEDS)


# use vehicle generation protocols to generate vehicle list
def get_controlled_vehicles(route_filename, connection_info, \
    num_controlled_vehicles=20, num_uncontrolled_vehicles=30, pattern = 2,
    spawn_interval=None, seed=None, run_dir=None):
    '''
    :param @route_filename <str>: the name of the route file to generate
    :param @connection_info <object>: an object that includes the map inforamtion
    :param @num_controlled_vehicles <int>: the number of vehicles controlled by the route controller
    :param @num_uncontrolled_vehicles <int>: the number of vehicles not controlled by the route controller
    :param @pattern <int>: one of four possible patterns. FORMAT:
    :param @spawn_interval <float|None>: optional controlled-vehicle release spacing
    :param @seed <int|None>: optional seed for reproducible route generation
    :param @run_dir <str|None>: optional directory for all generated files, including trips.trips.xml
            -- CASES BEGIN --
                #1. one start point, one destination for all target vehicles
                #2. ranged start point, one destination for all target vehicles
                #3. ranged start points, ranged destination for all target vehicles
            -- CASES ENDS --
    '''
    vehicle_dict = {}
    print(connection_info.net_filename)
    generator = target_vehicles_generator(connection_info.net_filename)

    # list of target vehicles is returned by generate_vehicles
    vehicle_list = generator.generate_vehicles(
        num_controlled_vehicles,
        num_uncontrolled_vehicles,
        pattern,
        route_filename,
        connection_info.net_filename,
        spawn_interval=spawn_interval,
        seed=seed,
        run_dir=run_dir,
    )

    for vehicle in vehicle_list:
        vehicle_dict[str(vehicle.vehicle_id)] = vehicle

    return vehicle_dict


def test_dijkstra_policy(vehicles, fast_mode=False, traci_port=8873, sumocfg_path=DEFAULT_SUMOCFG,
                         route_file_override=None, runtime_sumocfg_path=None, connection_info=None, sumo_binary=None):
    """See run_simulation() for the options."""
    print("Testing Dijkstra's Algorithm Route Controller")
    sumocfg_path = sumocfg_path or DEFAULT_SUMOCFG
    connection_info = resolve_connection_info(connection_info, sumocfg_path)
    scheduler = DijkstraPolicy(connection_info)
    return run_simulation(
        scheduler, vehicles, fast_mode=fast_mode, traci_port=traci_port, sumocfg_path=sumocfg_path,
        route_file_override=route_file_override, runtime_sumocfg_path=runtime_sumocfg_path,
        connection_info=connection_info, sumo_binary=sumo_binary)


def test_mappo(vehicles, model_path, fast_mode=False, traci_port=8873, deterministic=True,
               detour_throttle=None, route_reservations=None, seed=0, sumocfg_path=DEFAULT_SUMOCFG,
               route_file_override=None, runtime_sumocfg_path=None, connection_info=None, sumo_binary=None):
    """See run_simulation() for the options."""
    print("Testing MAPPO Route Controller ({} inference)".format("greedy" if deterministic else "stochastic"))
    sumocfg_path = sumocfg_path or DEFAULT_SUMOCFG
    connection_info = resolve_connection_info(connection_info, sumocfg_path)
    scheduler = MAPPOPolicy(
        vehicles, connection_info, model_path, net_xml_file=connection_info.net_filename,
        deterministic=deterministic,
        detour_throttle=detour_throttle, route_reservations=route_reservations,
        rng=np.random.default_rng(derive_stream_seed(seed, "deployment")),
    )
    return run_simulation(
        scheduler, vehicles, fast_mode=fast_mode, traci_port=traci_port, sumocfg_path=sumocfg_path,
        route_file_override=route_file_override, runtime_sumocfg_path=runtime_sumocfg_path,
        connection_info=connection_info, sumo_binary=sumo_binary)


def run_simulation(scheduler, vehicles, fast_mode=False, traci_port=8873, sumocfg_path=DEFAULT_SUMOCFG,
                   route_file_override=None, runtime_sumocfg_path=None, connection_info=None, sumo_binary=None):
    """
    :param route_file_override: optional route file that replaces the one of the config. Needs runtime_sumocfg_path.
    :param runtime_sumocfg_path: optional place for the config that SUMO runs, instead of next to the source config.
    :param connection_info: network of sumocfg_path. Read from there by default.
    :param sumo_binary: SUMO executable. Found with checkBinary by default.
    """
    sumocfg_path = sumocfg_path or DEFAULT_SUMOCFG
    connection_info = resolve_connection_info(connection_info, sumocfg_path)
    if sumo_binary is None:
        sumo_binary = checkBinary('sumo')
    simulation = StrSumo(scheduler, connection_info, vehicles)
    if route_file_override is None and runtime_sumocfg_path is None:
        runtime_sumocfg = build_runtime_sumocfg(sumocfg_path, fast_mode=fast_mode)
    else:
        runtime_sumocfg = build_runtime_sumocfg(
            sumocfg_path, fast_mode=fast_mode, output_path=runtime_sumocfg_path, route_file=route_file_override)

    """
    The traci start below uses the file of --sumocfg. It should name the network that the checkpoint was trained on with train_rl.py --sumocfg.

    Output from main.py will be located in main_output to avoid confusion with the output generated by train_rl.py which located in configurations
    """
    traci_command = [sumo_binary, "-c", runtime_sumocfg, "--quit-on-end"]
    if fast_mode:
        traci_command.extend(["--no-step-log", "--no-warnings"])
    else:
        traci_command.extend([
            "--tripinfo-output", "./main_output/trips.trips.xml",
            "--fcd-output", "./main_output/testTrace.xml",
        ])
    if backend_name(traci) == "libsumo":
        traci.start(traci_command)  # Runs in this process, without a port.
    else:
        traci.start(traci_command, port=int(traci_port))
    try:
        total_time, end_number, deadlines_missed, stats = simulation.run(
            verbose=not fast_mode,
            return_stats=True,
            print_runtime_summary=True,
        )
        if end_number > 0:
            avg_timespan = str(total_time / end_number)
        else:
            avg_timespan = "N/A (no vehicles reached destination)"
        print("Average timespan: {}, total vehicle number: {}, total vehicles reached destination: {}".format(avg_timespan,\
            str(len(vehicles)), str(end_number)))
        if isinstance(stats, dict):
            print(
                "Travel summary: completion={:.3f}, p50={:.2f}, p90={:.2f}, tail_gap={:.2f}, p95/p50={:.2f}, timeout_rate={:.3f}".format(
                    float(stats.get("completion_rate", 0.0)),
                    float(stats.get("p50_travel_time", 0.0)),
                    float(stats.get("p90_travel_time", 0.0)),
                    float(stats.get("tail_completion_gap_steps", 0.0)),
                    float(stats.get("p95_to_p50_travel_ratio", 0.0)),
                    float(stats.get("timeout_rate", 0.0)),
                )
            )
        print(str(deadlines_missed) + ' deadlines missed.')
        return stats
    finally:
        if traci.isLoaded():
            traci.close()


def summarize_runs(label, rows):
    rows = [row for row in rows if isinstance(row, dict)]
    if not rows:
        return

    def mean_metric(key):
        values = [float(row.get(key, 0.0)) for row in rows]
        return sum(values) / float(len(values))

    print(
        "{} summary over {} run(s): completion={:.3f}, avg={:.2f}, p50={:.2f}, p90={:.2f}, tail_gap={:.2f}, p95/p50={:.2f}, timeout={:.3f}".format(
            label,
            len(rows),
            mean_metric("completion_rate"),
            mean_metric("avg_travel_time"),
            mean_metric("p50_travel_time"),
            mean_metric("p90_travel_time"),
            mean_metric("tail_completion_gap_steps"),
            mean_metric("p95_to_p50_travel_ratio"),
            mean_metric("timeout_rate"),
        )
    )


def evaluate_legacy(args, model_path, seeds, sumocfg_path=None, connection_info=None, sumo_binary=None):
    """Compare MAPPO with Dijkstra on the legacy run.

    ``sumocfg_path`` defaults to ``args.sumocfg``. ``connection_info`` must describe its network;
    without it, that network is read. ``sumo_binary`` defaults to the installed SUMO.
    The demand and the config of each seed live in a temporary directory, so the route file
    that --sumocfg names is never written.
    """
    if sumocfg_path is None:
        sumocfg_path = getattr(args, "sumocfg", None) or DEFAULT_SUMOCFG
    connection_info = resolve_connection_info(connection_info, sumocfg_path)
    if sumo_binary is None:
        sumo_binary = checkBinary('sumo')
    dijkstra_results = []
    rl_results = []
    for seed in seeds:
        with tempfile.TemporaryDirectory(prefix="str_main_legacy_") as tmp_dir:
            temp_route_file = os.path.join(tmp_dir, "routes.rou.xml")
            run_options = {
                "connection_info": connection_info,
                "sumo_binary": sumo_binary,
                "sumocfg_path": sumocfg_path,
                "route_file_override": temp_route_file,
                "runtime_sumocfg_path": os.path.join(tmp_dir, "runtime.sumocfg"),
            }
            vehicles = get_controlled_vehicles(
                temp_route_file,
                connection_info,
                args.controlled_vehicles,
                args.uncontrolled_vehicles,
                pattern=args.pattern,
                spawn_interval=args.spawn_interval,
                seed=seed,
                run_dir=tmp_dir,
            )
            print("Scenario seed:", seed)
            #print the controlled vehicles generated
            if not args.fast_mode:
                for vid, v in vehicles.items():
                    print("id: {}, destination: {}, start time:{}, deadline: {};".format(vid, \
                        v.destination, v.start_time, v.deadline))
            dijkstra_results.append(
                test_dijkstra_policy(
                    copy.deepcopy(vehicles), fast_mode=args.fast_mode, traci_port=args.traci_port, **run_options)
            )
            print("Using MAPPO checkpoint:", model_path)
            rl_results.append(
                test_mappo(
                    copy.deepcopy(vehicles), model_path, fast_mode=args.fast_mode,
                    traci_port=args.traci_port, deterministic=(args.eval_policy == "greedy"),
                    detour_throttle=False if args.disable_detour_throttle else None,
                    route_reservations=False if args.disable_route_reservations else None,
                    seed=seed,
                    **run_options,
                )
            )
    summarize_runs("Dijkstra", dijkstra_results)
    summarize_runs("MAPPO", rl_results)
    return {"Dijkstra": dijkstra_results, "MAPPO": rl_results}


if __name__ == "__main__":
    args = build_parser().parse_args()
    model_path = resolve_model_path(args.model_path)
    sumo_binary = checkBinary('sumo')
    # sumo_binary = checkBinary('sumo')#use this line if you do not want the UI of SUMO

    net_file, _ = resolve_sumocfg_paths(args.sumocfg)
    run_seeds = prepare_evaluation(args, model_path, net_file)
    init_connection_info = ConnectionInfo(net_file)
    print(
        "Inference scenario: controlled={}, uncontrolled={}, pattern={}, spawn_interval={}, seeds={}".format(
            args.controlled_vehicles,
            args.uncontrolled_vehicles,
            args.pattern,
            args.spawn_interval,
            ",".join(str(seed) for seed in run_seeds),
        )
    )
    if args.use_ledger:
        evaluate_with_ledger(
            args, model_path, run_seeds, sumocfg_path=args.sumocfg, connection_info=init_connection_info)
        sys.exit(0)
    evaluate_legacy(
        args, model_path, run_seeds, sumocfg_path=args.sumocfg, connection_info=init_connection_info,
        sumo_binary=sumo_binary)
