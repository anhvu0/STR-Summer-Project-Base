"""Entry point for training the MAPPO routing policy."""
import argparse
import os

# Nothing here may import TraCI, directly or through the pipeline: main() first picks
# the backend. libsumo runs SUMO in-process and returns the same values as TraCI without
# the socket round-trips. It is registered as "traci" for this process only.
from core.provenance import resolve_traci_backend, seed_all_rngs
from core.run_claim import (
    OutputClaimError, claim_paths, default_best_path, junction_records, matched_records, planned_outputs,
    refuse_existing, run_directory,
)

LEGACY_MODEL_OUTPUT = "./configurations/model/mappo_policy_nyc.pt"
# Median seconds between route decisions at the legacy cadence: 94, 82 and 88 in the first
# three clean episodes of an untrained policy. Measure it again on trained P1 policies.
F3_GAE_TIME_SCALE_S = 88.0


def parse_eval_seeds(raw_value):
    raw_value = (raw_value or "").strip()
    if not raw_value:
        return []
    return [int(token.strip()) for token in raw_value.split(",") if token.strip()]


def build_parser():
    """
    Build the CLI argument parser.
    """
    parser = argparse.ArgumentParser(description="Train a routing policy with MAPPO.")
    parser.add_argument(
        "--sumocfg",
        default="./configurations/myconfig.sumocfg",
        help="Path to SUMO .sumocfg file.",
    )       #If you change the sumocfg file, you need to retrain the model so it will reflect new files in there. At least for now until we can generalize routes and net

    parser.add_argument(
        "--model-output",
        default=None,
        help="Path to save the trained model. Default: the directory of --run-name. Without either, the junction "
             "executor uses {} and the matched one refuses to start.".format(LEGACY_MODEL_OUTPUT),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Give the run its own directory <runs-root>/<first 8 characters of the network hash>/<run-name>/"
             "seed<seed>, with policy.pt and policy.best.pt. The junction executor then also keeps its demand, "
             "SUMO config and metrics there, in runtime/. Use one name per arm.",
    )
    parser.add_argument("--runs-root", default="runs/train", help="Parent directory of the runs with a --run-name.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete and replace the outputs of an earlier run. By default training refuses to start "
                             "if any exist. A run that is still going is never replaced.")
    parser.add_argument(
        "--best-model-output",
        default=None,
        help="Optional path for the best held-out frozen-eval checkpoint. Defaults to <model-output>.best.pt.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of training episodes.",
    )
    parser.add_argument(
        "--spawn-interval",
        type=float,
        default=0.5,
        help="Interval between vehicle spawns.",
    )
    parser.add_argument(
        "--num-target-vehicles",
        type=int,
        default=450,
        help="Number of controlled (RL) vehicles per episode.",
    )
    parser.add_argument(
        "--num-random-vehicles",
        type=int,
        default=150,
        help="Number of uncontrolled background vehicles per episode.",
    )
    parser.add_argument(
        "--target-pattern",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Demand pattern: 1=one O/D, 2=ranged origins -> one shared destination "
             "(creates corridor congestion; use this for the selfless-routing study), "
             "3=ranged origins -> ranged destinations (dispersed, ~no congestion).",
    )
    parser.add_argument(
        "--team-reward-alpha",
        type=float,
        default=1.0,
        help="Weight in [0,1] on the shared fleet-congestion cost internalized by each "
             "agent. 0 = purely individual (selfish) objective; >0 rewards relieving "
             "congestion for the whole fleet (selfless routing). Recommended: 1.0.",
    )
    parser.add_argument(
        "--team-reward-scale",
        type=float,
        default=0.30,
        help="Per-step magnitude (travel-time units) of the shared fleet-congestion cost "
             "before scaling by --team-reward-alpha.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=25,
        help="Run frozen held-out inference evaluation every N episodes. 0 disables frozen evaluation.",
    )
    parser.add_argument(
        "--eval-seeds",
        default=None,
        help="Comma-separated held-out seeds for frozen inference evaluation. Default: 6000-6010 with the "
             "junction executor; with the matched one the first 40 seeds of VAL-select outside stratum X, "
             "so an evaluation takes several times longer. VAL-select is 31000-31999.",
    )
    parser.add_argument(
        "--eval-spawn-interval",
        type=float,
        default=0.5,
        help="Optional spawn interval override for held-out frozen inference evaluation.",
    )
    parser.add_argument(
        "--eval-policy",
        choices=["greedy", "stochastic"],
        default="greedy",
        help="Deployment / frozen-eval route selection mode. greedy=argmax (reproducible); "
             "stochastic=sample from the policy so the fleet spreads across alternative routes "
             "(option (b) in docs/selfless_routing_analysis.md).",
    )
    parser.add_argument(
        "--eval-stochastic-samples",
        type=int,
        default=3,
        help="Extra sampled-policy rollouts per seed in frozen eval. A greedy-argmax eval on "
             "fixed seeds is bit-identical across checkpoints until the argmax flips, so it "
             "cannot detect sub-argmax learning; the stochastic pass exposes it. 0 disables.",
    )
    parser.add_argument(
        "--disable-tail-delay-penalty",
        action="store_true",
        help="Zero the tail-delay penalty, which otherwise escalates exactly when a vehicle "
             "detours (structurally anti-selfless). Part of the arm-C 'full authority' config."
             "Include it in the cli to turn it to True. True is better because False actually add selfish noises.",
    )
    parser.add_argument(
        "--disable-route-balance",
        action="store_true",
        help="Zero the legacy hand-crafted route_balance reward so the principled team-reward "
             "term is the sole selfless driver. Part of the arm-C 'full authority' config."
             "Include it in the cli to turn it to True. True is better because False actually add selfish noises.",
    )
    
    parser.add_argument(
        "--fast-mode",
        dest="fast_mode",
        action="store_true",
        help="Enable the stripped runtime SUMO config and skip heavy output files for faster iteration.",
    )
    parser.add_argument(
        "--no-fast-mode",
        dest="fast_mode",
        action="store_false",
        help="Disable fast mode and keep the heavier debug outputs.",
    )
    parser.add_argument("--actor-arch", choices=["mlp", "attention"], default="mlp",
                        help="Route scorer. mlp rates each candidate alone; attention compares the offered candidates, "
                             "with about as many parameters.")
    parser.add_argument("--actor-lr", type=float, default=3.0e-4, help="MAPPO actor learning rate.")
    parser.add_argument("--critic-lr", type=float, default=1.0e-3, help="MAPPO critic learning rate.")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Discount factor per simulated second. Default: 0.995 (legacy) or 1.0 (clean).")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda for advantage estimation.")
    parser.add_argument("--clip-epsilon", type=float, default=0.05, help="PPO clipping coefficient.")
    parser.add_argument("--entropy-coef", type=float, default=0.15,
                        help="Initial entropy bonus coefficient. Raised from 0.03 to combat entropy collapse (see diagnosis).")
    parser.add_argument("--entropy-coef-end", type=float, default=0.05,
                        help="Final entropy coefficient after linear annealing over all training episodes. "
                             "Set equal to --entropy-coef to disable annealing.")
    parser.add_argument("--value-coef", type=float, default=0.50, help="Value-loss coefficient.")
    parser.add_argument("--update-epochs", type=int, default=4, help="MAPPO epochs per episode rollout.")
    parser.add_argument("--minibatch-size", type=int, default=512, help="MAPPO minibatch size.")
    parser.add_argument("--target-kl", type=float, default=0.015, help="KL divergence threshold for early stopping per update epoch. 0 disables.")
    parser.add_argument(
        "--min-transitions-per-update",
        type=int,
        default=2048,
        help="Skip policy updates until at least this many decision transitions are collected.",
    )
    parser.add_argument(
        "--no-value-normalization",
        dest="normalize_value_targets",
        action="store_false",
        help="Disable running-statistics normalization of the critic's value target. "
             "Normalization is ON by default and keeps the value loss well-conditioned "
             "despite the large episode-to-episode swing in raw return scale.",
    )
    parser.add_argument(
        "--team-reward-mode",
        choices=["difference", "shared"],
        default="difference",
        help="How the fleet-congestion term is credited to each agent. "
             "difference=leave-one-out (each agent internalizes its slowness relative to "
             "the live fleet; the exogenous demand-driven common level cancels -> far higher "
             "learning signal-to-noise). shared=legacy global fleet-delay level paid identically "
             "by every agent. Recommended: difference."
             "Needs team_reward_alpha > 0 to have any effect.",
    )
    parser.add_argument(
        "--disable-route-reservations",
        action="store_true",
        help="Disable the Layer B anticipatory reservation field. When ON (default), a "
             "committed route books its leading edges in a decaying field so the route-"
             "candidate generator scores against effective (live + reserved) density, "
             "damping the simultaneous detour pile-on. See docs/coordination_throttle.md.",
    )
    parser.add_argument(
        "--disable-detour-throttle",
        action="store_true",
        help="Turn off Layer A, the detour veto, in frozen evaluation and in the saved protocol. "
             "It is on by default in legacy mode and off in clean mode.",
    )
    parser.add_argument("--backend", choices=["libsumo", "traci"], default="libsumo",
                        help="SUMO backend. It is an error if it is not installed.")
    parser.add_argument("--allow-backend-fallback", action="store_true",
                        help="Use traci, with a warning, if libsumo is not installed.")
    parser.add_argument(
        "--reward-mode",
        choices=["legacy", "clean"],
        default="legacy",
        help="legacy=shaped reward. clean=travel time only, scored by the trip ledger (a teleported "
             "trip costs as much as one stuck until the end), on the matched executor. The team, "
             "balance and tail options only apply to legacy.",
    )
    parser.add_argument(
        "--route-executor",
        choices=["junction", "matched"],
        default=None,
        help="junction=historical stack, only for the legacy reward. matched=full routes, G2 candidates and "
             "the trip ledger. Default: matched for clean, junction for legacy. "
             "--reward-mode legacy --route-executor matched is arm L0.",
    )
    parser.add_argument("--no-strict-protocol", dest="strict_protocol", action="store_false",
                        help="Matched executor: allow other demand patterns and frozen evaluation outside "
                             "VAL-select. TEST seeds stay forbidden. Not for reported results.")
    parser.add_argument("--schema-version", choices=["v1", "v2"], default="v1",
                        help="Candidate features. v2 adds live ETA, jam, queue, lane and signal values.")
    parser.add_argument("--generator-mode", choices=["G1", "G2"], default=None,
                        help="Candidate generator. G2 filters for feasibility first and flags the baseline. "
                             "Default: G2 with the matched executor, else G1.")
    parser.add_argument("--enable-live-eta", action="store_true",
                        help="F1: estimate travel times from current traffic. Use with --schema-version v2.")
    parser.add_argument("--include-signal-delay", action="store_true",
                        help="With --enable-live-eta: add the expected red-light wait (Webster). Off by default: "
                             "it made routing by live ETA worse on three DEV-cal seeds.")
    parser.add_argument("--no-live-route-pin", dest="pin_live_shortest", action="store_false",
                        help="With --enable-live-eta: offer the same G2 routes as without it, so the fastest live "
                             "route may be missing. For ablations of the ETA as a score.")
    parser.add_argument("--first-meaningful-branch", action="store_true",
                        help="F2 (matched executor only): first decision at the first edge with a real choice of turn.")
    parser.add_argument("--enable-f3-cadence", action="store_true",
                        help="F3 (matched executor only, needs --enable-live-eta): 20 s dwell, 15 s switching gain, "
                             "replanning after 60 s of waiting, lane support and a GAE trace in time.")
    parser.add_argument("--gae-time-scale", type=float, default=None,
                        help="Apply --gae-lambda once per this many seconds instead of once per decision. "
                             "Default: {:g} with --enable-f3-cadence, else off. 0 turns it off.".format(
                                 F3_GAE_TIME_SCALE_S))
    parser.add_argument("--residual-prior-beta", type=float, default=0.0,
                        help="F4: weight in 1/s of a bounded prior for the fastest candidate. 0 disables.")
    parser.add_argument("--residual-prior-kl-coef", type=float, default=0.0,
                        help="F4: weight of KL(policy || prior), which then replaces the entropy bonus. "
                             "Needed with --residual-prior-beta.")
    parser.add_argument("--allow-unregularized-prior", action="store_true",
                        help="F4: allow a prior without its KL term.")
    parser.add_argument("--stall-penalty-extra-rate", type=float, default=0.0,
                        help="Clean only: extra cost per second after 60 s of waiting, relative to the "
                             "normal cost. 0.5 is the planned value if the teleport guardrail fails.")
    parser.add_argument("--popart", dest="popart", action="store_true",
                        help="Keep critic predictions unchanged when value statistics move. Default with the matched executor.")
    parser.add_argument("--no-popart", dest="popart", action="store_false", help="Turn PopArt off.")
    parser.add_argument("--max-kl-rollback", type=float, default=0.03,
                        help="Undo an actor epoch that ends above this KL divergence. 0 disables.")
    parser.add_argument("--min-policy-decisions", type=int, default=None,
                        help="Update once this many decisions with a real choice are buffered. Default: 800 "
                             "with the matched executor; else --min-transitions-per-update applies instead.")
    parser.add_argument("--max-episodes-per-update", type=int, default=4,
                        help="With --min-policy-decisions: after this many episodes, update with at least 32 such "
                             "decisions or drop the data.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed of all random streams. With the matched executor it also sets the order of the "
                             "TRAIN scenarios; the junction executor always uses the episode number.")
    parser.add_argument("--torch-seed", type=int, default=None,
                        help="Separate seed for network weights and action sampling.")
    parser.add_argument("--p3-pilot", choices=["H1", "H2"], default=None,
                        help="Pilot of stage S4: train only on this Pattern 3 regime, which sets the load. All other "
                             "options must be the locked preset (core/training_mixture.py), and the outputs must be "
                             "inside runs_part_b/.")
    parser.add_argument("--s4-smoke", action="store_true",
                        help="With --p3-pilot H1: a check with 2 episodes, --seed 901 and a run name that starts with "
                             "S4_PILOT_SMOKE. With --mixture: --episodes 16 --eval-every 8, --seed 901 and a run name "
                             "that starts with S4_SMOKE. No evaluation accepts its policy.")
    parser.add_argument("--mixture", choices=["t3_mix_v1", "t3_mix_v1b"], default=None,
                        help="Stage S4: train on this cycle of pattern 2 and three Pattern 3 loads. Needs --episodes "
                             "312 --eval-every 104 --eval-stochastic-samples 0. All other options must be the locked "
                             "preset (core/training_mixture.py), and the outputs must be inside runs_part_b/.")
    parser.add_argument("--s4-refs", default="runs_part_b/s4_refs.json",
                        help="With --mixture: frozen reference costs of the checkpoint score, from "
                             "tools/part_b_stats.py --freeze-s4-refs.")
    parser.set_defaults(fast_mode=True, normalize_value_targets=True, popart=None,
                        strict_protocol=True, pin_live_shortest=True)
    return parser


def resolve_outputs(args, executor):
    """
    Return (model_output, best_model_output, isolated_output_dir) without touching any file.

    Raises ValueError if the options are not usable and OutputClaimError if an output exists.
    """
    matched = executor == "matched"
    if args.run_name is None and not args.model_output and matched:
        raise ValueError("training with the matched executor needs --run-name or --model-output, so that maps, arms "
                         "and seeds never overwrite each other")
    run_dir = None
    if args.run_name is not None:
        run_dir = run_directory(args.runs_root, args.sumocfg, args.run_name, args.seed)
    model_output = args.model_output or (os.path.join(run_dir, "policy.pt") if run_dir else LEGACY_MODEL_OUTPUT)
    best_output = args.best_model_output or default_best_path(model_output)
    isolated_dir = None if matched else run_dir
    records = matched_records(model_output) if matched else junction_records(
        model_output, args.sumocfg, isolated_dir, fast_mode=args.fast_mode,
        decision_debug_csv=None if args.fast_mode else getattr(args, "decision_debug_csv", None))
    outputs = planned_outputs(model_output, best_output, records)
    if not args.overwrite:
        refuse_existing(claim_paths(model_output, best_output, records) + outputs)
    return model_output, best_output, isolated_dir


def main(argv=None):
    """
    Run the RL training pipeline.

    Better run main.py without arguments to avoid conflicts with files declared in main.py
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    clean = args.reward_mode == "clean"
    executor = args.route_executor or ("matched" if clean else "junction")
    matched = executor == "matched"
    if clean and not matched:
        parser.error("--reward-mode clean needs --route-executor matched")
    if args.stall_penalty_extra_rate and not clean:
        parser.error("--stall-penalty-extra-rate needs --reward-mode clean")
    if (args.first_meaningful_branch or args.enable_f3_cadence) and not matched:
        parser.error("--first-meaningful-branch and --enable-f3-cadence need --route-executor matched")
    if args.popart and not args.normalize_value_targets:
        parser.error("--popart needs value normalization")
    if args.residual_prior_beta > 0 and args.residual_prior_kl_coef <= 0 and not args.allow_unregularized_prior:
        parser.error("--residual-prior-beta needs --residual-prior-kl-coef or --allow-unregularized-prior")
    if args.enable_f3_cadence and not args.enable_live_eta:
        parser.error("--enable-f3-cadence needs --enable-live-eta")
    if args.s4_smoke and not args.p3_pilot and not args.mixture:
        parser.error("--s4-smoke needs --p3-pilot or --mixture")
    if args.p3_pilot or args.mixture:
        from core.training_mixture import validate_mixture_arguments, validate_pilot_arguments
        try:
            (validate_mixture_arguments if args.mixture else validate_pilot_arguments)(args, executor)
        except ValueError as error:
            parser.error(str(error))
    if args.enable_live_eta and args.schema_version == "v1":
        print("Note: schema v1 has no live ETA feature; only rules and the F4 prior will use it.")
    try:  # Early, before anything slow. The pipeline claims the outputs atomically when it starts.
        model_output, best_model_output, isolated_output_dir = resolve_outputs(args, executor)
    except (ValueError, OSError, SyntaxError, OutputClaimError) as error:  # ElementTree raises SyntaxErrors.
        parser.error(str(error))
    gae_time_scale = args.gae_time_scale
    if gae_time_scale is None and args.enable_f3_cadence:
        gae_time_scale = F3_GAE_TIME_SCALE_S

    resolve_traci_backend(args.backend, allow_fallback=args.allow_backend_fallback, install=True)
    if args.seed is not None or args.torch_seed is not None:
        seed_all_rngs(args.seed or 0, args.torch_seed)
    from core.mappo import MAPPOConfig
    from core.rl_training_pipeline import RLTrainingPipeline

    mappo_config = MAPPOConfig(
        actor_arch=args.actor_arch,
        actor_learning_rate=args.actor_lr,
        critic_learning_rate=args.critic_lr,
        gamma=args.gamma if args.gamma is not None else (1.0 if clean else 0.995),
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        entropy_coef_end=args.entropy_coef_end,
        value_coef=args.value_coef,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        min_transitions_per_update=args.min_transitions_per_update,
        target_kl=args.target_kl if args.target_kl > 0 else None,
        normalize_value_targets=args.normalize_value_targets,
        max_kl_rollback=args.max_kl_rollback if args.max_kl_rollback > 0 else None,
        popart=(matched and args.normalize_value_targets) if args.popart is None else args.popart,
        gae_time_scale=gae_time_scale or None,
        residual_prior_beta=args.residual_prior_beta,
        residual_prior_kl_coef=args.residual_prior_kl_coef,
        allow_unregularized_prior=args.allow_unregularized_prior,
    )
    try:
        pipeline = RLTrainingPipeline(
            sumocfg_path=args.sumocfg,
            model_output_path=model_output,
            best_model_output_path=best_model_output,
            episodes=args.episodes,
            spawn_interval=args.spawn_interval,
            mappo_config=mappo_config,
            eval_every=args.eval_every,
            frozen_eval_seeds=parse_eval_seeds(args.eval_seeds),
            eval_spawn_interval=args.eval_spawn_interval,
            fast_training_profile=args.fast_mode,
            target_pattern=args.target_pattern,
            num_target_vehicles=args.num_target_vehicles,
            num_random_vehicles=args.num_random_vehicles,
            team_reward_alpha=args.team_reward_alpha,
            team_reward_scale=args.team_reward_scale,
            team_reward_mode=args.team_reward_mode,
            eval_deterministic=(args.eval_policy == "greedy"),
            route_reservations=False if args.disable_route_reservations else None,
            detour_throttle=False if args.disable_detour_throttle else None,
            reward_mode=args.reward_mode,
            route_executor=executor,
            strict_protocol=args.strict_protocol,
            schema_version=args.schema_version,
            generator_mode=args.generator_mode,
            live_eta=args.enable_live_eta,
            include_signal_delay=args.include_signal_delay,
            pin_live_shortest=args.pin_live_shortest,
            first_meaningful_branch=args.first_meaningful_branch,
            f3_cadence=args.enable_f3_cadence,
            min_policy_decisions=args.min_policy_decisions,
            max_episodes_per_update=args.max_episodes_per_update,
            stall_penalty_extra_rate=args.stall_penalty_extra_rate,
            run_seed=args.seed,
            eval_stochastic_samples=args.eval_stochastic_samples,
            run_name=args.run_name,
            isolated_output_dir=isolated_output_dir,
            overwrite=args.overwrite,
            p3_pilot=args.p3_pilot,
            s4_smoke=args.s4_smoke,
            mixture=args.mixture,
            s4_refs_path=args.s4_refs if args.mixture else None,
        )
    except ValueError as error:
        if not args.p3_pilot and not args.mixture:
            raise
        parser.error(str(error))  # A difference from the preset, or an output outside of runs_part_b/.
    if args.disable_tail_delay_penalty:
        pipeline.disable_tail_delay_penalty()
    if args.disable_route_balance:
        pipeline.disable_route_balance()
    pipeline.run()


if __name__ == "__main__":
    main()
