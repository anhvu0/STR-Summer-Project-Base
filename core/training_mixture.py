"""Load regimes of stage S4 (T3_MIX, Plan v3), and the exact presets of its pilot and its mixtures.

``RLTrainingPipeline(p3_pilot="H1")`` trains on one regime and ``RLTrainingPipeline(mixture="t3_mix_v1")``
on a cycle of four, both with the reward and PPO settings of P2_300. For a mixture, this module also has
the score that selects its checkpoint, the reader of the frozen reference costs and the record of a
completed training, ``completion.json``, without which no evaluation accepts the policy.

This module must not import TraCI or torch: train_rl.py uses it before it chooses the backend.
"""

import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from core.provenance import OutputContainmentError, require_contained_output, sha256_file

PART_B_ROOT = Path(__file__).resolve().parent.parent / "runs_part_b"
FIXED_NYC_NET_SHA256 = "93ed94a7030f55b2c8204ff95ca6338aa9018388cbe8ad09c6413328d721f2ab"
MULTI = "MULTI"  # Stratum of every Pattern 3 scenario, as in tools/part_b_eval.py.


class PresetError(ValueError):
    """A setting differs from the locked preset. Nothing has been written."""


class MixtureIntegrityError(RuntimeError):
    """An S4 episode did not give exactly one update from exactly its own data. Training stops."""


# --------------------------------------------------------------------------
# Regimes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Regime:
    name: str
    pattern: int
    controlled: int
    background: int
    spawn_interval: float
    baseline: str  # Reference arm of checkpoint selection.
    train_pool: Optional[str]  # In stats_protocol.PATTERN3_SEED_POOLS. None: the Pattern 2 roster.
    select_seeds: Tuple[int, ...] = ()  # Empty for P2: the 40 seeds of VAL-select.
    weight: float = 1.0
    max_minibatches: Optional[int] = None  # Per epoch. None: keep the configured minibatch size.


@dataclass(frozen=True)
class Mixture:
    name: str
    regimes: Tuple[Regime, ...]
    cycle: Tuple[str, ...]
    episodes: int = 312
    eval_every: int = 104

    def __post_init__(self):
        if {r.name for r in self.regimes} != set(self.cycle) or len(set(self.regimes)) != len(self.regimes):
            raise ValueError("The cycle must use every regime of the mixture and no other")
        if self.episodes % len(self.cycle) or self.eval_every % len(self.cycle):
            raise ValueError("Training and evaluation must end with a complete cycle")

    def regime(self, name: str) -> Regime:
        return next(r for r in self.regimes if r.name == name)

    def slot(self, episode: int) -> Tuple[Regime, int]:
        """The regime of an episode, and how many episodes of that regime came before it."""
        if not 0 <= episode < self.episodes:
            raise ValueError("Episode {} is outside of the {} episodes of {}".format(episode, self.episodes, self.name))
        cycles, position = divmod(episode, len(self.cycle))
        name = self.cycle[position]
        return self.regime(name), cycles * self.cycle.count(name) + self.cycle[:position].count(name)

    def episode_counts(self) -> Dict[str, int]:
        return {r.name: self.episodes // len(self.cycle) * self.cycle.count(r.name) for r in self.regimes}

    def smoke(self) -> "Mixture":
        """The same regimes for two cycles, with an evaluation after each."""
        return replace(self, episodes=MIXTURE_SMOKE_EPISODES, eval_every=MIXTURE_SMOKE_EVAL_EVERY)

    def validate_pipeline(self, pipeline) -> None:
        """Raise ``PresetError`` unless ``pipeline`` is exactly this mixture, or its smoke run."""
        if validate_mixture_pipeline(pipeline).name != self.name:
            raise PresetError("The pipeline has mixture {!r}, not {}".format(pipeline.mixture, self.name))


_LOADS = {"H0": (450, 150, 0.5), "H1": (1200, 150, 0.1875), "H2": (1600, 300, 0.28125)}


def _mixture(name: str, caps: Mapping[str, int]) -> Mixture:
    return Mixture(name, (
        Regime("P2", 2, 450, 150, 0.5, "A0t", None, (), 0.5),
        Regime("H1", 3, *_LOADS["H1"], "A3", "P3-TRAIN-H1", tuple(range(29000, 29016)), 0.25, caps["H1"]),
        Regime("H2", 3, *_LOADS["H2"], "A3", "P3-TRAIN-H2", tuple(range(29100, 29116)), 0.125, caps["H2"]),
        Regime("H0", 3, *_LOADS["H0"], "A3", "P3-TRAIN-H0", tuple(range(29200, 29208)), 0.125, caps["H0"]),
    ), ("H1", "P2", "H2", "P2", "H1", "P2", "H0", "P2"))


MIXTURES: Dict[str, Mixture] = {m.name: m for m in (
    _mixture("t3_mix_v1", {"H1": 4, "H2": 4, "H0": 4}),
    _mixture("t3_mix_v1b", {"H1": 3, "H2": 2, "H0": 4}),
)}

S4_REGIMES = ("P2", "H1", "H2", "H0")

P3_PILOT_REGIMES: Dict[str, Regime] = {
    name: Regime(name, 3, *_LOADS[name], "A3", "P3-PILOT-TRAIN-" + name) for name in ("H1", "H2")}
PILOT_TRAINING_SEEDS: Dict[str, Tuple[int, ...]] = {"H1": (111, 112), "H2": (113, 114)}
PILOT_EPISODES = 78
SMOKE_REGIME = "H1"  # Plan v3 has no smoke run of H2.
SMOKE_TRAINING_SEED = 901
SMOKE_EPISODES = 2
SMOKE_RUN_PREFIX = "S4_PILOT_SMOKE"

MIXTURE_TRAINING_SEEDS: Dict[str, Tuple[int, ...]] = {"t3_mix_v1": (101, 102, 103), "t3_mix_v1b": (104, 105, 106)}
CONFIRMATION_TRAINING_SEEDS = tuple(range(301, 309))  # Only as far as an approved plan names them.
MIN_CONFIRMATION_TRAINING_SEEDS = 5
CONFIRMATION_PLAN_NAME = "s4_confirmation_plan.json"
MIXTURE_SMOKE_EPISODES, MIXTURE_SMOKE_EVAL_EVERY = 16, 8
MIXTURE_SMOKE_RUN_PREFIX = "S4_SMOKE"
# Fresh Pattern 2 controls of S4, which train without a mixture. None: the seeds of the confirmation plan.
S4_CONTROL_RUNS: Dict[str, Optional[Tuple[int, ...]]] = {"P2_300_CTRL": (104, 105, 106), "P2_F1F2_CPU": None}
# Episodes, and episodes between two evaluations. Those of the archived P2_300 and P2_F1F2, which they repeat.
CONTROL_LENGTHS: Dict[str, Tuple[int, int]] = {"P2_300_CTRL": (300, 100), "P2_F1F2_CPU": (150, 50)}

# The policies behind the P2 reference. Training seed -> SHA-256 of
# runs_part_b/train/93ed94a7/P2_300/seed*/policy.best.pt.
P2_300 = "P2_300"
P2_300_CHECKPOINTS = {
    101: "a96f895c46936ce34e8c288cc014e2f801f21545590e8cb75c8a837c413568c0",
    102: "002e2a28aac64eb1a543b995c20ee79cda800585848fb81be6ba24612ad66cf9",
    103: "6b06099969c15104a7bdc1720ca0e79b4f3dbef3b6c9bf561c346ef447928816"}
# What their trainings stored for them on the 40 scenarios of VAL-select.
S4_P2_SCORES, S4_P2_MEAN, S4_SCORE_TOLERANCE_S = {101: 509.431, 102: 511.389, 103: 525.744}, 515.521, 1e-2
# These 40 scenarios on the pinned net, where every one is usable. Same as part_b_eval.reference_seeds("P2").
P2_SELECT_SEEDS: Tuple[int, ...] = tuple(range(31000, 31040))


# --------------------------------------------------------------------------
# Output containment
# --------------------------------------------------------------------------
def require_s4_output(*paths) -> None:
    """Call this immediately before a write. Every path must be strictly inside ``runs_part_b/``.

    No symlink may be on the way, also not one that stays inside, and no ``..``: after a
    symlink it leads elsewhere than the text of the path says. Every component is checked, so
    ``link/../a`` cannot hide the link. Unlike ``require_contained_output``, this does not
    depend on an environment variable. If ``PART_B_OUTPUT_ROOT`` is set, it counts too.
    """
    root = os.path.abspath(PART_B_ROOT)
    if os.path.realpath(root) != root:
        raise OutputContainmentError("{} is a symlink or behind one".format(root))
    for path in paths:
        real = os.path.realpath(path)
        if real == root or os.path.commonpath([root, real]) != root:
            raise OutputContainmentError("S4 output {} -> {} is outside of {}".format(path, real, root))
        absolute = os.path.join(os.getcwd(), path)  # Not normalized, which would remove "link/..".
        if os.pardir in absolute.split(os.sep):
            raise OutputContainmentError("S4 output {} must not contain '..'".format(path))
        if os.path.commonpath([root, absolute]) != root:
            raise OutputContainmentError("S4 output {} goes through a symlink to {}".format(path, real))
        component = root
        for name in Path(absolute).relative_to(root).parts:
            component = os.path.join(component, name)
            if os.path.islink(component):
                raise OutputContainmentError("S4 output {} goes through the symlink {}".format(path, component))
    require_contained_output(*paths)


# --------------------------------------------------------------------------
# Preset of the pilot
# --------------------------------------------------------------------------
# Equal to the config stored in the P2_300 checkpoints, which are older than actor_arch.
PPO_PRESET: Dict[str, Any] = {
    "actor_learning_rate": 3.0e-4, "critic_learning_rate": 1.0e-3, "gamma": 0.995, "gae_lambda": 0.95,
    "clip_epsilon": 0.05, "entropy_coef": 0.15, "entropy_coef_end": 0.05, "value_coef": 0.5, "max_grad_norm": 10.0,
    "update_epochs": 4, "minibatch_size": 512, "normalize_advantages": True, "normalize_value_targets": True,
    "min_transitions_per_update": 2048, "target_kl": 0.015, "actor_hidden_sizes": (256, 128),
    "critic_hidden_sizes": (256, 128), "route_candidate_feature_dim": 22, "actor_arch": "mlp",
    "max_kl_rollback": 0.03, "popart": True, "gae_time_scale": None, "residual_prior_beta": 0.0,
    "residual_prior_clip": (-3.0, 0.0), "residual_prior_kl_coef": 0.0, "allow_unregularized_prior": False,
}
INTERFACE_PRESET: Dict[str, Any] = {
    "observation_schema_version": "v2", "max_simulation_steps": 4000, "route_k": 4, "edge_embedding_dim": 8,
    "loop_window": 12, "generator_mode": "G2", "live_eta": True, "route_executor": "matched",
    "first_meaningful_branch": True, "f3_cadence": False, "include_signal_delay": False,
    "eta_estimator_version": "lane-group-3", "pin_live_shortest": True, "legacy_replay": False,
}
INTERFACE_SHA256 = "a37228654d997d4d62f7649085ebdf1267b45ea5fadaaaf0d269bd5753c831fb"  # With the edge embeddings.
PROTOCOL_PRESET: Dict[str, Any] = {
    "horizon": 4000, "density_refresh_every": 1, "detour_throttle": False, "route_reservations": False,
    "teleport_policy": "cap", "time_to_teleport": 300, "backend": "libsumo", "net_sha256": FIXED_NYC_NET_SHA256,
}
# The champion reward: every coefficient that core/legacy_objective.py reaches.
REWARD_PRESET: Dict[str, Any] = {
    "reward_mode": "legacy", "team_reward_mode": "difference", "team_reward_alpha": 1.0, "team_reward_scale": 0.30,
    "team_reward_diff_clip": 1.0, "team_reward_speed_norm": 13.89, "destination_reward": 50.0,
    "teleport_penalty": -40.0, "stall_penalty_extra_rate": 0.0, "normalize_per_step_cost_by_route_difficulty": False,
    "system_congestion_scale": 0.04, "selfless_reward_scale": 0.35, "selfless_reward_clip": 3.0,
    "externality_density_deadband": 0.005, "externality_pressure_scale": 0.015,
    "route_balance_density_deadband": 0.004, "route_balance_detour_relief_slope": 0.06,
    "route_balance_reward_scale": 3.0, "route_balance_detour_penalty_scale": 1.0,
    "route_balance_congestion_penalty_scale": 1.5, "route_balance_reward_clip": 5.0,
    "route_balance_diversion_weight": 0.15, "route_balance_congestion_relax": 0.75,
    "route_balance_required_relief_floor": 0.60, "route_balance_congestion_relief_bonus": 0.4,
    "route_balance_detour_refund_fraction": 0.6, "route_eta_delta_feature_scale_s": 120.0,
    "travel_time_penalty": 0.07, "progress_reward_scale": 1.0, "eta_progress_scale": 0.30,
    "distance_tiebreak_scale": 0.02, "coordination_pressure_penalty": 0.35, "pending_coordination_penalty": 0.04,
    "reward_clip_low": -20.0, "reward_clip_high": 20.0, "terminal_reward_clip_high": 55.0,
    "pending_timeout_penalty": -18.0, "pending_latency_penalty_per_step": 0.008, "stale_disappeared_penalty": -14.0,
    "hard_brake_event_penalty": 0.35, "loop_repeat_penalty": 1.5, "density_scale_m": 100.0,
    "congestion_density_threshold": 0.30,
    "tail_delay_threshold_eta_mult": 1.35, "tail_delay_threshold_min_steps": 180.0,
    "tail_delay_threshold_max_steps": 320.0, "tail_delay_linear_penalty": 0.075,
    "tail_delay_quadratic_penalty": 0.00016, "tail_arrival_penalty_per_25_steps": 0.90,
    "tail_arrival_penalty_cap": 8.0,
}
LOOP_PRESET: Dict[str, Any] = {
    "route_executor": "matched", "strict_protocol": True, "min_policy_decisions": 800, "max_episodes_per_update": 4,
    "min_flush_decisions": 32, "max_discarded_episodes": 0, "eval_every": 0, "eval_stochastic_samples": 0,
    "eval_deterministic": True, "frozen_eval_seeds": [], "overwrite": False, "isolated_output_dir": None,
}
_NOT_IN_RECIPE = ("overwrite", "isolated_output_dir")  # Of LOOP_PRESET: where a run writes, not what it trains.


def _different(what: str, found: Mapping[str, Any], expected: Mapping[str, Any]) -> List[str]:
    return ["{}{} is {!r}, not {!r}".format(what, name, found.get(name, "missing"), expected.get(name, "missing"))
            for name in sorted({*found, *expected}) if name not in found or name not in expected
            or found[name] != expected[name]]


def _environment_problems() -> List[str]:
    problems = []
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        problems.append("PYTHONHASHSEED must be 0 before Python starts")
    if not os.environ.get("TMPDIR"):
        problems.append("TMPDIR must be set, inside of {}".format(PART_B_ROOT))
    else:
        try:
            require_s4_output(os.environ["TMPDIR"])
        except OutputContainmentError as error:
            problems.append("TMPDIR: {}".format(error))
        else:
            if not os.path.isdir(os.environ["TMPDIR"]):  # Python would silently use /tmp instead.
                problems.append("TMPDIR {} must be an existing directory".format(os.environ["TMPDIR"]))
    return problems


def _run_problems(regime: str, smoke: bool, seed: Optional[int], episodes: int, run_name: Optional[str]) -> List[str]:
    """Training seed, length and name, which depend on the role of the run."""
    problems = []
    if smoke and regime != SMOKE_REGIME:
        problems.append("a smoke run is only for {}, not {}".format(SMOKE_REGIME, regime))
    seeds = (SMOKE_TRAINING_SEED,) if smoke else PILOT_TRAINING_SEEDS[regime]
    length = SMOKE_EPISODES if smoke else PILOT_EPISODES
    if seed not in seeds:
        problems.append("the training seed of {} must be one of {}, got {}".format(
            "a smoke run" if smoke else "pilot " + regime, seeds, seed))
    if episodes != length:
        problems.append("episodes is {}, not {}".format(episodes, length))
    if not run_name:
        problems.append("a run name is needed")
    elif run_name.startswith(SMOKE_RUN_PREFIX) != smoke:
        problems.append("a run name starts with {} exactly if it is a smoke run, got {!r}".format(
            SMOKE_RUN_PREFIX, run_name))
    return problems


def _raise(problems: List[str], what: str = "S4 pilot") -> None:
    if problems:
        raise PresetError("Not the locked preset of the {}: ".format(what) + "; ".join(problems))


def _argument_problems(args, executor: str) -> List[str]:
    problems = []
    if executor != "matched":
        problems.append("--route-executor matched is needed")
    for option in ("overwrite", "model_output", "best_model_output", "eval_seeds", "allow_backend_fallback",
                   "disable_tail_delay_penalty", "disable_route_balance"):
        if getattr(args, option):
            problems.append("--{} is not allowed".format(option.replace("_", "-")))
    if args.torch_seed is not None:
        problems.append("--torch-seed is not allowed")
    if args.backend != "libsumo":
        problems.append("--backend must be libsumo")
    return problems


def validate_pilot_arguments(args, executor: str) -> None:
    """What only the command line of train_rl.py shows. The pipeline checks everything else."""
    regime = P3_PILOT_REGIMES[args.p3_pilot]
    problems = _environment_problems() + _run_problems(
        args.p3_pilot, args.s4_smoke, args.seed, args.episodes, args.run_name) + _argument_problems(args, executor)
    # The regime sets the load. An option may be left at its default or repeat the regime.
    for option, default, value in (
            ("target_pattern", 2, regime.pattern), ("num_target_vehicles", 450, regime.controlled),
            ("num_random_vehicles", 150, regime.background), ("spawn_interval", 0.5, regime.spawn_interval),
            ("eval_spawn_interval", 0.5, regime.spawn_interval)):
        if getattr(args, option) not in (default, value):
            problems.append("--{} is {}, but {} has {}".format(
                option.replace("_", "-"), getattr(args, option), regime.name, value))
    _raise(problems)


def validate_pilot_pipeline(pipeline) -> Regime:
    """Compare a finished ``RLTrainingPipeline`` with the preset and return its regime.

    It looks at the values in effect and not at arguments, because the defaults of the constructor
    and of the command line differ and some settings change after the construction.
    """
    if pipeline.p3_pilot not in P3_PILOT_REGIMES:
        raise PresetError("p3_pilot must be one of {}, got {!r}".format(tuple(P3_PILOT_REGIMES), pipeline.p3_pilot))
    regime = P3_PILOT_REGIMES[pipeline.p3_pilot]
    _raise(_run_problems(regime.name, pipeline.s4_smoke, pipeline.run_seed, pipeline.episodes, pipeline.run_name)
           + _pipeline_problems(pipeline, regime, LOOP_PRESET))
    return regime


def _pipeline_problems(pipeline, regime: Regime, loop_preset: Mapping[str, Any]) -> List[str]:
    """Everything that the pilot and the mixtures have in common. ``regime`` is the load of the pipeline."""
    def attributes(expected):
        return _different("", {name: getattr(pipeline, name) for name in expected if hasattr(pipeline, name)}, expected)

    problems = _environment_problems() + attributes(loop_preset) + attributes(REWARD_PRESET)
    problems += attributes({
        "target_pattern": regime.pattern, "num_target_vehicles": regime.controlled,
        "num_random_vehicles": regime.background, "spawn_interval": regime.spawn_interval,
        "eval_spawn_interval": regime.spawn_interval})
    problems += _different("PPO ", asdict(pipeline.mappo_config), PPO_PRESET)
    if pipeline.trainer.config != pipeline.mappo_config:
        problems.append("the trainer has another PPO config than the pipeline")
    interface = pipeline.run_config.interface
    problems += _different(
        "interface ", {k: v for k, v in interface.to_dict().items() if k != "edge_embeddings"}, INTERFACE_PRESET)
    if interface.interface_hash() != INTERFACE_SHA256:
        problems.append("interface hash is {}, not {}".format(interface.interface_hash(), INTERFACE_SHA256))
    problems += _different("protocol ", pipeline.run_config.protocol.to_dict(), PROTOCOL_PRESET)
    if pipeline.trainer.device.type != "cpu":
        problems.append("the device is {}, not cpu. Set CUDA_VISIBLE_DEVICES=''".format(pipeline.trainer.device))
    # Where train_rl.py --run-name puts it, so that the seed and the name of a file are true.
    expected = os.path.join(FIXED_NYC_NET_SHA256[:8], str(pipeline.run_name), "seed{}".format(pipeline.run_seed))
    for path, name in ((pipeline.model_output_path, "policy.pt"), (pipeline.best_model_output_path, "policy.best.pt")):
        if not os.path.abspath(path).endswith(os.sep + os.path.join(expected, name)):
            problems.append("the output {} is not <runs-root>/{}/{}".format(path, expected, name))
    return problems


# --------------------------------------------------------------------------
# Presets of the mixtures and their controls
# --------------------------------------------------------------------------
def load_confirmation_plan() -> Dict[str, Any]:
    """The plan of the S4 confirmation, if the user approved it. Raises ``PresetError`` otherwise.

    ``runs_part_b/s4_confirmation_plan.json`` is written by hand after the user's decision, and no
    tool makes it: ``{"purpose": "s4_confirmation_plan", "user_approved": true, "mixture":
    "t3_mix_v1", "training_seeds": [301, ..., 305]}``, with 5 to 8 seeds from 301.
    """
    path = PART_B_ROOT / CONFIRMATION_PLAN_NAME
    try:
        require_s4_output(path)  # Not a link to a file elsewhere.
        plan = json.loads(path.read_text(encoding="utf-8"))
        approved = plan["purpose"] == "s4_confirmation_plan" and plan["user_approved"] is True
        mixture, seeds = plan["mixture"], plan["training_seeds"]
        if not approved or mixture not in MIXTURES:
            raise ValueError("it does not have user_approved=true for a known mixture")
        if (not MIN_CONFIRMATION_TRAINING_SEEDS <= len(seeds) <= len(CONFIRMATION_TRAINING_SEEDS)
                or any(type(s) is not int for s in seeds)
                or tuple(seeds) != CONFIRMATION_TRAINING_SEEDS[:len(seeds)]):
            raise ValueError("training_seeds must be 5 to 8 seeds, 301 and the next ones")
    except (OSError, ValueError, KeyError, TypeError, OutputContainmentError) as error:
        raise PresetError("Training seeds {}-{} and the confirmation sets need the plan {} with the user's approval: "
                          "{!r}".format(CONFIRMATION_TRAINING_SEEDS[0], CONFIRMATION_TRAINING_SEEDS[-1], path, error))
    return plan


def _seed_problems(what: str, seed: Optional[int], seeds: Tuple[int, ...], mixture: Optional[str]) -> List[str]:
    """``seeds`` are always allowed. A confirmation seed needs the approved plan, for this ``mixture`` if any."""
    if type(seed) is int and seed in seeds:
        return []
    if type(seed) is int and seed in CONFIRMATION_TRAINING_SEEDS:
        try:
            plan = load_confirmation_plan()
        except PresetError as error:
            return [str(error)]
        if seed in plan["training_seeds"] and mixture in (None, plan["mixture"]):
            return []
        return ["training seed {} of {} is not part of the confirmation plan".format(seed, what)]
    return ["the training seed of {} must be one of {}, got {}".format(what, seeds, seed)]


def _mixture_run_problems(mixture: Mixture, smoke: bool, seed: Optional[int], episodes: int, eval_every: int,
                          run_name: Optional[str]) -> List[str]:
    """Training seed, length and name. ``mixture`` is already the one of the smoke run if ``smoke``."""
    if smoke:
        problems = [] if seed == SMOKE_TRAINING_SEED else [
            "the training seed of a smoke run must be {}, got {}".format(SMOKE_TRAINING_SEED, seed)]
    else:
        problems = _seed_problems(mixture.name, seed, MIXTURE_TRAINING_SEEDS[mixture.name], mixture.name)
    problems += _different("", {"episodes": episodes, "eval_every": eval_every},
                           {"episodes": mixture.episodes, "eval_every": mixture.eval_every})
    if not run_name:
        problems.append("a run name is needed")
    elif run_name.startswith(MIXTURE_SMOKE_RUN_PREFIX) != smoke:
        problems.append("a run name starts with {} exactly if it is a smoke run, got {!r}".format(
            MIXTURE_SMOKE_RUN_PREFIX, run_name))
    return problems


def resolve_mixture(name: Any, smoke: bool = False) -> Mixture:
    if name not in MIXTURES:
        raise PresetError("mixture must be one of {}, got {!r}".format(tuple(MIXTURES), name))
    return MIXTURES[name].smoke() if smoke else MIXTURES[name]


def validate_mixture_arguments(args, executor: str) -> None:
    """What only the command line of train_rl.py shows. The pipeline checks everything else."""
    mixture = resolve_mixture(args.mixture, args.s4_smoke)
    problems = _environment_problems() + _mixture_run_problems(
        mixture, args.s4_smoke, args.seed, args.episodes, args.eval_every, args.run_name)
    problems += _argument_problems(args, executor)
    if args.p3_pilot:
        problems.append("--p3-pilot is not allowed")
    if args.eval_policy != "greedy" or args.eval_stochastic_samples:
        problems.append("--eval-policy greedy and --eval-stochastic-samples 0 are needed")
    _raise(problems, "mixture " + mixture.name)


def validate_mixture_pipeline(pipeline) -> Mixture:
    """Like ``validate_pilot_pipeline``, for ``pipeline.mixture``. Returns the mixture that it trains."""
    mixture = resolve_mixture(pipeline.mixture, pipeline.s4_smoke)
    problems = _mixture_run_problems(mixture, pipeline.s4_smoke, pipeline.run_seed, pipeline.episodes,
                                     pipeline.eval_every, pipeline.run_name)
    if pipeline.p3_pilot is not None:
        problems.append("a mixture is no pilot")
    problems += _pipeline_problems(pipeline, mixture.regime("P2"), dict(LOOP_PRESET, eval_every=mixture.eval_every))
    _raise(problems, "mixture " + mixture.name)
    return mixture


def validate_control_run(run_name: str, seed: Optional[int]) -> None:
    """Training seeds of a fresh Pattern 2 control, a run named in ``S4_CONTROL_RUNS``."""
    _raise(_seed_problems(run_name, seed, S4_CONTROL_RUNS[run_name] or (), None), "control " + run_name)


def _control_loop_preset(run_name: str) -> Dict[str, Any]:
    return dict(LOOP_PRESET, eval_every=CONTROL_LENGTHS[run_name][1])


def validate_control_pipeline(pipeline) -> None:
    """Like ``validate_mixture_pipeline``, for a fresh control: the load and all settings of P2_300."""
    name = pipeline.run_name
    validate_control_run(name, pipeline.run_seed)
    problems = _different("", {"episodes": pipeline.episodes}, {"episodes": CONTROL_LENGTHS[name][0]})
    problems += _pipeline_problems(pipeline, MIXTURES["t3_mix_v1"].regime("P2"), _control_loop_preset(name))
    _raise(problems, "control " + name)


_CONTROL_LOAD = ("target_pattern", "num_target_vehicles", "num_random_vehicles", "spawn_interval", "eval_spawn_interval")


def _control_settings(episodes: int, load: Mapping[str, Any], reward: Mapping[str, Any],
                      loop: Mapping[str, Any]) -> Dict[str, Any]:
    return _canonical({"version": 1, "episodes": episodes, "load": dict(load), "reward": dict(reward),
                       "loop": {name: value for name, value in loop.items() if name not in _NOT_IN_RECIPE}})


def control_settings(pipeline) -> Dict[str, Any]:
    """What a control stores in its checkpoints, from the values in effect. The rest is there already."""
    return _control_settings(pipeline.episodes, *(
        {name: getattr(pipeline, name) for name in names} for names in (_CONTROL_LOAD, REWARD_PRESET, LOOP_PRESET)))


def expected_control_settings(run_name: str) -> Dict[str, Any]:
    """The ``control_settings`` that a control must have, from the presets alone."""
    p2 = MIXTURES["t3_mix_v1"].regime("P2")
    load = p2.pattern, p2.controlled, p2.background, p2.spawn_interval, p2.spawn_interval
    return _control_settings(CONTROL_LENGTHS[run_name][0], dict(zip(_CONTROL_LOAD, load)), REWARD_PRESET,
                             _control_loop_preset(run_name))


# --------------------------------------------------------------------------
# Frozen reference costs and the selection score
# --------------------------------------------------------------------------
def content_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _number(value: Any) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # An integer that is too large for a float.
        return False


REFS_NAME = "s4_refs.json"


def _require_p2_reference(entry: Mapping[str, Any]) -> None:
    """The P2 reference must be the mean cost of exactly the three pinned P2_300 policies on VAL-select."""
    if entry["arm"] != "L*" or entry["policies"] != P2_300:
        raise ValueError("P2: arm {!r} of {!r} instead of L* of {}".format(entry["arm"], entry["policies"], P2_300))
    if entry["checkpoints"] != {str(seed): digest for seed, digest in P2_300_CHECKPOINTS.items()}:
        raise ValueError("P2: not the pinned checkpoints of {}: {}".format(P2_300, entry["checkpoints"]))
    scores = entry["cost_by_training_seed"]
    if set(scores) != {str(seed) for seed in S4_P2_SCORES} or not all(map(_number, scores.values())):
        raise ValueError("P2: costs by training seed {!r}".format(scores))
    wrong = {seed: scores[str(seed)] for seed, expected in S4_P2_SCORES.items()
             if abs(scores[str(seed)] - expected) > S4_SCORE_TOLERANCE_S}
    mean = sum(scores.values()) / len(scores)
    if wrong or any(abs(entry["cost"] - expected) > S4_SCORE_TOLERANCE_S for expected in (S4_P2_MEAN, mean)):
        raise ValueError("P2: cost {!r} and costs by training seed {!r} are not those of {}".format(
            entry["cost"], scores, P2_300))
    seeds = entry["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("P2: seeds must be a non-empty list of integers, got {!r}".format(seeds))
    if seeds != list(P2_SELECT_SEEDS):  # Also duplicates, another order and TEST seeds.
        raise ValueError("P2: other VAL-select scenarios than the expected ones: {}".format(seeds))


def load_s4_refs(path, mixture: Mixture) -> Dict[str, Any]:
    """Read ``s4_refs.json`` of ``part_b_stats.py --freeze-s4-refs``. None: the one in ``runs_part_b/``.

    Returns ``{"path", "sha256", "costs", "p2_seeds"}``, with the SHA-256 of the file and one cost per
    regime: P2_300 at P2 and A3 at the others. Raises ``PresetError`` if the file is not usable.
    """
    path = PART_B_ROOT / REFS_NAME if path is None else path
    try:
        require_s4_output(path)
        with open(path, "rb") as handle:
            data = handle.read()
        refs = json.loads(data)
        if (refs["version"], refs["purpose"]) != (1, "s4_refs"):
            raise ValueError("not the references of S4")
        if refs["refs_sha256"] != content_sha256({k: v for k, v in refs.items() if k != "refs_sha256"}):
            raise ValueError("it was changed after it was frozen")
        if refs["net_sha256"] != FIXED_NYC_NET_SHA256:
            raise ValueError("another net")
        entries = refs["references"]
        if set(entries) != {r.name for r in mixture.regimes}:
            raise ValueError("it has the regimes {}".format(sorted(entries)))
        for regime in mixture.regimes:
            entry = entries[regime.name]
            if not _number(entry["cost"]) or entry["cost"] <= 0:
                raise ValueError("{}: cost {!r}".format(regime.name, entry["cost"]))
            if regime.pattern == 3 and (entry["seeds"] != list(regime.select_seeds) or entry["arm"] != regime.baseline):
                raise ValueError("{}: other scenarios or another arm".format(regime.name))
            if regime.pattern == 2:
                _require_p2_reference(entry)
    except (OSError, ValueError, KeyError, TypeError, OutputContainmentError) as error:
        raise PresetError("{} is not a usable file of frozen S4 references. Make it with part_b_stats.py "
                          "--freeze-s4-refs: {!r}".format(path, error))
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "costs": {name: float(entry["cost"]) for name, entry in entries.items()},
            "p2_seeds": tuple(entries["P2"]["seeds"])}


# As shares, like clean_arrivals and unfinished of TripLedger.endpoints().
MIN_CLEAN_ARRIVALS, MAX_UNFINISHED = 0.975, 0.005
SHARE_TOLERANCE = 1e-12  # The limits are allowed: a mean of shares may miss them by a rounding error.
SCORE_RULE: Dict[str, float] = {
    "p2_penalty": 2.0, "p2_threshold": 1.015, "p3_threshold": 1.05,
    "min_clean_arrivals": MIN_CLEAN_ARRIVALS, "max_unfinished": MAX_UNFINISHED, "share_tolerance": SHARE_TOLERANCE}


def selection_score(metrics: Mapping[str, Mapping[str, Any]], references: Mapping[str, float],
                    mixture: Mixture) -> Dict[str, Any]:
    """Score J of one evaluation, lower is better, and the ``key`` that ranks the checkpoints.

    ``metrics`` has mean_cost, clean_arrivals and unfinished of every regime. Regimes with gross
    failures count first. A missing or impossible number, or an overflow, raises ``MixtureIntegrityError``.
    """
    names = {r.name for r in mixture.regimes}
    if set(metrics) != names or set(references) != names:
        raise MixtureIntegrityError("the score needs exactly the regimes {}, got {} and references {}".format(
            sorted(names), sorted(metrics), sorted(references)))
    ratios, gross, score = {}, 0, 0.0
    for regime in mixture.regimes:
        found, reference = metrics[regime.name], references[regime.name]
        cost, clean, unfinished = (found.get(name) for name in ("mean_cost", "clean_arrivals", "unfinished"))
        if not all(map(_number, (cost, clean, unfinished, reference))) or cost <= 0 or reference <= 0 or not (
                -1e-9 <= clean <= 1 + 1e-9 and -1e-9 <= unfinished <= 1 + 1e-9):
            raise MixtureIntegrityError("{}: no score from cost {!r}, clean arrivals {!r}, unfinished {!r} and "
                                        "reference {!r}".format(regime.name, cost, clean, unfinished, reference))
        ratio = ratios[regime.name] = cost / reference
        if not math.isfinite(ratio):
            raise MixtureIntegrityError("{}: cost {!r} / reference {!r} is not finite".format(
                regime.name, cost, reference))
        gross += (clean < MIN_CLEAN_ARRIVALS - SHARE_TOLERANCE) or (unfinished > MAX_UNFINISHED + SHARE_TOLERANCE)
        score += regime.weight * ratio
        if regime.pattern == 2:
            score += SCORE_RULE["p2_penalty"] * max(0.0, ratio - SCORE_RULE["p2_threshold"])
        else:
            score += regime.weight * max(0.0, ratio - SCORE_RULE["p3_threshold"])
    if not math.isfinite(score):
        raise MixtureIntegrityError("the score is {!r}, from the ratios {}".format(score, ratios))
    return {"score": score, "q": ratios, "gross_regimes": int(gross), "key": (int(gross), score)}


# --------------------------------------------------------------------------
# Identity of a recipe
# --------------------------------------------------------------------------
def _canonical(value: Any) -> Any:
    """Equal settings give equal JSON: tuples are lists, and 1 is 1.0."""
    if isinstance(value, Mapping):
        return {str(name): _canonical(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def _recipe(preset: Union[Regime, Mixture], smoke: bool, episodes: int, reward: Mapping[str, Any],
            ppo: Mapping[str, Any], loop: Mapping[str, Any], interface_hash: str, protocol_hash: str, net_sha256: str,
            refs_sha256: Optional[str]) -> Dict[str, Any]:
    recipe = {
        "version": 1, "preset": {"kind": type(preset).__name__.lower(), **asdict(preset)}, "smoke": smoke,
        "episodes": episodes, "reward": dict(reward), "ppo": dict(ppo),
        "loop": {name: value for name, value in loop.items() if name not in _NOT_IN_RECIPE},
        "interface_hash": interface_hash, "protocol_hash": protocol_hash, "net_sha256": net_sha256}
    if isinstance(preset, Mixture):  # Not for a pilot, whose stored hashes stay valid.
        recipe.update(score_rule=SCORE_RULE, s4_refs_sha256=refs_sha256)
    return _canonical(recipe)


def recipe_dict(pipeline, preset: Union[Regime, Mixture]) -> Dict[str, Any]:
    """What makes two trainings the same experiment, from the values in effect in ``pipeline``.

    ``preset`` is the regime of a pilot or a mixture. A mixture also has the hash of its frozen
    references. Nothing here depends on the training seed: the seed, its schedules, the run name and
    the paths are left out.
    """
    config = pipeline.run_config
    return _recipe(
        preset, pipeline.s4_smoke, pipeline.episodes, {name: getattr(pipeline, name) for name in REWARD_PRESET},
        asdict(pipeline.mappo_config), {name: getattr(pipeline, name) for name in LOOP_PRESET},
        config.interface_hash(), config.protocol_hash(), config.protocol.net_sha256,
        (getattr(pipeline, "s4_refs", None) or {}).get("sha256"))


def _recipe_hash(recipe: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def recipe_hash(pipeline, preset: Union[Regime, Mixture]) -> str:
    """SHA-256 of ``recipe_dict``. Equal for all training seeds of one experiment."""
    return _recipe_hash(recipe_dict(pipeline, preset))


def expected_recipe_hash(mixture: Mixture, refs_sha256: str) -> str:
    """The hash that a full training of ``mixture`` must have, from the presets alone."""
    from core.run_config import EvalProtocolConfig
    return _recipe_hash(_recipe(
        mixture, False, mixture.episodes, REWARD_PRESET, PPO_PRESET, dict(LOOP_PRESET, eval_every=mixture.eval_every),
        INTERFACE_SHA256, EvalProtocolConfig(**PROTOCOL_PRESET).protocol_hash(), FIXED_NYC_NET_SHA256, refs_sha256))


# --------------------------------------------------------------------------
# Record of a completed training
# --------------------------------------------------------------------------
COMPLETION_NAME = "completion.json"
# Share of P2 in the accepted actor steps of a whole training.
BALANCE_BANDS: Dict[str, Tuple[float, float]] = {"t3_mix_v1": (0.45, 0.60), "t3_mix_v1b": (0.53, 0.68)}


def completion_path(best_checkpoint) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(best_checkpoint)), COMPLETION_NAME)


def _balance(mixture: str, steps: Mapping[str, int]) -> Tuple[Optional[float], bool]:
    total = sum(steps.values())
    share = steps["P2"] / total if total else None
    low, high = BALANCE_BANDS[mixture]
    return share, share is not None and low <= share <= high


def completion_record(mixture: Mixture, smoke: bool, train_seed: int, run_name: str, recipe: str,
                      best_checkpoint_sha256: str, regime_counts: Mapping[str, int], update_counts: Mapping[str, int],
                      dropped_transitions: int, accepted_actor_steps: Mapping[str, int]) -> Dict[str, Any]:
    """``completion.json``. Raises ``MixtureIntegrityError`` unless the training really is complete."""
    share, balance_ok = _balance(mixture.name, accepted_actor_steps)
    record = {
        "version": 1, "purpose": "s4_completion", "mixture": mixture.name, "smoke": bool(smoke),
        "run_name": run_name, "train_seed": int(train_seed), "recipe_hash": recipe,
        "best_checkpoint_sha256": best_checkpoint_sha256, "completed_episodes": sum(regime_counts.values()),
        "regime_counts": dict(regime_counts), "update_counts": dict(update_counts),
        "dropped_transitions": int(dropped_transitions),
        "accepted_actor_steps_by_regime": dict(accepted_actor_steps), "p2_accepted_step_share": share,
        "balance_ok": balance_ok, "promotable": not smoke}
    validate_completion(record)
    return record


def validate_completion(record: Any) -> Dict[str, Any]:
    """The record, if it is one of a complete training and does not contradict itself."""
    try:
        mixture = resolve_mixture(record["mixture"], record["smoke"])
        counts, steps = mixture.episode_counts(), record["accepted_actor_steps_by_regime"]
        if set(steps) != set(counts) or any(type(n) is not int or n < 0 for n in steps.values()):
            raise ValueError("accepted actor steps {!r}".format(steps))
        share, balance_ok = _balance(mixture.name, steps)
        expected = {"version": 1, "purpose": "s4_completion", "completed_episodes": mixture.episodes,
                    "regime_counts": counts, "update_counts": counts, "dropped_transitions": 0,
                    "p2_accepted_step_share": share, "balance_ok": balance_ok, "promotable": record["smoke"] is False}
        wrong = _different("", {name: record[name] for name in expected}, expected)
        if wrong:
            raise ValueError("; ".join(wrong))
        for name in ("best_checkpoint_sha256", "recipe_hash"):
            if not isinstance(record[name], str) or len(record[name]) != 64:
                raise ValueError("{} is {!r}".format(name, record[name]))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise MixtureIntegrityError("Not the record of a complete S4 training: {!r}".format(error))
    return record


def write_completion(path, record: Mapping[str, Any]) -> None:
    """Write once. An existing file is never replaced."""
    require_s4_output(path)
    text = json.dumps(validate_completion(record), indent=1, allow_nan=False)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666)
    with open(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)


def load_completion(checkpoint, training: Mapping[str, Any]) -> Dict[str, Any]:
    """The validated ``completion.json`` next to a policy of a mixture, and its ``completion_sha256``.

    It must name exactly this checkpoint file, and the recipe, seed and mixture that the checkpoint
    stores as its ``training``. Raises ``MixtureIntegrityError``.
    """
    path = completion_path(checkpoint)
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        record = validate_completion(json.loads(data))
    except (OSError, ValueError) as error:
        raise MixtureIntegrityError("{} has no usable {}, so its training may not be complete: {!r}".format(
            checkpoint, COMPLETION_NAME, error))
    wrong = _different("", {name: record.get(name) for name in ("mixture", "recipe_hash", "train_seed", "run_name")},
                       {name: training.get(name) for name in ("mixture", "recipe_hash", "train_seed", "run_name")})
    if record["best_checkpoint_sha256"] != sha256_file(checkpoint):
        wrong.append("it is for another checkpoint file")
    if record["smoke"] != bool(training.get("s4_smoke")):
        wrong.append("smoke differs")
    if wrong:
        raise MixtureIntegrityError("{} does not belong to {}: {}".format(path, checkpoint, "; ".join(wrong)))
    return dict(record, completion_sha256=hashlib.sha256(data).hexdigest())
