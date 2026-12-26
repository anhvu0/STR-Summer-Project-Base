from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple, Union
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from core.provenance import sha256_file
from core.run_config import RUN_CONFIG_KEY, RunConfig

# Smallest value standard deviation PopArt divides by.
POPART_MIN_STD = 1.0e-2
# PopArt restarts Adam for the output layer when one update moves the standard
# deviation, or the mean in units of it, by more than this fraction.
POPART_RESET_FRACTION = 0.20
# Route scorers: "mlp" rates each candidate alone, "attention" compares them (B2 of Part B).
ACTOR_ARCHS = ("mlp", "attention")


class RunningMeanStd:
    """Streaming mean/variance (Welford, batched) for value-target normalization.

    The critic regresses on returns whose raw scale swings ~25x across episodes
    (driven by exogenous demand, not the policy), which makes the value loss
    explode (1e3-1e5) and the resulting advantages noisy. Normalizing the value
    *target* to ~unit variance keeps the critic well-conditioned regardless of the
    absolute return scale. Advantages/returns are still computed in real reward
    units for GAE; only the regression target the critic sees is normalized.

    ``min_std`` is a floor on ``std``, shared by everything that scales with it.
    """

    def __init__(self, epsilon: float = 1.0e-4, min_std: Optional[float] = None):
        self.min_std = None if min_std is None else float(min_std)
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return
        batch_mean = float(x.mean())
        batch_var = float(x.var())
        batch_count = float(x.size)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self) -> float:
        if self.min_std is not None:
            return max(float(np.sqrt(self.var)), self.min_std)
        return float(np.sqrt(self.var) + 1.0e-8)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean

    def state_dict(self) -> Dict[str, float]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, state: Dict[str, float]) -> None:
        if not state:
            return
        self.mean = float(state.get("mean", 0.0))
        self.var = float(state.get("var", 1.0))
        self.count = float(state.get("count", 1.0e-4))


def _build_mlp(input_size: int, hidden_sizes: Sequence[int], output_size: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    previous = int(input_size)
    for hidden in hidden_sizes:
        hidden = int(hidden)
        layers.append(nn.Linear(previous, hidden))
        layers.append(nn.ReLU())
        previous = hidden
    layers.append(nn.Linear(previous, int(output_size)))
    return nn.Sequential(*layers)


def action_mask_from_valid_actions(action_size: int, valid_actions: Optional[Sequence[int]]) -> np.ndarray:
    mask = np.zeros(int(action_size), dtype=np.float32)
    if valid_actions is None:
        mask[:] = 1.0
        return mask
    for action in valid_actions:
        action_idx = int(action)
        if 0 <= action_idx < int(action_size):
            mask[action_idx] = 1.0
    return mask


def _masked_logits(logits: torch.Tensor, action_masks: torch.Tensor) -> torch.Tensor:
    action_masks = action_masks.to(dtype=torch.bool)
    if not bool(action_masks.any(dim=-1).all()):
        raise ValueError("An action mask allows no action, so there is no policy to evaluate")
    return logits.masked_fill(~action_masks, -1.0e9)


@dataclass(frozen=True)
class MAPPOConfig:
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 1.0e-3
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.20
    entropy_coef: float = 0.15
    # If set, entropy_coef is linearly annealed toward entropy_coef_end over training.
    entropy_coef_end: Optional[float] = 0.05
    value_coef: float = 0.50
    max_grad_norm: float = 10.0
    update_epochs: int = 6
    minibatch_size: int = 512
    normalize_advantages: bool = True
    # Normalize the critic's regression target with running return statistics so the
    # value loss stays well-conditioned despite the ~25x episode-to-episode swing in
    # raw return scale. Advantages/GAE remain in real reward units.
    normalize_value_targets: bool = True
    min_transitions_per_update: int = 64
    target_kl: Optional[float] = 0.015
    actor_hidden_sizes: Tuple[int, ...] = (256, 128)
    critic_hidden_sizes: Tuple[int, ...] = (256, 128)
    route_candidate_feature_dim: int = 0
    # One of ACTOR_ARCHS. Not part of ModelInterfaceConfig: both read the same observation.
    # "attention" has a fixed size and ignores actor_hidden_sizes.
    actor_arch: str = "mlp"
    # KL(old || new) after an epoch: above target_kl the actor stops for this update,
    # above max_kl_rollback that epoch of the actor is undone as well. None disables.
    max_kl_rollback: Optional[float] = 0.03
    # Rescale the critic's output layer whenever the return statistics change, so its
    # predictions in reward units stay the same.
    popart: bool = False
    # Seconds over which gae_lambda applies once. None applies it once per decision,
    # which makes the trace depend on how often a vehicle decides.
    gae_time_scale: Optional[float] = None
    # Residual ETA prior (F4): logits += clip(beta * (min ETA - ETA), *clip), beta in
    # 1/s. When beta > 0, kl_coef * KL(policy || prior) replaces the entropy bonus.
    residual_prior_beta: float = 0.0
    residual_prior_clip: Tuple[float, float] = (-3.0, 0.0)
    residual_prior_kl_coef: float = 0.0
    # beta > 0 with kl_coef = 0 trains without any regularizer. That has to be asked for.
    allow_unregularized_prior: bool = False

    def __post_init__(self):
        if self.actor_arch not in ACTOR_ARCHS:
            raise ValueError("actor_arch must be one of {}, got {!r}".format(ACTOR_ARCHS, self.actor_arch))
        if self.popart and not self.normalize_value_targets:
            raise ValueError("popart=True needs normalize_value_targets=True")
        if self.residual_prior_beta > 0 and self.residual_prior_kl_coef <= 0 and not self.allow_unregularized_prior:
            raise ValueError(
                "residual_prior_beta > 0 replaces the entropy bonus by the KL to the prior, so "
                "residual_prior_kl_coef must be positive. Set allow_unregularized_prior=True to train "
                "without a regularizer.")

    @classmethod
    def from_checkpoint(cls, saved: Optional[Mapping[str, Any]]) -> "MAPPOConfig":
        """Config of a saved checkpoint, made explicit where older code chose silently."""
        values = dict(saved or {})
        if values.get("popart"):
            values["normalize_value_targets"] = True  # PopArt always normalized.
        if values.get("residual_prior_beta", 0.0) > 0 and values.get("residual_prior_kl_coef", 0.0) <= 0:
            values["allow_unregularized_prior"] = True
        return cls(**values)


@dataclass
class MAPPOTransition:
    observation: np.ndarray
    central_observation: np.ndarray
    action: int
    action_mask: np.ndarray
    log_prob: float
    value: float
    reward: float
    next_observation: np.ndarray
    next_central_observation: np.ndarray
    done: bool
    discount_steps: int = 1
    metadata: Dict[str, object] = field(default_factory=dict)
    # Shorthand for a forced action: neither a trajectory member nor actor-eligible.
    critic_only: bool = False
    # Chain this transition belongs to. Without it, metadata["vehicle_id"] is used,
    # which is only safe if the buffer holds a single episode.
    trajectory_key: Optional[Tuple] = None
    # Part of its chain in GAE. A decision with one candidate is, although it has no
    # policy gradient: leaving it out would break the chain around it.
    trajectory_member: bool = True
    # Counts for the actor: loss, advantage normalization, entropy, KL, clip fraction.
    actor_eligible: bool = True
    old_probs: Optional[np.ndarray] = None  # Behavior policy over all actions.
    prior_logits: Optional[np.ndarray] = None  # Residual ETA prior, if it was used.

    def __post_init__(self):
        if self.critic_only:
            self.trajectory_member = False
            self.actor_eligible = False


@dataclass(frozen=True)
class ActionSelection:
    action: int
    log_prob: float
    value: float
    entropy: float
    action_mask: np.ndarray
    masked_logits: np.ndarray
    probs: Optional[np.ndarray] = None
    prior_logits: Optional[np.ndarray] = None


def residual_prior_logits(
    etas_s: Sequence[float], action_size: int, config: MAPPOConfig,
) -> Optional[np.ndarray]:
    """Bounded prior logits of the candidates, 0 for the fastest. None if disabled."""
    beta = float(config.residual_prior_beta)
    if beta <= 0.0 or not len(etas_s):
        return None
    etas = np.asarray(etas_s, dtype=np.float64)[:int(action_size)]
    low, high = config.residual_prior_clip
    logits = np.zeros(int(action_size), dtype=np.float32)
    logits[:len(etas)] = np.clip(beta * (etas.min() - etas), float(low), float(high))
    return logits


class CandidateAttentionScorer(nn.Module):
    """Scores K candidates jointly. Permutation-equivariant: it knows no positions.

    Candidates that are not ``valid`` influence no other score. In a row without a valid
    one, all of them attend to each other, so the output stays finite and equivariant;
    ``_masked_logits`` refuses such a row.
    """

    def __init__(self, input_size: int, width: int = 96, heads: int = 4, ff: int = 88):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = int(heads)
        self.embed, self.norm1 = nn.Linear(int(input_size), width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.ReLU(), nn.Linear(ff, width))
        self.out = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Scores [B, K] of candidates [B, K, input_size]. ``valid`` is boolean, [B, K]."""
        batch, count, _ = x.shape
        keys = valid | ~valid.any(dim=1, keepdim=True)
        h = self.embed(x)
        q, k, v = self.qkv(self.norm1(h)).view(batch, count, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :])
        h = h + self.proj(attended.transpose(1, 2).reshape(batch, count, -1))
        h = h + self.ff(self.norm2(h))
        return self.out(h).squeeze(-1)


class MAPPOActor(nn.Module):
    def __init__(
        self,
        observation_size: int,
        action_size: int,
        hidden_sizes: Sequence[int],
        route_candidate_feature_dim: int = 0,
        actor_arch: str = "mlp",
    ):
        super().__init__()
        if actor_arch not in ACTOR_ARCHS:
            raise ValueError("actor_arch must be one of {}, got {!r}".format(ACTOR_ARCHS, actor_arch))
        if actor_arch == "attention" and int(route_candidate_feature_dim) <= 0:
            raise ValueError("actor_arch='attention' needs route_candidate_feature_dim > 0")
        self.actor_arch = str(actor_arch)
        self.observation_size = int(observation_size)
        self.action_size = int(action_size)
        self.route_candidate_feature_dim = max(int(route_candidate_feature_dim), 0)
        self.route_feature_block_size = self.action_size * self.route_candidate_feature_dim
        if self.route_candidate_feature_dim > 0:
            self.base_observation_size = self.observation_size - self.route_feature_block_size
            if self.base_observation_size <= 0:
                raise ValueError(
                    "route_candidate_feature_dim={} with action_size={} leaves no base observation "
                    "features for observation_size={}.".format(
                        self.route_candidate_feature_dim,
                        self.action_size,
                        self.observation_size,
                    )
                )
            scorer_input_size = self.base_observation_size + self.route_candidate_feature_dim
            if self.actor_arch == "attention":
                self.candidate_scorer = CandidateAttentionScorer(scorer_input_size)
            else:
                self.candidate_scorer = _build_mlp(scorer_input_size, hidden_sizes, 1)
            self.network = None
        else:
            self.base_observation_size = self.observation_size
            self.candidate_scorer = None
            self.network = _build_mlp(self.observation_size, hidden_sizes, self.action_size)

    def _valid_candidates(self, route_features: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        """``valid`` after checking it against the padding, which is all zeros."""
        filled = (route_features != 0).any(dim=-1)
        if valid is None:
            return filled
        valid = valid.reshape(filled.shape).to(dtype=torch.bool)
        if bool(((valid != filled) & valid.any(dim=-1, keepdim=True)).any()):
            raise ValueError("The action mask does not match the candidates in the observation")
        return valid

    def forward(self, observations: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits of all actions. ``valid`` is the action mask; only attention reads it.

        Without it, attention takes the candidates that are not padding.
        """
        if self.candidate_scorer is None:
            return self.network(observations)

        observations = observations.reshape(-1, self.observation_size)
        batch_size = observations.shape[0]
        base = observations[:, :self.base_observation_size]
        route_features = observations[:, self.base_observation_size:].reshape(
            batch_size,
            self.action_size,
            self.route_candidate_feature_dim,
        )
        repeated_base = base.unsqueeze(1).expand(-1, self.action_size, -1)
        scorer_input = torch.cat((repeated_base, route_features), dim=-1)
        if self.actor_arch == "attention":
            return self.candidate_scorer(scorer_input, self._valid_candidates(route_features, valid))
        logits = self.candidate_scorer(
            scorer_input.reshape(batch_size * self.action_size, -1)
        )
        return logits.reshape(batch_size, self.action_size)


class MAPPOCritic(nn.Module):
    def __init__(self, observation_size: int, central_observation_size: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.observation_size = int(observation_size)
        self.central_observation_size = int(central_observation_size)
        critic_input_size = self.observation_size + self.central_observation_size
        self.network = _build_mlp(critic_input_size, hidden_sizes, 1)

    def forward(self, observations: torch.Tensor, central_observations: torch.Tensor) -> torch.Tensor:
        critic_input = torch.cat((observations, central_observations), dim=-1)
        return self.network(critic_input).squeeze(-1)


class MAPPOTrainer:
    def __init__(
        self,
        observation_size: int,
        central_observation_size: int,
        action_size: int,
        config: Optional[MAPPOConfig] = None,
        device: Optional[torch.device] = None,
        minibatch_seed: int = 0,
    ):
        # Minibatch order has its own stream, so nothing else that draws random numbers,
        # such as a frozen evaluation, can change the next update.
        self._minibatch_rng = np.random.default_rng(int(minibatch_seed))
        self.observation_size = int(observation_size)
        self.central_observation_size = int(central_observation_size)
        self.action_size = int(action_size)
        self.config = config or MAPPOConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor = MAPPOActor(
            self.observation_size,
            self.action_size,
            self.config.actor_hidden_sizes,
            route_candidate_feature_dim=self.config.route_candidate_feature_dim,
            actor_arch=self.config.actor_arch,
        ).to(self.device)
        self.critic = MAPPOCritic(
            self.observation_size,
            self.central_observation_size,
            self.config.critic_hidden_sizes,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=float(self.config.actor_learning_rate),
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=float(self.config.critic_learning_rate),
        )

        if self.config.popart:
            self.value_normalizer = RunningMeanStd(min_std=POPART_MIN_STD)
        else:
            self.value_normalizer = (
                RunningMeanStd() if bool(self.config.normalize_value_targets) else None
            )
        # Saved with every checkpoint when set (RunConfig or its dictionary).
        self.run_config: Optional[Union[RunConfig, Mapping[str, Any]]] = None
        # Seeds and scenario roster of the training run; saved with every checkpoint.
        self.training_provenance: Optional[Mapping[str, Any]] = None

        self.buffer: List[MAPPOTransition] = []
        self.buffer_generation: int = 0
        self.update_steps = 0
        self.transitions_collected = 0
        self.epsilon = 0.0
        self.epsilon_min = 0.0
        self.epsilon_decay = 1.0
        self.last_policy_loss: Optional[float] = None
        self.last_value_loss: Optional[float] = None
        self.last_entropy: Optional[float] = None
        self.last_approx_kl: Optional[float] = None
        self.last_clip_fraction: Optional[float] = None
        self.last_kl_p95: Optional[float] = None
        self.last_kl_max: Optional[float] = None
        self.last_kl_rollbacks: int = 0
        # Steps of rejected epochs count as attempted only; their weights were undone.
        self.last_actor_steps_attempted: int = 0
        self.last_actor_steps_accepted: int = 0
        self.last_critic_steps: int = 0
        self.last_actor_samples: int = 0
        self.last_popart_reset: bool = False
        self.last_entropy_coef: float = float(self.config.entropy_coef)
        self._effective_entropy_coef: float = float(self.config.entropy_coef)

    @property
    def last_actor_steps(self) -> int:
        """Actor steps that are part of the current weights."""
        return self.last_actor_steps_accepted

    @property
    def train_steps(self) -> int:
        return int(self.update_steps)

    def set_entropy_progress(self, progress: float) -> float:
        """Linearly anneal entropy_coef toward entropy_coef_end.

        Args:
            progress: Training progress in [0, 1] (episode / total_episodes).
        Returns:
            The effective entropy coefficient for this update.
        """
        end = self.config.entropy_coef_end
        if end is None:
            self._effective_entropy_coef = float(self.config.entropy_coef)
        else:
            p = float(np.clip(progress, 0.0, 1.0))
            self._effective_entropy_coef = float(
                self.config.entropy_coef + (end - self.config.entropy_coef) * p
            )
        self.last_entropy_coef = self._effective_entropy_coef
        return self._effective_entropy_coef

    @property
    def memory(self):
        return self.buffer

    @property
    def last_loss(self) -> Optional[float]:
        return self.last_policy_loss

    @classmethod
    def episode_metric_fields(cls) -> Tuple[str, ...]:
        return (
            "updates_cumulative",
            "updates_episode",
            "transitions_buffered",
            "transitions_collected_episode",
            "transitions_collected_cumulative",
            "policy_loss",
            "value_loss",
            "entropy",
            "entropy_coef_effective",
            "approx_kl",
            "clip_fraction",
            "kl_p95",
            "kl_max",
            "kl_rollbacks",
            "actor_steps_attempted",
            "actor_steps_accepted",
            "critic_steps",
            "actor_samples",
        )

    def reset_episode_tracking(self) -> None:
        self.last_policy_loss = None
        self.last_value_loss = None
        self.last_entropy = None
        self.last_approx_kl = None
        self.last_clip_fraction = None
        self.last_kl_p95 = None
        self.last_kl_max = None
        self.last_kl_rollbacks = 0
        self.last_actor_steps_attempted = self.last_actor_steps_accepted = 0
        self.last_critic_steps = 0
        self.last_actor_samples = 0

    def capture_episode_metric_snapshot(self) -> Dict[str, int]:
        return {
            "update_steps": int(self.update_steps),
            "transitions_collected": int(self.transitions_collected),
        }

    def episode_metric_row(self, counter_start: Dict[str, int]) -> Dict[str, object]:
        return {
            "updates_cumulative": int(self.update_steps),
            "updates_episode": int(self.update_steps - int(counter_start.get("update_steps", 0))),
            "transitions_buffered": int(len(self.buffer)),
            "transitions_collected_episode": int(
                self.transitions_collected - int(counter_start.get("transitions_collected", 0))
            ),
            "transitions_collected_cumulative": int(self.transitions_collected),
            "policy_loss": self.last_policy_loss if self.last_policy_loss is not None else "",
            "value_loss": self.last_value_loss if self.last_value_loss is not None else "",
            "entropy": self.last_entropy if self.last_entropy is not None else "",
            "entropy_coef_effective": self.last_entropy_coef,
            "approx_kl": self.last_approx_kl if self.last_approx_kl is not None else "",
            "clip_fraction": self.last_clip_fraction if self.last_clip_fraction is not None else "",
            "kl_p95": self.last_kl_p95 if self.last_kl_p95 is not None else "",
            "kl_max": self.last_kl_max if self.last_kl_max is not None else "",
            "kl_rollbacks": self.last_kl_rollbacks,
            "actor_steps_attempted": self.last_actor_steps_attempted,
            "actor_steps_accepted": self.last_actor_steps_accepted,
            "critic_steps": self.last_critic_steps,
            "actor_samples": self.last_actor_samples,
        }

    def _to_tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def select_action(
        self,
        observation: np.ndarray,
        valid_actions: Optional[Sequence[int]],
        central_observation: np.ndarray,
        *,
        deterministic: bool = False,
        candidate_etas_s: Optional[Sequence[float]] = None,
    ) -> ActionSelection:
        """Choose an action. ``candidate_etas_s`` feeds the residual prior, if enabled."""
        observation_array = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        central_array = np.asarray(central_observation, dtype=np.float32).reshape(1, -1)
        action_mask = action_mask_from_valid_actions(self.action_size, valid_actions).reshape(1, -1)
        prior_logits = None
        if candidate_etas_s is not None:
            prior_logits = residual_prior_logits(candidate_etas_s, self.action_size, self.config)

        with torch.no_grad():
            observation_tensor = self._to_tensor(observation_array)
            central_tensor = self._to_tensor(central_array)
            action_mask_tensor = self._to_tensor(action_mask)
            logits = self.actor(observation_tensor, action_mask_tensor > 0.5)
            if prior_logits is not None:
                logits = logits + self._to_tensor(prior_logits).reshape(1, -1)
            masked_logits = _masked_logits(logits, action_mask_tensor)
            distribution = Categorical(logits=masked_logits)
            if deterministic:
                action_tensor = torch.argmax(masked_logits, dim=-1)
            else:
                action_tensor = distribution.sample()
            log_prob_tensor = distribution.log_prob(action_tensor)
            entropy_tensor = distribution.entropy()
            value_tensor = self.critic(observation_tensor, central_tensor)

        # The critic predicts in normalized space when value normalization is on;
        # store the value in real reward units so GAE (which mixes it with raw
        # rewards) stays correct.
        value = float(value_tensor.item())
        if self.value_normalizer is not None:
            value = float(self.value_normalizer.denormalize(value))

        return ActionSelection(
            action=int(action_tensor.item()),
            log_prob=float(log_prob_tensor.item()),
            value=value,
            entropy=float(entropy_tensor.item()),
            action_mask=action_mask.reshape(-1).copy(),
            masked_logits=masked_logits.detach().cpu().numpy().reshape(-1).copy(),
            probs=distribution.probs.detach().cpu().numpy().reshape(-1).copy(),
            prior_logits=prior_logits,
        )

    def evaluate_critic(self, observation: np.ndarray, central_observation: np.ndarray) -> float:
        """Critic value in reward units, without involving the actor."""
        with torch.no_grad():
            value = float(self.critic(
                self._to_tensor(np.asarray(observation, dtype=np.float32).reshape(1, -1)),
                self._to_tensor(np.asarray(central_observation, dtype=np.float32).reshape(1, -1)),
            ).item())
        if self.value_normalizer is not None:
            value = float(self.value_normalizer.denormalize(value))
        return value

    @property
    def genuine_decisions_buffered(self) -> int:
        """Buffered decisions the actor can learn from."""
        return sum(1 for transition in self.buffer if transition.actor_eligible)

    def discard_buffer(self) -> int:
        """Drop everything collected since the last update. Returns the number dropped."""
        dropped = len(self.buffer)
        self.buffer.clear()
        self.buffer_generation += 1
        return dropped

    @contextmanager
    def atomic_recording(self):
        """Keep all transitions recorded inside the block, or none if it raises."""
        buffered, collected = len(self.buffer), self.transitions_collected
        generation = self.buffer_generation
        try:
            yield
        except BaseException:
            if self.buffer_generation != generation:
                raise RuntimeError("The buffer was cleared while an episode was being recorded")
            del self.buffer[buffered:]
            self.transitions_collected = collected
            raise

    def record_transition(
        self,
        *,
        observation: np.ndarray,
        central_observation: np.ndarray,
        action: int,
        action_mask: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        next_observation: np.ndarray,
        next_central_observation: np.ndarray,
        done: bool,
        discount_steps: int = 1,
        metadata: Optional[Dict[str, object]] = None,
        critic_only: bool = False,
        trajectory_key: Optional[Tuple] = None,
        trajectory_member: bool = True,
        actor_eligible: Optional[bool] = None,
        old_probs: Optional[np.ndarray] = None,
        prior_logits: Optional[np.ndarray] = None,
    ) -> None:
        """Buffer one transition.

        ``actor_eligible`` defaults to whether the mask leaves at least two actions; a
        decision without a choice has no policy gradient. ``discount_steps`` may be 0,
        for two decisions at the same time: gamma ** 0 = 1.
        """
        valid_actions = int((np.asarray(action_mask, dtype=np.float32) > 0.5).sum())
        if critic_only:
            actor_eligible = False
        elif actor_eligible is None:
            if valid_actions == 0:
                raise ValueError("The action mask allows no action")
            actor_eligible = valid_actions >= 2
        elif actor_eligible and valid_actions < 2:
            raise ValueError("actor_eligible=True needs at least two valid actions, got {}".format(valid_actions))
        if int(discount_steps) < 0:
            raise ValueError("discount_steps must not be negative, got {}".format(discount_steps))

        def optional_vector(values):
            return None if values is None else np.asarray(values, dtype=np.float32).reshape(-1).copy()

        transition = MAPPOTransition(
            observation=np.asarray(observation, dtype=np.float32).reshape(-1),
            central_observation=np.asarray(central_observation, dtype=np.float32).reshape(-1),
            action=int(action),
            action_mask=np.asarray(action_mask, dtype=np.float32).reshape(-1),
            log_prob=float(log_prob),
            value=float(value),
            reward=float(reward),
            next_observation=np.asarray(next_observation, dtype=np.float32).reshape(-1),
            next_central_observation=np.asarray(next_central_observation, dtype=np.float32).reshape(-1),
            done=bool(done),
            discount_steps=int(discount_steps),
            metadata=dict(metadata or {}),
            critic_only=bool(critic_only),
            trajectory_key=None if trajectory_key is None else tuple(trajectory_key),
            trajectory_member=bool(trajectory_member),
            actor_eligible=bool(actor_eligible),
            old_probs=optional_vector(old_probs),
            prior_logits=optional_vector(prior_logits),
        )
        self.buffer.append(transition)
        self.transitions_collected += 1

    def stage_transition(self, *args, **kwargs) -> None:
        return None

    def replay(self) -> int:
        return 0

    def flush_staged_episode(self, *args, **kwargs) -> None:
        return None

    def _compute_gae(
        self,
        rewards: np.ndarray,
        old_values: np.ndarray,
        next_values: np.ndarray,
        dones: np.ndarray,
        discount_steps: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(len(rewards), dtype=np.float32)

        # One chain per trajectory. Transitions that are not members (forced junction
        # mechanics) are value targets on their own: chaining them would mix the
        # advantages of a route with overlapping micro decisions.
        chains: Dict[Hashable, List[int]] = defaultdict(list)
        for i, transition in enumerate(self.buffer):
            key: Optional[Hashable] = None
            if transition.trajectory_member:
                key = transition.trajectory_key
                if key is None and isinstance(transition.metadata, dict):
                    key = transition.metadata.get("vehicle_id") or None
            chains[("alone", i) if key is None else ("chain", key)].append(i)

        gamma = float(self.config.gamma)
        lam = float(self.config.gae_lambda)
        time_scale = self.config.gae_time_scale
        for indices in chains.values():
            gae = 0.0
            for i in reversed(indices):
                df = float(np.power(gamma, discount_steps[i]))
                trace = lam if time_scale is None else lam ** (float(discount_steps[i]) / float(time_scale))
                delta = rewards[i] + df * next_values[i] * (1.0 - dones[i]) - old_values[i]
                gae = delta + df * trace * (1.0 - dones[i]) * gae
                advantages[i] = gae

        returns = advantages + old_values
        return advantages, returns

    def _update_value_statistics(self, returns: np.ndarray) -> None:
        """Add a batch of returns to the statistics; with PopArt, keep predictions unchanged."""
        normalizer = self.value_normalizer
        old_mean, old_std = normalizer.mean, normalizer.std
        normalizer.update(returns)
        self.last_popart_reset = False
        if not self.config.popart:
            return
        new_mean, new_std = normalizer.mean, normalizer.std
        output_layer = self.critic.network[-1]
        with torch.no_grad():
            output_layer.weight.mul_(old_std / new_std)
            output_layer.bias.mul_(old_std).add_(old_mean - new_mean).div_(new_std)
        self.last_popart_reset = (
            abs(new_std - old_std) / old_std > POPART_RESET_FRACTION
            or abs(new_mean - old_mean) > POPART_RESET_FRACTION * old_std
        )
        if self.last_popart_reset:
            # The moments were measured for the old scale. The other layers keep theirs.
            for parameter in output_layer.parameters():
                state = self.critic_optimizer.state.get(parameter, {})
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in state:
                        state[name].zero_()
                if "step" in state:
                    state["step"] = state["step"] * 0

    def _policy_logits(
        self, observations: torch.Tensor, action_masks: torch.Tensor, prior_logits: torch.Tensor,
    ) -> torch.Tensor:
        return _masked_logits(self.actor(observations, action_masks > 0.5) + prior_logits, action_masks)

    def _actor_losses(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Actor loss on actor-eligible samples."""
        clip = float(self.config.clip_epsilon)
        distribution = Categorical(logits=self._policy_logits(
            batch["observations"], batch["action_masks"], batch["prior_logits"]))
        ratio = torch.exp(distribution.log_prob(batch["actions"]) - batch["old_log_probs"])
        advantages = batch["advantages"]
        policy_loss = -torch.min(
            ratio * advantages, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages).mean()
        entropy = distribution.entropy().mean()
        if float(self.config.residual_prior_beta) > 0.0:
            prior = Categorical(logits=_masked_logits(batch["prior_logits"], batch["action_masks"]))
            regularizer = float(self.config.residual_prior_kl_coef) * (
                distribution.probs * (distribution.logits - prior.logits)
            ).masked_fill(batch["action_masks"] <= 0.5, 0.0).sum(dim=-1).mean()
        else:
            regularizer = -float(self._effective_entropy_coef) * entropy
        stats = {
            "policy_loss": float(policy_loss.detach().cpu().item()),
            "entropy": float(entropy.detach().cpu().item()),
            "clip_fraction": float((torch.abs(ratio - 1.0) > clip).float().mean().detach().cpu().item()),
        }
        return policy_loss + regularizer, stats

    def _behavior_kl(self, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        """KL(old || new) of every sample in ``batch``.

        Exact over all actions where the old distribution was stored. Otherwise the
        single-sample estimate (r - 1) - log r, which is never negative either.
        """
        with torch.no_grad():
            distribution = Categorical(logits=self._policy_logits(
                batch["observations"], batch["action_masks"], batch["prior_logits"]))
            old = batch["old_probs"]
            exact = torch.where(
                old > 0.0,
                old * (torch.log(old.clamp(min=1.0e-38)) - distribution.logits),
                torch.zeros_like(old),
            ).sum(dim=-1)
            log_ratio = distribution.log_prob(batch["actions"]) - batch["old_log_probs"]
            estimate = torch.exp(log_ratio) - 1.0 - log_ratio
            values = torch.where(batch["has_old_probs"], exact, estimate)
        return values.clamp(min=0.0).cpu().numpy()

    def _run_epoch(
        self,
        samples: Dict[str, torch.Tensor],
        eligible: np.ndarray,
        train_actor: bool,
        train_critic: bool,
        logs: Dict[str, List[float]],
    ) -> None:
        """One pass over the buffer in shuffled minibatches."""
        max_grad_norm = float(self.config.max_grad_norm)
        order = np.arange(len(eligible))
        self._minibatch_rng.shuffle(order)
        size = max(1, min(int(self.config.minibatch_size), len(order)))
        for start in range(0, len(order), size):
            batch_idx = order[start:start + size]
            if train_critic:
                values = self.critic(samples["observations"][batch_idx], samples["central_observations"][batch_idx])
                value_loss = torch.mean((values - samples["value_targets"][batch_idx]) ** 2)
                self.critic_optimizer.zero_grad(set_to_none=True)
                (float(self.config.value_coef) * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
                self.critic_optimizer.step()
                self.last_critic_steps += 1
                logs["value_loss"].append(float(value_loss.detach().cpu().item()))
            actor_idx = batch_idx[eligible[batch_idx]]
            # Adam's momentum would move the weights even with a zero gradient, so a
            # minibatch without genuine decisions must not reach the optimizer.
            if train_actor and len(actor_idx):
                loss, stats = self._actor_losses({name: values[actor_idx] for name, values in samples.items()})
                self.actor_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm)
                self.actor_optimizer.step()
                self.last_actor_steps_attempted += 1
                for name, value in stats.items():
                    logs[name].append(value)

    def _train(self, samples: Dict[str, torch.Tensor], eligible: np.ndarray, logs: Dict[str, List[float]]) -> None:
        """All epochs, with the KL rules of ``MAPPOConfig``."""
        target_kl, rollback_kl = self.config.target_kl, self.config.max_kl_rollback
        eligible_idx = np.flatnonzero(eligible)
        eligible_samples = {name: values[eligible_idx] for name, values in samples.items()}
        actor_active = len(eligible_idx) > 0

        for epoch in range(int(self.config.update_epochs)):
            attempts = 2 if epoch == 0 else 1  # Only a rejected first epoch is retried.
            for attempt in range(attempts):
                if attempt and not actor_active:
                    break
                if actor_active:
                    before = copy.deepcopy((self.actor.state_dict(), self.actor_optimizer.state_dict()))
                    attempted = self.last_actor_steps_attempted
                self._run_epoch(samples, eligible, actor_active, attempt == 0, logs)
                if not actor_active:
                    break
                kl = self._behavior_kl(eligible_samples)
                if rollback_kl is not None and float(kl.mean()) > float(rollback_kl):
                    self.actor.load_state_dict(before[0])
                    self.actor_optimizer.load_state_dict(before[1])
                    self.last_kl_rollbacks += 1
                    if attempt + 1 < attempts:
                        for group in self.actor_optimizer.param_groups:
                            group["lr"] *= 0.5
                        continue
                    actor_active = False
                    kl = self._behavior_kl(eligible_samples)  # Of the weights that are kept.
                else:
                    self.last_actor_steps_accepted += self.last_actor_steps_attempted - attempted
                    if target_kl is not None and float(kl.mean()) > float(target_kl):
                        actor_active = False
                self.last_approx_kl = float(kl.mean())
                self.last_kl_p95 = float(np.percentile(kl, 95))
                self.last_kl_max = float(kl.max())
                break

    def update(self, force: bool = False) -> int:
        """Train on the buffer and clear it. Returns the number of transitions used.

        ``force`` skips the ``min_transitions_per_update`` check, for callers that
        decide themselves when to update.

        A rejected first epoch is retried at half the actor learning rate. The lower
        rate lasts until the end of this update.
        """
        transition_count = len(self.buffer)
        if transition_count == 0 or (
            not force and transition_count < int(self.config.min_transitions_per_update)
        ):
            return 0

        def stack(name, dtype=np.float32):
            return np.asarray([getattr(t, name) for t in self.buffer], dtype=dtype)

        observations, central_observations = stack("observation"), stack("central_observation")
        old_values = stack("value")
        eligible = stack("actor_eligible", bool)
        no_vector = np.zeros(self.action_size, dtype=np.float32)

        with torch.no_grad():
            next_values = self.critic(
                self._to_tensor(stack("next_observation")),
                self._to_tensor(stack("next_central_observation")),
            ).cpu().numpy()
        # Bring bootstrapped values back to real reward units before GAE.
        if self.value_normalizer is not None:
            next_values = self.value_normalizer.denormalize(next_values)

        advantages, returns = self._compute_gae(
            stack("reward"), old_values, next_values, stack("done"), stack("discount_steps"))

        # The statistics change here only, after GAE and before the critic's targets.
        if self.value_normalizer is not None:
            self._update_value_statistics(returns)
            value_targets = self.value_normalizer.normalize(returns)
        else:
            value_targets = returns

        if self.config.normalize_advantages and eligible.sum() > 1:
            genuine = advantages[eligible]
            advantages[eligible] = (genuine - genuine.mean()) / max(genuine.std(), 1.0e-8)

        samples = {
            "observations": self._to_tensor(observations),
            "central_observations": self._to_tensor(central_observations),
            # Forced transitions may carry one of 6 directions instead of a route
            # index. They never reach the actor; -1 would fail loudly if one did.
            "actions": torch.as_tensor(
                np.where(eligible, stack("action", np.int64), -1), dtype=torch.int64, device=self.device),
            "action_masks": self._to_tensor(stack("action_mask")),
            "old_log_probs": self._to_tensor(stack("log_prob")),
            "advantages": self._to_tensor(advantages),
            "value_targets": self._to_tensor(value_targets),
            "old_probs": self._to_tensor(np.stack(
                [no_vector if t.old_probs is None else t.old_probs for t in self.buffer])),
            "has_old_probs": torch.as_tensor(
                np.asarray([t.old_probs is not None for t in self.buffer]), dtype=torch.bool, device=self.device),
            "prior_logits": self._to_tensor(np.stack(
                [no_vector if t.prior_logits is None else t.prior_logits for t in self.buffer])),
        }
        self.last_kl_rollbacks = self.last_critic_steps = 0
        self.last_actor_steps_attempted = self.last_actor_steps_accepted = 0
        self.last_actor_samples = int(eligible.sum())
        self.last_approx_kl = self.last_kl_p95 = self.last_kl_max = None
        logs: Dict[str, List[float]] = defaultdict(list)
        actor_lrs = [group["lr"] for group in self.actor_optimizer.param_groups]
        try:
            self._train(samples, eligible, logs)
        finally:
            for group, learning_rate in zip(self.actor_optimizer.param_groups, actor_lrs):
                group["lr"] = learning_rate

        def mean_log(name):
            return float(np.mean(logs[name])) if logs[name] else None

        self.last_policy_loss = mean_log("policy_loss")
        self.last_value_loss = mean_log("value_loss")
        self.last_entropy = mean_log("entropy")
        self.last_clip_fraction = mean_log("clip_fraction")
        self.update_steps += 1
        self.discard_buffer()
        return transition_count

    def save_checkpoint(
        self, path: str, run_config: Optional[Union[RunConfig, Mapping[str, Any]]] = None,
    ) -> None:
        """Write a checkpoint, with ``run_config`` (default ``self.run_config``) if there is one."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {
            "format": "str-mappo-v1",
            "state_size": int(self.observation_size),
            "central_observation_size": int(self.central_observation_size),
            "action_size": int(self.action_size),
            "config": asdict(self.config),
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "update_steps": int(self.update_steps),
            "transitions_collected": int(self.transitions_collected),
            "value_normalizer": (
                self.value_normalizer.state_dict() if self.value_normalizer is not None else None
            ),
        }
        run_config = self.run_config if run_config is None else run_config
        if run_config is not None:
            checkpoint[RUN_CONFIG_KEY] = (
                run_config.to_dict() if isinstance(run_config, RunConfig) else dict(run_config)
            )
        if self.training_provenance is not None:
            checkpoint["training_provenance"] = dict(self.training_provenance)
        torch.save(checkpoint, path)


def describe_checkpoint(path: str) -> Dict[str, Any]:
    """Where a checkpoint comes from: hash, interface and, from its .meta.json, its evaluation.

    ``stored_device`` is where its tensors were when it was saved. Optimizers keep a few on the CPU
    even on a GPU, so it is "cpu" only if all were there. ``recipe_hash`` and ``promotable`` are None
    if the training did not store them.
    """
    locations = set()

    def on_cpu(storage, location):
        locations.add(str(location))
        return storage  # Read into main memory, whatever device it was on.

    checkpoint = torch.load(path, map_location=on_cpu, weights_only=False)
    training = checkpoint.get("training_provenance") or {}
    saved = checkpoint.get(RUN_CONFIG_KEY)
    meta: Dict[str, Any] = {}
    if os.path.exists(path + ".meta.json"):
        with open(path + ".meta.json", encoding="utf-8") as handle:
            meta = json.load(handle)
    aggregate = meta.get("aggregate") or {}
    interface = saved["interface"] if saved is not None else {
        "observation_schema_version": "v1", "generator_mode": "G1", "live_eta": False, "route_executor": "junction"}
    return {
        "path": path,
        "sha256": sha256_file(path),
        "episode": meta.get("episode"),
        "nonzero_rate": aggregate.get("nonbaseline_rate", aggregate.get("route_choice_nonzero_rate_mean")),
        "has_run_config": saved is not None,
        "schema": interface["observation_schema_version"],
        "generator": interface["generator_mode"],
        "live_eta": interface["live_eta"],
        "executor": interface["route_executor"],
        "updates": checkpoint.get("update_steps"),
        "actor_arch": (checkpoint.get("config") or {}).get("actor_arch", "mlp"),  # Older files have only the MLP.
        "first_meaningful_branch": bool(interface.get("first_meaningful_branch", False)),
        "f3_cadence": bool(interface.get("f3_cadence", False)),
        "include_signal_delay": bool(interface.get("include_signal_delay", interface["live_eta"])),
        "interface_hash": None if saved is None else saved.get("interface_hash"),
        "training": checkpoint.get("training_provenance"),
        "recipe_hash": training.get("recipe_hash"),
        "stored_device": ",".join(sorted(locations - {"cpu"})) or "cpu",
        "promotable": training.get("promotable"),
    }


def ledger_required(info: Mapping[str, Any], requested: Optional[bool] = None) -> bool:
    """Whether a described checkpoint must be run on full routes with the trip ledger.

    ``requested`` is the user's choice, None if there was none. A checkpoint of the
    matched executor turns the ledger on; asking for the legacy run with one-edge
    routes, on which it was never trained, is an error. Call this before generating
    demand.
    """
    if info["executor"] != "matched":
        return bool(requested)
    if requested is False:
        raise ValueError(
            "{} was trained on the matched executor. It needs full initial routes and the trip ledger, so it "
            "cannot run in legacy mode. Remove the option that turns the ledger off.".format(info["path"]))
    return True


def format_checkpoint_description(info: Mapping[str, Any]) -> str:
    def shown(value, pattern="{}"):
        return "unknown" if value is None else pattern.format(value)

    return ("Checkpoint {path}\n  sha256={sha256}\n  episode={} updates={} schema={schema} generator={generator} "
            "live_eta={live_eta} executor={executor} nonzero_rate={}{}").format(
        shown(info["episode"]), shown(info["updates"]), shown(info["nonzero_rate"], "{:.1%}"),
        "" if info["has_run_config"] else "\n  No run_config: read with the settings from before it existed.",
        **{k: info[k] for k in ("path", "sha256", "schema", "generator", "live_eta", "executor")})


def load_mappo_checkpoint(path: str, device: Optional[torch.device] = None):
    """Return ``(actor, critic, checkpoint)``.

    ``checkpoint["run_config"]`` is checked against its own hashes when present.
    Checkpoints written before it existed load as they always did.
    """
    map_location = device if device is not None else "cpu"
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a valid MAPPO checkpoint.")
    if checkpoint.get("format") != "str-mappo-v1":
        raise ValueError(
            f"{path} uses checkpoint format {checkpoint.get('format')!r}; expected 'str-mappo-v1'."
        )

    if checkpoint.get(RUN_CONFIG_KEY) is not None:
        RunConfig.from_dict(checkpoint[RUN_CONFIG_KEY])

    config = MAPPOConfig.from_checkpoint(checkpoint.get("config"))
    runtime_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = MAPPOActor(
        checkpoint["state_size"],
        checkpoint["action_size"],
        config.actor_hidden_sizes,
        route_candidate_feature_dim=config.route_candidate_feature_dim,
        actor_arch=config.actor_arch,
    ).to(runtime_device)
    critic = MAPPOCritic(
        checkpoint["state_size"],
        checkpoint["central_observation_size"],
        config.critic_hidden_sizes,
    ).to(runtime_device)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    actor.eval()
    critic.eval()
    return actor, critic, checkpoint
