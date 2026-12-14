"""Core data structures and policy interfaces for MDP rollouts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np

CARTPOLE_STATE_NAMES: tuple[str, ...] = ("x", "v", "theta", "omega")
CARTPOLE_THETA_THRESHOLD_DEG: float = 12.0
CARTPOLE_THETA_THRESHOLD_RAD: float = math.radians(CARTPOLE_THETA_THRESHOLD_DEG)


class Policy(Protocol):
    """Minimal policy contract mapping an observation vector to a discrete action."""

    def select_action(self, state: np.ndarray) -> int:
        """Select a discrete action given the current state vector."""


@dataclass(frozen=True)
class ConstantActionPolicy:
    """Deterministic policy that always returns the same discrete action."""

    action: int

    def select_action(self, state: np.ndarray) -> int:
        del state  # Explicitly unused; policy is state-independent.
        return int(self.action)


@dataclass(frozen=True)
class RolloutConfig:
    """Configuration for running multi-episode MDP rollouts."""

    env_id: str = "CartPole-v1"
    num_episodes: int = 20
    seed: int = 42
    max_steps_per_episode: int | None = None
    render_mode: str | None = None

    def __post_init__(self) -> None:
        if self.num_episodes <= 0:
            raise ValueError(f"num_episodes must be positive, got {self.num_episodes}.")
        if self.max_steps_per_episode is not None and self.max_steps_per_episode <= 0:
            raise ValueError(
                "max_steps_per_episode must be positive when provided, "
                f"got {self.max_steps_per_episode}."
            )


@dataclass(frozen=True)
class Transition:
    """Single MDP transition tuple (s, a, r, s', terminated, truncated)."""

    episode: int
    step: int
    state: tuple[float, ...]
    action: int
    reward: float
    next_state: tuple[float, ...]
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class EpisodeRecord:
    """Complete rollout trajectory and summary flags for one episode."""

    episode: int
    seed: int
    initial_state: tuple[float, ...]
    transitions: tuple[Transition, ...]
    total_reward: float
    num_steps: int
    terminated: bool
    truncated: bool
