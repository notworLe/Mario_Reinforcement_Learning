"""Reusable deterministic and heuristic policies for MDP rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.rl.types import ConstantActionPolicy, Policy

CARTPOLE_FULL_STATE_WEIGHTS: tuple[float, ...] = (0.05, 0.1, 1.0, 1.0)


@dataclass(frozen=True)
class AngleVelocityPolicy:
    """Linear feedback policy based on pole angle and angular velocity.

    With default parameters, implements ``a = 1 if (theta + theta_dot) > 0 else 0``
    for CartPole state vectors ``[x, v, theta, theta_dot]``.
    """

    theta_index: int = 2
    theta_dot_index: int = 3
    theta_weight: float = 1.0
    theta_dot_weight: float = 1.0
    threshold: float = 0.0
    positive_action: int = 1
    non_positive_action: int = 0

    def __post_init__(self) -> None:
        if self.theta_index < 0 or self.theta_dot_index < 0:
            raise ValueError(
                "State indices must be non-negative, got "
                f"theta_index={self.theta_index}, theta_dot_index={self.theta_dot_index}."
            )

    def select_action(self, state: np.ndarray) -> int:
        arr = np.asarray(state, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D state vector, got shape {arr.shape}.")

        required_dim = max(self.theta_index, self.theta_dot_index) + 1
        if arr.shape[0] < required_dim:
            raise ValueError(
                f"State dimension {arr.shape[0]} is smaller than required {required_dim} "
                f"(theta_index={self.theta_index}, theta_dot_index={self.theta_dot_index})."
            )

        score = (
            self.theta_weight * float(arr[self.theta_index])
            + self.theta_dot_weight * float(arr[self.theta_dot_index])
        )
        return int(self.positive_action) if score > self.threshold else int(self.non_positive_action)


@dataclass(frozen=True)
class LinearStatePolicy:
    """Linear full-state dot-product feedback policy: ``w · s > threshold``.

    With default ``weights=CARTPOLE_FULL_STATE_WEIGHTS`` on CartPole ``[x, x_dot, theta, theta_dot]``,
    implements ``a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0``.
    """

    weights: tuple[float, ...] = CARTPOLE_FULL_STATE_WEIGHTS
    threshold: float = 0.0
    positive_action: int = 1
    non_positive_action: int = 0

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("weights must be a non-empty sequence.")
        object.__setattr__(self, "weights", tuple(float(w) for w in self.weights))

    def select_action(self, state: np.ndarray) -> int:
        arr = np.asarray(state, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D state vector, got shape {arr.shape}.")
        if arr.shape[0] != len(self.weights):
            raise ValueError(
                f"State dimension {arr.shape[0]} does not match weights length {len(self.weights)}."
            )

        score = float(np.dot(arr, self.weights))
        return int(self.positive_action) if score > self.threshold else int(self.non_positive_action)


__all__ = [
    "AngleVelocityPolicy",
    "CARTPOLE_FULL_STATE_WEIGHTS",
    "ConstantActionPolicy",
    "LinearStatePolicy",
    "Policy",
]
