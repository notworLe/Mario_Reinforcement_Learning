"""Reusable Gymnasium MDP rollout runners."""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from src.rl.types import EpisodeRecord, Policy, RolloutConfig, Transition

StepCallback = Callable[[Transition], None]


def _validate_vector_state(obs: np.ndarray, context: str) -> tuple[np.ndarray, tuple[float, ...]]:
    """Validate that an observation is a 1D numeric vector and return both ndarray and immutable tuple."""
    arr = np.asarray(obs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{context} must be a 1D state vector, got shape {arr.shape}.")
    return arr, tuple(float(v) for v in arr)


def run_episode(
    env: gym.Env,
    policy: Policy,
    episode_idx: int,
    seed: int,
    max_steps: int | None = None,
    on_step: StepCallback | None = None,
) -> EpisodeRecord:
    """Run one reproducible episode and record every (s, a, r, s', terminated, truncated) transition."""
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"max_steps must be positive when provided, got {max_steps}.")

    obs, _ = env.reset(seed=seed)
    state_arr, initial_state = _validate_vector_state(obs, "initial observation")
    state_tuple = initial_state

    transitions: list[Transition] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    step = 0

    while True:
        action = int(policy.select_action(state_arr))
        if not env.action_space.contains(action):
            raise ValueError(f"Action {action} is outside action space {env.action_space}.")

        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_arr, next_state_tuple = _validate_vector_state(next_obs, "next observation")
        reward_f = float(reward)

        transition = Transition(
            episode=episode_idx,
            step=step,
            state=state_tuple,
            action=action,
            reward=reward_f,
            next_state=next_state_tuple,
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
        transitions.append(transition)
        total_reward += reward_f

        if on_step is not None:
            on_step(transition)

        state_arr = next_arr
        state_tuple = next_state_tuple
        step += 1

        if terminated or truncated:
            break
        if max_steps is not None and step >= max_steps:
            break

    return EpisodeRecord(
        episode=episode_idx,
        seed=seed,
        initial_state=initial_state,
        transitions=tuple(transitions),
        total_reward=total_reward,
        num_steps=len(transitions),
        terminated=bool(terminated),
        truncated=bool(truncated),
    )


def run_rollout(
    config: RolloutConfig,
    policy: Policy,
    on_step: StepCallback | None = None,
) -> list[EpisodeRecord]:
    """Execute multiple reproducible episodes using deterministic per-episode seeds."""
    env = gym.make(config.env_id, render_mode=config.render_mode)
    try:
        env.action_space.seed(config.seed)
        episodes: list[EpisodeRecord] = []
        for episode_idx in range(config.num_episodes):
            episode_seed = config.seed + episode_idx
            record = run_episode(
                env=env,
                policy=policy,
                episode_idx=episode_idx,
                seed=episode_seed,
                max_steps=config.max_steps_per_episode,
                on_step=on_step,
            )
            episodes.append(record)
        return episodes
    finally:
        env.close()
