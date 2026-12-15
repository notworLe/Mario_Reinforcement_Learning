"""Vectorized CartPole sampling, sparse empirical MDP builder, Value Iteration, and real-env evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import gymnasium as gym
import numpy as np
from scipy import sparse

from src.rl.discretizer import CARTPOLE_DEFAULT_BOUNDS, StateDiscretizer
from src.rl.types import Policy

# Exact physical constants from gymnasium.envs.classic_control.CartPoleEnv
_GRAVITY: float = 9.8
_MASSCART: float = 1.0
_MASSPOLE: float = 0.1
_TOTAL_MASS: float = _MASSPOLE + _MASSCART
_LENGTH: float = 0.5
_POLEMASS_LENGTH: float = _MASSPOLE * _LENGTH
_FORCE_MAG: float = 10.0
_TAU: float = 0.02
_X_THRESHOLD: float = 2.4
_THETA_THRESHOLD_RAD: float = 12.0 * 2.0 * math.pi / 360.0


@dataclass(frozen=True)
class SparseMDP:
    """Empirical tabular MDP represented with CSR sparse transition matrices P[a] and reward vectors R[a]."""

    discretizer: StateDiscretizer
    n_actions: int
    P: tuple[sparse.csr_matrix, ...]
    R: tuple[np.ndarray, ...]
    sa_counts: tuple[np.ndarray, ...]
    n_samples: int
    visited_sa: int
    coverage_pct: float
    nnz: int
    sample_time_sec: float
    build_time_sec: float

    @property
    def n_states(self) -> int:
        return self.discretizer.n_states

    @property
    def terminal_state(self) -> int:
        return self.discretizer.terminal_state

    @property
    def total_states(self) -> int:
        return self.discretizer.total_states


@dataclass(frozen=True)
class ValueIterationResult:
    """Output of discounted Value Iteration on a SparseMDP."""

    values: np.ndarray
    policy_table: np.ndarray
    iterations: int
    final_delta: float
    converged: bool
    solve_time_sec: float


@dataclass(frozen=True)
class PolicyEvalResult:
    """Evaluation summary of a policy on the real Gymnasium environment."""

    num_episodes: int
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    pct_reached_target: float
    eval_time_sec: float
    returns: tuple[float, ...]


class TabularPolicy:
    """Discrete-state lookup policy backed by a StateDiscretizer and 1D action table."""

    def __init__(self, discretizer: StateDiscretizer, policy_table: np.ndarray) -> None:
        table = np.asarray(policy_table, dtype=np.int64)
        if table.ndim != 1 or table.shape[0] < discretizer.n_states:
            raise ValueError(
                f"policy_table must be 1D with length >= {discretizer.n_states}, got shape {table.shape}."
            )
        self.discretizer = discretizer
        self.policy_table = table

    def select_action(self, state: np.ndarray) -> int:
        state_id = self.discretizer.encode(state)
        return int(self.policy_table[state_id])


def step_cartpole_batch(
    states: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step a batch of CartPole-v1 states using exact Euler dynamics from Gymnasium CartPoleEnv.

    Returns ``(next_states, rewards, terminated)`` matching ``CartPole-v1`` (float64 dynamics).
    """
    arr = np.asarray(states, dtype=np.float64)
    act = np.asarray(actions, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"states must have shape (N, 4), got {arr.shape}.")
    if act.ndim != 1 or act.shape[0] != arr.shape[0]:
        raise ValueError(f"actions must have shape ({arr.shape[0]},), got {act.shape}.")

    x = arr[:, 0]
    x_dot = arr[:, 1]
    theta = arr[:, 2]
    theta_dot = arr[:, 3]

    force = np.where(act == 1, _FORCE_MAG, -_FORCE_MAG)
    costheta = np.cos(theta)
    sintheta = np.sin(theta)

    temp = (force + _POLEMASS_LENGTH * np.square(theta_dot) * sintheta) / _TOTAL_MASS
    thetaacc = (_GRAVITY * sintheta - costheta * temp) / (
        _LENGTH * (4.0 / 3.0 - _MASSPOLE * np.square(costheta) / _TOTAL_MASS)
    )
    xacc = temp - _POLEMASS_LENGTH * thetaacc * costheta / _TOTAL_MASS

    next_x = x + _TAU * x_dot
    next_x_dot = x_dot + _TAU * xacc
    next_theta = theta + _TAU * theta_dot
    next_theta_dot = theta_dot + _TAU * thetaacc

    next_states = np.column_stack((next_x, next_x_dot, next_theta, next_theta_dot))
    terminated = (
        (next_x < -_X_THRESHOLD)
        | (next_x > _X_THRESHOLD)
        | (next_theta < -_THETA_THRESHOLD_RAD)
        | (next_theta > _THETA_THRESHOLD_RAD)
    )
    rewards = np.ones(arr.shape[0], dtype=np.float64)
    return next_states, rewards, terminated


def sample_cartpole_transitions(
    n_samples: int,
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_DEFAULT_BOUNDS,
    seed: int = 42,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n_samples`` uniform-state CartPole-v1 transitions ``(s, a, r, s2, terminated)``."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    lows = np.array([lo for lo, _ in bounds], dtype=np.float64)
    highs = np.array([hi for _, hi in bounds], dtype=np.float64)

    states = generator.uniform(lows, highs, size=(n_samples, len(bounds)))
    actions = generator.integers(0, 2, size=n_samples, dtype=np.int64)
    next_states, rewards, terminated = step_cartpole_batch(states, actions)
    return states, actions, rewards, next_states, terminated


def _finalize_sparse_mdp(
    discretizer: StateDiscretizer,
    count_matrices: list[sparse.csr_matrix],
    reward_sums: list[np.ndarray],
    n_samples: int,
    sample_time_sec: float,
    build_time_sec: float,
) -> SparseMDP:
    """Normalize count matrices into row-stochastic P[a] and mean reward vectors R[a]."""
    n_actions = len(count_matrices)
    total_states = discretizer.total_states
    n_nonterminal = discretizer.n_states

    p_list: list[sparse.csr_matrix] = []
    r_list: list[np.ndarray] = []
    sa_counts_list: list[np.ndarray] = []
    visited_sa = 0

    for a in range(n_actions):
        c_mat = count_matrices[a].tocsr()
        c_mat.sum_duplicates()

        counts = np.asarray(c_mat.sum(axis=1)).ravel()
        sa_counts_list.append(counts)
        visited_sa += int(np.count_nonzero(counts[:n_nonterminal]))

        inv_counts = np.zeros(total_states, dtype=np.float64)
        mask = counts > 0
        inv_counts[mask] = 1.0 / counts[mask]

        p_mat = (sparse.diags(inv_counts, format="csr") @ c_mat).tocsr()
        r_vec = reward_sums[a] * inv_counts
        r_vec[discretizer.terminal_state] = 0.0

        p_list.append(p_mat)
        r_list.append(r_vec)

    coverage_pct = 100.0 * visited_sa / float(n_actions * n_nonterminal)
    nnz = sum(int(p_mat.nnz) for p_mat in p_list)

    return SparseMDP(
        discretizer=discretizer,
        n_actions=n_actions,
        P=tuple(p_list),
        R=tuple(r_list),
        sa_counts=tuple(sa_counts_list),
        n_samples=n_samples,
        visited_sa=visited_sa,
        coverage_pct=coverage_pct,
        nnz=nnz,
        sample_time_sec=sample_time_sec,
        build_time_sec=build_time_sec,
    )


def build_sparse_mdp(
    discretizer: StateDiscretizer,
    state_ids: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_state_ids: np.ndarray,
    n_actions: int = 2,
) -> SparseMDP:
    """Build a SparseMDP directly from pre-encoded discrete transition arrays."""
    t_build_start = time.perf_counter()
    s_arr = np.asarray(state_ids, dtype=np.int64)
    a_arr = np.asarray(actions, dtype=np.int64)
    r_arr = np.asarray(rewards, dtype=np.float64)
    s2_arr = np.asarray(next_state_ids, dtype=np.int64)

    n_samples = int(s_arr.shape[0])
    total_states = discretizer.total_states
    count_matrices: list[sparse.csr_matrix] = []
    reward_sums: list[np.ndarray] = []

    for a in range(n_actions):
        mask = a_arr == a
        s_a = s_arr[mask]
        s2_a = s2_arr[mask]
        r_a = r_arr[mask]
        ones = np.ones(s_a.shape[0], dtype=np.float64)
        c_mat = sparse.csr_matrix((ones, (s_a, s2_a)), shape=(total_states, total_states))
        r_sum = np.bincount(s_a, weights=r_a, minlength=total_states).astype(np.float64)
        count_matrices.append(c_mat)
        reward_sums.append(r_sum)

    t_build_sec = time.perf_counter() - t_build_start
    return _finalize_sparse_mdp(
        discretizer=discretizer,
        count_matrices=count_matrices,
        reward_sums=reward_sums,
        n_samples=n_samples,
        sample_time_sec=0.0,
        build_time_sec=t_build_sec,
    )


def sample_and_build_cartpole_mdp(
    discretizer: StateDiscretizer,
    n_samples: int,
    seed: int = 42,
    chunk_size: int = 500_000,
) -> SparseMDP:
    """Chunk-sample uniform CartPole-v1 transitions and accumulate into a CSR SparseMDP."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    n_actions = 2
    total_states = discretizer.total_states
    term_id = discretizer.terminal_state
    rng = np.random.default_rng(seed)

    count_matrices: list[sparse.csr_matrix] = [
        sparse.csr_matrix((total_states, total_states), dtype=np.float64) for _ in range(n_actions)
    ]
    reward_sums: list[np.ndarray] = [np.zeros(total_states, dtype=np.float64) for _ in range(n_actions)]

    sample_time_sec = 0.0
    build_time_sec = 0.0
    remaining = n_samples

    while remaining > 0:
        batch_n = min(chunk_size, remaining)

        t0 = time.perf_counter()
        states, actions, rewards, next_states, terminated = sample_cartpole_transitions(
            n_samples=batch_n,
            bounds=discretizer.bounds,
            rng=rng,
        )
        sample_time_sec += time.perf_counter() - t0

        t1 = time.perf_counter()
        s_ids = discretizer.encode_batch(states)
        s2_ids = discretizer.encode_batch(next_states)
        s2_ids = np.where(terminated, term_id, s2_ids)

        for a in range(n_actions):
            mask = actions == a
            if not np.any(mask):
                continue
            s_a = s_ids[mask]
            s2_a = s2_ids[mask]
            r_a = rewards[mask]
            ones = np.ones(s_a.shape[0], dtype=np.float64)
            chunk_mat = sparse.csr_matrix((ones, (s_a, s2_a)), shape=(total_states, total_states))
            count_matrices[a] = (count_matrices[a] + chunk_mat).tocsr()
            reward_sums[a] += np.bincount(s_a, weights=r_a, minlength=total_states)
        build_time_sec += time.perf_counter() - t1

        remaining -= batch_n

    t_norm = time.perf_counter()
    mdp = _finalize_sparse_mdp(
        discretizer=discretizer,
        count_matrices=count_matrices,
        reward_sums=reward_sums,
        n_samples=n_samples,
        sample_time_sec=sample_time_sec,
        build_time_sec=build_time_sec + (time.perf_counter() - t_norm),
    )
    return mdp


def value_iteration(
    mdp: SparseMDP,
    gamma: float = 0.99,
    tol: float = 1e-4,
    max_iter: int = 1000,
) -> ValueIterationResult:
    """Solve discounted Value Iteration on a SparseMDP and extract the greedy deterministic policy."""
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}.")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter}.")

    t0 = time.perf_counter()
    v_vec = np.zeros(mdp.total_states, dtype=np.float64)
    term_id = mdp.terminal_state
    delta = float("inf")
    converged = False
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        q_stack = np.vstack([mdp.R[a] + gamma * (mdp.P[a] @ v_vec) for a in range(mdp.n_actions)])
        v_new = np.max(q_stack, axis=0)
        v_new[term_id] = 0.0
        delta = float(np.max(np.abs(v_new - v_vec)))
        v_vec = v_new
        if delta < tol:
            converged = True
            break

    q_final = np.vstack([mdp.R[a] + gamma * (mdp.P[a] @ v_vec) for a in range(mdp.n_actions)])
    policy_table = np.argmax(q_final, axis=0).astype(np.int64)
    solve_time_sec = time.perf_counter() - t0

    return ValueIterationResult(
        values=v_vec,
        policy_table=policy_table,
        iterations=iterations,
        final_delta=delta,
        converged=converged,
        solve_time_sec=solve_time_sec,
    )


def evaluate_policy(
    policy: Policy,
    env_id: str = "CartPole-v1",
    num_episodes: int = 100,
    seed: int = 10_000,
    target_return: float = 500.0,
) -> PolicyEvalResult:
    """Evaluate any Policy on the real Gymnasium environment with deterministic per-episode seeds."""
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")

    t0 = time.perf_counter()
    env = gym.make(env_id)
    returns: list[float] = []
    try:
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_return = 0.0
            while True:
                action = int(policy.select_action(obs))
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_return += float(reward)
                if terminated or truncated:
                    break
            returns.append(ep_return)
    finally:
        env.close()

    arr = np.asarray(returns, dtype=np.float64)
    eval_time_sec = time.perf_counter() - t0
    return PolicyEvalResult(
        num_episodes=num_episodes,
        mean_return=float(np.mean(arr)),
        std_return=float(np.std(arr)),
        min_return=float(np.min(arr)),
        max_return=float(np.max(arr)),
        pct_reached_target=float(100.0 * np.mean(arr >= target_return)),
        eval_time_sec=eval_time_sec,
        returns=tuple(returns),
    )
