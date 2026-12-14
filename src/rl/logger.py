"""Structured CSV and JSON logging for MDP rollout transitions and episode summaries."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.rl.types import CARTPOLE_STATE_NAMES, EpisodeRecord, RolloutConfig, Transition


@dataclass(frozen=True)
class RolloutLogPaths:
    """File paths produced by saving rollout logs."""

    transitions_csv: Path
    summary_json: Path


def _resolve_state_names(state_dim: int, state_names: tuple[str, ...] | None) -> tuple[str, ...]:
    if state_names is None:
        return tuple(f"d{i}" for i in range(state_dim))
    if len(state_names) != state_dim:
        raise ValueError(
            f"Length of state_names ({len(state_names)}) does not match state dimension ({state_dim})."
        )
    return state_names


def save_rollout_logs(
    episodes: list[EpisodeRecord],
    config: RolloutConfig,
    output_dir: Path,
    state_names: tuple[str, ...] | None = CARTPOLE_STATE_NAMES,
    angle_index: int | None = 2,
    extra_metadata: dict[str, Any] | None = None,
) -> RolloutLogPaths:
    """Save step-level transitions to CSV and episode-level statistics to JSON."""
    if not episodes:
        raise ValueError("Cannot save rollout logs for an empty episode list.")

    state_dim = len(episodes[0].initial_state)
    resolved_names = _resolve_state_names(state_dim, state_names)
    if angle_index is not None and not (0 <= angle_index < state_dim):
        raise ValueError(f"angle_index {angle_index} out of bounds for state_dim {state_dim}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transitions_csv = output_dir / "transitions.csv"
    summary_json = output_dir / "episode_summary.json"

    s_cols = [f"s_{name}" for name in resolved_names]
    s2_cols = [f"s2_{name}" for name in resolved_names]
    angle_col_prefix = resolved_names[angle_index] if angle_index is not None else None

    header = ["episode", "step", *s_cols]
    if angle_col_prefix is not None:
        header.append(f"s_{angle_col_prefix}_deg")
    header.extend(["action", "reward", *s2_cols])
    if angle_col_prefix is not None:
        header.append(f"s2_{angle_col_prefix}_deg")
    header.extend(["terminated", "truncated"])

    total_transitions = 0
    with transitions_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)
        for ep in episodes:
            for tr in ep.transitions:
                row: list[Any] = [tr.episode, tr.step, *tr.state]
                if angle_index is not None:
                    row.append(math.degrees(tr.state[angle_index]))
                row.extend([tr.action, tr.reward, *tr.next_state])
                if angle_index is not None:
                    row.append(math.degrees(tr.next_state[angle_index]))
                row.extend([tr.terminated, tr.truncated])
                writer.writerow(row)
                total_transitions += 1

    steps_arr = np.array([ep.num_steps for ep in episodes], dtype=np.float64)
    rewards_arr = np.array([ep.total_reward for ep in episodes], dtype=np.float64)

    episode_summaries: list[dict[str, Any]] = []
    for ep in episodes:
        final_state = ep.transitions[-1].next_state if ep.transitions else ep.initial_state
        entry: dict[str, Any] = {
            "episode": ep.episode,
            "seed": ep.seed,
            "num_steps": ep.num_steps,
            "total_reward": ep.total_reward,
            "terminated": ep.terminated,
            "truncated": ep.truncated,
            "initial_state": list(ep.initial_state),
            "final_state": list(final_state),
        }
        if angle_index is not None:
            init_angle = ep.initial_state[angle_index]
            final_angle = final_state[angle_index]
            entry["initial_angle_rad"] = init_angle
            entry["initial_angle_deg"] = math.degrees(init_angle)
            entry["final_angle_rad"] = final_angle
            entry["final_angle_deg"] = math.degrees(final_angle)
        episode_summaries.append(entry)

    payload: dict[str, Any] = {
        "config": asdict(config),
        "state_names": list(resolved_names),
        "aggregate": {
            "num_episodes": len(episodes),
            "total_transitions": total_transitions,
            "mean_steps": float(np.mean(steps_arr)),
            "std_steps": float(np.std(steps_arr)),
            "min_steps": int(np.min(steps_arr)),
            "max_steps": int(np.max(steps_arr)),
            "mean_reward": float(np.mean(rewards_arr)),
            "std_reward": float(np.std(rewards_arr)),
            "terminated_episodes": sum(1 for ep in episodes if ep.terminated),
            "truncated_episodes": sum(1 for ep in episodes if ep.truncated),
        },
        "episodes": episode_summaries,
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata

    with summary_json.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2)

    return RolloutLogPaths(transitions_csv=transitions_csv, summary_json=summary_json)


def load_transitions_csv(
    csv_path: Path,
    state_names: tuple[str, ...] = CARTPOLE_STATE_NAMES,
) -> list[Transition]:
    """Reload saved transitions from a CSV log file."""
    csv_path = Path(csv_path)
    s_cols = [f"s_{name}" for name in state_names]
    s2_cols = [f"s2_{name}" for name in state_names]

    transitions: list[Transition] = []
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            state = tuple(float(row[col]) for col in s_cols)
            next_state = tuple(float(row[col]) for col in s2_cols)
            transitions.append(
                Transition(
                    episode=int(row["episode"]),
                    step=int(row["step"]),
                    state=state,
                    action=int(row["action"]),
                    reward=float(row["reward"]),
                    next_state=next_state,
                    terminated=row["terminated"].strip().lower() == "true",
                    truncated=row["truncated"].strip().lower() == "true",
                )
            )
    return transitions
