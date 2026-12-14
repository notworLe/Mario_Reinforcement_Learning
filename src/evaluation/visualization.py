"""Trajectory visualization utilities for MDP rollouts (reward, action, pole angle over time)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from src.rl.logger import load_transitions_csv
from src.rl.types import (
    CARTPOLE_STATE_NAMES,
    CARTPOLE_THETA_THRESHOLD_DEG,
    EpisodeRecord,
    Transition,
)

DEFAULT_ACTION_LABELS: dict[int, str] = {
    0: "0 (Left)",
    1: "1 (Right)",
}


def _group_transitions_into_episodes(transitions: list[Transition]) -> list[EpisodeRecord]:
    """Reconstruct EpisodeRecord objects from a flat list of transitions (e.g. loaded from CSV)."""
    grouped: dict[int, list[Transition]] = defaultdict(list)
    for tr in transitions:
        grouped[tr.episode].append(tr)

    episodes: list[EpisodeRecord] = []
    for ep_idx in sorted(grouped):
        ep_transitions = sorted(grouped[ep_idx], key=lambda t: t.step)
        last = ep_transitions[-1]
        episodes.append(
            EpisodeRecord(
                episode=ep_idx,
                seed=-1,
                initial_state=ep_transitions[0].state,
                transitions=tuple(ep_transitions),
                total_reward=float(sum(t.reward for t in ep_transitions)),
                num_steps=len(ep_transitions),
                terminated=last.terminated,
                truncated=last.truncated,
            )
        )
    return episodes


def plot_rollout_trajectories(
    episodes: list[EpisodeRecord],
    output_path: Path,
    angle_index: int = 2,
    theta_threshold_deg: float | None = CARTPOLE_THETA_THRESHOLD_DEG,
    highlight_episode: int = 0,
    action_labels: dict[int, str] | None = None,
    title: str | None = None,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Plot reward (r), action (a), and pole angle (theta) over step/time across episodes.

    Uses an off-screen Agg canvas when `show=False` so headless runs never require a GUI backend.
    """
    if not episodes:
        raise ValueError("Cannot plot trajectories for an empty episode list.")

    state_dim = len(episodes[0].initial_state)
    if not (0 <= angle_index < state_dim):
        raise ValueError(f"angle_index {angle_index} out of bounds for state_dim {state_dim}.")

    if highlight_episode < 0 or highlight_episode >= len(episodes):
        highlight_episode = 0

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if show:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
    else:
        fig = Figure(figsize=(11, 9.5))
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 1, sharex=True)

    ax_reward, ax_action, ax_angle = axes
    ax_cum_reward = ax_reward.twinx()

    steps_counts = [ep.num_steps for ep in episodes]
    mean_steps = float(np.mean(steps_counts))
    std_steps = float(np.std(steps_counts))
    min_steps = int(np.min(steps_counts))
    max_steps = int(np.max(steps_counts))
    terminated_count = sum(1 for ep in episodes if ep.terminated)
    truncated_count = sum(1 for ep in episodes if ep.truncated)

    all_actions: set[int] = set()
    all_rewards: list[float] = []
    all_cum_rewards: list[float] = []
    other_label_added = False
    terminal_label_added = False
    truncated_label_added = False

    # Draw non-highlighted episodes first so the highlighted episode stays visually prominent.
    ordered_indices = [i for i in range(len(episodes)) if i != highlight_episode] + [highlight_episode]

    for idx in ordered_indices:
        ep = episodes[idx]
        if not ep.transitions:
            continue

        is_highlight = idx == highlight_episode
        t_steps = np.array([tr.step for tr in ep.transitions], dtype=np.int64)
        rewards = np.array([tr.reward for tr in ep.transitions], dtype=np.float64)
        cum_rewards = np.cumsum(rewards)
        actions = np.array([tr.action for tr in ep.transitions], dtype=np.int64)
        all_actions.update(int(a) for a in actions)
        all_rewards.extend(rewards.tolist())
        all_cum_rewards.extend(cum_rewards.tolist())

        # Include initial state at t=0 and every post-step state s2 at t=1..T so threshold crossing is visible.
        t_angle = np.arange(0, len(ep.transitions) + 1, dtype=np.int64)
        angles_rad = np.array(
            [ep.initial_state[angle_index], *[tr.next_state[angle_index] for tr in ep.transitions]],
            dtype=np.float64,
        )
        angles_deg = np.degrees(angles_rad)

        show_point_markers = is_highlight and ep.num_steps <= 30

        if is_highlight:
            ep_label = f"Episode {ep.episode} (highlighted, {ep.num_steps} steps)"
            r_color, a_color, th_color = "#1F77B4", "#2CA02C", "#1F77B4"
            cum_color = "#FF7F0E"
            lw = 2.2 if ep.num_steps <= 30 else 1.5
            alpha, zorder = 0.95, 4
            marker_size = 4.5 if show_point_markers else 0.0
        else:
            ep_label = None if other_label_added else f"Other episodes (n={len(episodes) - 1})"
            other_label_added = True
            r_color, a_color, th_color = "#9ECAE1", "#A1D99B", "#9ECAE1"
            cum_color = "#FDD0A2"
            lw = 1.0 if ep.num_steps <= 30 else 0.75
            alpha, zorder = 0.45 if ep.num_steps <= 30 else 0.30, 2
            marker_size = 0.0

        # Panel 1: Step reward r_t (left) & cumulative reward (right)
        ax_reward.plot(
            t_steps,
            rewards,
            color=r_color,
            linewidth=lw,
            alpha=alpha,
            marker="o" if show_point_markers else None,
            markersize=marker_size,
            label=ep_label,
            zorder=zorder,
        )
        ax_cum_reward.plot(
            t_steps,
            cum_rewards,
            color=cum_color,
            linestyle="--",
            linewidth=1.8 if is_highlight else 0.9,
            alpha=0.9 if is_highlight else 0.35,
            label=f"Cumulative Return (Ep {ep.episode})" if is_highlight else None,
            zorder=zorder - 1,
        )

        # Panel 2: Discrete action a_t over time
        ax_action.step(
            t_steps,
            actions,
            where="post",
            color=a_color,
            linewidth=lw,
            alpha=alpha,
            label=ep_label,
            zorder=zorder,
        )
        if show_point_markers:
            ax_action.scatter(t_steps, actions, color=a_color, s=24, zorder=zorder + 1)

        # Panel 3: Pole angle theta_t over time (degrees on left axis, radians on right axis)
        ax_angle.plot(
            t_angle,
            angles_deg,
            color=th_color,
            linewidth=lw,
            alpha=alpha,
            marker="o" if show_point_markers else None,
            markersize=marker_size,
            label=ep_label,
            zorder=zorder,
        )

        # Mark exact termination or truncation point across all three panels
        if ep.terminated:
            term_label = None if terminal_label_added else "terminated=True"
            terminal_label_added = True
            term_alpha = 0.95 if is_highlight else 0.55
            term_size = 75 if is_highlight else 35
            ax_reward.scatter(
                [t_steps[-1]],
                [rewards[-1]],
                color="#D62728",
                marker="X",
                s=term_size,
                alpha=term_alpha,
                label=term_label,
                zorder=5,
            )
            ax_action.scatter(
                [t_steps[-1]],
                [actions[-1]],
                color="#D62728",
                marker="X",
                s=term_size,
                alpha=term_alpha,
                label=term_label,
                zorder=5,
            )
            ax_angle.scatter(
                [t_angle[-1]],
                [angles_deg[-1]],
                color="#D62728",
                marker="X",
                s=term_size,
                alpha=term_alpha,
                label=term_label,
                zorder=5,
            )
        elif ep.truncated:
            trunc_label = None if truncated_label_added else "truncated=True"
            truncated_label_added = True
            trunc_alpha = 0.95 if is_highlight else 0.55
            trunc_size = 65 if is_highlight else 30
            ax_reward.scatter(
                [t_steps[-1]],
                [rewards[-1]],
                color="#9467BD",
                marker="D",
                s=trunc_size,
                alpha=trunc_alpha,
                label=trunc_label,
                zorder=5,
            )
            ax_action.scatter(
                [t_steps[-1]],
                [actions[-1]],
                color="#9467BD",
                marker="D",
                s=trunc_size,
                alpha=trunc_alpha,
                label=trunc_label,
                zorder=5,
            )
            ax_angle.scatter(
                [t_angle[-1]],
                [angles_deg[-1]],
                color="#9467BD",
                marker="D",
                s=trunc_size,
                alpha=trunc_alpha,
                label=trunc_label,
                zorder=5,
            )

    # Panel 1 formatting
    ax_reward.set_ylabel("Step Reward $r_t$", color="#1F77B4")
    if all_rewards:
        r_min, r_max = min(all_rewards), max(all_rewards)
        if r_min == r_max:
            ax_reward.set_ylim(min(0.0, r_min - 0.35), max(1.35, r_max + 0.35))
        else:
            pad = 0.15 * (r_max - r_min)
            ax_reward.set_ylim(r_min - pad, r_max + pad)
    ax_reward.grid(True, linestyle=":", alpha=0.6)
    ax_cum_reward.set_ylabel("Cumulative Return $\\sum r_t$", color="#D95F02")
    if all_cum_rewards:
        c_min, c_max = min(all_cum_rewards), max(all_cum_rewards)
        c_pad = max(1.0, 0.15 * (c_max - c_min))
        ax_cum_reward.set_ylim(min(0.0, c_min - c_pad), c_max + c_pad)
    h1, l1 = ax_reward.get_legend_handles_labels()
    h2, l2 = ax_cum_reward.get_legend_handles_labels()
    ax_reward.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.5, framealpha=0.95)
    ax_reward.set_title("Reward $r_t$ & Cumulative Return over Time", fontsize=10.5)

    # Panel 2 formatting
    sorted_actions = sorted(all_actions) if all_actions else [0, 1]
    ticks = sorted(set(sorted_actions) | {0, 1}) if max(sorted_actions) <= 1 else sorted_actions
    resolved_labels = action_labels if action_labels is not None else DEFAULT_ACTION_LABELS
    ax_action.set_yticks(ticks)
    ax_action.set_yticklabels([resolved_labels.get(a, str(a)) for a in ticks])
    ax_action.set_ylim(min(ticks) - 0.35, max(ticks) + 0.35)
    ax_action.set_ylabel("Action $a_t$")
    ax_action.grid(True, linestyle=":", alpha=0.6)
    ax_action.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax_action.set_title("Action $a_t$ over Time", fontsize=10.5)

    # Panel 3 formatting
    ax_angle.axhline(0.0, color="#666666", linestyle="-", linewidth=0.9, alpha=0.6)
    if theta_threshold_deg is not None:
        ax_angle.axhline(
            theta_threshold_deg,
            color="#D62728",
            linestyle="--",
            linewidth=1.3,
            label=f"Termination threshold (±{theta_threshold_deg:.1f}° / ±{np.radians(theta_threshold_deg):.4f} rad)",
        )
        ax_angle.axhline(-theta_threshold_deg, color="#D62728", linestyle="--", linewidth=1.3)

    ax_angle.set_ylabel("Pole Angle $\\theta_t$ (deg)")
    ax_angle.set_xlabel("Time Step $t$")
    ax_angle.grid(True, linestyle=":", alpha=0.6)
    sec_rad = ax_angle.secondary_yaxis("right", functions=(np.deg2rad, np.rad2deg))
    sec_rad.set_ylabel("Pole Angle $\\theta_t$ (rad)")
    ax_angle.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax_angle.set_title(
        "Pole Angle $\\theta_t$ over Time ($s_0 \\rightarrow s_T$, crosses threshold at terminal step)",
        fontsize=10.5,
    )

    max_x = max(steps_counts)
    if max_x <= 25:
        ax_angle.set_xticks(np.arange(0, max_x + 1, 1))
    else:
        ax_angle.xaxis.set_major_locator(MaxNLocator(integer=True))
    pad_left = max(0.3, max_x * 0.015)
    pad_right = max(0.6, max_x * 0.025)
    ax_angle.set_xlim(-pad_left, max_x + pad_right)

    status_summary = f"terminated={terminated_count}/{len(episodes)}"
    if truncated_count > 0:
        status_summary += f", truncated={truncated_count}/{len(episodes)}"

    overall_title = title or (
        f"MDP Rollout Trajectories ({len(episodes)} episodes | "
        f"steps: {min_steps}–{max_steps}, mean={mean_steps:.2f}±{std_steps:.2f} | "
        f"{status_summary})"
    )
    fig.suptitle(overall_title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    fig.savefig(output_path, dpi=dpi)

    if show:
        import matplotlib.pyplot as plt

        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    return output_path


def plot_trajectories_from_csv(
    csv_path: Path,
    output_path: Path,
    state_names: tuple[str, ...] = CARTPOLE_STATE_NAMES,
    angle_index: int = 2,
    theta_threshold_deg: float | None = CARTPOLE_THETA_THRESHOLD_DEG,
    highlight_episode: int = 0,
    title: str | None = None,
    show: bool = False,
) -> Path:
    """Reload transitions from a saved CSV log and render the (r, a, theta) trajectory chart."""
    transitions = load_transitions_csv(csv_path=csv_path, state_names=state_names)
    episodes = _group_transitions_into_episodes(transitions)
    return plot_rollout_trajectories(
        episodes=episodes,
        output_path=output_path,
        angle_index=angle_index,
        theta_threshold_deg=theta_threshold_deg,
        highlight_episode=highlight_episode,
        title=title,
        show=show,
    )
