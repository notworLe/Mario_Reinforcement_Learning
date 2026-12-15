"""Trajectory visualization utilities for MDP rollouts (reward, action, pole angle over time)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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


def _format_compact_int(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k" if value < 10_000 else f"{round(value / 1_000)}k"
    return str(value)


def plot_discretization_tradeoff(
    fixed_rows: Sequence[Mapping[str, Any]],
    proportional_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    fixed_label: str = "Fixed samples (500k)",
    proportional_label: str = "Proportional samples (50 × NB⁴)",
    target_return: float = 500.0,
    title: str | None = None,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Plot discretization trade-off: (1) Mean Return vs NB comparing two sampling regimes,
    and (2) Value Iteration time (log Y-axis) + sparse memory (nnz) vs NB.
    """
    if not fixed_rows or not proportional_rows:
        raise ValueError("Both fixed_rows and proportional_rows must be non-empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if show:
        import matplotlib.pyplot as plt

        fig, (ax_ret, ax_time) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    else:
        fig = Figure(figsize=(13.5, 5.4))
        FigureCanvasAgg(fig)
        ax_ret, ax_time = fig.subplots(1, 2)

    nb_fixed = np.array([int(r["nb"]) for r in fixed_rows], dtype=np.int64)
    ret_fixed = np.array([float(r["mean_return"]) for r in fixed_rows], dtype=np.float64)
    t_vi_fixed = np.array([float(r["t_vi_sec"]) for r in fixed_rows], dtype=np.float64)
    nnz_fixed = np.array([int(r["nnz"]) for r in fixed_rows], dtype=np.int64)

    nb_prop = np.array([int(r["nb"]) for r in proportional_rows], dtype=np.int64)
    ret_prop = np.array([float(r["mean_return"]) for r in proportional_rows], dtype=np.float64)
    t_vi_prop = np.array([float(r["t_vi_sec"]) for r in proportional_rows], dtype=np.float64)
    nnz_prop = np.array([int(r["nnz"]) for r in proportional_rows], dtype=np.int64)

    # Panel 1: Mean Return vs NB (Fixed vs Proportional)
    ax_ret.plot(
        nb_fixed,
        ret_fixed,
        "o-",
        color="#1F77B4",
        linewidth=2.2,
        markersize=7,
        label=fixed_label,
        zorder=4,
    )
    ax_ret.plot(
        nb_prop,
        ret_prop,
        "s--",
        color="#FF7F0E",
        linewidth=2.2,
        markersize=7,
        label=proportional_label,
        zorder=4,
    )
    ax_ret.axhline(
        target_return,
        color="#2CA02C",
        linestyle=":",
        linewidth=1.5,
        label=f"CartPole-v1 max ({int(target_return)})",
    )

    for x_val, y_f, y_p in zip(nb_fixed, ret_fixed, ret_prop):
        f_on_top = y_f > y_p
        ax_ret.annotate(
            f"{y_f:.0f}",
            (x_val, y_f),
            textcoords="offset points",
            xytext=(0, 9 if f_on_top else -15),
            ha="center",
            fontsize=8,
            color="#1F77B4",
        )
        ax_ret.annotate(
            f"{y_p:.0f}",
            (x_val, y_p),
            textcoords="offset points",
            xytext=(0, -15 if f_on_top else 9),
            ha="center",
            fontsize=8,
            color="#D95F02",
        )

    tick_labels = [f"{int(nb)}\n({_format_compact_int(int(nb) ** 4)})" for nb in nb_fixed]
    ax_ret.set_xticks(nb_fixed)
    ax_ret.set_xticklabels(tick_labels)
    ax_ret.set_xlabel("Bins per dimension $NB$ (total non-terminal states $NB^4$)")
    ax_ret.set_ylabel("Mean Return (100 real CartPole-v1 episodes)")
    ax_ret.set_ylim(0.0, target_return * 1.12)
    ax_ret.grid(True, linestyle=":", alpha=0.6)
    ax_ret.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax_ret.set_title("Accuracy: Mean Return vs $NB$ (Data Bottleneck)", fontsize=11)

    # Panel 2: VI Time (log Y-axis) & Sparse Memory (nnz, secondary log Y-axis) vs NB
    ax_time.plot(
        nb_fixed,
        t_vi_fixed,
        "o-",
        color="#1F77B4",
        linewidth=2.2,
        markersize=7,
        label=f"VI Time — {fixed_label}",
        zorder=4,
    )
    ax_time.plot(
        nb_prop,
        t_vi_prop,
        "s--",
        color="#FF7F0E",
        linewidth=2.2,
        markersize=7,
        label=f"VI Time — {proportional_label}",
        zorder=4,
    )
    ax_time.set_yscale("log")
    ax_time.set_xticks(nb_fixed)
    ax_time.set_xticklabels(tick_labels)
    ax_time.set_xlabel("Bins per dimension $NB$ (total non-terminal states $NB^4$)")
    ax_time.set_ylabel("Value Iteration Time (seconds, log scale)")
    ax_time.grid(True, which="both", linestyle=":", alpha=0.55)

    ax_nnz = ax_time.twinx()
    ax_nnz.plot(
        nb_fixed,
        nnz_fixed,
        "^:",
        color="#555555",
        linewidth=1.4,
        markersize=5.5,
        alpha=0.75,
        label="Sparse nnz (Fixed)",
        zorder=2,
    )
    ax_nnz.plot(
        nb_prop,
        nnz_prop,
        "v:",
        color="#8C564B",
        linewidth=1.4,
        markersize=5.5,
        alpha=0.75,
        label="Sparse nnz (Proportional)",
        zorder=2,
    )
    ax_nnz.set_yscale("log")
    ax_nnz.set_ylabel("Sparse Memory $\\sum P[a].\\mathrm{nnz}$ (log scale)", color="#555555")

    h1, l1 = ax_time.get_legend_handles_labels()
    h2, l2 = ax_nnz.get_legend_handles_labels()
    ax_time.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, framealpha=0.95)
    ax_time.set_title("Compute & Memory Cost: VI Time & nnz vs $NB$ (log scale)", fontsize=11)

    overall_title = title or "CartPole-v1 Discretization Trade-off: Fixed (500k) vs Proportional (50 × NB⁴)"
    fig.suptitle(overall_title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=dpi)

    if show:
        import matplotlib.pyplot as plt

        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    return output_path


def plot_coverage_vs_lambda(
    grid_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    title: str | None = None,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Plot empirical (s,a) Coverage vs lambda = N / (2 * NB^4) (log X-axis) against theory 1 - exp(-lambda)."""
    if not grid_rows:
        raise ValueError("grid_rows must be non-empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if show:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10.0, 5.8))
    else:
        fig = Figure(figsize=(10.0, 5.8))
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)

    by_nb: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    all_lams: list[float] = []
    for row in grid_rows:
        nb = int(row["nb"])
        lam = float(row["lam"])
        by_nb[nb].append(row)
        all_lams.append(lam)

    lam_min = max(min(all_lams) * 0.75, 1e-4)
    lam_max = max(all_lams) * 1.35
    lam_curve = np.logspace(np.log10(lam_min), np.log10(lam_max), 400)
    theory_cov = 100.0 * (1.0 - np.exp(-lam_curve))

    ax.plot(
        lam_curve,
        theory_cov,
        color="#111111",
        linestyle="--",
        linewidth=2.0,
        label=r"Theory: $1 - e^{-\lambda}$",
        zorder=5,
    )

    palette = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for idx, nb in enumerate(sorted(by_nb)):
        rows = sorted(by_nb[nb], key=lambda r: float(r["lam"]))
        xs = np.array([float(r["lam"]) for r in rows], dtype=np.float64)
        ys = np.array([float(r["coverage_pct"]) for r in rows], dtype=np.float64)
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            linestyle="none",
            markersize=7.0,
            markeredgecolor="white",
            markeredgewidth=0.5,
            alpha=0.92,
            label=f"NB={nb} ($S={nb**4:,}$)",
            zorder=6,
        )

    ax.axvline(5.0, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(5.4, 28.0, r"$\lambda=5$" + "\n(99.3% cov)", fontsize=8.5, color="#444444")

    ax.axvline(25.0, color="#2CA02C", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.text(27.0, 28.0, r"$\lambda=25$" + "\n(NB=10 @ 500k)", fontsize=8.5, color="#1B6E1B")

    ax.set_xscale("log")
    ax.set_xlim(lam_min, lam_max)
    ax.set_ylim(-2.0, 105.0)
    ax.set_xlabel(r"Average samples per $(s, a)$ pair: $\lambda = N / (2 \times NB^4)$ (log scale)")
    ax.set_ylabel("Empirical $(s, a)$ Coverage (%)")
    ax.grid(True, which="both", linestyle=":", alpha=0.55)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.set_title(
        title or r"Q1: Coverage vs $\lambda$ across $NB \in \{4..18\}$ & $N \in \{10\text{k}..500\text{k}\}$ (Collapse onto $1 - e^{-\lambda}$)",
        fontsize=11.0,
        fontweight="bold",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)

    if show:
        import matplotlib.pyplot as plt

        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    return output_path


def plot_model_vs_real_distribution(
    real_lengths: np.ndarray,
    model_results_by_nb: Mapping[int, Mapping[str, Any]],
    output_path: Path,
    title: str | None = None,
    show: bool = False,
    dpi: int = 150,
) -> Path:
    """Plot 2x3 overlaid histograms (% of episodes) comparing Random Policy lengths: Model P_hat vs Real Env."""
    if not model_results_by_nb:
        raise ValueError("model_results_by_nb must be non-empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_nbs = sorted(model_results_by_nb)
    n_panels = len(sorted_nbs)
    n_cols = 3 if n_panels >= 3 else n_panels
    n_rows = (n_panels + n_cols - 1) // n_cols

    if show:
        import matplotlib.pyplot as plt

        fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.8 * n_rows), sharex=True, sharey=True)
    else:
        fig = Figure(figsize=(4.6 * n_cols, 3.8 * n_rows))
        FigureCanvasAgg(fig)
        axes_grid = fig.subplots(n_rows, n_cols, sharex=True, sharey=True)

    axes_flat = np.atleast_1d(axes_grid).ravel()

    real_arr = np.asarray(real_lengths, dtype=np.float64)
    real_mean = float(np.mean(real_arr))
    real_std = float(np.std(real_arr))

    # Determine a clean shared X-axis upper bound (covers 99% of lengths without extreme-tail squashing)
    p99_values = [float(np.percentile(real_arr, 99.5))]
    for nb in sorted_nbs:
        m_arr = np.asarray(model_results_by_nb[nb]["lengths"], dtype=np.float64)
        p99_values.append(float(np.percentile(m_arr, 99.0)))
    x_upper = min(max(80.0, max(p99_values) * 1.05), 140.0)
    bins = np.linspace(0.0, x_upper, 29)

    for idx, nb in enumerate(sorted_nbs):
        ax = axes_flat[idx]
        entry = model_results_by_nb[nb]
        m_arr = np.asarray(entry["lengths"], dtype=np.float64)
        m_mean = float(entry["model_mean"])
        m_std = float(entry["model_std"])
        lam = float(entry["lam"])
        unseen_pct = float(entry.get("unseen_stop_pct", 0.0))

        m_weights = np.full(m_arr.size, 100.0 / float(m_arr.size), dtype=np.float64)
        r_weights = np.full(real_arr.size, 100.0 / float(real_arr.size), dtype=np.float64)

        ax.hist(
            np.clip(m_arr, 0.0, x_upper),
            bins=bins,
            weights=m_weights,
            color="#4C78A8",
            alpha=0.55,
            edgecolor="#2B4C7E",
            linewidth=0.6,
            label=f"Model $\\hat{{P}}$ ({m_arr.size:,} ep)",
        )
        ax.hist(
            np.clip(real_arr, 0.0, x_upper),
            bins=bins,
            weights=r_weights,
            histtype="step",
            color="#E45756",
            linewidth=2.0,
            label=f"Real Env ({real_arr.size:,} ep)",
        )

        ax.axvline(m_mean, color="#1F4E79", linestyle="--", linewidth=1.6)
        ax.axvline(real_mean, color="#C0392B", linestyle="-", linewidth=1.6)

        stats_lines = [
            f"Real : {real_mean:.1f} ± {real_std:.1f}",
            f"Model: {m_mean:.1f} ± {m_std:.1f}",
            f"unseen stop: {unseen_pct:.1f}%",
        ]

        ax.text(
            0.97,
            0.95,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CCCCCC"},
        )
        ax.set_title(f"NB = {nb} ($\\lambda = {lam:.2f}$)", fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="center right", fontsize=8.0, framealpha=0.92)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    for r in range(n_rows):
        axes_flat[r * n_cols].set_ylabel("Episodes (%)")
    for c in range(n_cols):
        bottom_idx = (n_rows - 1) * n_cols + c
        if bottom_idx < n_panels:
            axes_flat[bottom_idx].set_xlabel("Episode Length (steps, clipped at plot max)")

    first_model_n = int(np.asarray(model_results_by_nb[sorted_nbs[0]]["lengths"]).size)
    fig.suptitle(
        title
        or (
            f"Q2: Random Policy Episode Length Distribution — "
            f"Model $\\hat{{P}}$ ({first_model_n:,} ep) vs Real CartPole-v1 ({real_arr.size:,} ep)"
        ),
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=dpi)

    if show:
        import matplotlib.pyplot as plt

        if matplotlib.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

    return output_path
