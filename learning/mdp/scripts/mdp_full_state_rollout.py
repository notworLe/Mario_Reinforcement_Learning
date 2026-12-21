"""Run CartPole-v1 with LinearStatePolicy: a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

# Ensure this workspace's `src/` resolves before any other editable `src` namespace in the venv.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.visualization import plot_rollout_trajectories
from src.rl.logger import save_rollout_logs
from src.rl.policies import CARTPOLE_FULL_STATE_WEIGHTS, LinearStatePolicy
from src.rl.rollout import run_rollout
from src.rl.types import (
    CARTPOLE_STATE_NAMES,
    CARTPOLE_THETA_THRESHOLD_DEG,
    RolloutConfig,
    Transition,
)

DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "mdp_full_state_rollout"


def _format_state(values: tuple[float, ...]) -> str:
    formatted = ", ".join(f"{v:+.4f}" for v in values)
    return f"[{formatted}]"


def _make_step_printer(
    weights: tuple[float, ...],
    print_episode: int,
    print_all: bool,
    max_print_steps: int,
    theta_index: int = 2,
):
    printed_per_episode: dict[int, int] = {}
    ellipsis_shown: set[int] = set()

    def _on_step(tr: Transition) -> None:
        if not print_all and tr.episode != print_episode:
            return

        count = printed_per_episode.get(tr.episode, 0)
        is_end = tr.terminated or tr.truncated
        within_limit = max_print_steps <= 0 or count < max_print_steps

        if not within_limit and not is_end:
            if tr.episode not in ellipsis_shown:
                print(
                    f"ep={tr.episode:02d} ... (truncated console output after {max_print_steps} steps; "
                    "pass --max-print-steps 0 to print all steps; full log saved to CSV)"
                )
                ellipsis_shown.add(tr.episode)
            return

        s_str = _format_state(tr.state)
        s2_str = _format_state(tr.next_state)
        score = sum(w * v for w, v in zip(weights, tr.state))
        s_th = tr.state[theta_index]
        s2_th = tr.next_state[theta_index]
        print(
            f"ep={tr.episode:02d} step={tr.step:03d} | "
            f"s={s_str}  (score={score:+.4f}) -> a={tr.action}  r={tr.reward:.1f}  s2={s2_str} | "
            f"theta: {math.degrees(s_th):+.2f} -> {math.degrees(s2_th):+.2f} deg | "
            f"terminated={tr.terminated} truncated={tr.truncated}"
        )
        printed_per_episode[tr.episode] = count + 1

    return _on_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run CartPole-v1 with LinearStatePolicy (a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0), "
            "print sample (s, a, r, s2) transitions, save logs, and plot (r, a, theta)."
        )
    )
    parser.add_argument("--env-id", type=str, default="CartPole-v1", help="Gymnasium environment ID.")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility.")
    parser.add_argument(
        "--print-episode",
        type=int,
        default=0,
        help="Episode index to print step-by-step (s, a, r, s2) when --print-all is not set.",
    )
    parser.add_argument(
        "--max-print-steps",
        type=int,
        default=20,
        help="Max leading steps printed per episode (always prints final step; 0 prints all steps).",
    )
    parser.add_argument(
        "--print-all",
        action="store_true",
        help="Print transitions for all episodes (subject to --max-print-steps).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save CSV/JSON rollout logs and PNG visualization.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib chart window interactively after saving PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RolloutConfig(
        env_id=args.env_id,
        num_episodes=args.episodes,
        seed=args.seed,
        render_mode=None,
    )
    policy = LinearStatePolicy(weights=CARTPOLE_FULL_STATE_WEIGHTS)

    print(
        f"=== MDP Rollout: env={config.env_id} | "
        f"policy=LinearStatePolicy(0.05*x + 0.1*x_dot + theta + theta_dot > 0) | "
        f"episodes={config.num_episodes} | seed={config.seed} ==="
    )
    print(f"State vector format: [{', '.join(CARTPOLE_STATE_NAMES)}]")
    if args.print_all:
        print(f"Printing transitions for ALL episodes (max_print_steps={args.max_print_steps}):")
    else:
        print(
            f"Printing transitions for episode {args.print_episode} "
            f"(max_print_steps={args.max_print_steps}; use --max-print-steps 0 for all):"
        )

    episodes = run_rollout(
        config=config,
        policy=policy,
        on_step=_make_step_printer(
            weights=policy.weights,
            print_episode=args.print_episode,
            print_all=args.print_all,
            max_print_steps=args.max_print_steps,
        ),
    )

    step_counts = [ep.num_steps for ep in episodes]
    total_transitions = sum(step_counts)
    terminated_count = sum(1 for ep in episodes if ep.terminated)
    truncated_count = sum(1 for ep in episodes if ep.truncated)
    mean_steps = total_transitions / len(episodes)

    max_abs_x = max(
        max(abs(tr.state[0]), abs(tr.next_state[0]))
        for ep in episodes
        for tr in ep.transitions
    )
    max_abs_theta_deg = math.degrees(
        max(
            max(abs(tr.state[2]), abs(tr.next_state[2]))
            for ep in episodes
            for tr in ep.transitions
        )
    )

    print("\n=== Episode Summary ===")
    print(
        f"Episodes: {len(episodes)} | Total transitions: {total_transitions} | "
        f"Steps min/mean/max: {min(step_counts)} / {mean_steps:.2f} / {max(step_counts)} | "
        f"Terminated: {terminated_count}/{len(episodes)} | Truncated: {truncated_count}/{len(episodes)}"
    )
    print(f"Peak excursions across all episodes: max|x|={max_abs_x:.4f} (limit 2.4) | max|theta|={max_abs_theta_deg:.2f} deg (limit 12.0)")

    log_paths = save_rollout_logs(
        episodes=episodes,
        config=config,
        output_dir=args.output_dir,
        state_names=CARTPOLE_STATE_NAMES,
        angle_index=2,
        extra_metadata={
            "policy": "LinearStatePolicy(a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0)",
            "weights": list(policy.weights),
            "max_abs_x": max_abs_x,
            "max_abs_theta_deg": max_abs_theta_deg,
        },
    )

    chart_path = plot_rollout_trajectories(
        episodes=episodes,
        output_path=args.output_dir / "mdp_full_state_trajectories.png",
        angle_index=2,
        theta_threshold_deg=CARTPOLE_THETA_THRESHOLD_DEG,
        highlight_episode=args.print_episode,
        title=(
            f"{config.env_id} — Policy: a = 1 if (0.05x + 0.1x_dot + theta + theta_dot) > 0 else 0 "
            f"({len(episodes)} episodes, seed={config.seed})"
        ),
        show=args.show,
    )

    print("\n=== Saved Artifacts ===")
    print(f"Transitions CSV : {log_paths.transitions_csv}")
    print(f"Summary JSON    : {log_paths.summary_json}")
    print(f"Trajectory Plot : {chart_path}")


if __name__ == "__main__":
    main()
