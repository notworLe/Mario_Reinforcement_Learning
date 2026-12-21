"""Run CartPole-v1 with constant action=0 to inspect MDP (s, a, r, s2), save logs, and plot (r, a, theta)."""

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
from src.rl.rollout import run_rollout
from src.rl.types import (
    CARTPOLE_STATE_NAMES,
    CARTPOLE_THETA_THRESHOLD_DEG,
    ConstantActionPolicy,
    RolloutConfig,
    Transition,
)

DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "mdp_action0_rollout"


def _format_state(values: tuple[float, ...]) -> str:
    formatted = ", ".join(f"{v:+.4f}" for v in values)
    return f"[{formatted}]"


def _make_step_printer(print_episode: int, print_all: bool, angle_index: int = 2):
    def _on_step(tr: Transition) -> None:
        if not print_all and tr.episode != print_episode:
            return
        s_str = _format_state(tr.state)
        s2_str = _format_state(tr.next_state)
        s_th = tr.state[angle_index]
        s2_th = tr.next_state[angle_index]
        print(
            f"ep={tr.episode:02d} step={tr.step:02d} | "
            f"s={s_str}  a={tr.action}  r={tr.reward:.1f}  s2={s2_str} | "
            f"theta: {s_th:+.4f} -> {s2_th:+.4f} rad "
            f"({math.degrees(s_th):+.2f} -> {math.degrees(s2_th):+.2f} deg) | "
            f"terminated={tr.terminated} truncated={tr.truncated}"
        )

    return _on_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect MDP transitions (s, a, r, s2) with constant action=0, save logs, and visualize (r, a, theta)."
    )
    parser.add_argument("--env-id", type=str, default="CartPole-v1", help="Gymnasium environment ID.")
    parser.add_argument("--action", type=int, default=0, help="Constant discrete action to apply at every step.")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility.")
    parser.add_argument(
        "--print-episode",
        type=int,
        default=0,
        help="Episode index to print step-by-step (s, a, r, s2) when --print-all is not set.",
    )
    parser.add_argument(
        "--print-all",
        action="store_true",
        help="Print step-by-step (s, a, r, s2) for all episodes.",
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
    policy = ConstantActionPolicy(action=args.action)

    print(
        f"=== MDP Rollout: env={config.env_id} | constant action={policy.action} | "
        f"episodes={config.num_episodes} | seed={config.seed} ==="
    )
    print(f"State vector format: [{', '.join(CARTPOLE_STATE_NAMES)}]")
    if args.print_all:
        print("Printing transitions for ALL episodes:")
    else:
        print(f"Printing step-by-step (s, a, r, s2) for episode {args.print_episode} (use --print-all for all):")

    episodes = run_rollout(
        config=config,
        policy=policy,
        on_step=_make_step_printer(print_episode=args.print_episode, print_all=args.print_all),
    )

    step_counts = [ep.num_steps for ep in episodes]
    total_transitions = sum(step_counts)
    terminated_count = sum(1 for ep in episodes if ep.terminated)
    mean_steps = total_transitions / len(episodes)

    print("\n=== Episode Summary ===")
    print(
        f"Episodes: {len(episodes)} | Total transitions: {total_transitions} | "
        f"Steps min/mean/max: {min(step_counts)} / {mean_steps:.2f} / {max(step_counts)} | "
        f"Terminated: {terminated_count}/{len(episodes)}"
    )

    log_paths = save_rollout_logs(
        episodes=episodes,
        config=config,
        output_dir=args.output_dir,
        state_names=CARTPOLE_STATE_NAMES,
        angle_index=2,
        extra_metadata={"policy": f"ConstantActionPolicy(action={policy.action})"},
    )

    chart_path = plot_rollout_trajectories(
        episodes=episodes,
        output_path=args.output_dir / "mdp_action0_trajectories.png",
        angle_index=2,
        theta_threshold_deg=CARTPOLE_THETA_THRESHOLD_DEG,
        highlight_episode=args.print_episode,
        title=(
            f"{config.env_id} — Constant Action a={policy.action} "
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
