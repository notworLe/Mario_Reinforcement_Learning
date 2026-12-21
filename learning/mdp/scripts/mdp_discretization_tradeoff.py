"""Benchmark CartPole-v1 discretization trade-off: Fixed (500k) vs Proportional (50 * NB^4) samples."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

# Ensure this workspace's `src/` resolves before any other editable `src` namespace in the venv.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.visualization import plot_discretization_tradeoff
from src.rl.discretizer import CARTPOLE_DEFAULT_BOUNDS, StateDiscretizer
from src.rl.tabular_mdp import (
    TabularPolicy,
    evaluate_policy,
    sample_and_build_cartpole_mdp,
    value_iteration,
)

DEFAULT_BINS_GRID: tuple[int, ...] = (4, 6, 8, 10, 14, 18)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "mdp_discretization_tradeoff"


def run_pipeline(
    regime: str,
    nb: int,
    n_samples: int,
    gamma: float,
    tol: float,
    max_iter: int,
    eval_episodes: int,
    sample_seed: int,
    eval_seed: int,
) -> dict[str, Any]:
    """Run Steps 1-4 for one (NB, n_samples) setting: Discretize -> Sample/Build -> VI -> Evaluate."""
    discretizer = StateDiscretizer(bins=nb, bounds=CARTPOLE_DEFAULT_BOUNDS)
    mdp = sample_and_build_cartpole_mdp(
        discretizer=discretizer,
        n_samples=n_samples,
        seed=sample_seed,
    )
    vi_res = value_iteration(mdp=mdp, gamma=gamma, tol=tol, max_iter=max_iter)
    policy = TabularPolicy(discretizer=discretizer, policy_table=vi_res.policy_table)
    eval_res = evaluate_policy(
        policy=policy,
        env_id="CartPole-v1",
        num_episodes=eval_episodes,
        seed=eval_seed,
        target_return=500.0,
    )

    return {
        "regime": regime,
        "nb": int(nb),
        "n_states": int(discretizer.n_states),
        "n_samples": int(n_samples),
        "samples_per_sa": float(n_samples / (2.0 * discretizer.n_states)),
        "nnz": int(mdp.nnz),
        "t_sample_sec": float(mdp.sample_time_sec),
        "t_build_sec": float(mdp.build_time_sec),
        "t_vi_sec": float(vi_res.solve_time_sec),
        "vi_iters": int(vi_res.iterations),
        "vi_converged": bool(vi_res.converged),
        "coverage_pct": float(mdp.coverage_pct),
        "mean_return": float(eval_res.mean_return),
        "std_return": float(eval_res.std_return),
        "min_return": float(eval_res.min_return),
        "max_return": float(eval_res.max_return),
        "pct_500": float(eval_res.pct_reached_target),
        "t_eval_sec": float(eval_res.eval_time_sec),
    }


def _print_row(row: dict[str, Any]) -> None:
    print(
        f"[{row['regime']:<12}] NB={row['nb']:>2} | S={row['n_states']:>7,} | "
        f"N={row['n_samples']:>9,} ({row['samples_per_sa']:>6.2f}/sa) | "
        f"nnz={row['nnz']:>9,} | t_vi={row['t_vi_sec']:>6.3f}s ({row['vi_iters']:>3} it) | "
        f"cov={row['coverage_pct']:>6.2f}% | "
        f"return={row['mean_return']:>6.2f}±{row['std_return']:>5.1f} | "
        f"%500={row['pct_500']:>5.1f}%",
        flush=True,
    )


def _save_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure CartPole-v1 discretization trade-off across NB values under two sampling regimes: "
            "Fixed samples (500k) vs Proportional samples (50 * NB^4)."
        )
    )
    parser.add_argument(
        "--bins",
        type=int,
        nargs="+",
        default=list(DEFAULT_BINS_GRID),
        help="List of NB values (bins per dimension), default: 4 6 8 10 14 18.",
    )
    parser.add_argument(
        "--fixed-samples",
        type=int,
        default=500_000,
        help="Fixed transition sample budget for Regime 1 (default: 500000).",
    )
    parser.add_argument(
        "--samples-per-state",
        type=int,
        default=50,
        help="Multiplier k for Regime 2 where n_samples = k * NB^4 (default: 50).",
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor for Value Iteration.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Convergence tolerance for Value Iteration.")
    parser.add_argument("--max-iter", type=int, default=1000, help="Max iterations for Value Iteration.")
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100,
        help="Number of real CartPole-v1 episodes used to evaluate each solved policy.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed for reproducible sampling.")
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=10_000,
        help="Base seed for deterministic 100-episode real-env evaluation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save CSV/JSON logs and trade-off PNG chart.",
    )
    parser.add_argument("--show", action="store_true", help="Display plot interactively after saving.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bins_grid = [int(b) for b in args.bins]

    print(
        f"=== CartPole-v1 Discretization Trade-off Experiment ===\n"
        f"NB grid={bins_grid} | Fixed={args.fixed_samples:,} | Proportional={args.samples_per_state} * NB^4 | "
        f"gamma={args.gamma} | eval_episodes={args.eval_episodes} (seed={args.eval_seed}..{args.eval_seed + args.eval_episodes - 1})",
        flush=True,
    )

    fixed_rows: list[dict[str, Any]] = []
    proportional_rows: list[dict[str, Any]] = []

    print("\n--- Regime 1: Fixed Sample Budget ---", flush=True)
    for nb in bins_grid:
        row = run_pipeline(
            regime="fixed",
            nb=nb,
            n_samples=args.fixed_samples,
            gamma=args.gamma,
            tol=args.tol,
            max_iter=args.max_iter,
            eval_episodes=args.eval_episodes,
            sample_seed=args.seed + nb,
            eval_seed=args.eval_seed,
        )
        fixed_rows.append(row)
        _print_row(row)

    print("\n--- Regime 2: Proportional Sample Budget (k * NB^4) ---", flush=True)
    for nb in bins_grid:
        n_prop = args.samples_per_state * (nb**4)
        row = run_pipeline(
            regime="proportional",
            nb=nb,
            n_samples=n_prop,
            gamma=args.gamma,
            tol=args.tol,
            max_iter=args.max_iter,
            eval_episodes=args.eval_episodes,
            sample_seed=args.seed + nb,
            eval_seed=args.eval_seed,
        )
        proportional_rows.append(row)
        _print_row(row)

    all_rows = fixed_rows + proportional_rows
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "tradeoff_results.csv"
    json_path = output_dir / "tradeoff_summary.json"
    plot_path = output_dir / "discretization_tradeoff.png"

    _save_results_csv(all_rows, csv_path)
    summary_payload = {
        "config": {
            "env_id": "CartPole-v1",
            "bins_grid": bins_grid,
            "bounds": [list(b) for b in CARTPOLE_DEFAULT_BOUNDS],
            "fixed_samples": args.fixed_samples,
            "samples_per_state": args.samples_per_state,
            "gamma": args.gamma,
            "tol": args.tol,
            "max_iter": args.max_iter,
            "eval_episodes": args.eval_episodes,
            "sample_seed_base": args.seed,
            "eval_seed_base": args.eval_seed,
            "sampling_distribution": "uniform_box_over_bounds",
        },
        "fixed": fixed_rows,
        "proportional": proportional_rows,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    plot_discretization_tradeoff(
        fixed_rows=fixed_rows,
        proportional_rows=proportional_rows,
        output_path=plot_path,
        fixed_label=f"Fixed samples ({args.fixed_samples // 1000}k)",
        proportional_label=f"Proportional samples ({args.samples_per_state} × NB⁴)",
        target_return=500.0,
        show=args.show,
    )

    print("\n=== Saved Artifacts ===", flush=True)
    print(f"Results CSV  : {csv_path}")
    print(f"Summary JSON : {json_path}")
    print(f"Trade-off PNG: {plot_path}")


if __name__ == "__main__":
    main()
