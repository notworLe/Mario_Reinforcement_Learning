"""Lab 1 Phase 2: Model-Based MDP estimation (P_hat, R_hat), Coverage vs lambda (Q1),
and Random Policy rollout distribution check (Q2) — strictly NO DP / Value Iteration.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

# Ensure this workspace's `src/` resolves before any other editable `src` namespace in the venv.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.visualization import (
    plot_coverage_vs_lambda,
    plot_model_vs_real_distribution,
)
from src.rl.discretizer import CARTPOLE_DEFAULT_BOUNDS, StateDiscretizer
from src.rl.model_audit import (
    SamplingMode,
    build_empirical_model_audit,
    compare_length_distributions,
    evaluate_real_random_episodes,
    generate_raw_cartpole_dataset,
    load_raw_dataset,
    save_nb_audit_artifacts,
    save_raw_dataset,
    simulate_random_episodes_in_model,
)

DEFAULT_BINS_GRID: tuple[int, ...] = (4, 6, 8, 10, 14, 18)
DEFAULT_N_GRID: tuple[int, ...] = (10_000, 50_000, 100_000, 250_000, 500_000)
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "cartpole_500k.npz"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "phase2"


def _save_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_or_generate_raw(
    raw_path: Path,
    n_samples: int,
    sampling: SamplingMode,
    seed: int,
    force_regen: bool,
):
    meta_path = raw_path.with_suffix(".meta.json")
    can_reuse = False
    if not force_regen and raw_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("sampling") == sampling
            and int(meta.get("seed", -1)) == seed
            and int(meta.get("n_samples", -1)) == n_samples
        ):
            can_reuse = True

    if can_reuse:
        print(f"Loading existing verified raw dataset: {raw_path}", flush=True)
        return load_raw_dataset(raw_path, verify_sha256=True)

    print(
        f"Generating raw CartPole-v1 dataset: n_samples={n_samples:,} | sampling={sampling} | seed={seed}...",
        flush=True,
    )
    dataset = generate_raw_cartpole_dataset(
        n_samples=n_samples,
        sampling=sampling,
        bounds=CARTPOLE_DEFAULT_BOUNDS,
        seed=seed,
    )
    saved = save_raw_dataset(
        dataset=dataset,
        npz_path=raw_path,
        sampling=sampling,
        seed=seed,
        bounds=CARTPOLE_DEFAULT_BOUNDS,
        repo_root=REPO_ROOT,
    )
    size_mb = saved.metadata["file_size_bytes"] / (1024 * 1024)
    print(
        f"Saved raw dataset: {saved.npz_path} ({size_mb:.2f} MB) | "
        f"terminated={saved.metadata['terminated_count']:,} ({saved.metadata['terminated_rate_pct']:.2f}%) | "
        f"sha256={saved.metadata['sha256'][:16]}...",
        flush=True,
    )
    return dataset, saved.metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lab 1 Phase 2: Build empirical Model-Based MDP (P_hat, R_hat) from raw samples, "
            "measure Coverage vs lambda (Q1), and validate Random Policy distributions in P_hat vs real env (Q2)."
        )
    )
    parser.add_argument(
        "--sampling",
        type=str,
        choices=("uniform", "rollout"),
        default="uniform",
        help="Sampling strategy for generating raw CartPole-v1 transitions (default: uniform).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset, real eval, and model rollouts.")
    parser.add_argument("--n-samples", type=int, default=500_000, help="Total transitions in the raw dataset.")
    parser.add_argument(
        "--bins",
        type=int,
        nargs="+",
        default=list(DEFAULT_BINS_GRID),
        help="List of NB values (bins per dimension), default: 4 6 8 10 14 18.",
    )
    parser.add_argument(
        "--n-grid",
        type=int,
        nargs="+",
        default=list(DEFAULT_N_GRID),
        help="Sample prefix sizes N for Q1 Coverage vs lambda sweep (default: 10k 50k 100k 250k 500k).",
    )
    parser.add_argument(
        "--real-episodes",
        type=int,
        default=10_000,
        help="Number of real CartPole-v1 Random Policy episodes for Q2 (default: 10000, equal to model episodes).",
    )
    parser.add_argument(
        "--model-episodes",
        type=int,
        default=10_000,
        help="Number of simulated Random Policy episodes inside P_hat for Q2 (default: 10000).",
    )
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH, help="Path to compressed raw .npz dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for Phase 2.")
    parser.add_argument("--force-regen", action="store_true", help="Force regeneration of raw .npz dataset.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively after saving.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bins_grid = [int(b) for b in args.bins]
    n_grid = [int(n) for n in args.n_grid]
    if max(n_grid) > args.n_samples:
        raise ValueError(f"Max N in --n-grid ({max(n_grid)}) exceeds --n-samples ({args.n_samples}).")

    dataset, raw_meta = _load_or_generate_raw(
        raw_path=args.raw_path,
        n_samples=args.n_samples,
        sampling=args.sampling,
        seed=args.seed,
        force_regen=args.force_regen,
    )

    print(
        f"\n=== Lab 1 Phase 2: Model-Based MDP Audit (NO DP/VI) ===\n"
        f"sampling={args.sampling} | N={args.n_samples:,} | seed={args.seed} | "
        f"terminated={raw_meta['terminated_rate_pct']:.2f}% | gymnasium={raw_meta['gymnasium_version']} | "
        f"git={raw_meta['git_commit'][:8]}",
        flush=True,
    )

    # Real CartPole-v1 Random Policy baseline (same seed as Bài 3)
    real_lengths = evaluate_real_random_episodes(
        env_id="CartPole-v1",
        num_episodes=args.real_episodes,
        seed=args.seed,
    )
    real_mean = float(np.mean(real_lengths))
    real_std = float(np.std(real_lengths))
    real_se = real_std / float(np.sqrt(real_lengths.size))
    print(
        f"\nReal CartPole-v1 Random Policy ({args.real_episodes} ep, seed={args.seed}): "
        f"mean={real_mean:.2f} ± {real_std:.2f} (SE={real_se:.2f}, median={float(np.median(real_lengths)):.1f})",
        flush=True,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    grid_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    model_plot_entries: dict[int, dict[str, Any]] = {}

    print("\n--- Sweeping (NB x N) for Q1 & Simulating 10k Random Rollouts in P_hat for Q2 ---", flush=True)
    for nb in bins_grid:
        discretizer = StateDiscretizer(bins=nb, bounds=CARTPOLE_DEFAULT_BOUNDS)
        # Encode full 500k once per NB for fast prefix slicing
        s_ids_full = discretizer.encode_batch(dataset.s)
        s2_ids_full = discretizer.encode_batch(dataset.s2)
        s2_ids_full = np.where(dataset.terminated, discretizer.terminal_state, s2_ids_full)
        pre_encoded = (s_ids_full, s2_ids_full)

        full_audit = None
        for n_sub in n_grid:
            audit = build_empirical_model_audit(
                discretizer=discretizer,
                dataset=dataset,
                n_samples=n_sub,
                pre_encoded=pre_encoded,
            )
            grid_rows.append(
                {
                    "nb": nb,
                    "n_states": discretizer.n_states,
                    "n_samples": n_sub,
                    "lam": audit.lam,
                    "nnz": audit.nnz,
                    "coverage_pct": audit.coverage_pct,
                    "coverage_theory_pct": audit.coverage_theory_pct,
                    "coverage_ge10_pct": audit.coverage_ge10_pct,
                    "n_min": audit.n_min,
                    "se_mean": audit.se_mean,
                    "se_worst": audit.se_worst if audit.se_worst is not None else "N/A",
                }
            )
            if n_sub == args.n_samples:
                full_audit = audit

        if full_audit is None:
            full_audit = build_empirical_model_audit(
                discretizer=discretizer,
                dataset=dataset,
                n_samples=args.n_samples,
                pre_encoded=pre_encoded,
            )

        # Q2: Pure model rollout in P_hat (10,000 episodes, NO DP / NO Bellman)
        rollout_res = simulate_random_episodes_in_model(
            discretizer=discretizer,
            P=full_audit.P,
            num_episodes=args.model_episodes,
            max_steps=500,
            seed=args.seed + nb,
        )
        dist_stats = compare_length_distributions(real_lengths=real_lengths, model_lengths=rollout_res.lengths)

        row: dict[str, Any] = {
            "nb": nb,
            "n_states": discretizer.n_states,
            "n_samples": full_audit.n_samples,
            "lam": full_audit.lam,
            "nnz": full_audit.nnz,
            "coverage_pct": full_audit.coverage_pct,
            "coverage_theory_pct": full_audit.coverage_theory_pct,
            "coverage_ge10_pct": full_audit.coverage_ge10_pct,
            "n_min": full_audit.n_min,
            "n_median": full_audit.n_median,
            "se_mean": full_audit.se_mean,
            "se_worst": full_audit.se_worst if full_audit.se_worst is not None else "N/A",
            "r_hat_mean": full_audit.r_hat_mean,
            "real_mean": dist_stats["real_mean"],
            "real_std": dist_stats["real_std"],
            "real_se": dist_stats["real_se"],
            "model_mean": dist_stats["model_mean"],
            "model_std": dist_stats["model_std"],
            "model_se": dist_stats["model_se"],
            "model_median": dist_stats["model_median"],
            "mean_diff": dist_stats["mean_diff"],
            "ks_stat": dist_stats["ks_stat"],
            "ks_pvalue": dist_stats["ks_pvalue"],
            "wasserstein_dist": dist_stats["wasserstein_dist"],
            "unseen_stop_pct": rollout_res.unseen_stop_pct,
            "max_step_stops": rollout_res.max_step_stops,
        }
        summary_rows.append(row)

        metrics_payload = {
            "raw_dataset": {
                "file": raw_meta["file_name"],
                "sha256": raw_meta["sha256"],
                "sampling": raw_meta["sampling"],
                "seed": raw_meta["seed"],
                "terminated_rate_pct": raw_meta["terminated_rate_pct"],
            },
            "discretization": {
                "nb": nb,
                "n_states": discretizer.n_states,
                "terminal_state": discretizer.terminal_state,
                "total_states": discretizer.total_states,
            },
            "q1_coverage": {
                "n_samples": full_audit.n_samples,
                "lam": full_audit.lam,
                "nnz": full_audit.nnz,
                "visited_sa": full_audit.visited_sa,
                "coverage_pct": full_audit.coverage_pct,
                "coverage_theory_pct": full_audit.coverage_theory_pct,
                "coverage_ge10_pct": full_audit.coverage_ge10_pct,
                "n_min": full_audit.n_min,
                "n_median": full_audit.n_median,
                "se_mean": full_audit.se_mean,
                "se_worst": full_audit.se_worst,
                "r_hat_min": full_audit.r_hat_min,
                "r_hat_mean": full_audit.r_hat_mean,
                "r_hat_max": full_audit.r_hat_max,
            },
            "q2_random_rollout_comparison": {
                **dist_stats,
                "term_stops": rollout_res.term_stops,
                "unseen_stops": rollout_res.unseen_stops,
                "unseen_stop_pct": rollout_res.unseen_stop_pct,
                "max_step_stops": rollout_res.max_step_stops,
            },
        }
        save_nb_audit_artifacts(
            audit=full_audit,
            metrics_payload=metrics_payload,
            nb_dir=output_dir / f"nb_{nb}",
        )

        model_plot_entries[nb] = {
            "lengths": rollout_res.lengths,
            "lam": full_audit.lam,
            "model_mean": dist_stats["model_mean"],
            "model_std": dist_stats["model_std"],
            "wasserstein_dist": dist_stats["wasserstein_dist"],
            "ks_stat": dist_stats["ks_stat"],
            "unseen_stop_pct": rollout_res.unseen_stop_pct,
        }

        se_w_str = f"{full_audit.se_worst:.3f}" if full_audit.se_worst is not None else "  N/A"
        print(
            f"NB={nb:>2} | S={discretizer.n_states:>7,} | lam={full_audit.lam:>6.2f} | "
            f"nnz={full_audit.nnz:>7,} | cov={full_audit.coverage_pct:>6.2f}% (th={full_audit.coverage_theory_pct:>6.2f}%) | "
            f"cov>=10={full_audit.coverage_ge10_pct:>6.2f}% | n_min={full_audit.n_min:>3} | SE_w={se_w_str} | "
            f"Model={dist_stats['model_mean']:>5.2f}±{dist_stats['model_std']:>4.1f} vs Real={real_mean:.2f}±{real_std:.1f} "
            f"(W1={dist_stats['wasserstein_dist']:.2f}, KS={dist_stats['ks_stat']:.3f}, unseen={rollout_res.unseen_stop_pct:.2f}%)",
            flush=True,
        )

    summary_csv = output_dir / "summary.csv"
    grid_csv = output_dir / "coverage_grid.csv"
    q1_plot = output_dir / "q1_coverage_vs_lambda.png"
    q2_plot = output_dir / "q2_model_vs_real_dist.png"

    _save_csv(summary_rows, summary_csv)
    _save_csv(grid_rows, grid_csv)
    plot_coverage_vs_lambda(grid_rows=grid_rows, output_path=q1_plot, show=args.show)
    plot_model_vs_real_distribution(
        real_lengths=real_lengths,
        model_results_by_nb=model_plot_entries,
        output_path=q2_plot,
        show=args.show,
    )

    print("\n=== Saved Phase 2 Artifacts ===", flush=True)
    print(f"Raw dataset (gitignored): {args.raw_path}")
    print(f"Summary CSV (6 NB)      : {summary_csv}")
    print(f"Coverage Grid (NB x N)  : {grid_csv}")
    print(f"Q1 Plot (Cov vs lambda) : {q1_plot}")
    print(f"Q2 Plot (Model vs Real) : {q2_plot}")


if __name__ == "__main__":
    main()
