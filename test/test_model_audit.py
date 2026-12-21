"""Smoke and functional tests for Lab 1 Phase 2 Model-Based MDP audit (no DP/VI)."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy import sparse

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.visualization import (
    plot_coverage_vs_lambda,
    plot_model_vs_real_distribution,
)
from src.rl.discretizer import CARTPOLE_DEFAULT_BOUNDS, StateDiscretizer
from src.rl.model_audit import (
    RawTransitionDataset,
    build_empirical_model_audit,
    compare_length_distributions,
    evaluate_real_random_episodes,
    generate_raw_cartpole_dataset,
    load_raw_dataset,
    save_nb_audit_artifacts,
    save_raw_dataset,
    simulate_random_episodes_in_model,
    validate_raw_dataset,
)

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


class TestPhase2ModelAudit(unittest.TestCase):
    """Verify raw dataset sanity/sha256, Q1 coverage vs lambda & SE_worst, Q2 pure model rollout, and gitignore."""

    def test_raw_dataset_samplers_sanity_checks_and_sha256(self) -> None:
        for mode in ("uniform", "rollout"):
            ds = generate_raw_cartpole_dataset(n_samples=300, sampling=mode, seed=42)
            stats_info = validate_raw_dataset(ds, sampling=mode, bounds=CARTPOLE_DEFAULT_BOUNDS)
            self.assertEqual(stats_info["n_samples"], 300)
            self.assertGreaterEqual(stats_info["terminated_rate_pct"], 0.0)
            self.assertLessEqual(stats_info["terminated_rate_pct"], 100.0)

        # Sanity guard catches r != 1.0, NaN, and uniform out-of-bounds
        base = generate_raw_cartpole_dataset(n_samples=50, sampling="uniform", seed=7)
        bad_r = RawTransitionDataset(
            s=base.s.copy(),
            a=base.a.copy(),
            r=np.zeros_like(base.r),
            s2=base.s2.copy(),
            terminated=base.terminated.copy(),
        )
        with self.assertRaises(ValueError):
            validate_raw_dataset(bad_r, sampling="uniform")

        bad_nan_s = base.s.copy()
        bad_nan_s[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_raw_dataset(
                RawTransitionDataset(bad_nan_s, base.a, base.r, base.s2, base.terminated),
                sampling="uniform",
            )

        bad_oob_s = base.s.copy()
        bad_oob_s[0, 0] = 5.0
        with self.assertRaises(ValueError):
            validate_raw_dataset(
                RawTransitionDataset(bad_oob_s, base.a, base.r, base.s2, base.terminated),
                sampling="uniform",
            )

        # Save, verify meta.json required fields + sha256 verification + tamper detection
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "sample.npz"
            saved = save_raw_dataset(
                dataset=base,
                npz_path=npz_path,
                sampling="uniform",
                seed=7,
                repo_root=REPO_ROOT,
            )
            for key in (
                "gymnasium_version",
                "sampling",
                "bounds",
                "seed",
                "git_commit",
                "terminated_rate_pct",
                "sha256",
            ):
                self.assertIn(key, saved.metadata)
            self.assertTrue(saved.meta_path.exists())
            self.assertTrue(saved.sha256_path.exists())

            loaded, loaded_meta = load_raw_dataset(npz_path, verify_sha256=True)
            self.assertEqual(loaded.n_samples, 50)
            self.assertEqual(loaded_meta["sha256"], saved.metadata["sha256"])

            # Tamper checksum -> must raise ValueError
            saved.sha256_path.write_text("0" * 64 + "  sample.npz\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_raw_dataset(npz_path, verify_sha256=True)

    def test_coverage_lambda_theory_and_worst_case_se(self) -> None:
        disc = StateDiscretizer(bins=4, bounds=CARTPOLE_DEFAULT_BOUNDS)  # 256 states -> 512 pairs
        ds = generate_raw_cartpole_dataset(n_samples=12_800, sampling="uniform", seed=42)
        audit = build_empirical_model_audit(discretizer=disc, dataset=ds, n_samples=12_800)

        self.assertAlmostEqual(audit.lam, 25.0, places=6)
        self.assertAlmostEqual(audit.coverage_theory_pct, 100.0 * (1.0 - math.exp(-25.0)), places=6)
        self.assertEqual(audit.coverage_pct, 100.0)
        self.assertGreater(audit.n_min, 0)
        self.assertAlmostEqual(audit.se_mean, 0.5 / math.sqrt(25.0), places=9)
        assert audit.se_worst is not None
        self.assertAlmostEqual(audit.se_worst, 0.5 / math.sqrt(audit.n_min), places=9)
        self.assertEqual(audit.r_hat_min, 1.0)
        self.assertEqual(audit.r_hat_mean, 1.0)
        self.assertEqual(audit.r_hat_max, 1.0)

        # Tiny sample -> empty cells -> n_min == 0 and se_worst is None
        sparse_audit = build_empirical_model_audit(discretizer=disc, dataset=ds, n_samples=100)
        self.assertEqual(sparse_audit.n_min, 0)
        self.assertIsNone(sparse_audit.se_worst)
        self.assertLess(sparse_audit.coverage_pct, 50.0)

    def test_model_rollout_matches_analytical_geometric_distribution(self) -> None:
        # Toy MDP: 16 non-terminal states (2^4), TERM = 16.
        # From state 0, every action transitions to TERM with prob p = 0.1 and stays in 0 with prob 0.9.
        # Exact episode length ~ Geometric(p=0.1) -> E[L] = 10.0, Std[L] = sqrt(90) ~= 9.487.
        disc = StateDiscretizer(bins=2, bounds=CARTPOLE_DEFAULT_BOUNDS)
        s_total = disc.total_states
        term_id = disc.terminal_state

        p_mat = sparse.csr_matrix(
            ([0.9, 0.1], ([0, 0], [0, term_id])),
            shape=(s_total, s_total),
            dtype=np.float64,
        )
        init_zeros = np.zeros(20_000, dtype=np.int64)
        res = simulate_random_episodes_in_model(
            discretizer=disc,
            P=(p_mat, p_mat),
            num_episodes=20_000,
            max_steps=500,
            seed=123,
            init_states_discrete=init_zeros,
        )
        self.assertEqual(res.unseen_stops, 0)
        self.assertAlmostEqual(float(np.mean(res.lengths)), 10.0, delta=0.35)
        self.assertAlmostEqual(float(np.std(res.lengths)), math.sqrt(90.0), delta=0.5)

        # Unseen state (state 1 has empty row) -> stops immediately with unseen_stops == N
        init_ones = np.ones(100, dtype=np.int64)
        res_unseen = simulate_random_episodes_in_model(
            discretizer=disc,
            P=(p_mat, p_mat),
            num_episodes=100,
            max_steps=500,
            seed=123,
            init_states_discrete=init_ones,
        )
        self.assertEqual(res_unseen.unseen_stops, 100)
        self.assertTrue(np.all(res_unseen.lengths == 1.0))

    def test_artifacts_plots_real_eval_and_gitignore(self) -> None:
        disc = StateDiscretizer(bins=4, bounds=CARTPOLE_DEFAULT_BOUNDS)
        ds = generate_raw_cartpole_dataset(n_samples=5_000, sampling="uniform", seed=42)
        audit = build_empirical_model_audit(discretizer=disc, dataset=ds, n_samples=5_000)

        real_lens = evaluate_real_random_episodes(num_episodes=10, seed=42)
        model_res = simulate_random_episodes_in_model(
            discretizer=disc,
            P=audit.P,
            num_episodes=200,
            max_steps=500,
            seed=42,
        )
        dist_stats = compare_length_distributions(real_lens, model_res.lengths)
        self.assertGreater(dist_stats["real_mean"], 5.0)
        self.assertGreater(dist_stats["model_mean"], 5.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            paths = save_nb_audit_artifacts(audit, {"nb": 4, "lam": audit.lam}, tmp / "nb_4")
            for p in paths.values():
                self.assertTrue(p.exists())
            reloaded_c0 = sparse.load_npz(paths["counts_a0"])
            self.assertEqual(reloaded_c0.nnz, audit.counts[0].nnz)

            q1_png = plot_coverage_vs_lambda(
                grid_rows=[
                    {"nb": 4, "lam": 1.0, "coverage_pct": 63.2},
                    {"nb": 4, "lam": 10.0, "coverage_pct": 99.9},
                ],
                output_path=tmp / "q1.png",
                show=False,
            )
            q2_png = plot_model_vs_real_distribution(
                real_lengths=real_lens,
                model_results_by_nb={
                    4: {
                        "lengths": model_res.lengths,
                        "lam": audit.lam,
                        "model_mean": dist_stats["model_mean"],
                        "model_std": dist_stats["model_std"],
                        "wasserstein_dist": dist_stats["wasserstein_dist"],
                        "ks_stat": dist_stats["ks_stat"],
                        "unseen_stop_pct": model_res.unseen_stop_pct,
                    }
                },
                output_path=tmp / "q2.png",
                show=False,
            )
            for png in (q1_png, q2_png):
                self.assertTrue(png.exists())
                self.assertEqual(png.read_bytes()[:8], PNG_MAGIC_BYTES)

        # Verify data/raw/*.npz is ignored by Git
        proc = subprocess.run(
            ["git", "check-ignore", "data/raw/cartpole_500k.npz"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, "data/raw/cartpole_500k.npz must be gitignored.")

        # Verify script path resolution
        script_path = REPO_ROOT / "labs" / "lab1" / "scripts" / "phase2_model_audit.py"
        spec = importlib.util.spec_from_file_location("check_phase2_script", script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.REPO_ROOT.resolve(), REPO_ROOT.resolve())
        self.assertEqual(
            module.DEFAULT_OUTPUT_DIR.resolve(),
            (REPO_ROOT / "labs" / "lab1" / "outputs" / "phase2").resolve(),
        )

    def test_phase2_report_links_and_metrics_match_outputs(self) -> None:
        doc_path = REPO_ROOT / "labs" / "lab1" / "docs" / "PHASE2.md"
        self.assertTrue(doc_path.exists())
        report = doc_path.read_text(encoding="utf-8")

        links = re.findall(r"\]\(([^)]+)\)", report)
        self.assertGreater(len(links), 0)
        for rel_link in links:
            target = (doc_path.parent / rel_link).resolve()
            self.assertTrue(target.exists(), f"Broken link in PHASE2.md: {rel_link} -> {target}")

        summary_csv = REPO_ROOT / "labs" / "lab1" / "outputs" / "phase2" / "summary.csv"
        if summary_csv.exists():
            with summary_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertIn(f"{float(row['lam']):.1f}", report)
                self.assertIn(f"{float(row['coverage_pct']):.2f}%", report)
                se_w = row["se_worst"]
                se_w_text = "N/A" if se_w == "N/A" else f"{float(se_w):.3f}"
                self.assertIn(f"{int(row['n_min'])} ({se_w_text})", report)
                self.assertIn(f"{float(row['model_mean']):.1f} ± {float(row['model_std']):.1f}", report)
                self.assertIn(f"{float(row['unseen_stop_pct']):.1f}%", report)


if __name__ == "__main__":
    unittest.main()
