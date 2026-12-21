"""Smoke, physics-parity, and functional tests for StateDiscretizer, SparseMDP, and Value Iteration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.visualization import plot_discretization_tradeoff
from src.rl.discretizer import CARTPOLE_DEFAULT_BOUNDS, StateDiscretizer
from src.rl.tabular_mdp import (
    TabularPolicy,
    build_sparse_mdp,
    evaluate_policy,
    sample_and_build_cartpole_mdp,
    step_cartpole_batch,
    value_iteration,
)

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


class TestDiscretizationAndTabularMDP(unittest.TestCase):
    """Verify discretization math, CartPole physics parity, sparse MDP invariants, and VI pipeline."""

    def test_discretizer_examples_mixed_radix_and_batch_parity(self) -> None:
        disc = StateDiscretizer(bins=10, bounds=CARTPOLE_DEFAULT_BOUNDS)
        self.assertEqual(disc.n_states, 10_000)
        self.assertEqual(disc.terminal_state, 10_000)
        self.assertEqual(disc.total_states, 10_001)

        # User's example 1: x = 0.4 in [-2.4, 2.4] with NB=10 -> bin 5 ([0.0, 0.48))
        bin_tuple = disc.encode_tuple([0.4, 0.1, -0.02, 0.3])
        self.assertEqual(bin_tuple[0], 5)

        # User's example 2: (2, 5, 2, 1) -> 2521 == np.ravel_multi_index((2,5,2,1), (10,)*4)
        expected_id = int(np.ravel_multi_index((2, 5, 2, 1), (10, 10, 10, 10)))
        self.assertEqual(expected_id, 2521)
        self.assertEqual(disc.decode(2521), (2, 5, 2, 1))
        self.assertEqual(disc.decode(disc.terminal_state), (-1, -1, -1, -1))

        # Out-of-bounds clamping to boundary bins 0 and nb-1
        self.assertEqual(disc.encode_tuple([-99.0, -99.0, -99.0, -99.0]), (0, 0, 0, 0))
        self.assertEqual(disc.encode_tuple([99.0, 99.0, 99.0, 99.0]), (9, 9, 9, 9))
        self.assertEqual(disc.encode([-99.0, -99.0, -99.0, -99.0]), 0)
        self.assertEqual(disc.encode([99.0, 99.0, 99.0, 99.0]), 9_999)

        # Unequal bins mixed-radix + encode_batch == encode parity
        mixed_disc = StateDiscretizer(bins=(4, 6, 8, 10), bounds=CARTPOLE_DEFAULT_BOUNDS)
        rng = np.random.default_rng(123)
        lows = np.array([lo for lo, _ in CARTPOLE_DEFAULT_BOUNDS])
        highs = np.array([hi for _, hi in CARTPOLE_DEFAULT_BOUNDS])
        batch = rng.uniform(lows * 1.2, highs * 1.2, size=(200, 4))
        batch_ids = mixed_disc.encode_batch(batch)
        for i in range(batch.shape[0]):
            single_tuple = mixed_disc.encode_tuple(batch[i])
            single_id = mixed_disc.encode(batch[i])
            self.assertEqual(int(batch_ids[i]), single_id)
            self.assertEqual(
                single_id,
                int(np.ravel_multi_index(single_tuple, mixed_disc.bins)),
            )
            self.assertEqual(mixed_disc.decode(single_id), single_tuple)

    def test_vectorized_cartpole_physics_matches_real_gymnasium(self) -> None:
        rng = np.random.default_rng(2026)
        lows = np.array([lo for lo, _ in CARTPOLE_DEFAULT_BOUNDS])
        highs = np.array([hi for _, hi in CARTPOLE_DEFAULT_BOUNDS])
        states = rng.uniform(lows, highs, size=(1_000, 4))
        actions = rng.integers(0, 2, size=1_000, dtype=np.int64)

        vec_next, vec_rewards, vec_term = step_cartpole_batch(states, actions)

        env = gym.make("CartPole-v1")
        try:
            env.reset(seed=0)
            unwrapped = env.unwrapped
            for i in range(states.shape[0]):
                unwrapped.state = states[i].copy()
                unwrapped.steps_beyond_terminated = None
                gym_next, gym_reward, gym_term, _, _ = unwrapped.step(int(actions[i]))

                max_diff = float(np.max(np.abs(vec_next[i].astype(np.float32) - gym_next)))
                self.assertLess(max_diff, 1e-6, f"Physics mismatch at sample {i}: diff={max_diff}")
                self.assertEqual(bool(vec_term[i]), bool(gym_term))
                self.assertAlmostEqual(float(vec_rewards[i]), float(gym_reward), places=6)
        finally:
            env.close()

    def test_sparse_mdp_row_stochasticity_nnz_and_coverage(self) -> None:
        disc = StateDiscretizer(bins=4, bounds=CARTPOLE_DEFAULT_BOUNDS)
        mdp = sample_and_build_cartpole_mdp(discretizer=disc, n_samples=10_000, seed=42)

        self.assertEqual(mdp.n_states, 256)
        self.assertEqual(mdp.total_states, 257)
        self.assertEqual(mdp.nnz, sum(int(p.nnz) for p in mdp.P))
        self.assertGreater(mdp.nnz, 0)
        self.assertGreater(mdp.coverage_pct, 90.0)
        self.assertLessEqual(mdp.coverage_pct, 100.0)

        for a in range(mdp.n_actions):
            row_sums = np.asarray(mdp.P[a].sum(axis=1)).ravel()
            counts = mdp.sa_counts[a]
            visited = counts > 0
            self.assertTrue(np.allclose(row_sums[visited], 1.0, atol=1e-12))
            self.assertTrue(np.all(row_sums[~visited] == 0.0))
            self.assertEqual(row_sums[mdp.terminal_state], 0.0)
            self.assertEqual(mdp.R[a][mdp.terminal_state], 0.0)

        # Direct build_sparse_mdp sanity check
        direct_mdp = build_sparse_mdp(
            discretizer=disc,
            state_ids=np.array([0, 0, 1]),
            actions=np.array([0, 0, 1]),
            rewards=np.array([1.0, 1.0, 1.0]),
            next_state_ids=np.array([1, 2, disc.terminal_state]),
        )
        self.assertAlmostEqual(float(direct_mdp.P[0][0, 1]), 0.5, places=12)
        self.assertAlmostEqual(float(direct_mdp.P[0][0, 2]), 0.5, places=12)
        self.assertAlmostEqual(float(direct_mdp.P[1][1, disc.terminal_state]), 1.0, places=12)
        self.assertEqual(direct_mdp.visited_sa, 2)

    def test_value_iteration_evaluate_and_tradeoff_plot_smoke(self) -> None:
        disc = StateDiscretizer(bins=6, bounds=CARTPOLE_DEFAULT_BOUNDS)
        mdp = sample_and_build_cartpole_mdp(discretizer=disc, n_samples=30_000, seed=42)
        vi_res = value_iteration(mdp=mdp, gamma=0.99, tol=1e-4, max_iter=1000)

        self.assertTrue(vi_res.converged)
        self.assertEqual(float(vi_res.values[mdp.terminal_state]), 0.0)
        self.assertGreater(float(np.max(vi_res.values)), 10.0)

        policy = TabularPolicy(discretizer=disc, policy_table=vi_res.policy_table)
        eval_res = evaluate_policy(policy=policy, num_episodes=5, seed=10_000)
        self.assertEqual(eval_res.num_episodes, 5)
        self.assertGreater(eval_res.mean_return, 20.0)

        mock_fixed = [
            {"nb": 4, "mean_return": 120.0, "t_vi_sec": 0.01, "nnz": 1000},
            {"nb": 6, "mean_return": 350.0, "t_vi_sec": 0.05, "nnz": 5000},
        ]
        mock_prop = [
            {"nb": 4, "mean_return": 110.0, "t_vi_sec": 0.01, "nnz": 900},
            {"nb": 6, "mean_return": 360.0, "t_vi_sec": 0.06, "nnz": 5200},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            png_path = plot_discretization_tradeoff(
                fixed_rows=mock_fixed,
                proportional_rows=mock_prop,
                output_path=Path(tmp_dir) / "tradeoff.png",
                show=False,
            )
            self.assertTrue(png_path.exists())
            self.assertEqual(png_path.read_bytes()[:8], PNG_MAGIC_BYTES)

    def test_tradeoff_script_paths_are_consistent(self) -> None:
        script_path = REPO_ROOT / "learning" / "mdp" / "scripts" / "mdp_discretization_tradeoff.py"
        self.assertTrue(script_path.exists())
        spec = importlib.util.spec_from_file_location("check_tradeoff_script", script_path)
        self.assertIsNotNone(spec)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual(module.REPO_ROOT.resolve(), REPO_ROOT.resolve())
        self.assertEqual(
            module.DEFAULT_OUTPUT_DIR.resolve(),
            (REPO_ROOT / "learning" / "mdp" / "outputs" / "mdp_discretization_tradeoff").resolve(),
        )

        doc_path = REPO_ROOT / "learning" / "mdp" / "docs" / "discretization_tradeoff.md"
        self.assertTrue(doc_path.exists())
        report = doc_path.read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)]+)\)", report)
        self.assertGreater(len(links), 0)
        for rel_link in links:
            target = (doc_path.parent / rel_link).resolve()
            self.assertTrue(target.exists(), f"Broken link in {doc_path}: {rel_link} -> {target}")

        summary_path = module.DEFAULT_OUTPUT_DIR / "tradeoff_summary.json"
        if summary_path.exists():
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            for regime in ("fixed", "proportional"):
                for row in payload[regime]:
                    self.assertIn(f"{row['mean_return']:.2f}", report)
                    self.assertIn(f"{row['pct_500']:.1f}%", report)
                    self.assertIn(f"{row['nnz']:,}", report)
                    self.assertIn(f"{row['coverage_pct']:.2f}%", report)
                    self.assertIn(f"{row['t_vi_sec']:.3f}s", report)


if __name__ == "__main__":
    unittest.main()
