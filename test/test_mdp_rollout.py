"""Smoke and functional tests for reusable MDP rollout, logging, and visualization modules."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

import src.evaluation as evaluation_pkg
import src.rl as rl_pkg
from src.evaluation.visualization import plot_rollout_trajectories, plot_trajectories_from_csv
from src.rl.logger import load_transitions_csv, save_rollout_logs
from src.rl.policies import AngleVelocityPolicy, CARTPOLE_FULL_STATE_WEIGHTS, LinearStatePolicy
from src.rl.rollout import run_rollout
from src.rl.types import (
    CARTPOLE_THETA_THRESHOLD_RAD,
    ConstantActionPolicy,
    RolloutConfig,
)

PNG_MAGIC_BYTES = b"\x89PNG\r\n\x1a\n"


class TestMDPRollout(unittest.TestCase):
    """Verify module resolution, MDP physics invariants, reproducibility, logging, and plotting."""

    def test_imports_resolve_to_workspace_src(self) -> None:
        expected_src_root = (REPO_ROOT / "src").resolve()
        rl_path = Path(rl_pkg.__file__).resolve()
        eval_path = Path(evaluation_pkg.__file__).resolve()

        self.assertTrue(
            str(rl_path).startswith(str(expected_src_root)),
            f"src.rl resolved outside workspace: {rl_path}",
        )
        self.assertTrue(
            str(eval_path).startswith(str(expected_src_root)),
            f"src.evaluation resolved outside workspace: {eval_path}",
        )

    def test_smoke_single_episode_action0_terminates_with_increasing_theta(self) -> None:
        config = RolloutConfig(env_id="CartPole-v1", num_episodes=1, seed=42)
        policy = ConstantActionPolicy(action=0)
        collected_steps = []

        episodes = run_rollout(config=config, policy=policy, on_step=collected_steps.append)

        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertEqual(ep.num_steps, len(collected_steps))
        self.assertGreaterEqual(ep.num_steps, 5)
        self.assertLessEqual(ep.num_steps, 20)
        self.assertTrue(ep.terminated)
        self.assertFalse(ep.truncated)
        self.assertEqual(ep.total_reward, float(ep.num_steps))

        for tr in ep.transitions:
            self.assertEqual(len(tr.state), 4)
            self.assertEqual(len(tr.next_state), 4)
            self.assertEqual(tr.action, 0)
            self.assertEqual(tr.reward, 1.0)

        init_theta = ep.initial_state[2]
        final_theta = ep.transitions[-1].next_state[2]
        self.assertGreater(final_theta, init_theta)
        self.assertGreater(final_theta, CARTPOLE_THETA_THRESHOLD_RAD)

    def test_twenty_episode_reproducibility_with_fixed_seed(self) -> None:
        config = RolloutConfig(env_id="CartPole-v1", num_episodes=20, seed=42)
        policy = ConstantActionPolicy(action=0)

        run_a = run_rollout(config=config, policy=policy)
        run_b = run_rollout(config=config, policy=policy)

        self.assertEqual(len(run_a), 20)
        self.assertEqual(run_a, run_b)
        self.assertTrue(all(ep.terminated for ep in run_a))

    def test_logging_roundtrip_and_visualization_output(self) -> None:
        config = RolloutConfig(env_id="CartPole-v1", num_episodes=20, seed=42)
        policy = ConstantActionPolicy(action=0)
        episodes = run_rollout(config=config, policy=policy)
        expected_transitions = [tr for ep in episodes for tr in ep.transitions]

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            log_paths = save_rollout_logs(episodes=episodes, config=config, output_dir=out_dir)

            self.assertTrue(log_paths.transitions_csv.exists())
            self.assertTrue(log_paths.summary_json.exists())

            reloaded = load_transitions_csv(log_paths.transitions_csv)
            self.assertEqual(len(reloaded), len(expected_transitions))
            for actual, expected in zip(reloaded, expected_transitions):
                self.assertEqual(actual.episode, expected.episode)
                self.assertEqual(actual.step, expected.step)
                self.assertEqual(actual.action, expected.action)
                self.assertAlmostEqual(actual.reward, expected.reward, places=6)
                self.assertEqual(actual.terminated, expected.terminated)
                self.assertEqual(actual.truncated, expected.truncated)
                for a_val, e_val in zip(actual.state, expected.state):
                    self.assertAlmostEqual(a_val, e_val, places=6)
                for a_val, e_val in zip(actual.next_state, expected.next_state):
                    self.assertAlmostEqual(a_val, e_val, places=6)

            summary = json.loads(log_paths.summary_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["aggregate"]["num_episodes"], 20)
            self.assertEqual(summary["aggregate"]["total_transitions"], len(expected_transitions))
            self.assertEqual(len(summary["episodes"]), 20)

            direct_png = plot_rollout_trajectories(
                episodes=episodes,
                output_path=out_dir / "direct.png",
                show=False,
            )
            csv_png = plot_trajectories_from_csv(
                csv_path=log_paths.transitions_csv,
                output_path=out_dir / "from_csv.png",
                show=False,
            )

            for png_path in (direct_png, csv_png):
                self.assertTrue(png_path.exists())
                header = png_path.read_bytes()[:8]
                self.assertEqual(header, PNG_MAGIC_BYTES)

    def test_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            RolloutConfig(num_episodes=0)

        with self.assertRaises(ValueError):
            run_rollout(
                config=RolloutConfig(env_id="CartPole-v1", num_episodes=1, seed=42),
                policy=ConstantActionPolicy(action=99),
            )

    def test_angle_velocity_policy_decision_rule_and_guards(self) -> None:
        policy = AngleVelocityPolicy()

        # Positive (theta + theta_dot) -> 1
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, 0.1, 0.0])), 1)
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, -0.05, 0.2])), 1)

        # Negative (theta + theta_dot) -> 0
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, -0.1, 0.0])), 0)
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, 0.05, -0.2])), 0)

        # Exact boundary (theta + theta_dot == 0.0) -> 0
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, 0.0, 0.0])), 0)
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, 0.1, -0.1])), 0)

        # Input shape & config guards
        with self.assertRaises(ValueError):
            AngleVelocityPolicy(theta_index=-1)
        with self.assertRaises(ValueError):
            policy.select_action(np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            policy.select_action(np.zeros((2, 4)))

    def test_angle_velocity_policy_rollout_logging_and_plotting(self) -> None:
        config = RolloutConfig(env_id="CartPole-v1", num_episodes=20, seed=42)
        policy = AngleVelocityPolicy()

        run_a = run_rollout(config=config, policy=policy)
        run_b = run_rollout(config=config, policy=policy)
        self.assertEqual(run_a, run_b)
        self.assertEqual(len(run_a), 20)

        for ep in run_a:
            self.assertTrue(ep.terminated or ep.truncated)
            for tr in ep.transitions:
                expected_action = 1 if (tr.state[2] + tr.state[3]) > 0.0 else 0
                self.assertEqual(tr.action, expected_action)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            log_paths = save_rollout_logs(episodes=run_a, config=config, output_dir=out_dir)
            reloaded = load_transitions_csv(log_paths.transitions_csv)
            expected_total = sum(ep.num_steps for ep in run_a)
            self.assertEqual(len(reloaded), expected_total)

            png_path = plot_rollout_trajectories(
                episodes=run_a,
                output_path=out_dir / "angle_velocity.png",
                show=False,
            )
            self.assertTrue(png_path.exists())
            self.assertEqual(png_path.read_bytes()[:8], PNG_MAGIC_BYTES)

    def test_linear_state_policy_decision_rule_and_guards(self) -> None:
        policy = LinearStatePolicy(weights=CARTPOLE_FULL_STATE_WEIGHTS)

        # Positive full-state score -> 1 (0.05*1.0 + 0.1*0.0 + 0.0 + 0.0 = +0.05 > 0)
        self.assertEqual(policy.select_action(np.array([1.0, 0.0, 0.0, 0.0])), 1)
        # Positive via x_dot term (0.05*(-0.5) + 0.1*1.0 + 0 + 0 = +0.075 > 0)
        self.assertEqual(policy.select_action(np.array([-0.5, 1.0, 0.0, 0.0])), 1)

        # Negative full-state score -> 0
        self.assertEqual(policy.select_action(np.array([-1.0, 0.0, 0.0, 0.0])), 0)
        self.assertEqual(policy.select_action(np.array([0.0, -1.0, 0.05, 0.0])), 0)

        # Exact boundary == 0.0 -> 0 (0.05*2.0 + 0.1*(-1.0) + 0.0 + 0.0 == 0.0)
        self.assertEqual(policy.select_action(np.array([0.0, 0.0, 0.0, 0.0])), 0)
        self.assertEqual(policy.select_action(np.array([2.0, -1.0, 0.0, 0.0])), 0)

        # Config and shape guards
        with self.assertRaises(ValueError):
            LinearStatePolicy(weights=())
        with self.assertRaises(ValueError):
            policy.select_action(np.array([0.1, 0.2, 0.3]))
        with self.assertRaises(ValueError):
            policy.select_action(np.zeros((2, 4)))

    def test_linear_state_policy_rollout_logging_and_plotting(self) -> None:
        config = RolloutConfig(env_id="CartPole-v1", num_episodes=20, seed=42)
        policy = LinearStatePolicy(weights=CARTPOLE_FULL_STATE_WEIGHTS)

        run_a = run_rollout(config=config, policy=policy)
        run_b = run_rollout(config=config, policy=policy)
        self.assertEqual(run_a, run_b)
        self.assertEqual(len(run_a), 20)

        for ep in run_a:
            self.assertTrue(ep.terminated or ep.truncated)
            for tr in ep.transitions:
                x, x_dot, theta, theta_dot = tr.state
                expected_action = 1 if (theta + theta_dot + 0.05 * x + 0.1 * x_dot) > 0.0 else 0
                self.assertEqual(tr.action, expected_action)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            log_paths = save_rollout_logs(episodes=run_a, config=config, output_dir=out_dir)
            reloaded = load_transitions_csv(log_paths.transitions_csv)
            self.assertEqual(len(reloaded), sum(ep.num_steps for ep in run_a))

            png_path = plot_rollout_trajectories(
                episodes=run_a,
                output_path=out_dir / "full_state.png",
                show=False,
            )
            self.assertTrue(png_path.exists())
            self.assertEqual(png_path.read_bytes()[:8], PNG_MAGIC_BYTES)

    def test_learning_mdp_scripts_and_readme_paths_are_consistent(self) -> None:
        mdp_dir = REPO_ROOT / "learning" / "mdp"
        expected_scripts = {
            "mdp_action0_rollout.py": "mdp_action0_rollout",
            "mdp_angle_velocity_rollout.py": "mdp_angle_velocity_rollout",
            "mdp_full_state_rollout.py": "mdp_full_state_rollout",
        }
        for filename, output_subdir in expected_scripts.items():
            script_path = mdp_dir / "scripts" / filename
            self.assertTrue(script_path.exists(), f"Missing script: {script_path}")
            spec = importlib.util.spec_from_file_location(f"check_{output_subdir}", script_path)
            self.assertIsNotNone(spec)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            self.assertEqual(module.REPO_ROOT.resolve(), REPO_ROOT.resolve())
            self.assertEqual(
                module.DEFAULT_OUTPUT_DIR.resolve(),
                (mdp_dir / "outputs" / output_subdir).resolve(),
            )

        readme_path = mdp_dir / "docs" / "README.md"
        self.assertTrue(readme_path.exists())
        links = re.findall(r"\]\(([^)]+)\)", readme_path.read_text(encoding="utf-8"))
        self.assertGreater(len(links), 0)
        for rel_link in links:
            target = (readme_path.parent / rel_link).resolve()
            self.assertTrue(target.exists(), f"Broken link in {readme_path}: {rel_link} -> {target}")


if __name__ == "__main__":
    unittest.main()
