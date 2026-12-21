"""Unit and verification tests for Lab 1 Phase 3 Dynamic Programming (Step 0 Gate + Model Invariants)."""

from __future__ import annotations

from pathlib import Path
import json
import re
import sys
import unittest

import numpy as np

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.rl.dp import (
    build_toy_mdp,
    load_phase2_dp_model,
    policy_iteration_dp,
    validate_dp_model,
    value_iteration_dp,
)


class TestPhase3DP(unittest.TestCase):
    """Verify Step 0 Toy MDP, row-stochastic P=1, TERM self-loop, and heatmap reshape order."""

    def test_step0_toy_mdp_vi_and_pi_match_analytical_solution(self) -> None:
        model = build_toy_mdp()
        validate_dp_model(model)

        # Exact analytical solution for gamma = 0.9: V1* = 58/13.9, V2* = 1 + 0.45 * V1*
        expected_v1 = 58.0 / 13.9
        expected_v2 = 1.0 + 0.45 * expected_v1
        expected_v = np.array([expected_v1, expected_v2, 0.0], dtype=np.float64)
        expected_pi = np.array([0, 1, 0], dtype=np.int64)

        vi = value_iteration_dp(model, gamma=0.9, eps=1e-9)
        pi_iter = policy_iteration_dp(model, gamma=0.9, eps=1e-9, eval_method="iterative")
        pi_direct = policy_iteration_dp(model, gamma=0.9, eps=1e-9, eval_method="spsolve")

        self.assertTrue(vi.converged)
        self.assertTrue(pi_iter.converged)
        self.assertTrue(pi_direct.converged)

        for res_name, v_vec, pi_vec in (
            ("VI", vi.V, vi.pi),
            ("PI-iter", pi_iter.V, pi_iter.pi),
            ("PI-spsolve", pi_direct.V, pi_direct.pi),
        ):
            self.assertEqual(v_vec.shape, (3,), f"{res_name}: unexpected V shape")
            self.assertAlmostEqual(float(v_vec[0]), 4.17266187, places=4, msg=f"{res_name} V[S1]")
            self.assertAlmostEqual(float(v_vec[1]), 2.87769784, places=4, msg=f"{res_name} V[S2]")
            self.assertEqual(float(v_vec[2]), 0.0, f"{res_name} V[TERM] must be 0")
            self.assertTrue(np.allclose(v_vec, expected_v, atol=1e-6), f"{res_name} V mismatch")
            self.assertTrue(np.array_equal(pi_vec[:2], expected_pi[:2]), f"{res_name} pi mismatch")

        self.assertLess(float(np.max(np.abs(pi_iter.V - pi_direct.V))), 1e-6)
        self.assertLess(float(np.max(np.abs(vi.V - pi_direct.V))), 1e-6)

    def test_phase2_models_row_sums_term_self_loop_and_conservative_unvisited(self) -> None:
        for nb in (10, 14):
            nb_dir = REPO_ROOT / "labs" / "lab1" / "outputs" / "phase2" / f"nb_{nb}"
            model = load_phase2_dp_model(nb_dir)
            validate_dp_model(model)

            expected_s = nb**4
            self.assertEqual(model.n_states, expected_s)
            self.assertEqual(model.terminal_state, expected_s)
            self.assertEqual(model.total_states, expected_s + 1)

            for a in range(2):
                p_mat = model.P[a]
                row_sums = np.asarray(p_mat.sum(axis=1)).ravel()
                self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-12))

                # TERM self-loop = 1.0, R[TERM] = 0.0
                term_row = p_mat.getrow(expected_s)
                self.assertEqual(term_row.nnz, 1)
                self.assertEqual(int(term_row.indices[0]), expected_s)
                self.assertAlmostEqual(float(term_row.data[0]), 1.0, places=12)
                self.assertEqual(float(model.R[expected_s, a]), 0.0)

                # Unvisited pairs conservatively transition to TERM with prob 1.0 and R = 0.0
                unvisited = np.flatnonzero(model.n_sa[:, a] == 0)
                if nb == 10:
                    self.assertEqual(unvisited.size, 0)
                else:
                    self.assertGreater(unvisited.size, 0)
                    for s_u in unvisited[:20]:
                        row = p_mat.getrow(int(s_u))
                        self.assertEqual(row.nnz, 1)
                        self.assertEqual(int(row.indices[0]), expected_s)
                        self.assertAlmostEqual(float(row.data[0]), 1.0, places=12)
                        self.assertEqual(float(model.R[int(s_u), a]), 0.0)

            # Verify reshape order (x, x_dot, theta, theta_dot) matches StateDiscretizer.encode_tuple / ravel
            assert model.discretizer is not None
            mid = nb // 2
            grid = np.arange(expected_s, dtype=np.int64).reshape(nb, nb, nb, nb)
            for i_th in (0, mid, nb - 1):
                for i_om in (0, mid, nb - 1):
                    flat_expected = int(np.ravel_multi_index((mid, mid, i_th, i_om), (nb, nb, nb, nb)))
                    self.assertEqual(int(grid[mid, mid, i_th, i_om]), flat_expected)
                    self.assertEqual(model.discretizer.decode(flat_expected), (mid, mid, i_th, i_om))

    def test_phase3_artifacts_and_completion_criteria(self) -> None:
        phase3_dir = REPO_ROOT / "labs" / "lab1" / "outputs" / "phase3"
        self.assertTrue((phase3_dir / "toy_mdp_summary.json").exists())
        self.assertTrue((phase3_dir / "summary.json").exists())

        required_files = [
            "V_vi.npy",
            "pi_vi.npy",
            "V_pi.npy",
            "pi_pi.npy",
            "V_pi_iter.npy",
            "pi_pi_iter.npy",
            "V_pi_spsolve.npy",
            "pi_pi_spsolve.npy",
            "convergence.csv",
            "metrics.json",
            "eval_vs_random.csv",
            "convergence.png",
            "resources.png",
            "eval_vs_random.png",
            "heatmap_V_pi.png",
        ]

        for nb in (10, 14):
            nb_dir = phase3_dir / f"nb_{nb}"
            for fname in required_files:
                fpath = nb_dir / fname
                self.assertTrue(fpath.exists(), f"Missing artifact: {fpath}")
                if fname.endswith(".png"):
                    with fpath.open("rb") as fh:
                        self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {fpath}")

            metrics = json.loads((nb_dir / "metrics.json").read_text(encoding="utf-8"))
            expected_total = nb**4 + 1

            v_vi = np.load(nb_dir / "V_vi.npy")
            v_pi_iter = np.load(nb_dir / "V_pi_iter.npy")
            v_pi_direct = np.load(nb_dir / "V_pi_spsolve.npy")

            self.assertEqual(v_vi.shape, (expected_total,))
            self.assertEqual(v_pi_iter.shape, (expected_total,))
            self.assertEqual(v_pi_direct.shape, (expected_total,))
            self.assertEqual(float(v_vi[-1]), 0.0)
            self.assertLessEqual(float(np.max(v_vi)), 100.0 + 1e-9)
            self.assertLess(float(np.max(np.abs(v_pi_iter - v_pi_direct))), 1e-5)

            checks = metrics["completion_checks"]
            for check_name, passed in checks.items():
                self.assertTrue(passed, f"NB={nb} completion check failed: {check_name}")

            if nb == 10:
                ex = metrics["state_5595_example"]
                self.assertEqual(ex["state_id"], 5595)
                self.assertEqual(ex["greedy_action"], 1)
                self.assertGreater(ex["actions"]["1"]["Q_sa"], ex["actions"]["0"]["Q_sa"])

    def test_phase3_report_links_and_metric_consistency(self) -> None:
        report_path = REPO_ROOT / "labs" / "lab1" / "docs" / "PHASE3.md"
        self.assertTrue(report_path.exists())
        text = report_path.read_text(encoding="utf-8")

        # Every relative Markdown link/image must resolve to an existing file or directory
        link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        links = link_pattern.findall(text)
        self.assertGreater(len(links), 10)
        for target in links:
            if target.startswith(("http://", "https://", "#")):
                continue
            clean_target = target.split("#", 1)[0]
            resolved = (report_path.parent / clean_target).resolve()
            self.assertTrue(resolved.exists(), f"Broken link in PHASE3.md: {target} -> {resolved}")

        # Verify key measured numbers in PHASE3.md match metrics.json
        m10 = json.loads((REPO_ROOT / "labs/lab1/outputs/phase3/nb_10/metrics.json").read_text(encoding="utf-8"))
        m14 = json.loads((REPO_ROOT / "labs/lab1/outputs/phase3/nb_14/metrics.json").read_text(encoding="utf-8"))

        expected_snippets = [
            f"{m10['real_eval']['dp_vi']['mean_return']:.2f}",
            f"{m14['real_eval']['dp_vi']['mean_return']:.2f}",
            f"{m10['benchmarks']['vi']['time_mean_sec']:.3f}",
            f"{m10['benchmarks']['pi_iter']['time_mean_sec']:.3f}",
            f"{m10['benchmarks']['pi_spsolve']['time_mean_sec']:.3f}",
            f"{m14['benchmarks']['vi']['time_mean_sec']:.3f}",
            f"{m14['benchmarks']['pi_iter']['time_mean_sec']:.3f}",
            f"{m14['benchmarks']['pi_spsolve']['time_mean_sec']:.2f}",
            f"{m10['benchmarks']['pi_spsolve']['peak_rss_mb']:.1f} MB",
            f"{m14['benchmarks']['pi_spsolve']['peak_rss_mb']:.1f} MB",
            f"{m10['state_5595_example']['actions']['0']['Q_sa']:.4f}",
            f"{m10['state_5595_example']['actions']['1']['Q_sa']:.4f}",
            "4.1727",
            "2.8777",
        ]
        for snippet in expected_snippets:
            self.assertIn(snippet, text, f"Expected measured value {snippet!r} missing from PHASE3.md")


if __name__ == "__main__":
    unittest.main()
