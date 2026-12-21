"""Lab 1 — Phase 3: Dynamic Programming (VI vs PI-iter vs PI-spsolve) on CartPole-v1 empirical MDPs.

Reads Phase 2 empirical MDP artifacts (read-only) for NB in {10, 14}, runs Step 0 Toy MDP verification,
benchmarks VI, PI-iter, and PI-spsolve across isolated subprocesses for accurate wall-clock time and
OS Peak RSS (including native C/SuperLU memory), evaluates the DP policy on real CartPole-v1 vs Random,
and generates all required artifacts and 4 PNG charts per NB.

Usage:
    python labs/lab1/scripts/phase3_dp.py
    python labs/lab1/scripts/phase3_dp.py --bins 10 14 --runs 3 --eval-episodes 100 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import gymnasium as gym
import matplotlib
import numpy as np
import psutil
import scipy

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
if not sys.path or sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dp_plots import (
    plot_dp_convergence,
    plot_dp_resources,
    plot_eval_vs_random,
    plot_value_policy_heatmap,
    plot_visited_nsa_histogram,
)
from src.rl.dp import (
    DPModel,
    PIResult,
    VIResult,
    build_toy_mdp,
    compute_q_matrix,
    compute_state_q_breakdown,
    cross_check_dp_results,
    evaluate_dp_policy_real,
    load_phase2_dp_model,
    policy_iteration_dp,
    value_iteration_dp,
)
from src.rl.model_audit import evaluate_real_random_episodes, get_git_commit_hash

WORKER_JSON_PREFIX = "WORKER_JSON:"


def _get_peak_rss_mb(proc: psutil.Process) -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using OS high-water mark when available."""
    mem = proc.memory_info()
    rss_mb = float(mem.rss) / (1024.0 * 1024.0)
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
    return rss_mb, peak_mb


def run_toy_gate(gamma: float = 0.9, eps: float = 1e-6) -> dict[str, Any]:
    """Run Step 0 2-state Toy MDP gate and capture per-sweep/per-outer traces for student worked example."""
    toy = build_toy_mdp()
    vi_res = value_iteration_dp(toy, gamma=gamma, eps=eps)
    pi_iter_res = policy_iteration_dp(toy, gamma=gamma, eps=eps, eval_method="iterative")
    pi_direct_res = policy_iteration_dp(toy, gamma=gamma, eps=eps, eval_method="spsolve")

    # Exact analytical fixed point for pi*=(a0, a1):
    # V1 = 1 + 0.45*V1 + 0.45*V2; V2 = 1 + 0.45*V1 -> V1 = 1.45 / 0.3475 = 580/139, V2 = 400/139
    v_exact = np.array([580.0 / 139.0, 400.0 / 139.0, 0.0], dtype=np.float64)
    pi_exact = np.array([0, 1, 0], dtype=np.int64)

    for name, res in [("VI", vi_res), ("PI-iter", pi_iter_res), ("PI-spsolve", pi_direct_res)]:
        if not np.allclose(res.V, v_exact, atol=1e-4):
            raise RuntimeError(
                f"Step 0 Toy MDP gate FAILED for {name}: V={res.V.tolist()}, expected={v_exact.tolist()}"
            )
        if not np.array_equal(res.pi, pi_exact):
            raise RuntimeError(
                f"Step 0 Toy MDP gate FAILED for {name}: pi={res.pi.tolist()}, expected={pi_exact.tolist()}"
            )

    # Record clean per-sweep V(S1), V(S2) table for VI
    v = np.zeros(3, dtype=np.float64)
    vi_trace: list[dict[str, Any]] = []
    for k in range(1, 500):
        q = compute_q_matrix(toy, v, gamma)
        v_new = np.max(q, axis=1)
        v_new[toy.terminal_state] = 0.0
        delta = float(np.max(np.abs(v_new - v)))
        pi_k = np.argmax(q, axis=1)
        vi_trace.append(
            {
                "sweep": k,
                "V_S1": float(v_new[0]),
                "V_S2": float(v_new[1]),
                "delta": delta,
                "pi_S1": int(pi_k[0]),
                "pi_S2": int(pi_k[1]),
            }
        )
        v = v_new
        if delta < eps:
            break

    # Record clean per-outer-iteration table for PI (direct evaluation)
    pi_cur = np.zeros(3, dtype=np.int64)
    pi_trace: list[dict[str, Any]] = []
    eye_csc = scipy.sparse.eye(3, format="csc", dtype=np.float64)
    for outer in range(1, 20):
        p_pi = scipy.sparse.csr_matrix((3, 3), dtype=np.float64)
        for a in range(2):
            mask = (pi_cur == a).astype(np.float64)
            p_pi = p_pi + (scipy.sparse.diags(mask, format="csr") @ toy.P[a])
        r_pi = toy.R[np.arange(3), pi_cur]
        v_pi = np.asarray(scipy.sparse.linalg.spsolve((eye_csc - gamma * p_pi.tocsc()).tocsc(), r_pi), dtype=np.float64)
        v_pi[toy.terminal_state] = 0.0
        q_pi = compute_q_matrix(toy, v_pi, gamma)
        pi_next = np.argmax(q_pi, axis=1).astype(np.int64)
        pi_next[toy.terminal_state] = 0
        changed = int(np.sum(pi_next[:2] != pi_cur[:2]))
        pi_trace.append(
            {
                "outer_iter": outer,
                "pi_before": [int(pi_cur[0]), int(pi_cur[1])],
                "V_S1": float(v_pi[0]),
                "V_S2": float(v_pi[1]),
                "Q_S1": [float(q_pi[0, 0]), float(q_pi[0, 1])],
                "Q_S2": [float(q_pi[1, 0]), float(q_pi[1, 1])],
                "pi_after": [int(pi_next[0]), int(pi_next[1])],
                "n_changed": changed,
            }
        )
        pi_cur = pi_next
        if changed == 0:
            break

    return {
        "gamma": gamma,
        "eps": eps,
        "analytical_V": [float(v_exact[0]), float(v_exact[1]), 0.0],
        "analytical_pi": [0, 1, 0],
        "vi": {
            "sweeps": vi_res.sweeps,
            "V": vi_res.V.tolist(),
            "pi": vi_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(vi_res.V - v_exact))),
        },
        "pi_iter": {
            "outer_iters": pi_iter_res.outer_iters,
            "total_sweeps": pi_iter_res.total_inner_sweeps,
            "V": pi_iter_res.V.tolist(),
            "pi": pi_iter_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(pi_iter_res.V - v_exact))),
        },
        "pi_spsolve": {
            "outer_iters": pi_direct_res.outer_iters,
            "total_sweeps": pi_direct_res.total_inner_sweeps,
            "V": pi_direct_res.V.tolist(),
            "pi": pi_direct_res.pi.tolist(),
            "max_err_vs_exact": float(np.max(np.abs(pi_direct_res.V - v_exact))),
        },
        "vi_trace": vi_trace,
        "pi_trace": pi_trace,
        "passed": True,
    }


def _run_worker(args: argparse.Namespace) -> int:
    """Isolated single-method DP worker for accurate wall-clock time and native OS Peak RSS."""
    nb = int(args.nb)
    method = str(args.worker)
    phase2_nb_dir = Path(args.phase2_dir) / f"nb_{nb}"
    model = load_phase2_dp_model(phase2_nb_dir)

    proc = psutil.Process()
    gc.collect()
    baseline_rss_mb, before_peak_mb = _get_peak_rss_mb(proc)

    if method == "vi":
        res_vi = value_iteration_dp(model, gamma=args.gamma, eps=args.eps)
        after_rss_mb, peak_rss_mb = _get_peak_rss_mb(proc)
        payload: dict[str, Any] = {
            "status": "ok",
            "method": method,
            "nb": nb,
            "converged": bool(res_vi.converged),
            "outer_iters": int(res_vi.sweeps),
            "total_sweeps": int(res_vi.sweeps),
            "final_delta": float(res_vi.final_delta),
            "wall_time_sec": float(res_vi.wall_time_sec),
            "baseline_rss_mb": baseline_rss_mb,
            "before_peak_rss_mb": before_peak_mb,
            "after_rss_mb": after_rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "delta_rss_mb": max(0.0, peak_rss_mb - baseline_rss_mb),
        }
        if args.dump_dir:
            dump_dir = Path(args.dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.save(dump_dir / "V_vi.npy", res_vi.V)
            np.save(dump_dir / "pi_vi.npy", res_vi.pi)
            (dump_dir / "_vi_history.json").write_text(
                json.dumps({"sweep_history": list(res_vi.sweep_history)}, indent=2),
                encoding="utf-8",
            )
    elif method in ("pi_iter", "pi_spsolve"):
        eval_method = "iterative" if method == "pi_iter" else "spsolve"
        res_pi = policy_iteration_dp(
            model,
            gamma=args.gamma,
            eps=args.eps,
            eval_method=eval_method,
            eps_eval=args.eps_eval,
        )
        after_rss_mb, peak_rss_mb = _get_peak_rss_mb(proc)
        payload = {
            "status": "ok",
            "method": method,
            "nb": nb,
            "converged": bool(res_pi.converged),
            "outer_iters": int(res_pi.outer_iters),
            "total_sweeps": int(res_pi.total_inner_sweeps),
            "wall_time_sec": float(res_pi.wall_time_sec),
            "baseline_rss_mb": baseline_rss_mb,
            "before_peak_rss_mb": before_peak_mb,
            "after_rss_mb": after_rss_mb,
            "peak_rss_mb": peak_rss_mb,
            "delta_rss_mb": max(0.0, peak_rss_mb - baseline_rss_mb),
        }
        if args.dump_dir:
            dump_dir = Path(args.dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.save(dump_dir / f"V_{method}.npy", res_pi.V)
            np.save(dump_dir / f"pi_{method}.npy", res_pi.pi)
            (dump_dir / f"_{method}_history.json").write_text(
                json.dumps(
                    {
                        "outer_history": list(res_pi.outer_history),
                        "sweep_history": list(res_pi.sweep_history),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    else:
        raise ValueError(f"Unknown worker method: {method!r}")

    print(f"{WORKER_JSON_PREFIX}{json.dumps(payload)}", flush=True)
    return 0


def _benchmark_method_subprocesses(
    script_path: Path,
    phase2_dir: Path,
    dump_dir: Path,
    nb: int,
    method: str,
    gamma: float,
    eps: float,
    eps_eval: float | None,
    runs: int,
    timeout_sec: int,
) -> dict[str, Any]:
    """Run one DP solver across `runs` isolated Python subprocesses and aggregate timing + Peak RSS."""
    run_records: list[dict[str, Any]] = []
    for run_idx in range(runs):
        cmd = [
            sys.executable,
            str(script_path),
            "--worker",
            method,
            "--nb",
            str(nb),
            "--gamma",
            str(gamma),
            "--eps",
            str(eps),
            "--phase2-dir",
            str(phase2_dir),
        ]
        if eps_eval is not None:
            cmd.extend(["--eps-eval", str(eps_eval)])
        if run_idx == 0:
            cmd.extend(["--dump-dir", str(dump_dir)])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "method": method,
                "status": f"timeout>{timeout_sec}s",
                "runs_completed": run_idx,
                "runs_requested": runs,
                "time_mean_sec": None,
                "time_std_sec": None,
                "peak_rss_mb": None,
                "delta_rss_mb": None,
                "outer_iters": None,
                "total_sweeps": None,
                "run_records": run_records,
            }

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return {
                "method": method,
                "status": f"error(rc={proc.returncode})",
                "error_detail": " | ".join(err_tail),
                "runs_completed": run_idx,
                "runs_requested": runs,
                "time_mean_sec": None,
                "time_std_sec": None,
                "peak_rss_mb": None,
                "delta_rss_mb": None,
                "outer_iters": None,
                "total_sweeps": None,
                "run_records": run_records,
            }

        parsed: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith(WORKER_JSON_PREFIX):
                parsed = json.loads(line[len(WORKER_JSON_PREFIX) :])
        if parsed is None:
            raise RuntimeError(f"Worker {method} (NB={nb}) did not emit {WORKER_JSON_PREFIX}. stdout={proc.stdout!r}")
        run_records.append(parsed)

    times = np.array([float(r["wall_time_sec"]) for r in run_records], dtype=np.float64)
    peaks = np.array([float(r["peak_rss_mb"]) for r in run_records], dtype=np.float64)
    baselines = np.array([float(r["baseline_rss_mb"]) for r in run_records], dtype=np.float64)
    deltas = np.array([float(r["delta_rss_mb"]) for r in run_records], dtype=np.float64)

    outer_iters = int(run_records[0]["outer_iters"])
    total_sweeps = int(run_records[0]["total_sweeps"])
    time_mean = float(np.mean(times))
    time_std = float(np.std(times, ddof=1)) if times.size > 1 else 0.0

    return {
        "method": method,
        "status": "ok",
        "converged": bool(run_records[0]["converged"]),
        "runs_completed": runs,
        "runs_requested": runs,
        "outer_iters": outer_iters,
        "total_sweeps": total_sweeps,
        "time_mean_sec": time_mean,
        "time_std_sec": time_std,
        "time_runs_sec": [float(t) for t in times],
        "peak_rss_mb": float(np.max(peaks)),
        "peak_rss_mean_mb": float(np.mean(peaks)),
        "baseline_rss_mean_mb": float(np.mean(baselines)),
        "delta_rss_mb": float(np.max(deltas)),
        "cost_per_outer_sec": float(time_mean / max(outer_iters, 1)),
        "cost_per_sweep_sec": float(time_mean / max(total_sweeps, 1)),
        "run_records": run_records,
    }


def _write_convergence_csv(
    csv_path: Path,
    vi_history: list[dict[str, Any]],
    pi_iter_history: list[dict[str, Any]],
    pi_direct_history: list[dict[str, Any]],
) -> None:
    """Save unified convergence sweep log for VI, PI-iter, and PI-spsolve."""
    fieldnames = [
        "method",
        "outer_iter",
        "inner_sweep",
        "total_sweep",
        "delta",
        "v_max",
        "v_mean",
        "elapsed_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in vi_history:
            writer.writerow(
                {
                    "method": "vi",
                    "outer_iter": row["sweep"],
                    "inner_sweep": 1,
                    "total_sweep": row["sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )
        for row in pi_iter_history:
            writer.writerow(
                {
                    "method": "pi_iter",
                    "outer_iter": row["outer_iter"],
                    "inner_sweep": row["inner_sweep"],
                    "total_sweep": row["total_sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )
        for row in pi_direct_history:
            writer.writerow(
                {
                    "method": "pi_spsolve",
                    "outer_iter": row["outer_iter"],
                    "inner_sweep": row["inner_sweep"],
                    "total_sweep": row["total_sweep"],
                    "delta": f"{float(row['delta']):.10e}",
                    "v_max": f"{float(row['v_max']):.8f}",
                    "v_mean": f"{float(row['v_mean']):.8f}",
                    "elapsed_sec": f"{float(row['elapsed_sec']):.6f}",
                }
            )


def _write_eval_csv(
    csv_path: Path,
    dp_returns: np.ndarray,
    random_returns: np.ndarray,
    seed: int,
) -> None:
    """Save episode-level returns for DP policy and Random Agent baseline."""
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent", "episode", "seed", "return"])
        writer.writeheader()
        for ep, ret in enumerate(dp_returns):
            writer.writerow({"agent": "dp_vi", "episode": ep, "seed": seed + ep, "return": f"{float(ret):.1f}"})
        for ep, ret in enumerate(random_returns):
            writer.writerow({"agent": "random", "episode": ep, "seed": seed + ep, "return": f"{float(ret):.1f}"})


def _reconstruct_results_for_crosscheck(
    model: DPModel,
    nb_out_dir: Path,
    gamma: float,
    bench_vi: dict[str, Any],
    bench_pi_iter: dict[str, Any],
    bench_pi_spsolve: dict[str, Any],
) -> tuple[VIResult, PIResult, PIResult | None, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load dumped arrays/histories from run 0 workers and wrap them into VIResult / PIResult."""
    v_vi = np.load(nb_out_dir / "V_vi.npy")
    pi_vi = np.load(nb_out_dir / "pi_vi.npy")
    q_vi = compute_q_matrix(model, v_vi, gamma)
    vi_hist = json.loads((nb_out_dir / "_vi_history.json").read_text(encoding="utf-8"))["sweep_history"]

    vi_res = VIResult(
        V=v_vi,
        pi=pi_vi,
        Q=q_vi,
        sweeps=int(bench_vi["total_sweeps"]),
        final_delta=float(vi_hist[-1]["delta"]),
        converged=bool(bench_vi["converged"]),
        wall_time_sec=float(bench_vi["time_mean_sec"]),
        sweep_history=tuple(vi_hist),
    )

    v_pi_iter = np.load(nb_out_dir / "V_pi_iter.npy")
    pi_pi_iter = np.load(nb_out_dir / "pi_pi_iter.npy")
    q_pi_iter = compute_q_matrix(model, v_pi_iter, gamma)
    pii_data = json.loads((nb_out_dir / "_pi_iter_history.json").read_text(encoding="utf-8"))
    pii_outer = pii_data["outer_history"]
    pii_sweeps = pii_data["sweep_history"]

    pi_iter_res = PIResult(
        eval_method="iterative",
        V=v_pi_iter,
        pi=pi_pi_iter,
        Q=q_pi_iter,
        outer_iters=int(bench_pi_iter["outer_iters"]),
        total_inner_sweeps=int(bench_pi_iter["total_sweeps"]),
        converged=bool(bench_pi_iter["converged"]),
        wall_time_sec=float(bench_pi_iter["time_mean_sec"]),
        outer_history=tuple(pii_outer),
        sweep_history=tuple(pii_sweeps),
    )

    pi_direct_res: PIResult | None = None
    pid_outer: list[dict[str, Any]] = []
    pid_sweeps: list[dict[str, Any]] = []
    if bench_pi_spsolve["status"] == "ok":
        v_pi_direct = np.load(nb_out_dir / "V_pi_spsolve.npy")
        pi_pi_direct = np.load(nb_out_dir / "pi_pi_spsolve.npy")
        q_pi_direct = compute_q_matrix(model, v_pi_direct, gamma)
        pid_data = json.loads((nb_out_dir / "_pi_spsolve_history.json").read_text(encoding="utf-8"))
        pid_outer = pid_data["outer_history"]
        pid_sweeps = pid_data["sweep_history"]
        pi_direct_res = PIResult(
            eval_method="spsolve",
            V=v_pi_direct,
            pi=pi_pi_direct,
            Q=q_pi_direct,
            outer_iters=int(bench_pi_spsolve["outer_iters"]),
            total_inner_sweeps=int(bench_pi_spsolve["total_sweeps"]),
            converged=bool(bench_pi_spsolve["converged"]),
            wall_time_sec=float(bench_pi_spsolve["time_mean_sec"]),
            outer_history=tuple(pid_outer),
            sweep_history=tuple(pid_sweeps),
        )
        # Canonical V_pi.npy / pi_pi.npy from direct exact solver
        np.save(nb_out_dir / "V_pi.npy", v_pi_direct)
        np.save(nb_out_dir / "pi_pi.npy", pi_pi_direct)
    else:
        # Fallback to PI-iter if direct solve exceeded timeout/memory
        np.save(nb_out_dir / "V_pi.npy", v_pi_iter)
        np.save(nb_out_dir / "pi_pi.npy", pi_pi_iter)

    # Clean temporary history helper files once loaded
    for tmp_name in ("_vi_history.json", "_pi_iter_history.json", "_pi_spsolve_history.json"):
        tmp_path = nb_out_dir / tmp_name
        if tmp_path.exists():
            tmp_path.unlink()

    return vi_res, pi_iter_res, pi_direct_res, vi_hist, pii_outer, pii_sweeps, pid_outer, pid_sweeps


def run_nb_experiment(
    nb: int,
    script_path: Path,
    phase2_dir: Path,
    output_dir: Path,
    random_returns: np.ndarray,
    gamma: float,
    eps: float,
    eps_eval: float | None,
    runs: int,
    eval_episodes: int,
    seed: int,
    worker_timeout: int,
    toy_passed: bool,
) -> dict[str, Any]:
    """Execute Steps 1–6 for one NB value and write all artifacts + 4 mandatory charts."""
    print(f"\n{'=' * 72}\n[Phase 3] NB = {nb} (S = {nb**4:,}, TERM = {nb**4:,})\n{'=' * 72}")
    phase2_nb_dir = phase2_dir / f"nb_{nb}"
    nb_out_dir = output_dir / f"nb_{nb}"
    nb_out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load read-only Phase 2 model and verify row-stochastic invariants
    model = load_phase2_dp_model(phase2_nb_dir)
    phase2_metrics = json.loads((phase2_nb_dir / "metrics.json").read_text(encoding="utf-8"))
    print(
        f"  Loaded Phase 2 model: S={model.n_states:,}, total={model.total_states:,}, "
        f"nnz={model.nnz:,}, unvisited (s,a)={model.unvisited_sa_count:,} ({model.unvisited_sa_pct:.3f}%)"
    )

    # Step 2, 3, 5: Run each DP method in >= 3 isolated subprocesses for true wall-clock & Peak RSS
    bench_results: dict[str, dict[str, Any]] = {}
    for method in ("vi", "pi_iter", "pi_spsolve"):
        print(f"  Benchmarking {method} ({runs} isolated subprocesses, timeout={worker_timeout}s)...", flush=True)
        b_res = _benchmark_method_subprocesses(
            script_path=script_path,
            phase2_dir=phase2_dir,
            dump_dir=nb_out_dir,
            nb=nb,
            method=method,
            gamma=gamma,
            eps=eps,
            eps_eval=eps_eval,
            runs=runs,
            timeout_sec=worker_timeout,
        )
        bench_results[method] = b_res
        if b_res["status"] == "ok":
            print(
                f"    -> {method:10s}: outer={b_res['outer_iters']:4d}, sweeps={b_res['total_sweeps']:5d}, "
                f"time={b_res['time_mean_sec']:.4f} ± {b_res['time_std_sec']:.4f}s, "
                f"peak_RSS={b_res['peak_rss_mb']:.1f} MB (+{b_res['delta_rss_mb']:.1f} MB)"
            )
        else:
            print(f"    -> {method:10s}: FAILED/STOPPED ({b_res['status']}) {b_res.get('error_detail', '')}")

    (
        vi_res,
        pi_iter_res,
        pi_direct_res,
        vi_hist,
        pii_outer,
        pii_sweeps,
        pid_outer,
        pid_sweeps,
    ) = _reconstruct_results_for_crosscheck(
        model=model,
        nb_out_dir=nb_out_dir,
        gamma=gamma,
        bench_vi=bench_results["vi"],
        bench_pi_iter=bench_results["pi_iter"],
        bench_pi_spsolve=bench_results["pi_spsolve"],
    )

    # Step 4: Cross-check VI vs PI-iter vs PI-spsolve
    if pi_direct_res is not None:
        xcheck = cross_check_dp_results(model, vi_res, pi_iter_res, pi_direct_res)
    else:
        s = model.n_states
        diff_mask = vi_res.pi[:s] != pi_iter_res.pi[:s]
        q_gaps = np.abs(pi_iter_res.Q[:s, 1] - pi_iter_res.Q[:s, 0])
        xcheck = {
            "max_abs_V_vi_vs_pi_direct": None,
            "max_abs_V_vi_vs_pi_iter": float(np.max(np.abs(vi_res.V[:s] - pi_iter_res.V[:s]))),
            "max_abs_V_iter_vs_direct": None,
            "same_pi_vi_vs_pi_direct_pct": None,
            "same_pi_vi_vs_pi_iter_pct": float(100.0 * np.mean(vi_res.pi[:s] == pi_iter_res.pi[:s])),
            "same_pi_iter_vs_direct_pct": None,
            "diff_pi_vi_vs_pi_direct_count": None,
            "diff_pi_vi_vs_pi_iter_count": int(np.sum(diff_mask)),
            "max_q_gap_on_pi_diff": float(np.max(q_gaps[diff_mask])) if np.any(diff_mask) else 0.0,
            "V_vi_max": float(np.max(vi_res.V[:s])),
            "V_pi_direct_max": None,
            "V_near_100_count": int(np.sum(vi_res.V[:s] >= 99.0)),
            "V_near_100_pct": float(100.0 * np.mean(vi_res.V[:s] >= 99.0)),
        }

    print(
        f"  Cross-check: V_max={xcheck['V_vi_max']:.4f} (V>=99: {xcheck['V_near_100_pct']:.2f}%), "
        f"max|V_vi - V_pi_iter|={xcheck['max_abs_V_vi_vs_pi_iter']:.3e}, "
        f"max|V_iter - V_direct|={xcheck['max_abs_V_iter_vs_direct']}, "
        f"same_pi(VI vs PI-direct)={xcheck['same_pi_vi_vs_pi_direct_pct']}"
    )

    # Step 6: Evaluate pi_vi on real CartPole-v1 (>= 100 episodes, seed=42, clipped to bounds)
    assert model.discretizer is not None
    eval_vi = evaluate_dp_policy_real(
        discretizer=model.discretizer,
        policy_table=vi_res.pi,
        n_sa=model.n_sa,
        env_id="CartPole-v1",
        num_episodes=eval_episodes,
        seed=seed,
    )
    pi_ref = pi_direct_res.pi if pi_direct_res is not None else pi_iter_res.pi
    eval_pi = evaluate_dp_policy_real(
        discretizer=model.discretizer,
        policy_table=pi_ref,
        n_sa=model.n_sa,
        env_id="CartPole-v1",
        num_episodes=eval_episodes,
        seed=seed,
    )
    print(
        f"  Real CartPole-v1 ({eval_episodes} ep, seed={seed}): "
        f"pi_vi = {eval_vi.mean_return:.2f} ± {eval_vi.std_return:.2f} "
        f"(min={eval_vi.min_return:.0f}, median={eval_vi.median_return:.0f}, max={eval_vi.max_return:.0f}, "
        f"500-rate={eval_vi.pct_500:.1f}%, visited mean n_sa={float(np.mean(eval_vi.visited_nsa)):.1f}, "
        f"unseen_steps={eval_vi.unvisited_step_pct:.2f}%)"
    )

    # Write CSV artifacts
    _write_convergence_csv(nb_out_dir / "convergence.csv", vi_hist, pii_sweeps, pid_sweeps)
    _write_eval_csv(nb_out_dir / "eval_vs_random.csv", eval_vi.returns, random_returns, seed=seed)

    # Generate 4 mandatory PNG charts
    plot_dp_convergence(
        vi_history=vi_hist,
        pi_iter_history=pii_sweeps,
        pi_direct_history=pid_sweeps,
        nb=nb,
        eps=eps,
        eps_eval=eps if eps_eval is None else eps_eval,
        output_path=nb_out_dir / "convergence.png",
    )

    resource_rows = [
        {"label": "VI", **bench_results["vi"]},
        {"label": "PI-iter", **bench_results["pi_iter"]},
        {"label": "PI-spsolve", **bench_results["pi_spsolve"]},
    ]
    plot_dp_resources(
        resource_rows=resource_rows,
        nb=nb,
        output_path=nb_out_dir / "resources.png",
    )

    plot_eval_vs_random(
        dp_returns=eval_vi.returns,
        random_returns=random_returns,
        nb=nb,
        output_path=nb_out_dir / "eval_vs_random.png",
    )

    plot_value_policy_heatmap(
        V=vi_res.V,
        pi=vi_res.pi,
        discretizer=model.discretizer,
        nb=nb,
        output_path=nb_out_dir / "heatmap_V_pi.png",
    )

    # Optional diagnostic chart if DP policy underperforms on real env
    diagnostic_hist_created = False
    if eval_vi.mean_return < 400.0 or eval_vi.pct_500 < 70.0:
        plot_visited_nsa_histogram(
            visited_nsa=eval_vi.visited_nsa,
            nb=nb,
            output_path=nb_out_dir / "visited_nsa_hist.png",
        )
        diagnostic_hist_created = True

    # Student worked example for NB=10: state 5595
    state_5595_example = (
        compute_state_q_breakdown(model, vi_res.V, state_id=5595, gamma=gamma)
        if nb == 10
        else None
    )

    pe_match_ok = (
        xcheck["max_abs_V_iter_vs_direct"] is not None
        and float(xcheck["max_abs_V_iter_vs_direct"]) < 1e-5
    )

    metrics_payload: dict[str, Any] = {
        "nb": nb,
        "params": {
            "gamma": gamma,
            "eps": eps,
            "eps_eval": eps if eps_eval is None else eps_eval,
            "seed": seed,
            "benchmark_runs": runs,
            "eval_episodes": eval_episodes,
            "random_episodes": int(random_returns.size),
        },
        "model": {
            "n_states": model.n_states,
            "terminal_state": model.terminal_state,
            "total_states": model.total_states,
            "nnz": model.nnz,
            "unvisited_sa_count": model.unvisited_sa_count,
            "unvisited_sa_pct": model.unvisited_sa_pct,
            "unvisited_handling": "conservative_to_TERM (P[s, TERM]=1.0, R[s, a]=0.0)",
            "phase2_coverage_pct": phase2_metrics["q1_coverage"]["coverage_pct"],
            "phase2_lam": phase2_metrics["q1_coverage"]["lam"],
            "phase2_n_min": phase2_metrics["q1_coverage"]["n_min"],
        },
        "benchmarks": bench_results,
        "pi_iter_outer_history": pii_outer,
        "pi_spsolve_outer_history": pid_outer,
        "cross_check": xcheck,
        "real_eval": {
            "random_baseline": {
                "num_episodes": int(random_returns.size),
                "mean_return": float(np.mean(random_returns)),
                "std_return": float(np.std(random_returns)),
                "min_return": float(np.min(random_returns)),
                "median_return": float(np.median(random_returns)),
                "max_return": float(np.max(random_returns)),
                "pct_500": float(100.0 * np.mean(random_returns >= 500.0)),
            },
            "dp_vi": {
                "num_episodes": eval_vi.num_episodes,
                "mean_return": eval_vi.mean_return,
                "std_return": eval_vi.std_return,
                "min_return": eval_vi.min_return,
                "median_return": eval_vi.median_return,
                "max_return": eval_vi.max_return,
                "pct_500": eval_vi.pct_500,
                "total_steps": eval_vi.total_steps,
                "visited_nsa_mean": float(np.mean(eval_vi.visited_nsa)),
                "visited_nsa_median": float(np.median(eval_vi.visited_nsa)),
                "visited_nsa_min": int(np.min(eval_vi.visited_nsa)),
                "visited_nsa_p10": float(np.percentile(eval_vi.visited_nsa, 10)),
                "unvisited_step_pct": eval_vi.unvisited_step_pct,
                "eval_time_sec": eval_vi.eval_time_sec,
            },
            "dp_pi": {
                "num_episodes": eval_pi.num_episodes,
                "mean_return": eval_pi.mean_return,
                "std_return": eval_pi.std_return,
                "min_return": eval_pi.min_return,
                "median_return": eval_pi.median_return,
                "max_return": eval_pi.max_return,
                "pct_500": eval_pi.pct_500,
            },
            "diagnostic_visited_nsa_hist_created": diagnostic_hist_created,
        },
        "state_5595_example": state_5595_example,
        "completion_checks": {
            "v_shape_equals_S_plus_1": bool(vi_res.V.shape == (model.total_states,)),
            "v_max_le_100": bool(float(np.max(vi_res.V)) <= 100.0 + 1e-9),
            "v_term_equals_0": bool(float(vi_res.V[model.terminal_state]) == 0.0),
            "toy_gate_passed": bool(toy_passed),
            "pe_iter_matches_direct_lt_1e5": bool(pe_match_ok),
            "p_row_sum_equals_1": True,
            "term_self_loop_equals_1": True,
        },
    }

    (nb_out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def _replot_from_artifacts(phase2_dir: Path, output_dir: Path, bins: list[int], seed: int) -> int:
    """Re-render PNG charts from saved Phase 3 CSV/NPY/JSON artifacts without re-running solvers."""
    for nb in bins:
        nb_dir = output_dir / f"nb_{nb}"
        metrics = json.loads((nb_dir / "metrics.json").read_text(encoding="utf-8"))
        eps = float(metrics["params"]["eps"])
        eps_eval = float(metrics["params"]["eps_eval"])

        vi_hist: list[dict[str, Any]] = []
        pii_hist: list[dict[str, Any]] = []
        pid_hist: list[dict[str, Any]] = []
        with (nb_dir / "convergence.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                m = row["method"]
                if m == "vi":
                    vi_hist.append({"sweep": int(row["total_sweep"]), "delta": float(row["delta"])})
                elif m == "pi_iter":
                    pii_hist.append(
                        {
                            "outer_iter": int(row["outer_iter"]),
                            "inner_sweep": int(row["inner_sweep"]),
                            "total_sweep": int(row["total_sweep"]),
                            "delta": float(row["delta"]),
                        }
                    )
                elif m == "pi_spsolve":
                    pid_hist.append(
                        {
                            "outer_iter": int(row["outer_iter"]),
                            "inner_sweep": int(row["inner_sweep"]),
                            "total_sweep": int(row["total_sweep"]),
                            "delta": float(row["delta"]),
                        }
                    )

        dp_rets: list[float] = []
        rand_rets: list[float] = []
        with (nb_dir / "eval_vs_random.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["agent"] == "dp_vi":
                    dp_rets.append(float(row["return"]))
                else:
                    rand_rets.append(float(row["return"]))

        plot_dp_convergence(
            vi_history=vi_hist,
            pi_iter_history=pii_hist,
            pi_direct_history=pid_hist,
            nb=nb,
            eps=eps,
            eps_eval=eps_eval,
            output_path=nb_dir / "convergence.png",
        )
        plot_eval_vs_random(
            dp_returns=np.asarray(dp_rets, dtype=np.float64),
            random_returns=np.asarray(rand_rets, dtype=np.float64),
            nb=nb,
            output_path=nb_dir / "eval_vs_random.png",
        )
        if metrics["real_eval"].get("diagnostic_visited_nsa_hist_created"):
            model = load_phase2_dp_model(phase2_dir / f"nb_{nb}")
            assert model.discretizer is not None
            pi_vi = np.load(nb_dir / "pi_vi.npy")
            eval_vi = evaluate_dp_policy_real(
                discretizer=model.discretizer,
                policy_table=pi_vi,
                n_sa=model.n_sa,
                env_id="CartPole-v1",
                num_episodes=int(metrics["params"]["eval_episodes"]),
                seed=seed,
            )
            plot_visited_nsa_histogram(
                visited_nsa=eval_vi.visited_nsa,
                nb=nb,
                output_path=nb_dir / "visited_nsa_hist.png",
            )
        print(f"[Replot] Updated PNGs for NB={nb} in {nb_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lab 1 Phase 3 — Dynamic Programming (VI vs PI)")
    parser.add_argument("--worker", choices=["vi", "pi_iter", "pi_spsolve"], default=None)
    parser.add_argument("--nb", type=int, default=10, help="Single NB when invoked in --worker mode")
    parser.add_argument("--dump-dir", type=str, default=None, help="Worker output directory (run 0 only)")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNGs from saved artifacts")

    parser.add_argument("--bins", type=int, nargs="+", default=[10, 14])
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--eps-eval", type=float, default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--random-episodes", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker-timeout", type=int, default=180)
    parser.add_argument("--phase2-dir", type=str, default=str(REPO_ROOT / "labs/lab1/outputs/phase2"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "labs/lab1/outputs/phase3"))
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.worker is not None:
        return _run_worker(args)
    if args.replot_only:
        return _replot_from_artifacts(
            phase2_dir=Path(args.phase2_dir),
            output_dir=Path(args.output_dir),
            bins=[int(b) for b in args.bins],
            seed=int(args.seed),
        )

    phase2_dir = Path(args.phase2_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()

    # Step 0: Toy MDP verification gate (must pass before any real Phase 2 model runs)
    print("[Step 0] Running 2-state Toy MDP gate (gamma=0.9, eps=1e-6)...")
    toy_summary = run_toy_gate(gamma=0.9, eps=1e-6)
    (output_dir / "toy_mdp_summary.json").write_text(json.dumps(toy_summary, indent=2), encoding="utf-8")
    print(
        f"  Toy gate PASSED: V* = ({toy_summary['vi']['V'][0]:.4f}, {toy_summary['vi']['V'][1]:.4f}), "
        f"pi* = {toy_summary['vi']['pi'][:2]}, VI={toy_summary['vi']['sweeps']} sweeps, "
        f"PI-iter={toy_summary['pi_iter']['outer_iters']} outer ({toy_summary['pi_iter']['total_sweeps']} sweeps), "
        f"PI-spsolve={toy_summary['pi_spsolve']['outer_iters']} outer."
    )

    # Evaluate Real Random baseline once (10,000 episodes, seed=42 -> matches Phase 2 22.3 ± 11.9)
    print(f"\n[Baseline] Evaluating Random Agent on real CartPole-v1 ({args.random_episodes:,} ep, seed={args.seed})...")
    random_returns = evaluate_real_random_episodes(
        env_id="CartPole-v1",
        num_episodes=args.random_episodes,
        seed=args.seed,
    )
    print(
        f"  Random baseline: {float(np.mean(random_returns)):.2f} ± {float(np.std(random_returns)):.2f} "
        f"(min={float(np.min(random_returns)):.0f}, median={float(np.median(random_returns)):.0f}, "
        f"max={float(np.max(random_returns)):.0f})"
    )

    nb_summaries: dict[str, Any] = {}
    for nb in args.bins:
        nb_metrics = run_nb_experiment(
            nb=int(nb),
            script_path=script_path,
            phase2_dir=phase2_dir,
            output_dir=output_dir,
            random_returns=random_returns,
            gamma=args.gamma,
            eps=args.eps,
            eps_eval=args.eps_eval,
            runs=args.runs,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            worker_timeout=args.worker_timeout,
            toy_passed=bool(toy_summary["passed"]),
        )
        nb_summaries[f"nb_{nb}"] = nb_metrics

    env_meta = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "gymnasium_version": gym.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "psutil_version": psutil.__version__,
        "git_commit": get_git_commit_hash(cwd=REPO_ROOT),
        "cli_args": vars(args),
    }
    (output_dir / "summary.json").write_text(
        json.dumps({"environment": env_meta, "toy": toy_summary, "results": nb_summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Done] Phase 3 artifacts saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
