import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")                                             # -> backend vẽ ra file ảnh (không mở cửa sổ GUI)
import matplotlib.pyplot as plt
import numpy as np

# Cho phép import các module ML Pipeline từ `labs/lab2/scripts/` và `root/src/config.py`
SCRIPTS_DIR = Path(__file__).resolve().parents[1]                 # -> Path(".../labs/lab2/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from algorithm import epsilon_greedy
from config import LAB2_ROOT
from eval import evaluate_policy
from inference import run_episode
from model import QTable
from src.config import DEFAULT_SEED, set_seed
from visualization import moving_average, plot_q_policy_heatmap, print_policy_grid

OUT_DIR = LAB2_ROOT / "outputs" / "monte_carlo_experiments"       # -> Path lưu CSV, model tốt nhất và 3 ảnh PNG

# Danh sách 5 cấu hình thí nghiệm Monte Carlo Control (từ cấu hình MONTE_SCRATH ban đầu -> tối ưu)
EXPERIMENTS: list[dict[str, Any]] = [
    {
        "name": "E1_scratch_every_visit",
        "label": "E1: Every-Visit (a=0.1, eps=0.1, 10k)",
        "first_visit": False,
        "sample_avg": False,
        "alpha": 0.1,
        "gamma": 0.99,
        "eps_start": 0.1,
        "eps_min": 0.1,
        "eps_decay": 1.0,
        "n_episodes": 10_000,
    },
    {
        "name": "E2_every_visit_tuned",
        "label": "E2: Every-Visit (a=0.01, eps 1->0.05, 10k)",
        "first_visit": False,
        "sample_avg": False,
        "alpha": 0.01,
        "gamma": 0.99,
        "eps_start": 1.0,
        "eps_min": 0.05,
        "eps_decay": 0.9997,
        "n_episodes": 10_000,
    },
    {
        "name": "E3_first_visit_10k",
        "label": "E3: First-Visit (a=0.01, eps 1->0.05, 10k)",
        "first_visit": True,
        "sample_avg": False,
        "alpha": 0.01,
        "gamma": 0.99,
        "eps_start": 1.0,
        "eps_min": 0.05,
        "eps_decay": 0.9997,
        "n_episodes": 10_000,
    },
    {
        "name": "E4_first_visit_25k",
        "label": "E4: First-Visit (a=0.01, eps 1->0.05, 25k)",
        "first_visit": True,
        "sample_avg": False,
        "alpha": 0.01,
        "gamma": 0.99,
        "eps_start": 1.0,
        "eps_min": 0.05,
        "eps_decay": 0.99985,
        "n_episodes": 25_000,
    },
    {
        "name": "E5_first_visit_sample_avg_25k",
        "label": "E5: First-Visit (1/N, eps 1->0.05, 25k)",
        "first_visit": True,
        "sample_avg": True,
        "alpha": 0.0,
        "gamma": 0.99,
        "eps_start": 1.0,
        "eps_min": 0.05,
        "eps_decay": 0.99985,
        "n_episodes": 25_000,
    },
]


def train_monte_carlo(
    env: gym.Env,
    n_episodes: int = 10_000,
    alpha: float = 0.01,
    gamma: float = 0.99,
    eps_start: float = 1.0,
    eps_min: float = 0.05,
    eps_decay: float = 0.9997,
    first_visit: bool = True,
    sample_avg: bool = False,
    seed: int = DEFAULT_SEED,
) -> tuple[QTable, np.ndarray, float]:
    """Huấn luyện Monte Carlo Control (First-Visit hoặc Every-Visit) trên môi trường rời rạc.

    Sử dụng trực tiếp ``QTable`` (``q[s, a]``) và ``epsilon_greedy`` lấy ``RNG`` từ ``root/src/config.py``.

    :param env: Môi trường Gymnasium (vd ``FrozenLake-v1``).
    :type env: gym.Env
    :param n_episodes: Số episode huấn luyện.
    :type n_episodes: int
    :param alpha: Tốc độ học cố định (bỏ qua nếu ``sample_avg=True``).
    :type alpha: float
    :param gamma: Hệ số chiết khấu return ``G_t``.
    :type gamma: float
    :param eps_start: Giá trị ``epsilon`` ban đầu.
    :type eps_start: float
    :param eps_min: Ngưỡng dưới của ``epsilon``.
    :type eps_min: float
    :param eps_decay: Hệ số nhân giảm ``epsilon`` sau mỗi episode.
    :type eps_decay: float
    :param first_visit: ``True`` = First-Visit MC (tránh đếm lặp vòng lặp); ``False`` = Every-Visit MC.
    :type first_visit: bool
    :param sample_avg: ``True`` = dùng bước học trung bình mẫu ``1 / N(s, a)``; ``False`` = dùng ``alpha`` cố định.
    :type sample_avg: bool
    :param seed: Hạt giống ngẫu nhiên tái lập kết quả.
    :type seed: int
    :return: Bộ 3 gồm ``(q_table, episode_rewards, elapsed)`` với ``episode_rewards`` shape ``(n_episodes,)``.
    :rtype: tuple[QTable, np.ndarray, float]
    """
    set_seed(seed)                                                # -> cố định RNG dùng chung trong root/src/config.py
    q_table = QTable(env.observation_space.n, env.action_space.n)  # -> QTable shape (16, 4) float64 toàn 0.0
    visit_counts = np.zeros_like(q_table.Q, dtype=np.int64)       # -> ndarray (16, 4) đếm N(s, a) nếu sample_avg=True
    episode_rewards = np.zeros(n_episodes, dtype=np.float64)      # -> ndarray (n_episodes,) ghi 0.0 hoặc 1.0 mỗi ván
    epsilon = eps_start

    t0 = time.perf_counter()
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)                      # -> state: int (= 0)
        trajectory: list[tuple[int, int, float]] = []             # -> sổ ghi (s, a, r) của riêng ván này

        while True:
            action = epsilon_greedy(q_table, state, epsilon)      # -> int ∈ {0..3}
            next_state, reward, terminated, truncated, _ = env.step(action)
            trajectory.append((int(state), action, float(reward)))  # -> ghi TRƯỚC break để không mất thưởng +1

            if terminated or truncated:
                episode_rewards[ep] = float(reward)
                break
            state = next_state

        # Nếu First-Visit: tìm vị trí xuất hiện ĐẦU TIÊN của từng cặp (s, a) trong ván
        first_idx: dict[tuple[int, int], int] = {}
        if first_visit:
            for idx, (s, a, _) in enumerate(trajectory):
                if (s, a) not in first_idx:
                    first_idx[(s, a)] = idx

        # Lội ngược từ cuối ván về đầu ván: G_t = r_t + gamma * G_{t+1}
        G = 0.0
        for idx in range(len(trajectory) - 1, -1, -1):
            s, a, r = trajectory[idx]
            G = r + gamma * G
            if first_visit and first_idx[(s, a)] != idx:
                continue                                          # -> bỏ qua lần ghé lặp lại trong cùng ván

            if sample_avg:
                visit_counts[s, a] += 1
                lr = 1.0 / visit_counts[s, a]                     # -> bước học trung bình cộng mẫu 1/N(s,a)
            else:
                lr = alpha                                        # -> bước học alpha cố định

            q_table[s, a] = q_table[s, a] + lr * (G - q_table[s, a])

        epsilon = max(eps_min, epsilon * eps_decay)               # -> giảm dần khám phá theo từng episode

    elapsed = time.perf_counter() - t0
    return q_table, episode_rewards, elapsed


def plot_mc_learning_curves(
    results: list[dict[str, Any]],
    out_path: Path,
    window: int = 500,
    is_slippery: bool = True,
) -> Path:
    """Vẽ learning curve (tỉ lệ thắng trượt %) của tất cả các cấu hình Monte Carlo trên cùng 1 đồ thị.

    :param results: Danh sách dict kết quả từng thí nghiệm (chứa ``label`` và ``episode_rewards``).
    :type results: list[dict[str, Any]]
    :param out_path: Đường dẫn file PNG đầu ra.
    :type out_path: Path
    :param window: Kích thước cửa sổ moving average.
    :type window: int
    :param is_slippery: Trạng thái mặt băng để ghi tiêu đề.
    :type is_slippery: bool
    :return: Đường dẫn file PNG đã lưu.
    :rtype: Path
    """
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for item in results:
        rewards = item["episode_rewards"]
        w = min(window, max(50, len(rewards) // 10))
        ma = moving_average(rewards, w) * 100.0                   # -> ndarray % thắng trượt
        x = np.arange(w, len(rewards) + 1)
        ax.plot(x, ma, linewidth=2.0, label=item["label"])

    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Tỉ lệ thắng trượt (%) [MA {window} ep]")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Monte Carlo Control — Learning Curves (FrozenLake 4x4 | slippery={is_slippery})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_mc_eval_comparison(
    results: list[dict[str, Any]],
    random_win: float,
    out_path: Path,
    is_slippery: bool = True,
) -> Path:
    """Vẽ biểu đồ cột so sánh tỉ lệ thắng Greedy Eval (500 ep) giữa các cấu hình Monte Carlo.

    :param results: Danh sách kết quả từng thí nghiệm (chứa ``name`` và ``eval``).
    :type results: list[dict[str, Any]]
    :param random_win: Tỉ lệ thắng (%) của Random Baseline cùng bộ seed để vẽ đường đối chứng.
    :type random_win: float
    :param out_path: Đường dẫn file PNG đầu ra.
    :type out_path: Path
    :param is_slippery: Trạng thái mặt băng để ghi tiêu đề và mốc Q-learning tham chiếu.
    :type is_slippery: bool
    :return: Đường dẫn file PNG đã lưu.
    :rtype: Path
    """
    short_names = [r["name"].split("_", 1)[0] + "\n" + ("1st-V" if r["cfg"]["first_visit"] else "Ev-V") for r in results]
    win_rates = [r["eval"]["win_rate"] for r in results]
    colors = ["#9aa0a6" if not r["cfg"]["first_visit"] else "#1f77b4" for r in results]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(results))
    bars = ax.bar(x, win_rates, width=0.55, color=colors)

    for bar, r in zip(bars, results):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 1.8,
            f"{h:.1f}%\n({r['cfg']['n_episodes'] // 1000}k)",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.axhline(random_win, color="#d62728", linestyle=":", linewidth=1.6, label=f"Random Baseline ({random_win:.1f}%)")
    if is_slippery:
        ax.axhline(73.6, color="#2ca02c", linestyle="--", linewidth=1.6, label="Q-learning Phase 1 (73.6%)")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Greedy Eval Win Rate (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    ax.set_title(f"Monte Carlo Control — Đánh giá 500 episodes (slippery={is_slippery})")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_summary_csv(results: list[dict[str, Any]], out_path: Path) -> Path:
    """Xuất bảng kết quả toàn bộ các cấu hình thí nghiệm Monte Carlo ra file CSV.

    :param results: Danh sách dict kết quả từng thí nghiệm.
    :type results: list[dict[str, Any]]
    :param out_path: Đường dẫn file ``summary.csv``.
    :type out_path: Path
    :return: Đường dẫn file CSV đã lưu.
    :rtype: Path
    """
    fieldnames = [
        "name", "visit_type", "update_rule", "n_episodes", "eps_schedule",
        "train_last1k_win_pct", "eval_win_pct", "eval_hole_pct", "eval_trunc_pct",
        "eval_steps_all", "eval_steps_win", "train_time_s",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            c = item["cfg"]
            ev = item["eval"]
            writer.writerow({
                "name": item["name"],
                "visit_type": "first_visit" if c["first_visit"] else "every_visit",
                "update_rule": "1/N" if c["sample_avg"] else f"alpha={c['alpha']}",
                "n_episodes": c["n_episodes"],
                "eps_schedule": f"{c['eps_start']}->{c['eps_min']} (d={c['eps_decay']})",
                "train_last1k_win_pct": round(item["train_last1k_win"], 2),
                "eval_win_pct": round(ev["win_rate"], 2),
                "eval_hole_pct": round(ev["hole_rate"], 2),
                "eval_trunc_pct": round(ev["trunc_rate"], 2),
                "eval_steps_all": round(ev["avg_steps_all"], 2),
                "eval_steps_win": round(ev["avg_steps_win"], 2),
                "train_time_s": round(item["elapsed"], 2),
            })
    return out_path


def run_mc_inference_suite(
    env: gym.Env,
    model_paths: list[tuple[str, Path]],
    episodes: int = 1,
    base_seed: int = 100_248,
    print_trajectory: bool = True,
) -> list[dict[str, Any]]:
    """Nạp từng checkpoint Monte Carlo ``.npy`` đã lưu và chạy Inference Greedy để đối chiếu trực tiếp.

    :param env: Môi trường Gymnasium (có thể bật ``render_mode="human"`` để xem trực quan).
    :type env: gym.Env
    :param model_paths: Danh sách cặp ``(label, path_to_npy)`` của các cấu hình muốn chạy suy luận.
    :type model_paths: list[tuple[str, Path]]
    :param episodes: Số ván suy luận cho mỗi cấu hình.
    :type episodes: int
    :param base_seed: Hạt giống ván đầu (ván ``i`` dùng ``base_seed + i``).
    :type base_seed: int
    :param print_trajectory: Nếu ``True`` in chi tiết chuỗi bước ``s --(a)--> s'`` của từng ván.
    :type print_trajectory: bool
    :return: Danh sách kết quả suy luận theo từng cấu hình.
    :rtype: list[dict[str, Any]]
    """
    from config import ACTION_ARROWS

    suite_results: list[dict[str, Any]] = []
    print("\n--- INFERENCE COMPARISON (tat exploration, argmax Q) ---")
    for label, path in model_paths:
        if not path.exists():
            raise FileNotFoundError(f"Chưa tìm thấy checkpoint '{path}'. Hãy chạy train trước khi dùng --inference-only.")
        q_table = QTable.load(path)
        ep_runs: list[dict[str, Any]] = []
        for i in range(episodes):
            res = run_episode(env, q_table, seed=base_seed + i)
            ep_runs.append(res)
            path_preview = " -> ".join(f"{s}({ACTION_ARROWS[a]})" for s, a, _, _ in res["trajectory"][:8])
            if len(res["trajectory"]) > 8:
                path_preview += " -> ..."
            end_s = res["trajectory"][-1][2] if res["trajectory"] else 0
            print(
                f"  {label:<42} | Van {i + 1} (seed={res['seed']}): "
                f"{res['outcome']:<9} sau {res['steps']:2d} buoc | r={res['total_reward']:.0f}"
            )
            if print_trajectory:
                print(f"      Quy dao: {path_preview} -> [{end_s}]")
        suite_results.append({"label": label, "model_path": path, "runs": ep_runs})
    return suite_results


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho bộ thí nghiệm & suy luận Monte Carlo Control.

    :return: Đối tượng ``Namespace`` gồm ``det``, ``eval_episodes``, ``seed``, ``quick``,
        ``no_plot``, ``inference_only``, ``exp``, ``episodes`` và ``render``.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Full Pipeline thí nghiệm nhiều cấu hình Monte Carlo Control trên FrozenLake.")
    parser.add_argument("--det", action="store_true", help="Chạy bản không trơn (is_slippery=False) thay vì mặc định trơn")
    parser.add_argument("--eval-episodes", type=int, default=500, help="Số ván đánh giá Greedy (mặc định: 500)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Hạt giống huấn luyện (mặc định: 248)")
    parser.add_argument("--quick", action="store_true", help="Chỉ chạy 3 cấu hình đại diện (E1, E3, E5) cho nhanh")
    parser.add_argument("--no-plot", action="store_true", help="Bỏ qua bước lưu biểu đồ PNG")
    parser.add_argument("--inference-only", action="store_true", help="Nạp checkpoint .npy đã lưu để chạy inference ngay (không train lại)")
    parser.add_argument("--exp", default=None, help="Lọc đúng 1 cấu hình theo tên (vd: E5_first_visit_sample_avg_25k hoặc E5)")
    parser.add_argument("--episodes", type=int, default=1, help="Số ván chạy inference cho mỗi cấu hình (mặc định: 1)")
    parser.add_argument("--render", action="store_true", help="Mở cửa sổ Pygame khi chạy --inference-only")
    return parser.parse_args()


def main() -> None:
    """Chạy full pipeline Monte Carlo Control: Train nhiều cấu hình -> Save từng .npy -> Eval 500 ep -> Inference -> CSV & PNG.

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()
    is_slippery = not args.det
    eval_seed = args.seed + 100_000                               # -> 100_248 (trùng bộ seed Eval của Phase 1 Q-learning)

    if args.exp:
        selected = [c for c in EXPERIMENTS if c["name"] == args.exp or c["name"].startswith(args.exp + "_")]
        if not selected:
            raise ValueError(f"Không tìm thấy cấu hình '{args.exp}'. Các tên hợp lệ: {[c['name'] for c in EXPERIMENTS]}")
    else:
        selected = [EXPERIMENTS[0], EXPERIMENTS[2], EXPERIMENTS[4]] if args.quick else EXPERIMENTS

    out_dir = OUT_DIR / ("det" if args.det else "slippery")
    models_dir = out_dir / "models"                               # -> thư mục lưu riêng từng checkpoint E1..E5 (.npy)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Nhánh riêng: chỉ chạy Inference từ các checkpoint đã train (không cần train lại)
    if args.inference_only:
        render_mode = "human" if args.render else None
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=is_slippery, render_mode=render_mode)
        try:
            model_paths = [(c["label"], models_dir / f"{c['name']}.npy") for c in selected]
            run_mc_inference_suite(env, model_paths, episodes=args.episodes, base_seed=eval_seed, print_trajectory=True)
        finally:
            env.close()
        return

    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=is_slippery)
    try:
        print("====================================================================================")
        print(f"MONTE CARLO CONTROL — EXPERIMENT PIPELINE | FrozenLake-v1 4x4 (slippery={is_slippery})")
        print(f"So cau hinh: {len(selected)} | Train seed: {args.seed} | Eval: {args.eval_episodes} ep (seed={eval_seed})")
        print("====================================================================================")

        # 1) Mốc Random Baseline cùng bộ seed đánh giá
        random_eval = evaluate_policy(env, q_table=None, n_episodes=args.eval_episodes, seed=eval_seed)
        print(f"[Baseline] Random Agent ({args.eval_episodes} ep): Win {random_eval['win_rate']:.1f}% | Hole {random_eval['hole_rate']:.1f}%")
        print("-" * 84)

        # 2) Train, lưu checkpoint riêng từng cấu hình (.npy) & Eval 500 ván
        results: list[dict[str, Any]] = []
        saved_models: list[tuple[str, Path]] = []
        for cfg in selected:
            q_table, episode_rewards, elapsed = train_monte_carlo(
                env,
                n_episodes=cfg["n_episodes"],
                alpha=cfg["alpha"],
                gamma=cfg["gamma"],
                eps_start=cfg["eps_start"],
                eps_min=cfg["eps_min"],
                eps_decay=cfg["eps_decay"],
                first_visit=cfg["first_visit"],
                sample_avg=cfg["sample_avg"],
                seed=args.seed,
            )
            model_path = q_table.save(models_dir / f"{cfg['name']}.npy")
            saved_models.append((cfg["label"], model_path))
            ev = evaluate_policy(env, q_table=q_table, n_episodes=args.eval_episodes, seed=eval_seed)
            last1k_win = float(np.mean(episode_rewards[-1000:]) * 100.0)

            results.append({
                "name": cfg["name"],
                "label": cfg["label"],
                "cfg": cfg,
                "q_table": q_table,
                "model_path": model_path,
                "episode_rewards": episode_rewards,
                "train_last1k_win": last1k_win,
                "eval": ev,
                "elapsed": elapsed,
            })
            print(
                f"  {cfg['label']:<42} | Train(1k cuoi): {last1k_win:5.1f}% | "
                f"Eval Win: {ev['win_rate']:5.1f}% (Hole {ev['hole_rate']:4.1f}%) | {elapsed:4.1f}s"
            )

        # 3) Lưu thêm bản tốt nhất & chạy Inference đối chiếu trên TẤT CẢ các cấu hình đã train
        best = max(results, key=lambda r: r["eval"]["win_rate"])
        best_model_path = best["q_table"].save(out_dir / "best_mc_q_table.npy")

        run_mc_inference_suite(env, saved_models, episodes=args.episodes, base_seed=eval_seed, print_trajectory=True)

        print("-" * 84)
        print(
            f"[Best]      {best['label']} -> Eval Win {best['eval']['win_rate']:.1f}% "
            f"(Steps {best['eval']['avg_steps_all']:.1f}/{best['eval']['avg_steps_win']:.1f})"
        )
        print(f"[Models]    {len(saved_models)} file .npy -> {models_dir}")
        print(f"[Best NPY]  {best_model_path}")
        print_policy_grid(env, best["q_table"])

        # 4) Lưu CSV tổng hợp & xuất 3 biểu đồ PNG
        csv_path = save_summary_csv(results, out_dir / "summary.csv")
        print(f"\n[CSV]       {csv_path}")
        if not args.no_plot:
            p1 = plot_mc_learning_curves(results, out_dir / "mc_learning_curves.png", is_slippery=is_slippery)
            p2 = plot_mc_eval_comparison(results, random_eval["win_rate"], out_dir / "mc_eval_comparison.png", is_slippery=is_slippery)
            p3 = plot_q_policy_heatmap(
                env, best["q_table"], out_dir / "best_mc_policy_heatmap.png",
                title_suffix=f"{best['label']} | slippery={is_slippery}",
            )
            print(f"[Plots]     1. {p1}")
            print(f"            2. {p2}")
            print(f"            3. {p3}")
        print("====================================================================================")
    finally:
        env.close()


if __name__ == "__main__":
    main()
