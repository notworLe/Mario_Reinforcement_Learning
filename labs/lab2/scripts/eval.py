import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from config import DEFAULT_CONFIG_PATH, get_model_path, get_output_dir, load_config, make_env
from model import QTable
from src.config import get_rng, set_seed
from visualization import plot_eval_comparison


def evaluate_policy(
    env: gym.Env,
    q_table: QTable | None = None,
    n_episodes: int = 500,
    seed: int = 100_248,
) -> dict[str, int | float]:
    """Đánh giá định lượng chính sách trên môi trường thật (tắt exploration).

    :param env: Môi trường Gymnasium để chạy kiểm thử.
    :type env: gym.Env
    :param q_table: Bảng Q đã huấn luyện để chạy Greedy (``argmax Q``); nếu ``None`` thì chạy Random Agent.
    :type q_table: QTable | None
    :param n_episodes: Số episode đánh giá.
    :type n_episodes: int
    :param seed: Hạt giống gốc (ván thứ ``ep`` dùng ``seed + ep``).
    :type seed: int
    :return: Từ điển 6 chỉ số gồm ``episodes``, ``win_rate``, ``hole_rate``, ``trunc_rate``,
        ``avg_steps_all`` và ``avg_steps_win``.
    :rtype: dict[str, int | float]
    """
    set_seed(seed)                                                # -> đặt lại RNG dùng chung ở root/src/config.py cho đợt đánh giá
    wins = 0                                                      # -> int: số ván tới đích G
    holes = 0                                                     # -> int: số ván rơi xuống lỗ H
    truncated_count = 0                                           # -> int: số ván chạm giới hạn 100 bước
    all_steps = []                                                # -> list[int] độ dài tất cả n_episodes ván
    win_steps = []                                                # -> list[int] độ dài riêng các ván thắng

    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)                      # -> state: int (= 0), mỗi ván 1 seed cố định seed+ep
        steps = 0                                                 # -> int

        while True:
            if q_table is None:
                action = int(get_rng().integers(env.action_space.n))  # -> int ngẫu nhiên ∈ {0..3} (RNG từ root/src/config.py)
            else:
                action = q_table.best_action(state)               # -> int argmax Q[state] (Greedy, tắt epsilon)

            state, reward, terminated, truncated, _ = env.step(action)  # -> next state, reward (0/1), flags kết thúc
            steps += 1                                            # -> int

            if terminated or truncated:
                all_steps.append(steps)                           # -> ghi nhận độ dài ván vừa xong
                if reward > 0:
                    wins += 1                                     # -> tới đích G (+1)
                    win_steps.append(steps)
                elif terminated:
                    holes += 1                                    # -> rơi lỗ H (terminated=True, reward=0)
                else:
                    truncated_count += 1                          # -> hết 100 bước (truncated=True)
                break

    return {                                                      # -> dict 6 chỉ số tổng hợp trên n_episodes ván
        "episodes": n_episodes,
        "win_rate": 100.0 * wins / n_episodes,
        "hole_rate": 100.0 * holes / n_episodes,
        "trunc_rate": 100.0 * truncated_count / n_episodes,
        "avg_steps_all": float(np.mean(all_steps)),
        "avg_steps_win": float(np.mean(win_steps)) if win_steps else 0.0,
    }


def run_eval(
    cfg: dict[str, Any],
    model_path: str | Path | None = None,
    random_only: bool = False,
    save_plots: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Thực thi giai đoạn đánh giá: nạp ``q_table.npy``, chấm Random vs Greedy và lưu biểu đồ.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :param model_path: Đường dẫn file ``q_table.npy``; nếu ``None`` tự lấy qua ``get_model_path(cfg)``.
    :type model_path: str | Path | None
    :param random_only: Nếu ``True`` chỉ chấm Random Baseline (dùng ``cfg["seed"]``), không cần model.
    :type random_only: bool
    :param save_plots: Nếu ``True`` lưu biểu đồ ``eval_comparison.png``.
    :type save_plots: bool
    :param verbose: Nếu ``True`` in bảng chi tiết ra console.
    :type verbose: bool
    :return: Từ điển kết quả gồm ``random_eval``, ``greedy_eval`` (``None`` nếu ``random_only``),
        ``model_path``, ``eval_seed`` và ``plot_path``.
    :rtype: dict
    """
    seed = int(cfg["seed"])                                       # -> int (= 248)
    eval_episodes = int(cfg["eval"]["episodes"])                  # -> int (= 500 slippery / 200 det)

    env = make_env(cfg)                                           # -> FrozenLake-v1
    try:
        # Nhánh 1: Chỉ đo Random Baseline độc lập (dùng seed=248)
        if random_only:
            stats = evaluate_policy(env, q_table=None, n_episodes=eval_episodes, seed=seed)
            if verbose:
                print(f"=== EVAL (Random Baseline) | config: {cfg['_config_path']} ===")
                print(f"Env         : {cfg['env']}")
                print(f"Episodes    : {stats['episodes']} (seed={seed})")
                print(f"Win rate    : {stats['win_rate']:.1f}%")
                print(f"Fall hole   : {stats['hole_rate']:.1f}%")
                print(f"Truncated   : {stats['trunc_rate']:.1f}%")
                print(f"Avg steps   : {stats['avg_steps_all']:.1f} (win: {stats['avg_steps_win']:.1f})")
            return {
                "random_eval": stats,
                "greedy_eval": None,
                "model_path": None,
                "eval_seed": seed,
                "plot_path": None,
            }

        # Nhánh 2: Nạp model q_table.npy đã train và đánh giá đối chứng Random vs Greedy trên cùng bộ seed
        resolved_model = Path(model_path) if model_path is not None else get_model_path(cfg)
        if not resolved_model.exists():
            raise FileNotFoundError(
                f"Không tìm thấy model tại '{resolved_model}'. Hãy chạy train.py trước khi chạy eval.py."
            )
        q_table = QTable.load(resolved_model)                     # -> QTable nạp trọng số (16, 4) float64 từ đĩa

        eval_seed = seed + 100_000                                # -> int (= 100_248), tách biệt hoàn toàn với seed train
        random_eval = evaluate_policy(env, q_table=None, n_episodes=eval_episodes, seed=eval_seed)
        greedy_eval = evaluate_policy(env, q_table=q_table, n_episodes=eval_episodes, seed=eval_seed)

        if verbose:
            print(f"=== EVAL | config: {cfg['_config_path']} ===")
            print(f"Model : {resolved_model}")
            print(f"Env   : {cfg['env']} | Episodes: {eval_episodes} (seed={eval_seed})")
            print(f"\n{'Agent':<20} | {'Win(%)':>7} | {'Hole(%)':>7} | {'Trunc(%)':>8} | {'Steps(all/win)':>14}")
            print("-" * 68)
            for name, st in (("Random Baseline", random_eval), ("Q-learning (Greedy)", greedy_eval)):
                print(
                    f"{name:<20} | {st['win_rate']:>6.1f}% | {st['hole_rate']:>6.1f}% | "
                    f"{st['trunc_rate']:>7.1f}% | {st['avg_steps_all']:>5.1f} / {st['avg_steps_win']:<5.1f}"
                )

        plot_path = None
        if save_plots:
            out_dir = get_output_dir(cfg)                         # -> Path .../outputs/<run>
            env_cfg = cfg["env"]
            suffix = f"{env_cfg['id']} {env_cfg.get('map_name', '')} | slippery={env_cfg.get('is_slippery')}"
            plot_path = plot_eval_comparison(
                random_eval, greedy_eval, out_dir / "eval_comparison.png", title_suffix=suffix,
            )                                                     # -> Path .../eval_comparison.png
            if verbose:
                print(f"\nBieu do eval da luu: {plot_path}")

        return {                                                  # -> dict kết quả để phase1.py tổng hợp log nhanh
            "random_eval": random_eval,
            "greedy_eval": greedy_eval,
            "model_path": resolved_model,
            "eval_seed": eval_seed,
            "plot_path": plot_path,
        }
    finally:
        env.close()                                               # -> đóng môi trường


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho giai đoạn đánh giá (``eval.py``).

    :return: Đối tượng ``Namespace`` gồm ``config``, ``model``, ``random_only`` và ``no_plot``.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Đánh giá Random Baseline vs Model Q-table đã huấn luyện.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Đường dẫn file YAML config")
    parser.add_argument("--model", default=None, help="Đường dẫn file q_table.npy (mặc định lấy theo config)")
    parser.add_argument("--random-only", action="store_true", help="Chỉ chạy đánh giá Random Baseline (không cần model)")
    parser.add_argument("--no-plot", action="store_true", help="Bỏ qua bước vẽ biểu đồ eval_comparison.png")
    return parser.parse_args()


def main() -> None:
    """Entrypoint CLI cho ``eval.py``: nạp YAML và gọi ``run_eval()``.

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()                                           # -> Namespace(config, model, random_only, no_plot)
    cfg = load_config(args.config)                                # -> dict config đầy đủ
    run_eval(
        cfg,
        model_path=args.model,
        random_only=args.random_only,
        save_plots=not args.no_plot,
        verbose=True,
    )


if __name__ == "__main__":
    main()
