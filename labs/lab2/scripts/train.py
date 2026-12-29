import argparse
import time
from typing import Any

from algorithm import q_learning
from config import DEFAULT_CONFIG_PATH, get_model_path, get_output_dir, load_config, make_env
from visualization import plot_learning_curve, plot_q_policy_heatmap, print_policy_grid, print_q_table


def run_train(cfg: dict[str, Any], save_plots: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Thực thi giai đoạn huấn luyện Q-learning: train, lưu ``q_table.npy`` và vẽ biểu đồ học.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :param save_plots: Nếu ``True`` sẽ lưu ``learning_curve.png`` và ``q_policy_heatmap.png``.
    :type save_plots: bool
    :param verbose: Nếu ``True`` in đầy đủ bảng tiến trình, Q-table (16x4) và lưới ``pi*(s)``.
    :type verbose: bool
    :return: Từ điển kết quả gồm ``q_table``, ``history``, ``episode_rewards``, ``elapsed``,
        ``model_path`` và ``plots`` (list đường dẫn ảnh PNG đã lưu).
    :rtype: dict
    """
    seed = int(cfg["seed"])                                       # -> int (= 248)
    tr = cfg["train"]                                             # -> dict siêu tham số train

    env = make_env(cfg)                                           # -> FrozenLake-v1 (obs=Discrete(16), act=Discrete(4))
    try:
        if verbose:
            print(f"=== TRAIN ({tr.get('algorithm', 'q_learning')}) | config: {cfg['_config_path']} ===")
            print(f"Env   : {cfg['env']}")
            print(
                f"Train : episodes={tr['episodes']}, alpha={tr['alpha']}, gamma={tr['gamma']}, "
                f"eps={tr['eps_start']}->{tr['eps_min']} (decay={tr['eps_decay']}), seed={seed}"
            )

        # Huấn luyện mô hình QTable -> q_table (16x4), history (len=10), episode_rewards (N,)
        t0 = time.perf_counter()                                  # -> float mốc thời gian bắt đầu (giây)
        q_table, history, episode_rewards = q_learning(
            env,
            n_episodes=int(tr["episodes"]),
            alpha=float(tr["alpha"]),
            gamma=float(tr["gamma"]),
            eps_start=float(tr["eps_start"]),
            eps_min=float(tr["eps_min"]),
            eps_decay=float(tr["eps_decay"]),
            seed=seed,
            log_every=int(tr["log_every"]),
        )
        elapsed = time.perf_counter() - t0                        # -> float tổng thời gian train (~20s slippery / ~1.1s det)

        # Lưu trọng số model (q_table.npy) để eval.py và inference.py nạp lại độc lập
        model_path = q_table.save(get_model_path(cfg))            # -> Path .../outputs/<run>/q_table.npy

        if verbose:
            print("\n--- Tien trinh huan luyen ---")
            print(f"{'Episode':>8} | {'Epsilon':>8} | {'Win(%)':>7} | {'Steps':>6} | {'max|dQ|':>8}")
            print("-" * 50)
            for row in history:
                print(
                    f"{row['episode']:>8} | {row['epsilon']:>8.4f} | "
                    f"{row['win_rate']:>6.1f}% | {row['avg_steps']:>6.1f} | {row['max_delta_q']:>8.4f}"
                )
            print(f"Thoi gian train : {elapsed:.2f}s")
            print(f"Model da luu    : {model_path}")
            print_q_table(env, q_table)
            print_policy_grid(env, q_table)

        saved_plots = []                                          # -> list[Path] ảnh PNG đã xuất
        if save_plots:
            out_dir = get_output_dir(cfg)                         # -> Path .../outputs/<run>
            ma_window = int(cfg.get("output", {}).get("ma_window", 500))  # -> int cửa sổ moving average
            env_cfg = cfg["env"]
            suffix = f"{env_cfg['id']} {env_cfg.get('map_name', '')} | slippery={env_cfg.get('is_slippery')}"

            p1 = plot_learning_curve(
                episode_rewards, history, out_dir / "learning_curve.png",
                window=ma_window, eps_start=float(tr["eps_start"]), title_suffix=suffix,
            )                                                     # -> Path .../learning_curve.png
            p2 = plot_q_policy_heatmap(
                env, q_table, out_dir / "q_policy_heatmap.png", title_suffix=suffix,
            )                                                     # -> Path .../q_policy_heatmap.png
            saved_plots = [p1, p2]
            if verbose:
                print("\n--- Bieu do train da luu ---")
                print(f"1. {p1}")
                print(f"2. {p2}")

        return {                                                  # -> dict kết quả để phase1.py tổng hợp log nhanh
            "q_table": q_table,
            "history": history,
            "episode_rewards": episode_rewards,
            "elapsed": elapsed,
            "model_path": model_path,
            "plots": saved_plots,
        }
    finally:
        env.close()                                               # -> đóng môi trường


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho giai đoạn huấn luyện (``train.py``).

    :return: Đối tượng ``Namespace`` gồm ``config`` (đường dẫn file YAML) và ``no_plot`` (``bool``).
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Train Q-learning trên FrozenLake và lưu model q_table.npy.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Đường dẫn file YAML config")
    parser.add_argument("--no-plot", action="store_true", help="Bỏ qua bước vẽ biểu đồ huấn luyện PNG")
    return parser.parse_args()


def main() -> None:
    """Entrypoint CLI cho ``train.py``: nạp YAML và gọi ``run_train()``.

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()                                           # -> Namespace(config, no_plot)
    cfg = load_config(args.config)                                # -> dict config đầy đủ
    run_train(cfg, save_plots=not args.no_plot, verbose=True)


if __name__ == "__main__":
    main()
