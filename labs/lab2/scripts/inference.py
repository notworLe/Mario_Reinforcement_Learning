import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym

from config import ACTION_ARROWS, DEFAULT_CONFIG_PATH, get_model_path, load_config, make_env
from model import QTable


def run_episode(env: gym.Env, q_table: QTable, seed: int | None = None) -> dict[str, Any]:
    """Chạy suy luận (inference) 1 ván hoàn chỉnh bằng chính sách Greedy ``argmax Q(s, a)``.

    :param env: Môi trường Gymnasium (có thể bật ``render_mode="human"`` để quan sát trực quan).
    :type env: gym.Env
    :param q_table: Bảng Q đã huấn luyện nạp từ ``q_table.npy``.
    :type q_table: QTable
    :param seed: Hạt giống khởi tạo ván chơi (``None`` nếu muốn ngẫu nhiên).
    :type seed: int | None
    :return: Từ điển kết quả ván gồm ``seed``, ``steps``, ``total_reward``, ``outcome``
        (``"GOAL"``, ``"HOLE"``, hoặc ``"TRUNCATED"``) và ``trajectory`` (list các tuple ``(s, a, s', r)``).
    :rtype: dict
    """
    state, _ = env.reset(seed=seed)                               # -> state: int (= 0, ô 'S')
    trajectory = []                                               # -> list[tuple[int, int, int, float]] nhật ký từng bước
    total_reward = 0.0                                            # -> float (0.0 hoặc 1.0)

    while True:
        action = q_table.best_action(state)                       # -> int ∈ {0, 1, 2, 3} (tra bảng O(1), tắt epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        # -> next_state: int ∈ 0..15 | reward: 0 hoặc 1 | terminated/truncated: bool
        trajectory.append((int(state), int(action), int(next_state), float(reward)))
        total_reward += float(reward)
        state = next_state

        if terminated or truncated:
            if reward > 0:
                outcome = "GOAL"                                  # -> đến đích G (+1)
            elif terminated:
                outcome = "HOLE"                                  # -> rơi lỗ H (0)
            else:
                outcome = "TRUNCATED"                             # -> hết giới hạn bước (0)
            break

    return {                                                      # -> dict tóm tắt ván suy luận + toàn bộ quỹ đạo
        "seed": seed,
        "steps": len(trajectory),
        "total_reward": total_reward,
        "outcome": outcome,
        "trajectory": trajectory,
    }


def run_inference(
    cfg: dict[str, Any],
    model_path: str | Path | None = None,
    episodes: int = 1,
    seed: int | None = None,
    render: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Thực thi giai đoạn suy luận: nạp ``q_table.npy`` và chạy ``episodes`` ván Greedy.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :param model_path: Đường dẫn file ``q_table.npy``; nếu ``None`` tự lấy qua ``get_model_path(cfg)``.
    :type model_path: str | Path | None
    :param episodes: Số ván muốn chạy suy luận.
    :type episodes: int
    :param seed: Hạt giống ván đầu; nếu ``None`` dùng ``cfg["seed"] + 100_000``.
    :type seed: int | None
    :param render: Nếu ``True`` mở cửa sổ Pygame (``render_mode="human"``).
    :type render: bool
    :param verbose: Nếu ``True`` in chi tiết từng bước di chuyển ra console.
    :type verbose: bool
    :return: Danh sách kết quả từng ván (mỗi phần tử là dict từ ``run_episode()``).
    :rtype: list[dict]
    """
    base_seed = seed if seed is not None else int(cfg["seed"]) + 100_000  # -> int (= 100_248 mặc định)
    resolved_model = Path(model_path) if model_path is not None else get_model_path(cfg)
    if not resolved_model.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model tại '{resolved_model}'. Hãy chạy train.py trước khi chạy inference.py."
        )
    q_table = QTable.load(resolved_model)                         # -> QTable nạp trọng số (16, 4) float64 từ đĩa

    render_mode = "human" if render else None                     # -> "human" nếu bật --render, ngược lại None
    env = make_env(cfg, render_mode=render_mode)                  # -> FrozenLake-v1
    results = []                                                  # -> list[dict] kết quả các ván suy luận
    try:
        if verbose:
            print(f"=== INFERENCE | model: {resolved_model} ===")
            print(f"Env: {cfg['env']} | Episodes: {episodes} | Base seed: {base_seed}")

        for i in range(episodes):
            res = run_episode(env, q_table, seed=base_seed + i)   # -> dict {seed, steps, total_reward, outcome, trajectory}
            results.append(res)
            if verbose:
                print(f"\n--- Van {i + 1} (seed={res['seed']}) ---")
                for step_idx, (s, a, ns, r) in enumerate(res["trajectory"], start=1):
                    print(f"  Step {step_idx:2d}: s={s:2d} --({ACTION_ARROWS[a]})--> s'={ns:2d} | r={r:.0f}")
                print(f"Ket qua: {res['outcome']} sau {res['steps']} buoc | Tong reward: {res['total_reward']:.1f}")
        return results                                            # -> list[dict]
    finally:
        env.close()                                               # -> đóng môi trường


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho giai đoạn suy luận (``inference.py``).

    :return: Đối tượng ``Namespace`` gồm ``config``, ``model``, ``episodes``, ``seed`` và ``render``.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Chạy inference từ model q_table.npy đã huấn luyện.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Đường dẫn file YAML config")
    parser.add_argument("--model", default=None, help="Đường dẫn file q_table.npy (mặc định lấy theo config)")
    parser.add_argument("--episodes", type=int, default=1, help="Số ván muốn chạy suy luận (mặc định: 1)")
    parser.add_argument("--seed", type=int, default=None, help="Hạt giống ván đầu (mặc định: cfg.seed + 100000)")
    parser.add_argument("--render", action="store_true", help="Mở cửa sổ Pygame xem agent tự chơi")
    return parser.parse_args()


def main() -> None:
    """Entrypoint CLI cho ``inference.py``: nạp YAML và gọi ``run_inference()``.

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()                                           # -> Namespace(config, model, episodes, seed, render)
    cfg = load_config(args.config)                                # -> dict config đầy đủ
    run_inference(
        cfg,
        model_path=args.model,
        episodes=args.episodes,
        seed=args.seed,
        render=args.render,
        verbose=True,
    )


if __name__ == "__main__":
    main()
