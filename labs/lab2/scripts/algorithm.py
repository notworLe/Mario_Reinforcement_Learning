import gymnasium as gym
import numpy as np

import config  # noqa: F401  # bảo đảm REPO_ROOT nằm trong sys.path để import `src.config`
from model import QTable
from src.config import DEFAULT_SEED, get_rng, set_seed


def epsilon_greedy(Q: QTable | np.ndarray, state: int, epsilon: float) -> int:
    """Chọn 1 hành động theo chính sách ``epsilon``-greedy (phá hòa ngẫu nhiên khi nhiều action bằng Q max).

    Bộ sinh số ngẫu nhiên ``rng`` luôn được lấy tự động từ ``root/src/config.py`` (``get_rng()``),
    không cần truyền vào hàm.

    :param Q: Đối tượng ``QTable`` hoặc ma trận NumPy 2D ``q_table.Q`` shape ``(|S|, |A|)`` = ``(16, 4)``.
    :type Q: QTable | np.ndarray
    :param state: Chỉ số ô hiện tại ``s`` lấy từ ``env.reset()`` hoặc ``env.step()`` (``0 .. 15``).
    :type state: int
    :param epsilon: Xác suất đi bừa để khám phá, nằm trong ``[0.0, 1.0]`` (``1.0`` = 100% random, ``0.0`` = 100% greedy).
    :type epsilon: float
    :return: Đúng 1 số nguyên ``action`` để truyền vào ``env.step(action)`` (``0``: Left, ``1``: Down, ``2``: Right, ``3``: Up).
    :rtype: int

    Ví dụ Input -> Output thực tế::

        from src.config import set_seed

        set_seed(248)                                             # cố định RNG dùng chung trong root/src/config.py
        q_table = QTable(16, 4)

        # Truyền `q_table` hay `q_table.Q` đều hợp lệ:
        action = epsilon_greedy(q_table, state=0, epsilon=1.0)    # -> 3 (int: Up)
        action = epsilon_greedy(q_table.Q, state=14, epsilon=0.0) # -> 1 (int: Down nếu Q[14,1] lớn nhất)
    """
    q_matrix = Q.Q if isinstance(Q, QTable) else Q                # -> ndarray shape (|S|, |A|), float64
    rng = get_rng()                                               # -> lấy RNG dùng chung từ root/src/config.py
    if rng.random() < epsilon:                                    # -> bool: True với xác suất epsilon (khám phá)
        return int(rng.integers(q_matrix.shape[1]))               # -> int ngẫu nhiên đều ∈ {0, 1, 2, 3}

    q_values = q_matrix[state]                                    # -> ndarray shape (4,), float64 (4 giá trị Q của state)
    best_actions = np.flatnonzero(q_values == np.max(q_values))   # -> ndarray shape (k,), int64 (các action đồng hạng max)
    return int(rng.choice(best_actions))                          # -> int ∈ {0, 1, 2, 3} (phá hòa ngẫu nhiên nếu bằng nhau)


def q_learning(
    env: gym.Env,
    n_episodes: int = 10_000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    eps_start: float = 1.0,
    eps_min: float = 0.01,
    eps_decay: float = 0.9995,
    seed: int = DEFAULT_SEED,
    log_every: int = 1_000,
) -> tuple[QTable, list[dict[str, int | float]], np.ndarray]:
    """Huấn luyện agent theo thuật toán Q-learning (Off-policy TD Control) cơ bản.

    :param env: Môi trường Gymnasium rời rạc (vd ``FrozenLake-v1``).
    :type env: gym.Env
    :param n_episodes: Tổng số episode huấn luyện.
    :type n_episodes: int
    :param alpha: Tốc độ học (learning rate).
    :type alpha: float
    :param gamma: Hệ số chiết khấu phần thưởng tương lai (discount factor).
    :type gamma: float
    :param eps_start: Giá trị ``epsilon`` ban đầu.
    :type eps_start: float
    :param eps_min: Ngưỡng dưới của ``epsilon`` sau khi giảm dần.
    :type eps_min: float
    :param eps_decay: Hệ số nhân giảm ``epsilon`` sau mỗi episode.
    :type eps_decay: float
    :param seed: Hạt giống ngẫu nhiên để tái lập kết quả.
    :type seed: int
    :param log_every: Số episode giữa hai mốc ghi lịch sử ``history``.
    :type log_every: int
    :return: Bộ 3 gồm ``(q_table, history, episode_rewards)`` trong đó ``q_table.Q`` có shape ``(|S|, |A|)``,
        ``history`` là danh sách dict theo từng mốc ``log_every``, và ``episode_rewards`` có shape ``(n_episodes,)``.
    :rtype: tuple[QTable, list[dict], np.ndarray]
    """
    q_table = QTable(env.observation_space.n, env.action_space.n)  # -> QTable, Q shape (16, 4) float64 toàn 0.0
    set_seed(seed)                                                # -> đặt lại RNG dùng chung ở root/src/config.py
    epsilon = eps_start                                           # -> float: bắt đầu ở 1.0, giảm dần về eps_min

    episode_rewards = np.zeros(n_episodes, dtype=np.float64)      # -> ndarray shape (10000,), float64 (0.0 hoặc 1.0)
    rewards_window = []                                           # -> list[float] tổng reward của từng ván trong cửa sổ log
    steps_window = []                                             # -> list[int] số bước của từng ván trong cửa sổ log
    q_prev = q_table.Q.copy()                                     # -> ndarray (16, 4) float64: bản sao Q mốc log trước
    history = []                                                  # -> list[dict] lưu lịch sử mỗi `log_every` episode

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=seed + ep)                      # -> state: int (= 0, ô 'S'), info: {'prob': 1}
        total_reward = 0.0                                        # -> float (0.0 hoặc 1.0 khi xong ván FrozenLake)
        steps = 0                                                 # -> int (tối đa 100 bước trên map 4x4)

        while True:
            action = epsilon_greedy(q_table.Q, state, epsilon)             # -> int ∈ {0, 1, 2, 3} (dùng RNG từ root/src/config.py)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # -> next_state: int ∈ 0..15 | reward: 0 hoặc 1 | terminated: bool (H/G) | truncated: bool (đủ 100 bước)

            # Off-policy: dùng max Q ở state kế tiếp (chỉ bằng 0.0 khi terminated thật tại H hoặc G)
            best_next_q = 0.0 if terminated else q_table.max_value(next_state)  # -> float >= 0.0
            td_target = float(reward) + gamma * best_next_q                     # -> float: r + gamma * max_a' Q(s', a')
            q_table.update(state, action, td_target, alpha)                     # -> cập nhật in-place Q[state, action]

            state = next_state                                    # -> int: chuyển sang trạng thái mới
            total_reward += float(reward)                         # -> float: cộng dồn thưởng trong ván
            steps += 1                                            # -> int: đếm số bước của ván

            if terminated or truncated:
                break

        epsilon = max(eps_min, epsilon * eps_decay)               # -> float: giảm epsilon sau mỗi episode (chặn dưới eps_min)
        episode_rewards[ep - 1] = total_reward                    # -> ghi reward (0.0 hoặc 1.0) tại chỉ số ep - 1
        rewards_window.append(total_reward)                       # -> len tăng thêm 1 (tối đa = log_every)
        steps_window.append(steps)                                # -> len tăng thêm 1 (tối đa = log_every)

        if ep % log_every == 0:
            max_delta_q = float(np.max(np.abs(q_table.Q - q_prev)))  # -> float: độ thay đổi lớn nhất trên toàn bảng Q
            q_prev = q_table.Q.copy()                                # -> ndarray (16, 4) cập nhật mốc so sánh cho kỳ sau
            history.append(
                {
                    "episode": ep,                                   # -> int (1000, 2000, ..., 10000)
                    "epsilon": epsilon,                              # -> float (vd: 0.6065 -> ... -> 0.0100)
                    "win_rate": 100.0 * float(np.mean(rewards_window)),  # -> float % số ván thắng trong cửa sổ
                    "avg_steps": float(np.mean(steps_window)),       # -> float số bước trung bình mỗi ván
                    "max_delta_q": max_delta_q,                      # -> float biên độ biến động bảng Q
                }
            )
            rewards_window.clear()                                # -> [] xóa cửa sổ chuẩn bị kỳ log mới
            steps_window.clear()                                  # -> [] xóa cửa sổ chuẩn bị kỳ log mới

    return q_table, history, episode_rewards                      # -> (QTable, list[dict], ndarray (n_episodes,))
