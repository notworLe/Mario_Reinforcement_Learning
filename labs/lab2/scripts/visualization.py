from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")                                             # -> backend vẽ ra file ảnh (không mở cửa sổ GUI)
import matplotlib.pyplot as plt
import numpy as np

from config import ACTION_ARROWS
from model import QTable

ARROW_SYMBOLS = {0: "←", 1: "↓", 2: "→", 3: "↑"}                  # -> dict[int, str] mũi tên vẽ trên heatmap


def print_q_table(env: gym.Env, q_table: QTable) -> None:
    """In bảng ``Q(s, a)`` đầy đủ kèm ký hiệu ô và hành động tốt nhất ra console.

    :param env: Môi trường FrozenLake (dùng ``env.unwrapped.desc`` để biết loại ô ``S/F/H/G``).
    :type env: gym.Env
    :param q_table: Bảng Q đã huấn luyện.
    :type q_table: QTable
    :return: Không trả về giá trị (in trực tiếp ra ``stdout``).
    :rtype: None
    """
    flat_tiles = env.unwrapped.desc.astype(str).ravel()           # -> ndarray shape (16,), dtype <U1: ['S','F',...,'G']
    print("\n--- Q-table sau huan luyen ---")
    print(f"{'State':>5} | {'O':^3} | {'Left(0)':>8} | {'Down(1)':>8} | {'Right(2)':>8} | {'Up(3)':>8} | {'Best':^5}")
    print("-" * 62)
    for s in range(q_table.Q.shape[0]):                           # s = 0 .. 15
        tile = flat_tiles[s]                                      # -> str 1 ký tự: 'S', 'F', 'H', hoặc 'G'
        best = tile if tile in ("H", "G") else ACTION_ARROWS[q_table.best_action(s)]  # -> 'L'/'D'/'R'/'U' hoặc 'H'/'G'
        q0, q1, q2, q3 = q_table.Q[s]                             # -> 4 số float64: Q(s,0..3)
        print(f"{s:>5} | {tile:^3} | {q0:8.4f} | {q1:8.4f} | {q2:8.4f} | {q3:8.4f} | {best:^5}")


def print_policy_grid(env: gym.Env, q_table: QTable) -> None:
    """In chính sách tối ưu ``pi*(s)`` dạng lưới 2D (``L/D/R/U``) ra console.

    :param env: Môi trường FrozenLake (dùng ``env.unwrapped.desc`` để lấy kích thước lưới).
    :type env: gym.Env
    :param q_table: Bảng Q đã huấn luyện.
    :type q_table: QTable
    :return: Không trả về giá trị (in trực tiếp ra ``stdout``).
    :rtype: None
    """
    desc = env.unwrapped.desc.astype(str)                         # -> ndarray shape (4, 4), dtype <U1 bản đồ ô
    nrows, ncols = desc.shape                                     # -> (4, 4)
    print("\n--- Chinh sach pi*(s) (L=Left, D=Down, R=Right, U=Up) ---")
    for r in range(nrows):
        cells = []                                                # -> list[str] 4 ô trên hàng r (vd: [" 0:L ", " 1:U ", ...])
        for c in range(ncols):
            s = r * ncols + c                                     # -> int mã state 1D = r * 4 + c ∈ 0..15
            tile = desc[r, c]                                     # -> str: 'S', 'F', 'H', hoặc 'G'
            if tile in ("H", "G"):
                cells.append(f"  {tile}  ")
            else:
                cells.append(f"{s:2d}:{ACTION_ARROWS[q_table.best_action(s)]} ")
        print(" | ".join(cells))                                  # -> in 1 hàng lưới 4 ô


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Tính trung bình trượt (moving average) để làm mượt đường cong học.

    :param values: Chuỗi giá trị 1D theo từng episode (vd mảng reward ``0.0/1.0``).
    :type values: np.ndarray
    :param window: Kích thước cửa sổ trượt (số episode gộp trung bình).
    :type window: int
    :return: Mảng 1D kết quả shape ``(len(values) - window + 1,)``, kiểu ``float64``.
    :rtype: np.ndarray
    """
    kernel = np.ones(window, dtype=np.float64) / window           # -> ndarray shape (window,) tổng bằng 1.0
    return np.convolve(values, kernel, mode="valid")              # -> ndarray trung bình trượt theo cửa sổ `window`


def plot_learning_curve(
    episode_rewards: np.ndarray,
    history: list[dict[str, int | float]],
    out_path: str | Path,
    window: int = 500,
    eps_start: float = 1.0,
    title_suffix: str = "",
) -> Path:
    """Vẽ 2 biểu đồ tiến trình học: Learning Curve (Win rate % + Epsilon) và Hội tụ Q (``max|dQ|`` + Avg steps).

    :param episode_rewards: Mảng reward từng episode shape ``(n_episodes,)``, kiểu ``float64``.
    :type episode_rewards: np.ndarray
    :param history: Danh sách dict log theo từng mốc ``log_every`` từ ``q_learning()``.
    :type history: list[dict]
    :param out_path: Đường dẫn file ảnh ``.png`` đầu ra.
    :type out_path: str | Path
    :param window: Cửa sổ trung bình trượt cho đường tỉ lệ thắng.
    :type window: int
    :param eps_start: Giá trị ``epsilon`` ban đầu tại episode 0.
    :type eps_start: float
    :param title_suffix: Chuỗi mô tả cấu hình gắn vào tiêu đề hình.
    :type title_suffix: str
    :return: Đường dẫn file ảnh ``.png`` đã lưu.
    :rtype: Path
    """
    out_path = Path(out_path)                                     # -> Path file ảnh đầu ra
    win_ma = moving_average(episode_rewards, window) * 100.0      # -> ndarray (N - window + 1,), đơn vị % thắng
    x_ma = np.arange(window, len(episode_rewards) + 1)            # -> ndarray trục x (episode từ `window` .. N)

    ep_marks = [row["episode"] for row in history]                # -> list[int] mốc log (vd: [1000, 2000, ..., 10000])
    eps_marks = [row["epsilon"] for row in history]               # -> list[float] giá trị epsilon tại từng mốc
    dq_marks = [row["max_delta_q"] for row in history]            # -> list[float] max|dQ| tại từng mốc
    step_marks = [row["avg_steps"] for row in history]            # -> list[float] số bước TB mỗi ván

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))       # -> 2 subplot ngang kích thước 12 x 4.5 inch

    # --- Subplot 1: Tỉ lệ thắng trượt (%) + đường giảm Epsilon ---
    l1 = ax1.plot(x_ma, win_ma, color="#1f77b4", linewidth=2, label=f"Win rate (MA {window} ep)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Tỉ lệ thắng (%)", color="#1f77b4")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.3)

    ax1_eps = ax1.twinx()                                         # -> trục y phụ bên phải cho epsilon (0..1)
    l2 = ax1_eps.plot(
        [0] + ep_marks, [eps_start] + eps_marks,
        color="#ff7f0e", linestyle="--", marker="o", markersize=4, label="Epsilon (ε)",
    )
    ax1_eps.set_ylabel("Epsilon (ε)", color="#ff7f0e")
    ax1_eps.set_ylim(-0.05, 1.05)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
    ax1.set_title("Learning Curve (Tỉ lệ thắng & Epsilon)")

    # --- Subplot 2: Hội tụ Q-table (max|dQ|) + Số bước trung bình ---
    l3 = ax2.plot(ep_marks, dq_marks, color="#d62728", marker="s", linewidth=2, label="max|ΔQ|")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("max|ΔQ|", color="#d62728")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.3)

    ax2_st = ax2.twinx()                                          # -> trục y phụ bên phải cho số bước TB
    l4 = ax2_st.plot(ep_marks, step_marks, color="#2ca02c", linestyle="--", marker="^", label="Avg steps")
    ax2_st.set_ylabel("Số bước trung bình / ván", color="#2ca02c")
    ax2_st.set_ylim(bottom=0)

    lines2 = l3 + l4
    ax2.legend(lines2, [l.get_label() for l in lines2], loc="upper center")
    ax2.set_title("Hội tụ Q-table & Độ dài ván")

    if title_suffix:
        fig.suptitle(f"Q-learning Training — {title_suffix}", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)                                # -> ghi file PNG độ phân giải 150 DPI
    plt.close(fig)                                                # -> đóng figure giải phóng RAM
    return out_path                                               # -> Path file ảnh đã lưu


def plot_q_policy_heatmap(
    env: gym.Env,
    q_table: QTable,
    out_path: str | Path,
    title_suffix: str = "",
) -> Path:
    """Vẽ heatmap 2D của ``V(s) = max_a Q(s, a)`` kèm nhãn ô (``S/F/H/G``) và mũi tên chính sách ``pi*(s)``.

    :param env: Môi trường FrozenLake đã khởi tạo (cần ``env.unwrapped.desc``).
    :type env: gym.Env
    :param q_table: Bảng Q đã huấn luyện.
    :type q_table: QTable
    :param out_path: Đường dẫn file ảnh ``.png`` đầu ra.
    :type out_path: str | Path
    :param title_suffix: Chuỗi mô tả cấu hình gắn vào tiêu đề hình.
    :type title_suffix: str
    :return: Đường dẫn file ảnh ``.png`` đã lưu.
    :rtype: Path
    """
    out_path = Path(out_path)                                     # -> Path file ảnh đầu ra
    desc = env.unwrapped.desc.astype(str)                         # -> ndarray shape (4, 4), dtype <U1
    nrows, ncols = desc.shape                                     # -> (4, 4)

    v_grid = np.max(q_table.Q, axis=1).reshape(nrows, ncols)      # -> ndarray shape (4, 4), float64: V(s) = max_a Q(s,a)

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(v_grid, cmap="YlGnBu", vmin=0.0, vmax=1.0)     # -> tô màu theo giá trị V(s) ∈ [0, 1]
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="V(s) = max_a Q(s, a)")

    for r in range(nrows):
        for c in range(ncols):
            s = r * ncols + c                                     # -> int mã state ∈ 0..15
            tile = desc[r, c]                                     # -> 'S', 'F', 'H', hoặc 'G'
            val = v_grid[r, c]                                    # -> float64 giá trị V(s)

            if tile == "H":
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#3b3b3b", alpha=0.88))
                ax.text(c, r, f"{s}: H\n(Lỗ)", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
            elif tile == "G":
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#2ca02c", alpha=0.85))
                ax.text(c, r, f"{s}: G\n(+1)", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
            else:
                arrow = ARROW_SYMBOLS[q_table.best_action(s)]     # -> '←', '↓', '→', hoặc '↑'
                txt_color = "white" if val > 0.55 else "#111111"  # -> tự đổi màu chữ để dễ đọc trên nền đậm/nhạt
                label = f"{s} ({tile})\n{arrow}\n{val:.3f}"
                ax.text(c, r, label, ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    ax.set_xticks(range(ncols))
    ax.set_yticks(range(nrows))
    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title(f"Heatmap V(s) & Chính sách π*(s)\n{title_suffix}" if title_suffix else "Heatmap V(s) & Chính sách π*(s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)                                # -> ghi file PNG 150 DPI
    plt.close(fig)
    return out_path                                               # -> Path file ảnh đã lưu


def plot_eval_comparison(
    random_eval: dict[str, int | float],
    greedy_eval: dict[str, int | float],
    out_path: str | Path,
    title_suffix: str = "",
) -> Path:
    """Vẽ biểu đồ cột đôi so sánh tỉ lệ Thắng / Rơi lỗ / Hết bước giữa Random và Q-learning (Greedy).

    :param random_eval: Kết quả đánh giá của Random Agent từ ``evaluate_policy(env, q_table=None)``.
    :type random_eval: dict
    :param greedy_eval: Kết quả đánh giá của Greedy Agent từ ``evaluate_policy(env, q_table=q_table)``.
    :type greedy_eval: dict
    :param out_path: Đường dẫn file ảnh ``.png`` đầu ra.
    :type out_path: str | Path
    :param title_suffix: Chuỗi mô tả cấu hình gắn vào tiêu đề hình.
    :type title_suffix: str
    :return: Đường dẫn file ảnh ``.png`` đã lưu.
    :rtype: Path
    """
    out_path = Path(out_path)                                     # -> Path file ảnh đầu ra
    labels = ["Thắng (Goal)", "Rơi lỗ (Hole)", "Hết bước (Trunc)"]
    rand_vals = [random_eval["win_rate"], random_eval["hole_rate"], random_eval["trunc_rate"]]  # -> list[float] 3 tỉ lệ %
    q_vals = [greedy_eval["win_rate"], greedy_eval["hole_rate"], greedy_eval["trunc_rate"]]     # -> list[float] 3 tỉ lệ %

    x = np.arange(len(labels))                                    # -> array([0, 1, 2])
    width = 0.35                                                  # -> độ rộng mỗi cột

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars_r = ax.bar(x - width / 2, rand_vals, width, label="Random Baseline", color="#9aa0a6")
    bars_q = ax.bar(x + width / 2, q_vals, width, label="Q-learning (Greedy)", color="#1f77b4")

    for bars in (bars_r, bars_q):
        for bar in bars:
            h = bar.get_height()                                  # -> float chiều cao cột (%)
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Tỉ lệ (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    n_ep = greedy_eval["episodes"]
    title = f"Đánh giá {n_ep} episodes: Random vs Q-learning"
    ax.set_title(f"{title}\n{title_suffix}" if title_suffix else title)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)                                # -> ghi file PNG 150 DPI
    plt.close(fig)
    return out_path                                               # -> Path file ảnh đã lưu
