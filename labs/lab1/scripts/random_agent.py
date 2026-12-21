import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


class RandomAgent:
    """Agent cơ bản (baseline): luôn chọn hành động ngẫu nhiên, không học từ kinh nghiệm."""

    def __init__(self, action_space: gym.Space) -> None:
        self.action_space = action_space

    def select_action(self, obs: np.ndarray) -> int:
        # Không sử dụng obs — chỉ bốc ngẫu nhiên từ tập hành động hợp lệ
        return self.action_space.sample()


def evaluate_random_agent(
    env_id: str = "CartPole-v1",
    num_episodes: int = 200,
    seed: int = 248,
) -> np.ndarray:
    """Chạy Random Agent trong `num_episodes` ván và trả về mảng tổng reward mỗi episode."""
    # Không bật render_mode="human" để chạy nhanh hàng trăm episode
    env = gym.make(env_id)
    env.action_space.seed(seed)
    agent = RandomAgent(env.action_space)

    episode_rewards = np.zeros(num_episodes, dtype=np.float32)

    for ep in range(num_episodes):
        # Đổi seed theo từng episode để vừa đa dạng vừa tái lập được (reproducible)
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0

        while True:
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)

            if terminated or truncated:
                break

        episode_rewards[ep] = total_reward

    env.close()
    return episode_rewards


def moving_average(values: np.ndarray, window: int = 20) -> np.ndarray:
    """Tính trung bình trượt với cửa sổ `window` episode."""
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curve(
    env_id: str,
    seed: int,
    rewards: np.ndarray,
    output_path: Path,
    window: int = 20,
    show: bool = True,
) -> None:
    """Vẽ và lưu biểu đồ learning curve (reward theo episode, trung bình trượt & trung bình tích lũy)."""
    episodes = np.arange(1, len(rewards) + 1)
    running_mean = np.cumsum(rewards) / episodes
    ma = moving_average(rewards, window=window)
    overall_mean = float(np.mean(rewards))

    plt.figure(figsize=(10, 5))
    plt.plot(episodes, rewards, alpha=0.35, color="#4C78A8", label="Reward từng episode")
    plt.plot(
        episodes[window - 1 :],
        ma,
        color="#F58518",
        linewidth=2.0,
        label=f"Trung bình trượt ({window} episodes)",
    )
    plt.plot(
        episodes,
        running_mean,
        color="#E45756",
        linewidth=2.0,
        label="Reward trung bình tích lũy",
    )
    plt.axhline(
        overall_mean,
        color="#54A24B",
        linestyle="--",
        linewidth=1.5,
        label=f"Trung bình toàn bộ ({overall_mean:.2f})",
    )

    plt.title(f"{env_id} — Random Agent Learning Curve ({len(rewards)} episodes) - Seed: {seed}")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"Đã lưu biểu đồ tại: {output_path}")

    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1: Đánh giá Random Agent trên CartPole-v1 & MountainCar-v0")
    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        help="Tên môi trường Gymnasium (vd: CartPole-v1, MountainCar-v0)",
    )
    parser.add_argument("--episodes", type=int, default=200, help="Số episode chạy (>= 100)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định để tái lập kết quả")
    parser.add_argument("--window", type=int, default=20, help="Cửa sổ trung bình trượt")
    parser.add_argument("--no-show", action="store_true", help="Chỉ lưu ảnh PNG, không mở cửa sổ biểu đồ")
    args = parser.parse_args()

    if args.episodes < 100:
        raise ValueError("Cần chạy ít nhất 100 episodes theo yêu cầu Lab 1.")

    rewards = evaluate_random_agent(
        env_id=args.env,
        num_episodes=args.episodes,
        seed=args.seed,
    )

    half = args.episodes // 2
    print(f"=== Kết quả Random Agent — {args.env} ({args.episodes} episodes, seed={args.seed}) ===")
    print(f"Reward trung bình : {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Min / Max reward  : {np.min(rewards):.0f} / {np.max(rewards):.0f}")
    print(f"Nửa đầu ({half} ep)  : {np.mean(rewards[:half]):.2f}")
    print(f"Nửa sau ({half} ep)  : {np.mean(rewards[half:]):.2f}")

    output_dir = Path(__file__).resolve().parent.parent / "outputs" / "phase1"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        "random_agent_learning_curve.png"
        if args.env == "CartPole-v1"
        else f"random_agent_{args.env.lower().replace('-', '_')}_learning_curve.png"
    )
    output_path = output_dir / filename
    plot_learning_curve(
        env_id=args.env,
        seed=args.seed,
        rewards=rewards,
        output_path=output_path,
        window=args.window,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
