import gymnasium as gym

env = gym.make("FrozenLake-v1", map_name="4x4", render_mode="human")

# In không gian đầu vào, đầu ra và giới hạn bước
print("Observation space:", env.observation_space) # 0 to 15
print("Action space:", env.action_space) # 0 to 3
print("Max steps / episode:", env.spec.max_episode_steps)

obs, info = env.reset()
total_reward = 0.0
step_count = 0


while True:
    # Choose action random policy
    action = env.action_space.sample()  # 0 1

    obs, reward, terminated, truncated, info = env.step(action)  # R(s, a) +1 reward

    total_reward += reward
    step_count += 1

    if terminated or truncated:
        reason = "terminated (luật game)" if terminated else "truncated (hết bước/giờ)"
        print(f"Kết thúc sau {step_count} bước | Lý do: {reason} | Tổng reward: {total_reward}")
        print("Info cuối ván:", info)
        break

env.close()