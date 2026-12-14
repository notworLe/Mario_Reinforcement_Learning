import gymnasium as gym

env = gym.make("CartPole-v1")

# In không gian đầu vào, đầu ra và giới hạn bước
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
print("Max steps / episode:", env.spec.max_episode_steps)

obs, info = env.reset()
total_reward = 0.0
step_count = 0

while True:
    # Choose action
    action = env.action_space.sample()

    # Execute action
    ## Đặc thù mỗi game môi env khác nên số variable khác nhau
    ## obs, reward, info la bắt buộc, truncated, terminate là quy định env của cartpole
    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    step_count += 1

    if terminated or truncated:
        reason = "terminated (luật game)" if terminated else "truncated (hết bước/giờ)"
        print(f"Kết thúc sau {step_count} bước | Lý do: {reason} | Tổng reward: {total_reward}")
        print("Info cuối ván:", info)
        break

env.close()