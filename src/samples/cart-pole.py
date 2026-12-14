import gymnasium as gym

if __name__ == '__main__':

    v_env = gym.make("CartPole-v1", render_mode="human")
    print(f"Observation space: {v_env.observation_space}")
    print(f"Action: {v_env.action_space}")
    print(f"Max steps / episode: {v_env.spec.max_episode_steps}")

    v_obs, v_info = v_env.reset()

    for _ in range(500):
        v_action = v_env.action_space.sample()
        v_obs, v_reward, v_terminated, v_truncated, v_info = v_env.step(v_action)

        if v_terminated or v_truncated:
            v_obs, v_info = v_env.reset()

    v_env.close()