import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# Environment
env = gym.make('FrozenLake-v1')
env.reset()

# Q-table
Q = np.zeros([env.observation_space.n, env.action_space.n])
print(Q)

# SARSA
ALPHA = 0.1
GAMMA = 0.99
EPSILON = 0.1
N_EPISODE = 1000

# Training
reward_sarsa = []
step_per_episode = []

for i in range(N_EPISODE):
    state = env.reset()

    if np.random.rand() < EPSILON:
        action = env.action_space.sample()
    else:
        action = np.argmax(Q[action, :])


    while True:
        state_next, reward, terminated, truncated, info = env.step(action)  # R(s, a) +1 reward

        if np.random.rand() < EPSILON:
            new_action = env.action_space.sample()
        else:
            new_action = np.argmax(Q[new_state, :])


        Q[state, action] += ALPHA * (
            reward + GAMMA * Q[new_state, new_action] - Q[state, action]
        )
