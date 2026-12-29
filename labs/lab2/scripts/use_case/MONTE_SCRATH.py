# PATH
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))



import gymnasium as gym
import numpy as np
from model import QTable
from algorithm import epsilon_greedy

GAMMA, EPSILON = 0.99, 0.1
ALPHA = 0.1
N_EPISODE = 10000
SEED = 248

# 1. Environment
v_objEnv = gym.make("FrozenLake-v1")


# 2. Data structure
v_objQ_Table = QTable(v_objEnv.observation_space.n, v_objEnv.action_space.n)

wins = 0

for i in range(N_EPISODE):
    v_objState, _ = v_objEnv.reset(seed=SEED + i) # + 1 để mooi

    v_listEpisode = []  # Sổ ghi nhật ký

    # Log
    print(f"Episode: {i}")
    while True:
        v_iAction = epsilon_greedy(v_objQ_Table, v_objState, EPSILON)
        v_objNext_State, v_iReward, v_boolTerm, v_boolTruncate, info = v_objEnv.step(v_iAction)

        # (2) GHI NHẬT KÝ TRƯỚC `if break`!
        v_listEpisode.append((v_objState, v_iAction, float(v_iReward))) # s a r

        if v_boolTerm or v_boolTruncate:
            wins += int(v_iReward > 0)
            break

        # Log
        # print(v_objState, v_iAction, v_objNext_State, v_iReward)

        # Finally
        v_objState = v_objNext_State

    # (3) KẾT THÚC VÁN -> Lội ngược từ bước cuối về bước đầu để tính Return G và
    # Update Q
    G = 0.0
    for s, a, r in reversed(v_listEpisode):
        G = r + GAMMA * G
        v_objQ_Table[s, a] = v_objQ_Table[s, a] + ALPHA * (G - v_objQ_Table[s, a])

print(f"Tỉ lệ thắng sau khi học: {wins}/{N_EPISODE} ({(wins/N_EPISODE) * 100}%)")