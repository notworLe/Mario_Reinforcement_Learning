---
title: Lab 2 — Outline (FrozenLake 4x4)
doc_type: Lab Outline
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-27
updated: 2026-12-27
version: 1.0.0
status: draft
---

# Overall
**Purpose:** Báo cáo Lab 2 chi tiết, bản chính thức.  
**Description:** Mô tả vấn đề một cách chi tiết.  
**References:** 


## Environment

- **Docs:** <https://gymnasium.farama.org/environments/toy_text/frozen_lake/>
- **Code sample:** [Code](../scripts/fronze_lake.py)
- **Note:** With 4x4 map.
- stochastic environment: môi trường ngẫu nhiên. (`is_slippery`)
- Model free.

### Observation space

- Discrete(16).
- **Current position:** `current_row * ncols + current_col`
- Started state: at state 0 [0,0].
### Action space

- **Action space:** 1d 4 elements left, down, right, up.

### Terminate

The episode ends if the following happens:

1. Termination:
   - The player moves into a hole.
   - The player reaches the goal: `max(nrow) * max(ncol) - 1.`
2. Truncation:
   - The length of the episode is 100 for FrozenLake4x4, 200 for FrozenLake8x8.

### Reward
**Sparse reward:** Chỉ +1 reward khi thắng, không có mỗi action.  
Default reward schedule:

- Reach goal: +1
- Reach hole: 0
- Reach frozen: 0

## Cơ sở lý thuyết
### Q-Table


## Baseline
Baseline đơn giản với random agent.  

### 