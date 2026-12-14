---
title: Execution Log — Full-State Linear Policy Experiment & MDP Docs
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: done
---

# Execution Log: `mdp_full_state_policy_experiment`

## Task

- Task definition: `.agents/tasks/mdp_full_state_policy_experiment/task.md`
- Approved plan: `.agents/tasks/mdp_full_state_policy_experiment/plan.md`

## Objective

Thêm `LinearStatePolicy` (`a = 1 if (0.05*x + 0.1*x_dot + θ + θ_dot) > 0 else 0`) vào `src/rl/policies.py`, chạy thí nghiệm có kiểm soát `20` episodes (`seed=42..61`), và gom báo cáo ngắn gọn toàn chuỗi 3 bước vào `docs/mdp/README.md`.

## Summary

- Đã bổ sung `LinearStatePolicy` tổng quát và hằng `CARTPOLE_FULL_STATE_WEIGHTS = (0.05, 0.1, 1.0, 1.0)` vào `src/rl/policies.py` (export qua `src/rl/__init__.py`).
- Đã tạo `temp/mdp_full_state_rollout.py` và chạy thực tế `20` episodes (`seed=42..61`): đạt **`500 / 500.00 / 500`** bước (`20/20 truncated`, `0/20 terminated`, `10,000` transitions, `max|x| = 1.7352`, `max|θ| = 3.19°`), xác nhận giả thuyết khắc phục hoàn toàn lỗi trôi xe của `AngleVelocityPolicy`.
- Đã gom toàn bộ báo cáo chuỗi thực nghiệm MDP ngắn gọn (3 bước + bảng so sánh + phân tích ngắn) vào `docs/mdp/README.md` và xóa bản trùng cũ `docs/pipelines/experiment.md` (cùng thư mục rỗng `docs/pipelines/`).

## Modified Files

### Created
- `temp/mdp_full_state_rollout.py`
- `temp/outputs/mdp_full_state_rollout/transitions.csv`
- `temp/outputs/mdp_full_state_rollout/episode_summary.json`
- `temp/outputs/mdp_full_state_rollout/mdp_full_state_trajectories.png`
- `docs/mdp/README.md`
- `.agents/tasks/mdp_full_state_policy_experiment/task.md`
- `.agents/tasks/mdp_full_state_policy_experiment/plan.md`
- `.agents/tests/mdp_full_state_policy_experiment.md`
- `.agents/logs/mdp_full_state_policy_experiment.md`

### Modified
- `src/rl/policies.py`
- `src/rl/__init__.py`
- `test/test_mdp_rollout.py`
- `.agents/knowledge_extraction/angle_velocity_policy_analysis.md` *(bổ sung kết quả kiểm chứng full-state feedback)*

### Removed (Moved to `docs/mdp/`)
- `docs/pipelines/experiment.md` (và thư mục rỗng `docs/pipelines/`)

## Deliverables

- `LinearStatePolicy` & `CARTPOLE_FULL_STATE_WEIGHTS` trong `src/rl/policies.py`
- Script & artifacts bước 3: `temp/mdp_full_state_rollout.py` & `temp/outputs/mdp_full_state_rollout/*`
- Tài liệu tổng hợp ngắn gọn: `docs/mdp/README.md`
- Bộ test `test/test_mdp_rollout.py` (`9/9 PASS`)

## Test Result

- Chi tiết tại `.agents/tests/mdp_full_state_policy_experiment.md`.
- **Smoke Test:** PASS (`2/2`, `0.003s`)
- **Normal Test:** PASS (`9/9`, `6.997s`) + script thực tế exit code `0` + `18/18` links & metrics trong `docs/mdp/README.md` khớp 100%.

## Remaining Issues

- Không có. Heuristic full-state đạt trần `500/500` trên `CartPole-v1` (`20/20` episodes, `seed=42..61`), sẵn sàng làm mốc chuẩn định lượng cho các bước học RL (Tabular Q-Learning / DQN / PPO) tiếp theo.
