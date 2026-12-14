---
title: Execution Log — Add Angle + Angular Velocity Heuristic Policy
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: done
---

# Execution Log: `add_angle_velocity_policy`

## Task

- Task definition: `.agents/tasks/add_angle_velocity_policy/task.md`
- Approved plan: `.agents/tasks/add_angle_velocity_policy/plan.md`

## Objective

Bổ sung policy tái sử dụng `AngleVelocityPolicy` (`a = 1 if (theta + theta_dot) > 0 else 0`) vào `src/rl/`, nâng cấp trực quan hóa cho episode dài / `truncated=True`, và tạo script chạy thử `temp/mdp_angle_velocity_rollout.py` (`20` episodes mặc định) kèm log và biểu đồ `(r, a, θ)`.

## Summary

- Đã tạo `src/rl/policies.py` chứa `AngleVelocityPolicy` (cấu hình hóa không hardcode magic numbers, mặc định thực thi đúng `a = 1 if (theta + theta_dot) > 0 else 0`, kiểm tra shape state 1D & độ dài tối thiểu) và re-export qua `src/rl/__init__.py` (giữ nguyên `ConstantActionPolicy` trong `src/rl/types.py`, không breaking change).
- Đã cập nhật `src/evaluation/visualization.py`: thêm marker tím hình thoi (`D`) cho `truncated=True`, tự ẩn chấm điểm từng step khi `num_steps > 30` để tránh bết nét trên episode dài, và căn chỉnh padding trục X tỷ lệ theo `max_x`.
- Đã tạo script `temp/mdp_angle_velocity_rollout.py` (mặc định `20` episodes, `seed=42`, `--max-print-steps 20` luôn in bước cuối cùng, lưu 100% transitions CSV + JSON + PNG vào `temp/outputs/mdp_angle_velocity_rollout/`).
- Kết quả thực tế trên `20` episodes (`seed=42`): trung bình `485.75` bước (`min=320`, `max=500`, `18/20 truncated`, `2/20 terminated` do lệch biên vị trí xe `|x| > 2.4` dù gậy vẫn thẳng quanh `0°`), vượt xa baseline `action=0` (`mean=9.50` bước).

## Modified Files

### Created
- `src/rl/policies.py`
- `temp/mdp_angle_velocity_rollout.py`
- `temp/outputs/mdp_angle_velocity_rollout/transitions.csv`
- `temp/outputs/mdp_angle_velocity_rollout/episode_summary.json`
- `temp/outputs/mdp_angle_velocity_rollout/mdp_angle_velocity_trajectories.png`
- `.agents/tasks/add_angle_velocity_policy/task.md`
- `.agents/tasks/add_angle_velocity_policy/plan.md`
- `.agents/tests/add_angle_velocity_policy.md`
- `.agents/logs/add_angle_velocity_policy.md`
- `.agents/knowledge_extraction/angle_velocity_policy_analysis.md`

### Modified
- `src/rl/__init__.py`
- `src/evaluation/visualization.py`
- `test/test_mdp_rollout.py`

## Deliverables

- Reusable policy module: `src/rl/policies.py` (`AngleVelocityPolicy`)
- Updated visualization module: `src/evaluation/visualization.py`
- CLI rollout script: `temp/mdp_angle_velocity_rollout.py`
- Expanded test suite: `test/test_mdp_rollout.py` (`7/7 PASS`)
- Verified run artifacts (`20` episodes, `9715` transitions) in `temp/outputs/mdp_angle_velocity_rollout/`

## Test Result

- Chi tiết tại `.agents/tests/add_angle_velocity_policy.md`.
- **Smoke Test:** PASS (`2/2`, `0.002s`)
- **Normal Test:** PASS (`7/7`, `4.533s`) + chạy thực tế `temp/mdp_angle_velocity_rollout.py` và kiểm thử hồi quy `temp/mdp_action0_rollout.py` đều exit code `0`.

## Remaining Issues

- `AngleVelocityPolicy` chỉ sử dụng `(theta, theta_dot)` nên không kiểm soát vị trí xe `x` → có thể trôi vượt `|x| > 2.4` ở các episode dài (quan sát thực tế `2/20` episodes: Ep 14 `x=+2.4045`, Ep 18 `x=-2.4032`). Nếu muốn đạt `20/20` truncated (`500` steps), bước tiếp theo có thể bổ sung thành phần hồi tiếp theo `(x, v)` hoặc so sánh với policy học bằng RL (DQN/PPO).
- Biểu đồ `Action a_t` với bang-bang controller trong 500 bước dao động `0 ↔ 1` rất dày đặc; hiện hiển thị chính xác toàn bộ chu kỳ, nếu về sau cần phóng to cửa sổ bước đầu (vd 0–50) có thể bổ sung tham số zoom tùy chọn trong `visualization.py`.
