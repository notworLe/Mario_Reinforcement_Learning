---
title: Execution Log — MDP Action-0 Rollout
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: done
---

# Execution Log: `mdp_action0_rollout`

## Task

- Task definition: `.agents/tasks/mdp_action0_rollout/task.md`
- Approved plan: `.agents/tasks/mdp_action0_rollout/plan.md`

## Objective

Xây dựng bộ module tái sử dụng cho rollout MDP, ghi log và trực quan hóa trong `src/`, đồng thời tạo script chạy thử `CartPole-v1` với chính sách cố định `action = 0` (`20` episodes mặc định) trong `temp/` để in rõ `(s, a, r, s2)`, lưu log và vẽ biểu đồ `r`, `a`, `θ` theo thời gian.

## Summary

- Đã xây dựng mới 2 subpackage tái sử dụng trong `src/` theo nguyên tắc Single Responsibility:
  - `src/rl/` (`types.py`, `rollout.py`, `logger.py`): định nghĩa cấu trúc `Transition`, `EpisodeRecord`, `RolloutConfig`, `Policy`, `ConstantActionPolicy`; runner `run_episode`/`run_rollout` có kiểm soát seed và callback theo bước; logger xuất/đọc `transitions.csv` và `episode_summary.json`.
  - `src/evaluation/` (`visualization.py`): vẽ biểu đồ 3 subplot đồng bộ theo `step` cho `Reward r_t` (+ Cumulative Return), `Action a_t`, và `Pole Angle θ_t` (song song đơn vị `deg` & `rad`, có đường ngưỡng `±12°` và marker `terminated=True`), dùng `FigureCanvasAgg` an toàn cho headless.
- Đã tạo script thực thi `temp/mdp_action0_rollout.py` nhận cấu hình qua CLI (mặc định `CartPole-v1`, `action=0`, `episodes=20`, `seed=42`), in chi tiết `(s, a, r, s2)` kèm `θ` & `terminated`, lưu log và xuất biểu đồ vào `temp/outputs/mdp_action0_rollout/`.
- Đã kiểm chứng toàn bộ qua Smoke Test, Normal Test (`test/test_mdp_rollout.py`), chạy thực tế từ cả repo root và từ `temp/`, và kiểm tra trực quan biểu đồ PNG.

## Modified Files

### Created
- `src/rl/__init__.py`
- `src/rl/types.py`
- `src/rl/rollout.py`
- `src/rl/logger.py`
- `src/evaluation/__init__.py`
- `src/evaluation/visualization.py`
- `temp/mdp_action0_rollout.py`
- `test/test_mdp_rollout.py`
- `.agents/tasks/mdp_action0_rollout/task.md`
- `.agents/tasks/mdp_action0_rollout/plan.md`
- `.agents/tests/mdp_action0_rollout.md`
- `.agents/logs/mdp_action0_rollout.md`

### Untouched (Verified within scope)
- `src/objects.py`, `src/samples/*`, `temp/temp1.py`, `labs/*`, `docs/*`, `pyproject.toml`

## Deliverables

- Reusable RL rollout & logging core: `src/rl/`
- Reusable RL visualization module: `src/evaluation/visualization.py`
- Runnable CLI demo script: `temp/mdp_action0_rollout.py`
- Automated test suite: `test/test_mdp_rollout.py`
- Generated run artifacts (`20` episodes, `seed=42`, `190` transitions):
  - `temp/outputs/mdp_action0_rollout/transitions.csv`
  - `temp/outputs/mdp_action0_rollout/episode_summary.json`
  - `temp/outputs/mdp_action0_rollout/mdp_action0_trajectories.png`

## Test Result

- Chi tiết đầy đủ tại `.agents/tests/mdp_action0_rollout.md`.
- **Smoke Test:** PASS (`2/2`, `0.011s`) — xác nhận đường dẫn import `src.rl` / `src.evaluation` đúng workspace và 1 episode `action=0` kết thúc với `terminated=True`, `θ > +12°`.
- **Normal Test:** PASS (`5/5`, `2.384s`) + chạy thực tế `temp/mdp_action0_rollout.py` (cả từ repo root và từ `temp/`): `20/20` episodes `terminated=True`, số bước `min/mean/max = 8 / 9.50 / 10`, tổng `190` transitions khớp CSV & JSON, biểu đồ PNG hợp lệ và sạch nhãn.

## Remaining Issues

- `Mario_Reinforcement.egg-info/top_level.txt` hiện rỗng và virtualenv dùng chung namespace `src` giữa nhiều project editable; hiện đã xử lý an toàn bằng `sys.path.insert(0, str(REPO_ROOT))` trong entrypoint và test, nhưng về lâu dài nếu muốn `import` trực tiếp từ bất kỳ thư mục nào không cần chèn `sys.path`, Kỹ sư nên cân nhắc đổi tên package chính của repo (hoặc dùng virtualenv riêng cho dự án).
- Thư mục kiểm thử hiện đặt tên `test/` (số ít) trùng với package chuẩn `test` của Python, nên cần chạy `python -m unittest discover -s test -p "test_*.py"` thay vì `python -m unittest test.<module>`.
