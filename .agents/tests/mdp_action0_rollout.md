---
title: Test Report — MDP Action-0 Rollout
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: passed
---

# Testing Report: `mdp_action0_rollout`

## Summary

Toàn bộ kiểm thử 2 tầng (**Smoke Test** → **Normal Test**) đều **PASS**. Một lỗi hiển thị nhẹ (legend đè nhẹ lên điểm dữ liệu/đường ngưỡng trên ảnh PNG) đã được phát hiện khi kiểm tra trực quan, sửa trong `src/evaluation/visualization.py` và chạy lại toàn bộ bộ test thành công.

---

## Executed Tests

### 1. Smoke Test
- **Purpose:** Xác minh `src.rl` và `src.evaluation` resolve đúng vào workspace hiện tại (không bị đụng namespace `src` của repo khác trong venv) và chạy 1 episode `CartPole-v1` với `ConstantActionPolicy(0)` không lỗi runtime, state 4 chiều, `θ` tăng vượt ngưỡng `+12°` và `terminated=True`.
- **Command:** `python test/test_mdp_rollout.py TestMDPRollout.test_imports_resolve_to_workspace_src TestMDPRollout.test_smoke_single_episode_action0_terminates_with_increasing_theta -v`
- **Result:** **PASS** (`2/2` tests, `0.011s`)

### 2. Normal Test — Unit & Integration Suite
- **Purpose:** Kiểm tra tái lập 20 episodes với `seed=42`, round-trip ghi/đọc `transitions.csv` + `episode_summary.json`, xuất file PNG hợp lệ từ cả bộ nhớ và CSV, và guard kiểm tra input không hợp lệ.
- **Command:** `python -m unittest discover -s test -p "test_mdp_rollout.py" -v`
- **Result:** **PASS** (`5/5` tests, `2.384s`)

### 3. Normal Test — End-to-End Script Execution & Visual Inspection
- **Purpose:** Chạy trực tiếp `temp/mdp_action0_rollout.py` từ cả repo root và từ thư mục `temp/` với cấu hình mặc định (`CartPole-v1`, `action=0`, `episodes=20`, `seed=42`), kiểm tra console output `(s, a, r, s2)`, log CSV/JSON và kiểm tra trực quan biểu đồ PNG.
- **Command:** `python temp/mdp_action0_rollout.py` và `Set-Location temp; python mdp_action0_rollout.py`
- **Result:** **PASS** (exit code `0`)

---

## Failed Tests

- **Lần chạy lệnh thử đầu tiên (`python -m unittest test.test_mdp_rollout...`):** Bị `ModuleNotFoundError` do thư mục `test/` trùng tên với package stdlib `test` của Python (RCA: không phải lỗi code, sửa bằng cách dùng `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` hoặc chạy trực tiếp `python test/test_mdp_rollout.py`).
- **Kiểm tra trực quan ảnh lần 1:** Legend ở góc trên trái của Panel 1 & Panel 3 chạm vào đường dữ liệu/đường ngưỡng `+12°` → đã chuyển legend sang `lower right` tại `src/evaluation/visualization.py`, chạy lại toàn bộ test và xác minh trực quan ảnh PNG lần 2 sạch hoàn toàn.

---

## Evidence

- **Console output mẫu (Episode 0, `seed=42`):**
  - `step=00`: `theta: +0.0359 -> +0.0363 rad (+2.05 -> +2.08 deg) | terminated=False`
  - `step=07`: `theta: +0.1675 -> +0.2117 rad (+9.60 -> +12.13 deg) | terminated=True`
- **Thống kê tổng hợp 20 episodes (`seed=42..61`):**
  - `total_transitions = 190` (`transitions.csv` gồm `191` dòng = 1 header + 190 transitions)
  - `steps min / mean / max = 8 / 9.50 / 10` (`std = 0.67`)
  - `terminated = 20 / 20`, `truncated = 0 / 20`
- **Artifacts đã xác minh:**
  - `temp/outputs/mdp_action0_rollout/transitions.csv`
  - `temp/outputs/mdp_action0_rollout/episode_summary.json`
  - `temp/outputs/mdp_action0_rollout/mdp_action0_trajectories.png` (PNG hợp lệ, 3 subplot `r`, `a`, `θ` rõ ràng, không đè chữ)

---

## Recommendation

**Ready for Logging** (`LOGGING.md`).
