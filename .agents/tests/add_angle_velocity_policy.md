---
title: Test Report — Add Angle + Angular Velocity Heuristic Policy
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: passed
---

# Testing Report: `add_angle_velocity_policy`

## Summary

Toàn bộ kiểm thử 2 tầng (**Smoke Test** → **Normal Test**) và kiểm thử hồi quy cho baseline `action=0` đều **PASS** (`7/7` unit/integration tests + end-to-end script + visual check biểu đồ PNG).

---

## Executed Tests

### 1. Smoke Test
- **Purpose:** Xác minh đường dẫn import `src.rl` / `src.evaluation` thuộc workspace hiện tại và xác minh `AngleVelocityPolicy` trả đúng `1` khi `theta + theta_dot > 0`, `0` khi `<= 0` (kể cả biên `0.0`), và chặn input thiếu chiều / sai shape / index âm.
- **Command:** `python test/test_mdp_rollout.py TestMDPRollout.test_imports_resolve_to_workspace_src TestMDPRollout.test_angle_velocity_policy_decision_rule_and_guards -v`
- **Result:** **PASS** (`2/2` tests, `0.002s`)

### 2. Normal Test — Full Suite & Regression
- **Purpose:** Chạy toàn bộ bộ test (bao gồm cả tests cũ của `ConstantActionPolicy(0)` và tests mới cho `AngleVelocityPolicy`: tính tái lập 20 episodes, kiểm tra mọi transition khớp công thức, round-trip CSV/JSON, xuất PNG hợp lệ cho episode dài tới `500` bước).
- **Command:** `python -m unittest discover -s test -p "test_mdp_rollout.py" -v`
- **Result:** **PASS** (`7/7` tests, `4.533s`)

### 3. Normal Test — End-to-End Script & Baseline Regression
- **Purpose:** Chạy trực tiếp `temp/mdp_angle_velocity_rollout.py` (`20` episodes, `seed=42`), kiểm tra trực quan `mdp_angle_velocity_trajectories.png` và chạy hồi quy `temp/mdp_action0_rollout.py`.
- **Commands:**
  - `python temp/mdp_angle_velocity_rollout.py`
  - `python temp/mdp_action0_rollout.py`
- **Result:** **PASS** (exit code `0` cả 2 script)

---

## Failed Tests

Không có.

---

## Evidence

- **`AngleVelocityPolicy` (`20` episodes, `seed=42..61`):**
  - `total_transitions = 9715`
  - `steps min / mean / max = 320 / 485.75 / 500` (`std = 44.36`)
  - `truncated = 18/20` (đạt tối đa `500` bước), `terminated = 2/20`
  - Error analysis 2 episode `terminated`:
    - Episode 14 (`395` steps): `final_x = +2.4045` (> `+2.4`), `final_theta = -0.10°`
    - Episode 18 (`320` steps): `final_x = -2.4032` (< `-2.4`), `final_theta = +0.27°`
- **Baseline regression (`temp/mdp_action0_rollout.py`, `20` episodes, `seed=42`):**
  - Không đổi so với trước: `total_transitions = 190`, `steps min / mean / max = 8 / 9.50 / 10`, `terminated = 20/20`.
- **Artifacts đã xác minh:**
  - `temp/outputs/mdp_angle_velocity_rollout/transitions.csv`
  - `temp/outputs/mdp_angle_velocity_rollout/episode_summary.json`
  - `temp/outputs/mdp_angle_velocity_rollout/mdp_angle_velocity_trajectories.png` (PNG rõ nét, hiển thị đầy đủ cả marker đỏ `X` `terminated=True` và marker tím `D` `truncated=True`, góc `θ` dao động ổn định quanh `0°` trong biên `±12°`).

---

## Recommendation

**Ready for Logging** (`LOGGING.md`).
