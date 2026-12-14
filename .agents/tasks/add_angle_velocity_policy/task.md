---
title: Add Angle + Angular Velocity Heuristic Policy
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `add_angle_velocity_policy`

## Task Metadata

- **Name:** `add_angle_velocity_policy`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(áp dụng rút gọn cho RL heuristic policy baseline)*
- **Version:** `0.1.0`
- **Priority:** `Medium`

---

## Objective

Bổ sung policy tái sử dụng mới theo luật phản hồi tuyến tính `a = 1 if (theta + theta_dot) > 0 else 0` vào core `src/rl/`, đồng thời cung cấp script chạy thử trong `temp/` để quan sát `(s, a, r, s2)`, lưu log 20 episodes và trực quan hóa `(r, a, θ)` theo thời gian so với baseline `action = 0`.

---

## Background

Sau khi chạy policy cố định `action = 0` (`mdp_action0_rollout`, trụ trung bình `9.50` bước, `20/20` đều `terminated=True`), Kỹ sư muốn thêm một heuristic policy đơn giản phụ thuộc trạng thái (`theta` và `theta_dot`) vào core tái sử dụng trong `src/` để kiểm chứng khả năng giữ cân bằng gậy trên `CartPole-v1`.

---

## Inputs

- **Environment:** `CartPole-v1` (state `[x, v, theta, omega]` với `theta = state[2]`, `theta_dot = omega = state[3]`, action `{0, 1}`).
- **Policy rule:** `a = 1 if (theta + theta_dot) > 0 else 0`.
- **Existing reusable core:**
  - `src/rl/types.py` (`Policy` protocol, `ConstantActionPolicy`, `RolloutConfig`, `Transition`, `EpisodeRecord`)
  - `src/rl/rollout.py` (`run_episode`, `run_rollout`)
  - `src/rl/logger.py` (`save_rollout_logs`, `load_transitions_csv`)
  - `src/evaluation/visualization.py` (`plot_rollout_trajectories`)

---

## Business Requirement

Mở rộng bộ policy tái sử dụng trong `src/rl/` với heuristic cân bằng theo góc và vận tốc góc (`theta + theta_dot`), giữ tương thích ngược hoàn toàn với code hiện tại và hỗ trợ chạy log + vẽ biểu đồ ngay trong `temp/`.

---

## Problem Definition

- **Task:** Cài đặt và kiểm chứng policy `AngleVelocityPolicy` tuân thủ `Policy` protocol trong `src/rl/`.
- **Input:** Vector state 1D có tối thiểu các thành phần `theta` (mặc định index `2`) và `theta_dot` (mặc định index `3`).
- **Output:**
  1. Class `AngleVelocityPolicy` trong `src/rl/policies.py` (export qua `src/rl/__init__.py`).
  2. Script chạy thử trong `temp/mdp_angle_velocity_rollout.py` chạy `20` episodes mặc định (`seed=42`), in mẫu transitions, lưu log CSV/JSON và biểu đồ PNG vào `temp/outputs/mdp_angle_velocity_rollout/`.
  3. Unit & integration tests xác minh logic biên (`>`, `==`, `< 0`), rollout tái lập, logging và visualization.
- **Target:** Policy tuân thủ chính xác luật `a = 1 if (theta + theta_dot) > 0 else 0`, tích hợp mượt với `run_rollout`, `save_rollout_logs`, `plot_rollout_trajectories` (kể cả trường hợp episode kéo dài tới `truncated=True` ở 500 bước).
- **Scope:** `src/rl/policies.py`, `src/rl/__init__.py`, tinh chỉnh nhỏ `src/evaluation/visualization.py` cho episode dài / `truncated=True`, `temp/mdp_angle_velocity_rollout.py`, và mở rộng test trong `test/test_mdp_rollout.py`.
- **Constraints:**
  - Không phá vỡ API hiện có (`ConstantActionPolicy`, `temp/mdp_action0_rollout.py`, `temp/outputs/mdp_action0_rollout/`).
  - Không thêm dependency mới.
  - Không hardcode magic numbers trong policy (cho phép cấu hình `theta_index`, `theta_dot_index`, `theta_weight`, `theta_dot_weight`, `threshold`, mặc định khớp đúng công thức `theta + theta_dot > 0`).
- **Acceptance Criteria:**
  - `AngleVelocityPolicy.select_action(state)` trả `1` khi `theta + theta_dot > 0` và `0` khi `theta + theta_dot <= 0` (bao gồm biên `== 0.0`).
  - Guard kiểm tra `state` có đủ chiều (`ndim == 1`, độ dài vượt `max(theta_index, theta_dot_index)`).
  - Chạy được script trong `temp/` (mặc định `20` episodes, `seed=42`), lưu log CSV/JSON và xuất biểu đồ PNG rõ ràng không đè nhãn kể cả với episode dài.
  - Toàn bộ Smoke Test và Normal Test PASS.

---

## Deliverables

- `src/rl/policies.py` & cập nhật export `src/rl/__init__.py`
- Cập nhật hỗ trợ episode dài & marker `truncated=True` trong `src/evaluation/visualization.py`
- Script chạy thử: `temp/mdp_angle_velocity_rollout.py`
- Artifacts chạy thực tế: `temp/outputs/mdp_angle_velocity_rollout/{transitions.csv, episode_summary.json, mdp_angle_velocity_trajectories.png}`
- Tests: cập nhật `test/test_mdp_rollout.py` + báo cáo tại `.agents/tests/`, `.agents/logs/`, `.agents/knowledge_extraction/`

---

## Assumptions

1. Đặt class `AngleVelocityPolicy` vào module riêng `src/rl/policies.py` (tách dần theo Single Responsibility, đồng thời re-export `ConstantActionPolicy` & `AngleVelocityPolicy` ở `src/rl/__init__.py`, giữ nguyên `src/rl/types.py` để không gây breaking change).
2. Công thức chuẩn hóa với tham số mặc định: `theta_index=2`, `theta_dot_index=3`, `theta_weight=1.0`, `theta_dot_weight=1.0`, `threshold=0.0`, `positive_action=1`, `non_positive_action=0` → mặc định thực hiện đúng `1 if (theta + theta_dot) > 0 else 0`.
3. Giữ nguyên `temp/mdp_action0_rollout.py` và thư mục kết quả cũ; tạo script riêng `temp/mdp_angle_velocity_rollout.py` chạy mặc định `20` episodes (`seed=42`) và lưu vào `temp/outputs/mdp_angle_velocity_rollout/`.
4. Vì policy cân bằng này có thể sống nhiều bước (tới 500 bước/episode), console mặc định in tối đa `20` bước đầu của Episode 0 (`--max-print-steps 20`, truyền `0` để in toàn bộ) để tránh trôi terminal, trong khi file CSV vẫn lưu 100% transitions.

---

## Validation Checklist

- [x] Đã đọc Project Rules (`PROJECT_RULE.md`)
- [x] Đã hiểu Objective và Policy rule
- [x] Inputs & constraints rõ ràng
- [x] Kỹ sư xác nhận Assumptions và duyệt `plan.md`
